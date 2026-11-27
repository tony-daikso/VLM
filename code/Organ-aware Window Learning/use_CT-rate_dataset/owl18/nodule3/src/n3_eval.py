#!/usr/bin/env python3
"""肺結節三類 — evaluation + report.md.

Every candidate (stack set / single probe) is scored on train 5-fold OOF only; the final cumulative-head model and the
final softmax model are chosen on OOF (mean of head-A and head-B OOF AUROC; softmax: OvR macro), and ONLY those two
(plus the current binary reference) are scored on dev, once. Patient-cluster bootstrap 1000x (RADAR boot_weights) for
all CIs; paired deltas use the same bootstrap draws. test_locked is never loaded.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import n3_common as C3
from n3_common import B, O3, auroc, matched_auc, fm

NB = 1000
SET_ZH = {
    "F1": "舊 8 個二元 base（5 RADAR＋3 OWL）", "F2": "舊 8 base＋opt6 肺結節頭", "F3": "F2＋其他 17 類交叉分數",
    "F4": "F3＋本次 embedding probe", "R2": "只有 RADAR（舊 base＋opt6 RADAR 頭）", "O2": "只有 OWL（舊 base＋opt6 OWL 頭）",
    "R4": "只有 RADAR＋本次 RADAR probe", "O4": "只有 OWL＋本次 OWL probe", "Re": "只有本次 RADAR probe", "Oe": "只有本次 OWL probe",
    "Me": "只有本次 OWL＋RADAR 線性 probe",
    "NR": "新頭：RADAR 5 base（現有程式重訓 A/B）", "NO": "新頭：OWL E2（unit z-score，逐頭 mean/max）",
    "NRO": "新頭：RADAR 5 base＋OWL E2（比照 stack_radar5_owl3）", "NROb": "NRO＋舊二元 base＋opt6",
    "NROe": "NROb＋本次 embedding probe", "NRe": "只有 RADAR：新 5 base＋舊 RADAR base＋RADAR probe",
    "NOe": "只有 OWL：新 E2＋舊 OWL base＋OWL probe",
}
REF_DIR = os.path.join(B, "opt6", "final", "v6")      # current best binary lung_nodule (OOF .706 / dev .688)


def wauc(y, p, Wb, rows):
    ok = ~np.isnan(y[rows])
    r = rows[ok]
    return C3.RM.wauc_boot(y[r], p[r], Wb[:, torch.from_numpy(r)])


def auc_ci(y, p, Wb, rows):
    pt = auroc(y[rows], p[rows])
    b = wauc(y, p, Wb, rows)
    return pt, np.nanpercentile(b, [2.5, 97.5]), b


def tasks(D, idx):
    """row subsets (positions inside idx) + labels for the AUROC tasks."""
    c = D.cls[idx]
    n = np.arange(len(idx))
    return {
        "A 任何 vs 陰性": (D.y_any[idx], n[~np.isnan(c)], "pa"),
        "B 確定 vs 其他": (D.y_def[idx], n[~np.isnan(c)], "pb"),
        "確定 vs 陰性": ((c == 2).astype(float), n[(c == 0) | (c == 2)], "pb"),
        "可能 vs 陰性（分數 P_A）": ((c == 1).astype(float), n[(c == 0) | (c == 1)], "pa"),
        "可能 vs 陰性（分數 P(可能)）": ((c == 1).astype(float), n[(c == 0) | (c == 1)], "p1"),
    }


def score_model(D, idx, s, Wb, with_ci=True):
    """s: dict pa, pb, P3 (n x 3). returns dict of metrics (+ bootstrap arrays for paired deltas)."""
    out, boots = {}, {}
    sc = {"pa": s["pa"], "pb": s["pb"], "p1": s["P3"][:, 1]}
    for nm, (y, rows, key) in tasks(D, idx).items():
        if with_ci:
            pt, ci, b = auc_ci(y, sc[key], Wb, rows)
            out[nm] = (pt, ci); boots[nm] = b
        else:
            out[nm] = (auroc(y[rows], sc[key][rows]), None)
    c = D.cls[idx]; ok = np.where(~np.isnan(c))[0]
    per = []
    bb = []
    for k in range(3):
        y = (c == k).astype(float)
        if with_ci:
            pt, ci, b = auc_ci(y, s["P3"][:, k], Wb, ok); per.append(pt); bb.append(b)
        else:
            per.append(auroc(y[ok], s["P3"][ok, k]))
    mac = float(np.mean(per))
    out["3 類 OvR macro"] = (mac, np.nanpercentile(np.mean(bb, 0), [2.5, 97.5]) if with_ci else None)
    if with_ci:
        boots["3 類 OvR macro"] = np.mean(bb, 0)
    for k in range(3):
        out[f"OvR {C3.CLS_ZH[k]}"] = (per[k], None)
    yb = D.y_def[idx]
    out["B 年齡配對（±2 歲）"] = (matched_auc(yb, s["pb"], D.age[idx]), None)
    return out, boots


def class_table(D, idx, s, ta, tb, Wb=None):
    c = D.cls[idx]; ok = ~np.isnan(c)
    yh = C3.predict3(s["pa"], s["pb"], ta, tb)
    Cm = C3.confusion(c[ok], yh[ok])
    sens = Cm.diagonal() / Cm.sum(1).clip(1); ppv = Cm.diagonal() / Cm.sum(0).clip(1)
    k = C3.qwk(c[ok].astype(int), yh[ok])
    ci = None
    if Wb is not None:
        cnt = Wb[:200].numpy().astype(int)        # 200 patient-bootstrap draws for the kappa CI
        okr = np.where(ok)[0]
        ks = []
        for w in cnt:
            r = np.repeat(okr, w[okr])
            ks.append(C3.qwk(c[r].astype(int), yh[r]))
        ci = np.percentile(ks, [2.5, 97.5])
    return Cm, sens, ppv, k, ci


def load_set(path, D, kind):
    """kind cum: columns A, B, cum_p*; soft: soft_p*. returns {'oof': s, 'dev': s}."""
    out = {}
    for part, rows in (("oof", D.tr), ("dev", D.dv)):
        x = C3.read_scores(path, D.vol[rows], None)
        if kind == "cum":
            P3 = x[["cum_p0", "cum_p1", "cum_p2"]].values
            out[part] = {"pa": x["A"].values, "pb": x["B"].values, "P3": P3}
        else:
            P3 = x[["soft_p0", "soft_p1", "soft_p2"]].values
            out[part] = {"pa": 1 - P3[:, 0], "pb": P3[:, 2], "P3": P3}
    return out


def load_ref(D):
    out = {}
    for part, rows in (("oof", D.tr), ("dev", D.dv)):
        p = C3.read_scores(REF_DIR, D.vol[rows])
        out[part] = {"pa": p, "pb": p, "P3": C3.cum_to3(p, p * 0)}   # binary model: P3 only for shape (not reported)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack-dir", default=os.path.join(O3, "stack"))
    ap.add_argument("--sets", default=None, help="comma list of stack sets to compare (default: all with scores)")
    ap.add_argument("--final-cum", default=None, help="force the final cumulative set (default: OOF-best)")
    ap.add_argument("--final-soft", default=None)
    ap.add_argument("--out", default=os.path.join(O3, "report"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = C3.load_rows()
    cpu = torch.device("cpu")
    Wo = C3.RM.boot_weights(D.pid[D.tr], NB, 0, cpu)
    Wd = C3.RM.boot_weights(D.pid[D.dv], NB, 1, cpu)
    summ = pd.read_csv(os.path.join(a.stack_dir, "summary_oof.csv")).drop_duplicates("set", keep="last")
    sets = a.sets.split(",") if a.sets else [s for s in summ.set if os.path.exists(os.path.join(a.stack_dir, s, "oof_scores.csv"))]
    summ = summ.set_index("set").loc[sets]
    fc = a.final_cum or (summ.oof_A + summ.oof_B).idxmax()
    fs = a.final_soft or summ.oof_soft_ovr.idxmax()
    ref = load_ref(D)
    L = ["# 肺結節三類（陰性／可能／確定）— 標籤、模型與評估\n",
         "標籤：v6 報告抽取（`n3_labels.py`）；確定＝陽性且最大徑 ≥5 mm；可能＝陽性且 <5 mm／微小字眼／沒寫大小；陰性＝absent／unmentioned；"
         "uncertain 遮罩。評估以 train 5-fold OOF（split.csv fold）為主；dev 只對 OOF 選出的最終模型評一次；test_locked 未讀。"
         f"CI＝病人層級 bootstrap {NB} 次（kappa 為 200 次）。\n"]
    # ---- distribution
    st = open(os.path.join(O3, "labels", "label_stats_train_dev.md")).read()
    L += ["## 1. 三類分布\n", st.split("## 三類分布")[1].split("## 大小來源")[0].strip(), ""]
    L += ["### 沒寫大小但寫 mass／腫瘤／轉移\n", st.split("待使用者決定）")[1].strip(), ""]
    # ---- OOF comparison of all sets
    L += ["## 2. 各模型 train OOF AUROC（堆疊層，巢狀 OOF）\n",
          "| 模型組 | 輸入 | 特徵數 | 頭 A 任何 vs 陰性 | 頭 B 確定 vs 其他 | 3 類 OvR macro（累積頭推導） | softmax：A | softmax：B | softmax：OvR macro |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, r in summ.iterrows():
        L.append(f"| {s}：{SET_ZH.get(s, '')} | {r.blocks} | {r.n_feat} | {fm(r.oof_A)} | {fm(r.oof_B)} | {fm(r.oof_cum_ovr)} | {fm(r.oof_soft_A)} | {fm(r.oof_soft_B)} | {fm(r.oof_soft_ovr)} |")
    pr = ref["oof"]
    L.append(f"| 現行二元最佳（opt6 final v6） | 二元肺結節分數 | – | {fm(auroc(D.y_any[D.tr], pr['pa']))} | {fm(auroc(D.y_def[D.tr], pr['pa']))}（同一分數） | – | – | – | – |")
    # ---- embedding probes (single models)
    er = os.path.join(O3, "emb", "runs")
    if os.path.isdir(er):
        L += ["\n## 3. embedding 層單一 probe（GPU，train OOF）\n", "| probe | 頭 A | 頭 B | 3 類 OvR macro |", "|---|---|---|---|"]
        for n in sorted(os.listdir(er)):
            if not os.path.exists(os.path.join(er, n, "oof_scores.csv")):
                continue
            x = C3.read_scores(os.path.join(er, n), D.vol[D.tr], None)
            if "A" in x:
                P3 = C3.cum_to3(x.A.values, x.B.values); pa, pb = x.A.values, x.B.values
            else:
                P3 = x[["p0", "p1", "p2"]].values; pa, pb = 1 - P3[:, 0], P3[:, 2]
            c = D.cls[D.tr]; ok = ~np.isnan(c)
            ovr = np.mean([auroc((c[ok] == k).astype(float), P3[ok, k]) for k in range(3)])
            L.append(f"| {n} | {fm(auroc(D.y_any[D.tr], pa))} | {fm(auroc(D.y_def[D.tr], pb))} | {fm(ovr)} |")
    # ---- final models: full metrics
    finals = {"累積雙頭（" + fc + "）": load_set(os.path.join(a.stack_dir, fc), D, "cum"),
              "3 類 softmax（" + fs + "）": load_set(os.path.join(a.stack_dir, fs), D, "soft")}
    L += [f"\n## 4. 最終模型（依 OOF 選）：累積雙頭＝`{fc}`；softmax＝`{fs}`\n"]
    res = {}
    for part, idx, Wb in (("OOF", D.tr, Wo), ("dev", D.dv, Wd)):
        r_ref, b_ref = score_model(D, idx, ref["oof" if part == "OOF" else "dev"], Wb)
        res[part] = {"ref": (r_ref, b_ref)}
        for nm, S in finals.items():
            res[part][nm] = score_model(D, idx, S["oof" if part == "OOF" else "dev"], Wb)
    keys = list(res["OOF"]["ref"][0].keys())
    for part in ("OOF", "dev"):
        L += [f"\n### {part} AUROC [95% CI]（現行二元＝opt6 final v6 的肺結節分數，同一分數同時當 P_A 與 P_B）\n",
              "| 指標 | " + " | ".join(list(finals) + ["現行二元"]) + " |", "|---" * (len(finals) + 2) + "|"]
        for k in keys:
            if k.startswith("可能 vs 陰性（分數 P(可能)") or k.startswith("OvR") or k == "3 類 OvR macro":
                cells = [fmt(res[part][nm][0][k]) for nm in finals] + ["–"]
            else:
                cells = [fmt(res[part][nm][0][k]) for nm in finals] + [fmt(res[part]["ref"][0][k])]
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L += ["\n配對 bootstrap 差值（最終 − 現行二元）：\n", "| 指標 | " + " | ".join(finals) + " |", "|---" * (len(finals) + 1) + "|"]
        for k in ("A 任何 vs 陰性", "B 確定 vs 其他", "確定 vs 陰性", "可能 vs 陰性（分數 P_A）"):
            cells = []
            for nm in finals:
                d = res[part][nm][1][k] - res[part]["ref"][1][k]
                pt = res[part][nm][0][k][0] - res[part]["ref"][0][k][0]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                cells.append(f"{fm(pt)} [{fm(lo)}, {fm(hi)}]{'＊' if lo > 0 or hi < 0 else ''}")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
    # ---- thresholds / confusion
    L += ["\n## 5. 三類判讀：閾值（只用 OOF 選）、混淆矩陣、每類敏感度／PPV、quadratic weighted kappa\n",
          "規則：P_B ≥ t_B → 確定；否則 P_A ≥ t_A → 可能；否則陰性。softmax 用 P_A＝1−P(陰性)、P_B＝P(確定)。"
          "Youden＝各頭在 OOF 上 Youden 最大；特異度 .90＝各頭在 OOF 上特異度 .90 的閾值。\n"]
    thr_rows = []
    for nm, S in finals.items():
        so = S["oof"]
        ths = {"Youden": (C3.youden(D.y_any[D.tr], so["pa"]), C3.youden(D.y_def[D.tr], so["pb"])),
               "特異度 .90": (C3.thr_at_spec(D.y_any[D.tr], so["pa"]), C3.thr_at_spec(D.y_def[D.tr], so["pb"]))}
        for tn, (ta, tb) in ths.items():
            thr_rows.append({"model": nm, "rule": tn, "t_A": ta, "t_B": tb})
            L.append(f"\n### {nm}｜{tn}（t_A＝{ta:.4f}，t_B＝{tb:.4f}）\n")
            for part, idx, Wb in (("OOF", D.tr, Wo), ("dev", D.dv, Wd)):
                s = S["oof" if part == "OOF" else "dev"]
                Cm, sens, ppv, k, ci = class_table(D, idx, s, ta, tb, Wb)
                L += [f"**{part}**　kappa（quadratic）＝{k:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]\n",
                      "| 真實＼預測 | 陰性 | 可能 | 確定 | 敏感度 | PPV |", "|---|---|---|---|---|---|"]
                for i in range(3):
                    L.append(f"| {C3.CLS_ZH[i]} | " + " | ".join(str(v) for v in Cm[i]) + f" | {sens[i]:.3f} | {ppv[i]:.3f} |")
                L.append("")
    pd.DataFrame(thr_rows).to_csv(os.path.join(a.out, "thresholds.csv"), index=False)
    # ---- export predictions of the finals
    for nm, S, tag in ((list(finals)[0], finals[list(finals)[0]], "cum"), (list(finals)[1], finals[list(finals)[1]], "soft")):
        for part, rows in (("oof", D.tr), ("dev", D.dv)):
            s = S[part]
            d = pd.DataFrame({"volume": D.vol[rows], "cls3": D.cls[rows], "P_A": s["pa"], "P_B": s["pb"],
                              "P_neg": s["P3"][:, 0], "P_poss": s["P3"][:, 1], "P_def": s["P3"][:, 2]})
            d.to_csv(os.path.join(a.out, f"pred_{tag}_{part}.csv"), index=False, float_format="%.6f")
    open(os.path.join(a.out, "report_tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def fmt(v):
    pt, ci = v
    return fm(pt) + (f" [{fm(ci[0])}, {fm(ci[1])}]" if ci is not None else "")


if __name__ == "__main__":
    main()
