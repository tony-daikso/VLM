#!/usr/bin/env python3
"""det5mm step 7n: lung-nodule 3-class f3b stack re-trained with the "noUnment" label definition (user decision 11-18).

Training classes (labels v3):  確定 = cls_v3 == 2;  可能 = cls_v3 == 1;  否認 = cls_v3 == 0 AND status == "absent".
Masked (NaN) in training: cls_v3 == 0 with status == "unmentioned" (report silent -> nodule may exist) + everything already
NaN in v3 (uncertain). Everything else = s7_cls.py recipe unchanged (same code imported): bases S5gbm / M5lr / MIL for the OLD
(nodule_enc cases_t5, Dataset913) and NEW (det5mm cases_new) detector, f3b stack with R4 logits per detector, old+new stack
over both base sets; base hp on OOF OvR macro, stack C on OOF 確定 vs 否認(absent). 5-fold OOF, split.csv folds,
main set = rest_clean train (15,421) + dev (2,384). All bases are re-fitted (nothing reused from cls/cache except the
NEW-detector feature matrix cls/cache/data_new.npz, which is loaded by explicit path and asserted to differ from OLD).
CPU only (CUDA_VISIBLE_DEVICES=""). Outputs -> det5mm/cls_noUnment/. test_locked / official valid never read.

Comparison reference = previous final model (cls/: v3 labels, unmentioned trained as 陰性, 舊＋新): cls/pred_oof_main_v3.csv
(both_logp*), cls/pred_dev_v3_both.csv.

usage: CUDA_VISIBLE_DEVICES= python s7n_cls.py --stage fit --feat old|new     (base + per-detector stack, cached)
       CUDA_VISIBLE_DEVICES= python s7n_cls.py --stage eval [--dev]           (old+new stack, final pick on OOF, report)
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s7_cls as S7  # noqa: E402
N, M = S7.N, S7.M

D5 = S7.D5
OUT = os.path.join(D5, "cls_noUnment")
CACHE = os.path.join(OUT, "cache")
S7.OUT, S7.CACHE = OUT, CACHE          # f3b / f3b_both write their caches + models here (never into cls/)
PREV = os.path.join(D5, "cls")
NEW_FEAT = os.path.join(PREV, "cache", "data_new.npz")   # features only (no predictions)
NB = 1000
CN = ["否認", "可能", "確定"]
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def build():
    Zall = S7.load_all()
    L = pd.read_csv(os.path.join(S7.NEROOT, "labels", "labels_nodule_v3_train_dev.csv")).set_index("volume").loc[Zall["vol"]]
    assert np.array_equal(L.status.values.astype(str), Zall["status"].astype(str))
    trv, dvv = set(S7.ids("rest_clean_ids.txt")), set(S7.ids("dev_ids.txt"))
    rows = np.where([(v in trv and s == "train") or (v in dvv and s == "dev") for v, s in zip(Zall["vol"], Zall["S"])])[0]
    Zo = S7.subset(Zall, rows)
    c3, st = Zo["cls_v3"], Zo["status"].astype(str)
    unm = (c3 == 0) & (st == "unmentioned")
    y = c3.copy()
    y[unm] = np.nan
    assert np.all((y[~np.isnan(y)] != 0) | (st[~np.isnan(y)] == "absent"))
    # group for evaluation: 0 否認, 1 可能, 2 確定, 3 沒提到, -1 other (masked)
    g = np.full(len(y), -1)
    g[y == 0], g[y == 1], g[y == 2], g[unm] = 0, 1, 2, 3
    Zo = dict(Zo, cls_v2=y, grp=g)
    # NEW features by explicit path; assert they differ from OLD on the same rows
    z = np.load(NEW_FEAT, allow_pickle=True)
    Znew = {k: z[k] for k in z.files}
    pos = {v: i for i, v in enumerate(Znew["vol"])}
    j = np.array([pos[v] for v in Zo["vol"]])
    assert list(Znew["scols"]) == list(Zo["scols"])
    Zn = dict(Zo)
    for k in ("S5", "lung", "tok", "valid", "cn"):
        Zn[k] = Znew[k][j]
    same_tok = np.mean([np.array_equal(Zn["tok"][i], Zo["tok"][i]) for i in range(0, len(j), 50)])
    same_s5 = np.mean([np.array_equal(np.nan_to_num(Zn["S5"][i]), np.nan_to_num(Zo["S5"][i])) for i in range(0, len(j), 50)])
    say(f"old/new identical fraction (sampled rows): tok {same_tok:.3f}, S5 {same_s5:.3f}")
    assert same_tok < 0.5 and same_s5 < 0.5, "NEW features look identical to OLD"
    return Zo, Zn


def counts(Zo):
    tr, dv = np.where(Zo["S"] == "train")[0], np.where(Zo["S"] == "dev")[0]
    out = {}
    for nm, ix in (("train(main)", tr), ("dev", dv)):
        g = Zo["grp"][ix]
        out[nm] = {"確定": int((g == 2).sum()), "可能": int((g == 1).sum()), "否認": int((g == 0).sum()),
                   "訓練用合計": int((g >= 0).sum() - (g == 3).sum()), "沒提到(排除)": int((g == 3).sum()),
                   "其他遮蔽(uncertain 等)": int((g == -1).sum()), "總數": int(len(g))}
    return out


# ------------------------------------------------------------------ metrics
PAIRS = [("確定 vs 否認（主）", 2, 0, "ratio"), ("確定 vs 可能", 2, 1, "ratio"), ("可能 vs 否認", 1, 0, "ratio"),
         ("確定 vs 沒提到", 2, 3, "ratio"), ("沒提到 vs 否認", 3, 0, "any")]


def pair_score(P, a, b, kind):
    """ratio: P(A)/(P(A)+P(B)) (沒提到 has no model class -> its model class is 否認 = 0); any: 1-P(否認)."""
    if kind == "any":
        return 1 - P[:, 0]
    ca, cb = (0 if a == 3 else a), (0 if b == 3 else b)
    return P[:, ca] / (P[:, ca] + P[:, cb] + 1e-12)


def compare(Z, idx, P_new, P_old, seed):
    """paired patient bootstrap; P_* = probabilities (n, 3) on rows idx. Δ = new − old."""
    import torch
    g, pid = Z["grp"][idx], Z["pid"][idx]
    Wb = N.C3.RM.boot_weights(pid, NB, seed, torch.device("cpu"))
    rows = []
    tasks = [(nm, (g == a) | (g == b), g == a, (a, b, kind)) for nm, a, b, kind in PAIRS]
    tasks += [(f"OvR {CN[k]}", np.isin(g, (0, 1, 2)), g == k, ("ovr", k)) for k in range(3)]
    macro_b = {"new": [], "old": []}
    for nm, sel, pos, spec in tasks:
        r = np.where(sel)[0]
        y = pos[r].astype(float)
        W = Wb[:, torch.from_numpy(r)]
        res = {}
        for mn, P in (("new", P_new), ("old", P_old)):
            p = P[:, spec[1]] if spec[0] == "ovr" else pair_score(P, *spec)
            p = p[r]
            res[mn] = (N.auroc(y, p), N.C3.RM.wauc_boot(y, p, W))
            if spec[0] == "ovr":
                macro_b[mn].append(res[mn])
        d = res["new"][1] - res["old"][1]
        rows.append(dict(task=nm, n_pos=int(y.sum()), n_neg=int(len(y) - y.sum()), old=res["old"][0], new=res["new"][0],
                         old_lo=np.nanpercentile(res["old"][1], 2.5), old_hi=np.nanpercentile(res["old"][1], 97.5),
                         new_lo=np.nanpercentile(res["new"][1], 2.5), new_hi=np.nanpercentile(res["new"][1], 97.5),
                         d=res["new"][0] - res["old"][0], d_lo=np.nanpercentile(d, 2.5), d_hi=np.nanpercentile(d, 97.5)))
    mo = {mn: (np.mean([x[0] for x in v]), np.mean([x[1] for x in v], 0)) for mn, v in macro_b.items()}
    d = mo["new"][1] - mo["old"][1]
    rows.append(dict(task="OvR macro", n_pos=np.nan, n_neg=np.nan, old=mo["old"][0], new=mo["new"][0],
                     old_lo=np.nanpercentile(mo["old"][1], 2.5), old_hi=np.nanpercentile(mo["old"][1], 97.5),
                     new_lo=np.nanpercentile(mo["new"][1], 2.5), new_hi=np.nanpercentile(mo["new"][1], 97.5),
                     d=mo["new"][0] - mo["old"][0], d_lo=np.nanpercentile(d, 2.5), d_hi=np.nanpercentile(d, 97.5)))
    return pd.DataFrame(rows)


def youden_rule(g, P):
    """thresholds on OOF among 確定/可能/否認 rows only: tA on 1-P(否認) (any vs 否認), tB on P(確定) (確定 vs rest)."""
    from sklearn.metrics import roc_curve
    k = np.isin(g, (0, 1, 2))
    def yd(t, s):
        fpr, tpr, thr = roc_curve(t, s)
        return float(thr[int(np.argmax(tpr - fpr))])
    return {"kind": "youden", "tA": yd((g[k] >= 1).astype(int), 1 - P[k, 0]), "tB": yd((g[k] == 2).astype(int), P[k, 2])}


def decide(P, rule):
    return M.decide(np.log(np.clip(P, 1e-12, 1)), rule)


def conf_md(g, yh):
    k = np.isin(g, (0, 1, 2))
    C = np.zeros((3, 3), int)
    for a, b in zip(g[k], yh[k]):
        C[a, b] += 1
    L = ["| 真實＼預測 | 否認 | 可能 | 確定 | 敏感度 |", "|---|---|---|---|---|"]
    for i in range(3):
        L.append(f"| {CN[i]} | " + " | ".join(str(v) for v in C[i]) + f" | {C[i, i] / max(C[i].sum(), 1):.3f} |")
    L.append("| PPV | " + " | ".join(f"{C[i, i] / max(C[:, i].sum(), 1):.3f}" for i in range(3)) + " | |")
    acc = np.trace(C) / C.sum()
    qwk = N.C3.qwk(g[k], yh[k])
    return "\n".join(L) + f"\n\n正確率 {acc:.3f}，QWK {qwk:.3f}", C


def unm_frac(g, yh):
    u = g == 3
    return [float((yh[u] == k).mean()) for k in range(3)], int(u.sum())


def medians_md(g, P_new, P_old):
    L = ["| 群組 | n | 新定義 中位數 P(確定) | 新定義 中位數 P(可能) | 新定義 中位數 P(否認) | 舊定義 中位數 P(確定) | 舊定義 中位數 P(可能) | 舊定義 中位數 P(陰性) |",
         "|---|---|---|---|---|---|---|---|"]
    for nm, k in (("否認", 0), ("沒提到", 3), ("可能", 1), ("確定", 2)):
        s = g == k
        L.append(f"| {nm} | {int(s.sum())} | " + " | ".join(f"{np.median(P[s, c]):.3f}" for P in (P_new, P_old) for c in (2, 1, 0)) + " |")
    return "\n".join(L)


def cmp_md(R):
    L = ["| 任務 | 例數（A／B） | 舊訓練定義（沒提到＝陰性） | 新訓練定義（排除沒提到） | Δ 新−舊 [95% CI] |", "|---|---|---|---|---|"]
    for _, x in R.iterrows():
        n = "" if pd.isna(x.n_pos) else f"{int(x.n_pos)}／{int(x.n_neg)}"
        L.append(f"| {x.task} | {n} | {x.old:.3f} [{x.old_lo:.3f},{x.old_hi:.3f}] | {x.new:.3f} [{x.new_lo:.3f},{x.new_hi:.3f}] | "
                 f"{x.d:+.3f} [{x.d_lo:+.3f},{x.d_hi:+.3f}] |")
    return "\n".join(L)


def prev_preds(Z, part):
    if part == "oof":
        p = pd.read_csv(os.path.join(PREV, "pred_oof_main_v3.csv")).set_index("volume")
        cols = ["both_logp0", "both_logp1", "both_logp2"]
        idx = np.where(Z["S"] == "train")[0]
    else:
        p = pd.read_csv(os.path.join(PREV, "pred_dev_v3_both.csv")).set_index("volume")
        cols = ["logp0", "logp1", "logp2"]
        idx = np.where(Z["S"] == "dev")[0]
    P = np.exp(p.loc[Z["vol"][idx], cols].values)
    assert np.allclose(P.sum(1), 1, atol=1e-4)
    return P


def stage_fit(feat):
    Zo, Zn = build()
    Z = Zo if feat == "old" else Zn
    say("fit", feat, json.dumps(counts(Zo), ensure_ascii=False))
    r = S7.f3b(Z, f"main_noUnment_{feat}")
    say("done", feat, "C", r["info"]["C"], "OOF main", round(r["info"]["oof_main"], 4))
    open(os.path.join(CACHE, f"fit_{feat}.done"), "w").write("ok\n")


def stage_eval(do_dev):
    Zo, Zn = build()
    tr, dv = np.where(Zo["S"] == "train")[0], np.where(Zo["S"] == "dev")[0]
    ro = S7.f3b(Zo, "main_noUnment_old")
    rn = S7.f3b(Zn, "main_noUnment_new")
    rb = S7.f3b_both(Zo, ro, rn, "main_noUnment_both")
    cnt = counts(Zo)
    g_tr, g_dv = Zo["grp"][tr], Zo["grp"][dv]
    L = ["# det5mm 第 7n 步：肺結節三類（f3b）改用「排除沒提到」標籤重新訓練\n",
         "- 訓練三類：確定＝cls_v3==2；可能＝cls_v3==1；否認＝cls_v3==0 且 status==absent。",
         "- 遮蔽不訓練：cls_v3==0 且 status==unmentioned（報告沒提到，可能仍有結節）＋原本就遮蔽者（uncertain 等）。",
         "- 全部基底（S5gbm／M5lr／MIL，舊與新偵測器）、各自堆疊與舊＋新堆疊都重新擬合；C 與基底超參數在 OOF 選；5-fold（split.csv）。",
         "- 對照＝前一版最終模型（cls/，v3 標籤、沒提到當陰性訓練、舊＋新）；同一評估子集、配對病人 bootstrap 1000 次。",
         "- 成對 AUROC 分數＝P(A)/(P(A)+P(B))；沒提到在模型中對應「否認」類別，故「確定 vs 沒提到」用 P(確定)/(P(確定)+P(否認))，"
         "「沒提到 vs 否認」用 1−P(否認)（模型認為有結節的機率）。",
         "- CPU only。test_locked 與官方 valid 未讀；dev 只對最終設定評一次。\n",
         "## 例數\n", "| 集合 | 確定 | 可能 | 否認 | 訓練用合計 | 沒提到（排除） | 其他遮蔽 | 總數 |", "|---|---|---|---|---|---|---|---|"]
    for k, v in cnt.items():
        L.append(f"| {k} | " + " | ".join(str(v[x]) for x in ("確定", "可能", "否認", "訓練用合計", "沒提到(排除)", "其他遮蔽(uncertain 等)", "總數")) + " |")
    # ---- OOF selection among old / new / old+new on the OOF main metric (確定 vs 否認)
    cand = {"舊偵測器": ro, "新偵測器": rn, "舊＋新": rb}
    L += ["\n## OOF 設定選擇（主指標＝確定 vs 否認，P(確定)；與訓練時選 C 的指標相同）\n", "| 設定 | 堆疊 C | OOF 主指標 | OOF OvR 否認／可能／確定 |", "|---|---|---|---|"]
    for nm, r in cand.items():
        o3 = S7.ovr(Zo["cls_v2"][tr], r["oof"])
        L.append(f"| {nm} | {r['info']['C']} | {r['info']['oof_main']:.4f} | {o3[0]:.3f}／{o3[1]:.3f}／{o3[2]:.3f} |")
    L.append(f"\n基底超參數：舊 {json.dumps(ro['info']['bases'], default=str)}；新 {json.dumps(rn['info']['bases'], default=str)}")
    fin = max(cand, key=lambda n: cand[n]["info"]["oof_main"])
    L.append(f"\n**最終設定（依 OOF 主指標）：{fin}**")
    rf = cand[fin]
    # ---- predictions: new-definition final vs previous final
    P_new = {"oof": np.exp(rf["oof"]), "dev": np.exp(rf["dev"])}
    P_old = {"oof": prev_preds(Zo, "oof"), "dev": prev_preds(Zo, "dev")}
    rules = {}
    for nm, P in (("new", P_new["oof"]), ("old", P_old["oof"])):
        rules[nm] = {"argmax": {"kind": "argmax"}, "youden": youden_rule(g_tr, P)}
    parts = [("oof", tr, g_tr, 0)] + ([("dev", dv, g_dv, 1)] if do_dev else [])
    summary = {}
    for part, idx, g, seed in parts:
        R = compare(Zo, idx, P_new[part], P_old[part], seed)
        R["part"] = part
        R.to_csv(os.path.join(OUT, f"results_{part}_compare.csv"), index=False)
        summary[part] = R
        ttl = "train 5-fold OOF" if part == "oof" else "dev（只評一次）"
        L += [f"\n## {ttl}：舊訓練定義 vs 新訓練定義（最終設定 {fin}）\n", cmp_md(R),
              f"\n### {ttl}：各群組中位數機率\n", medians_md(g, P_new[part], P_old[part])]
        for mn, lab in (("old", "舊訓練定義（沒提到＝陰性）"), ("new", "新訓練定義（排除沒提到）")):
            P = P_new[part] if mn == "new" else P_old[part]
            for rk, rl in (("argmax", "argmax"), ("youden", "OOF 閾值")):
                rule = rules[mn][rk]
                yh = decide(P, rule)
                md, C = conf_md(g, yh)
                fr, nu = unm_frac(g, yh)
                thr = f"（tA {rule['tA']:.3f} on 1−P(否認)，tB {rule['tB']:.3f} on P(確定)）" if rk == "youden" else ""
                L += [f"\n#### {ttl}・{lab}・規則 {rl}{thr}\n", md,
                      f"\n沒提到（n={nu}）被判為 否認／可能／確定：{fr[0]:.3f}／{fr[1]:.3f}／{fr[2]:.3f}"]
                summary.setdefault("unm", []).append(dict(part=part, model=mn, rule=rk, n=nu, 否認=fr[0], 可能=fr[1], 確定=fr[2],
                                                          acc=float(np.trace(C) / C.sum())))
    U = pd.DataFrame(summary["unm"])
    U.to_csv(os.path.join(OUT, "unmentioned_fractions.csv"), index=False)
    L += ["\n## 沒提到的病例被判成什麼（比例）\n", "| 集合 | 模型 | 規則 | n | 否認 | 可能 | 確定 |", "|---|---|---|---|---|---|---|"]
    for _, x in U.iterrows():
        L.append(f"| {x.part} | {'新訓練定義' if x.model == 'new' else '舊訓練定義'} | {'argmax' if x.rule == 'argmax' else 'OOF 閾值'} | {x.n} | {x['否認']:.3f} | {x['可能']:.3f} | {x['確定']:.3f} |")
    # ---- save predictions + config + final models
    pr = pd.DataFrame({"volume": Zo["vol"][tr], "fold": Zo["fold"][tr], "label_noUnment": Zo["cls_v2"][tr], "cls_v3": Zo["cls_v3"][tr],
                       "status": Zo["status"][tr], "group": g_tr})
    for nm, r in (("old", ro), ("new", rn), ("both", rb)):
        for k in range(3):
            pr[f"{nm}_logp{k}"] = r["oof"][:, k]
    pr.to_csv(os.path.join(OUT, "pred_oof_main_noUnment.csv"), index=False)
    if do_dev:
        key = {"舊偵測器": "old", "新偵測器": "new", "舊＋新": "both"}[fin]
        pd.DataFrame({"volume": Zo["vol"][dv], "group": g_dv, **{f"logp{k}": rf["dev"][:, k] for k in range(3)}}).to_csv(
            os.path.join(OUT, f"pred_dev_noUnment_{key}.csv"), index=False)
        json.dump(dict(final=fin, labels="v3_noUnment", C=rf["info"]["C"], oof_main=rf["info"]["oof_main"],
                       rules_new={k: v for k, v in rules["new"].items()}, counts=cnt,
                       models=dict(old=os.path.join(CACHE, "models_main_noUnment_old.pkl"), new=os.path.join(CACHE, "models_main_noUnment_new.pkl"),
                                   both_stack=os.path.join(CACHE, "models_main_noUnment_both.pkl"))),
                  open(os.path.join(OUT, "final_config.json"), "w"), ensure_ascii=False, indent=1)
    fn = "results_dev.md" if do_dev else "results_oof.md"
    open(os.path.join(OUT, fn), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    say("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["fit", "eval"])
    ap.add_argument("--feat", choices=["old", "new"])
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    import torch
    assert not torch.cuda.is_available(), "CPU only: run with CUDA_VISIBLE_DEVICES="
    os.makedirs(CACHE, exist_ok=True)
    if a.stage == "fit":
        stage_fit(a.feat)
    else:
        stage_eval(a.dev)


if __name__ == "__main__":
    main()
