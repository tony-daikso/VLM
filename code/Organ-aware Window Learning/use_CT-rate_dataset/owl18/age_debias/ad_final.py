#!/usr/bin/env python3
"""Final, one-time evaluation of the pre-registered selections (select_F.json, select_S.json, select_FS.json):
OOF + dev, v6 (primary) and v6.1 labels; patient bootstrap 1000 (radar_models.boot_weights, OOF seed 0 / dev seed 1)
for macro AUROC and macro age-matched AUROC, paired deltas vs the level baseline and vs the current best model
(stack_radar5_owl3). Writes final/results_*.csv, final/tables.md, final/summary.json. test_locked never touched."""
import json
import os

import numpy as np
import pandas as pd

import ad_common as C

RM = C.RM
FAM_ZH = {"baseline": "1 基準（不處理）", "add": "2 加法旁路 f＋g（推論只用 f）", "rubi": "3 RUBi 乘法遮罩", "grl": "4 對抗式 GRL",
          "resid": "5 特徵殘差化", "ref": "6 參照：f＋g（推論保留 g）", "plain": "去捷徑 E2 換入＋原堆疊器"}
LEVEL_ZH = {"S": "S 堆疊層（8 個基底 logit）", "F": "F 特徵層（OWL E2 單一探針）", "FS": "F→S（去捷徑 E2 換入堆疊）"}


def load_sel(level):
    p = os.path.join(C.AD, f"select_{level}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def scores(level, fam, c):
    """(oof, dev) probabilities of a selected candidate."""
    if level == "F":
        z = np.load(os.path.join(C.AD, "selected", f"F_{fam}.npz"), allow_pickle=True)
        return z["oof"], z["dev"], str(z["name"])
    d = os.path.join(C.AD, "stack_runs", level, c["cfg"])
    zo, zd = np.load(os.path.join(d, "oof.npz")), np.load(os.path.join(d, "dev_sealed.npz"))
    return zo[c["key"]], zd[c["key"]], f"{c['cfg']}:{c['key']}"


def boot_macro(Y, P, age, Wb):
    A = RM.boot_all(Y, P, Wb)                                           # [B, F]
    Wn = Wb.cpu().numpy().astype(np.float64)
    M = np.stack([C.matched_fast(Y[:, f], P[:, f], age, Wn) for f in range(C.NF)], 1)
    return A, M


def main():
    import torch
    D = C.load_rows()
    out = os.path.join(C.AD, "final"); os.makedirs(out, exist_ok=True)
    sets = {"oof": (D.tr, D.Y[D.tr], D.Y61[D.tr], D.age[D.tr], D.pid[D.tr], 0),
            "dev": (D.dv, D.Y[D.dv], D.Y61[D.dv], D.age[D.dv], D.pid[D.dv], 1)}
    W = {s: RM.boot_weights(v[4], 1000, v[5], "cpu") for s, v in sets.items()}
    models = []                                                         # (level, fam, name, oof, dev, sel-entry)
    for level in ("S", "F", "FS"):
        sj = load_sel(level)
        if sj is None:
            continue
        for fam, c in sj["selected"].items():
            po, pd_, nm = scores(level, fam, c)
            models.append((level, fam, nm, po, pd_, c))
    # current best model as saved on disk (sanity: S baseline must equal it)
    ref_o = C.read_scores(os.path.join(C.RUNS, "stack_radar5_owl3"), D.vol[D.tr])
    ref_d = C.read_scores(os.path.join(C.RUNS, "stack_radar5_owl3"), D.vol[D.dv])
    sb = [m for m in models if m[0] == "S" and m[1] == "baseline"][0]
    chk = {"oof_max_abs_diff_vs_saved_stack": float(np.abs(sb[3] - ref_o).max()), "dev_max_abs_diff_vs_saved_stack": float(np.abs(sb[4] - ref_d).max())}
    print("S baseline vs saved stack_radar5_owl3:", chk, flush=True)

    per, mac, boots = [], [], {}
    for level, fam, nm, po, pdv, c in models:
        for s, (idx, Y6, Y61, age, pid, _) in sets.items():
            P = po if s == "oof" else pdv
            for lab, Y in (("v6", Y6), ("v6.1", Y61)):
                R = C.eval_all(Y, P, age)
                R.insert(0, "labels", lab); R.insert(0, "split", s); R.insert(0, "name", nm); R.insert(0, "family", fam); R.insert(0, "level", level)
                per.append(R)
                m = {"level": level, "family": fam, "name": nm, "split": s, "labels": lab, **C.summ(R),
                     "sel_oof_auroc": c.get("auroc"), "sel_oof_age_matched": c.get("age_matched"), "ok": c.get("ok"),
                     "cfg": c.get("cfg"), "ep": c.get("ep"), "key": c.get("key")}
                if lab == "v6":
                    A, M = boot_macro(Y, P, age, W[s])
                    boots[(level, fam, s)] = (A, M)
                    m["auroc_ci"] = np.nanpercentile(A.mean(1), [2.5, 97.5]).tolist()
                    m["age_matched_ci"] = np.nanpercentile(np.nanmean(M, 1), [2.5, 97.5]).tolist()
                mac.append(m)
            print(level, fam, s, "done", flush=True)
    # paired deltas vs level baseline (FS: vs S baseline) and vs current best (S baseline)
    for m in mac:
        if m["labels"] != "v6":
            continue
        A, M = boots[(m["level"], m["family"], m["split"])]
        for tag, bl in (("lvl", ("S" if m["level"] == "FS" else m["level"], "baseline")), ("cur", ("S", "baseline"))):
            Ab, Mb = boots[(bl[0], bl[1], m["split"])]
            dA, dM = A.mean(1) - Ab.mean(1), np.nanmean(M, 1) - np.nanmean(Mb, 1)
            pb = [x for x in mac if x["level"] == bl[0] and x["family"] == bl[1] and x["split"] == m["split"] and x["labels"] == "v6"][0]
            m[f"d_auroc_{tag}"] = m["auroc"] - pb["auroc"]; m[f"d_auroc_{tag}_ci"] = np.nanpercentile(dA, [2.5, 97.5]).tolist()
            m[f"d_agem_{tag}"] = m["age_matched"] - pb["age_matched"]; m[f"d_agem_{tag}_ci"] = np.nanpercentile(dM, [2.5, 97.5]).tolist()
        # per-finding paired deltas vs level baseline
    PF = pd.concat(per, ignore_index=True)
    rows = []
    for (level, fam, s), (A, M) in boots.items():
        bl = ("S" if level == "FS" else level, "baseline")
        Ab, Mb = boots[(bl[0], bl[1], s)]
        for f, name in enumerate(C.FINDINGS):
            rows.append({"level": level, "family": fam, "split": s, "finding": name,
                         "d_auroc_lo": np.nanpercentile(A[:, f] - Ab[:, f], 2.5), "d_auroc_hi": np.nanpercentile(A[:, f] - Ab[:, f], 97.5),
                         "d_agem_lo": np.nanpercentile(M[:, f] - Mb[:, f], 2.5), "d_agem_hi": np.nanpercentile(M[:, f] - Mb[:, f], 97.5),
                         "auroc_lo": np.nanpercentile(A[:, f], 2.5), "auroc_hi": np.nanpercentile(A[:, f], 97.5),
                         "agem_lo": np.nanpercentile(M[:, f], 2.5), "agem_hi": np.nanpercentile(M[:, f], 97.5)})
    PB = pd.DataFrame(rows)
    PF.to_csv(os.path.join(out, "results_per_finding.csv"), index=False)
    PB.to_csv(os.path.join(out, "results_per_finding_boot.csv"), index=False)
    MA = pd.DataFrame(mac)
    MA.to_csv(os.path.join(out, "results_macro.csv"), index=False)
    json.dump({"check": chk, "macro": mac}, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    write_tables(MA, PF, PB, out, chk)
    print("FINAL DONE", flush=True)


def f3(x, sign=False):
    return RM.fm(x, sign) if x is not None and not (isinstance(x, float) and np.isnan(x)) else "–"


def ci(v, sign=False):
    return f"[{f3(v[0], sign)}, {f3(v[1], sign)}]" if isinstance(v, (list, tuple)) else ""


def write_tables(MA, PF, PB, out, chk):
    L = [f"S 基準與磁碟上 stack_radar5_owl3 分數的最大差：OOF {chk['oof_max_abs_diff_vs_saved_stack']:.1e}、dev {chk['dev_max_abs_diff_vs_saved_stack']:.1e}。\n"]
    for level in ("S", "F", "FS"):
        M = MA[(MA.level == level) & (MA.labels == "v6")]
        if M.empty:
            continue
        L += [f"\n### {LEVEL_ZH[level]}：macro（v6 標籤）\n",
              "| 方法 | 選定設定 | 符合限制 | OOF 整體 | OOF 年齡配對 | OOF 5 歲層內 | OOF <40 歲敏感度 | OOF Spearman | dev 整體 [95% CI] | dev Δ整體 [95% CI] | dev 年齡配對 [95% CI] | dev Δ年齡配對 [95% CI] | dev 5 歲層內 | dev <40 歲敏感度（特異度） | dev Spearman |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for fam in M.family.unique():
            o = M[(M.family == fam) & (M.split == "oof")].iloc[0]; d = M[(M.family == fam) & (M.split == "dev")].iloc[0]
            setting = f"`{o.cfg}`" + (f" ep{int(o.ep)}" if level == "F" and o.ep == o.ep and o.ep is not None else "") + (f"（{o.key}）" if o.key == "fg" else "")
            L.append(f"| {FAM_ZH.get(fam, fam)} | {setting} | {'是' if o.ok else '否'} | {f3(o.auroc)} | {f3(o.age_matched)} | {f3(o.strat5)} | {f3(o.young_sens90)} | {f3(o.spearman_neg)} | "
                     f"{f3(d.auroc)} {ci(d.auroc_ci)} | {f3(d.d_auroc_lvl, 1)} {ci(d.d_auroc_lvl_ci, 1)} | {f3(d.age_matched)} {ci(d.age_matched_ci)} | "
                     f"{f3(d.d_agem_lvl, 1)} {ci(d.d_agem_lvl_ci, 1)} | {f3(d.strat5)} | {f3(d.young_sens90)}（{f3(d.young_spec)}） | {f3(d.spearman_neg)} |")
        M61 = MA[(MA.level == level) & (MA.labels == "v6.1")]
        L += [f"\n{LEVEL_ZH[level]}：v6.1 標籤（同一組分數，模型未重訓）\n", "| 方法 | OOF 整體 | OOF 年齡配對 | OOF 5 歲層內 | dev 整體 | dev 年齡配對 | dev 5 歲層內 | dev <40 歲敏感度 | dev Spearman |", "|---|---|---|---|---|---|---|---|---|"]
        for fam in M61.family.unique():
            o = M61[(M61.family == fam) & (M61.split == "oof")].iloc[0]; d = M61[(M61.family == fam) & (M61.split == "dev")].iloc[0]
            L.append(f"| {FAM_ZH.get(fam, fam)} | {f3(o.auroc)} | {f3(o.age_matched)} | {f3(o.strat5)} | {f3(d.auroc)} | {f3(d.age_matched)} | {f3(d.strat5)} | {f3(d.young_sens90)} | {f3(d.spearman_neg)} |")
        # per finding (dev + OOF), all families: AUROC / age-matched
        for s in ("dev", "oof"):
            P = PF[(PF.level == level) & (PF.labels == "v6") & (PF.split == s)]
            fams = list(P.family.unique())
            if level == "FS":
                fams = ["baseline"] + fams
                P = pd.concat([PF[(PF.level == "S") & (PF.labels == "v6") & (PF.split == s) & (PF.family == "baseline")], P])
            L += [f"\n{LEVEL_ZH[level]}：逐類 {s}（v6；每格＝整體／年齡配對；括號＝相對同層基準的年齡配對 Δ，＊＝配對 bootstrap 95% CI 不含 0）\n",
                  "| 疾病 | " + " | ".join(FAM_ZH.get(f, f) for f in fams) + " |", "|---" * (len(fams) + 1) + "|"]
            for name in C.FINDINGS:
                cells = []
                PBL = PF[(PF.level == ("S" if level == "FS" else level)) & (PF.labels == "v6") & (PF.split == s)]
                b = PBL[(PBL.family == "baseline") & (PBL.finding == name)].iloc[0]
                for fam in fams:
                    r = P[(P.family == fam) & (P.finding == name)].iloc[0]
                    if fam == "baseline":
                        cells.append(f"{f3(r.auroc)}／{f3(r.age_matched)}")
                    else:
                        bb = PB[(PB.level == level) & (PB.family == fam) & (PB.split == s) & (PB.finding == name)].iloc[0]
                        sig = "＊" if bb.d_agem_lo > 0 or bb.d_agem_hi < 0 else ""
                        cells.append(f"{f3(r.auroc)}／{f3(r.age_matched)}（{f3(r.age_matched - b.age_matched, 1)}{sig}）")
                nm = C.ZH[name]
                L.append(f"| {'**' + nm + '**' if name in C.FOCUS else nm} | " + " | ".join(cells) + " |")
    open(os.path.join(out, "tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
