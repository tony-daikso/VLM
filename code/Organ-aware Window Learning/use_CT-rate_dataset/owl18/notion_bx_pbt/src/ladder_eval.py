#!/usr/bin/env python3
"""notion_bx_pbt (CT-rate CPU): ladder table for 支氣管擴張 / 支氣管周圍增厚, 5 mm only. Re-scoring only, no training.

Rows  : exactly the d117_5mm_full evaluation rows (results/{oof,dev}_pred_<f>.csv): train OOF 21,481 (PBT 21,478 labelled),
        dev 2,384.  y / fold in those files are cross-checked against all5mm U5_opt6 v6 labels + split.csv (assert).
Models (all scores read from existing files, fixed before looking at any number here):
  1 base(OWL)   = all5mm/heads/U4_owl_probe/out5mm/v6/runs/E0__mean__stdunit  {oof,dev}_scores.csv[<f>]
  2 base(RADAR) = all5mm/heads/U3_radar_base/out5mm/lin_gate                     {oof,dev}_scores.csv[<f>]
     (same two probes and same column-read as all5mm/heads/base_probe_eval/base_eval.py for 肺結節 / 肺纖維化 base)
  3 s0_5mm  = d117_5mm_full pred column 'A 基線 s0-5mm' (= airway_5mm_restack/s0_5mm logit, asserted)
  4 ＋MIL   = 'A＋MIL'   5 ＋D117 = 'A＋D117'   6 最終 = 'A＋MIL＋D117（主要）'
  refs: 'MIL 單獨', 'D117 定量＋嵌入'
Metrics: AUROC; ±2 y age-matched AUROC (bx_eval.pair_eval, copied); 5-y-bin age-matched AUROC weighted by min(n_pos,n_neg)
(a5_fib_final.bin_auc_boot, copied).  Patient-level bootstrap 1,000 (boot_counts copied; OOF seed 1, dev seed 2 = d117_5mm_full),
all models on the same draws -> paired Δ.  test_locked never read.  Ages / patient ids from owl18/split.csv."""
import json
import os
import time

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
OUT = O + "/notion_bx_pbt/results/"
A5H = O + "/all5mm/heads/"
SRC = {"owl": A5H + "U4_owl_probe/out5mm/v6/runs/E0__mean__stdunit", "radar": A5H + "U3_radar_base/out5mm/lin_gate"}
DF = O + "/d117_5mm_full/results/"
TARGETS = {"bronchiectasis": "支氣管擴張", "peribronchial_thickening": "支氣管周圍增厚"}
LADDER = [("1", "base(OWL)", "owl"), ("2", "base(RADAR)", "radar"), ("3", "5 mm 基準（s0_5mm）", "A 基線 s0-5mm"),
          ("4", "＋MIL", "A＋MIL"), ("5", "＋Dataset117", "A＋D117"), ("6", "最終", "A＋MIL＋D117（主要）"),
          ("ref", "MIL 單獨", "MIL 單獨"), ("ref", "Dataset117 單獨（定量＋嵌入）", "D117 定量＋嵌入")]
PAIRS = [("base(RADAR)", "base(OWL)"), ("5 mm 基準（s0_5mm）", "base(RADAR)"), ("5 mm 基準（s0_5mm）", "base(OWL)"),
         ("＋MIL", "5 mm 基準（s0_5mm）"), ("＋Dataset117", "5 mm 基準（s0_5mm）"), ("最終", "＋MIL"), ("最終", "＋Dataset117"),
         ("最終", "5 mm 基準（s0_5mm）"), ("最終", "base(RADAR)"), ("最終", "base(OWL)"), ("＋Dataset117", "＋MIL"),
         ("MIL 單獨", "5 mm 基準（s0_5mm）"), ("Dataset117 單獨（定量＋嵌入）", "5 mm 基準（s0_5mm）")]
AGE_TOL, NB = 2.0, 1000
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def boot_counts(pid, n_boot=NB, seed=0):  # = bronchiectasis_mil5/src/bx_eval.boot_counts
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def bin_auc_boot(G, binP, binN, WP, WN):  # = all5mm/src/a5_fib_final.bin_auc_boot
    num = np.zeros(WP.shape[0]); den = np.zeros(WP.shape[0])
    for b in np.intersect1d(np.unique(binP), np.unique(binN)):
        ip, iN = binP == b, binN == b
        wp, wn = WP[:, ip], WN[:, iN]
        sp, sn = wp.sum(1), wn.sum(1)
        ok = (sp > 0) & (sn > 0)
        a = np.zeros(WP.shape[0])
        a[ok] = ((wp @ G[np.ix_(ip, iN)]) * wn).sum(1)[ok] / (sp[ok] * sn[ok])
        w = np.where(ok, np.minimum(sp, sn), 0.0)
        num += a * w; den += w
    return num / np.where(den > 0, den, np.nan)


def evaluate(sp, sn, ap, an, WP, WN):
    """= bx_eval.pair_eval (unweighted point) + 5-y bins."""
    d = sp[:, None] - sn[None]
    G = ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
    del d
    near = (np.abs(ap[:, None] - an[None]) <= AGE_TOL).astype(np.float32)
    p_auc = float(G.mean())
    p_m = float((G * near).sum() / near.sum())
    t = WP @ G; tm = WP @ (G * near)
    b_auc = (t * WN).sum(1) / (WP.sum(1) * WN.sum(1))
    b_m = (tm * WN).sum(1) / ((WP @ near) * WN).sum(1)
    bP, bN = np.floor(ap / 5), np.floor(an / 5)
    p_bin = bin_auc_boot(G, bP, bN, np.ones((1, len(sp)), np.float32), np.ones((1, len(sn)), np.float32))[0]
    b_bin = bin_auc_boot(G, bP, bN, WP, WN)
    return dict(auc=p_auc, b_auc=b_auc, m2=p_m, b_m2=b_m, bin5=p_bin, b_bin5=b_bin)


def probe_scores(root, f, vols):
    o = pd.read_csv(root + "/oof_scores.csv").set_index("volume")
    d = pd.read_csv(root + "/dev_scores.csv").set_index("volume")
    return o, d


def main():
    sp = pd.read_csv(O + "/split.csv").set_index("volume")
    L = pd.read_csv(A5H + "U5_opt6/data5mm/labels_traindev.csv").set_index("volume")
    s0o = pd.read_csv(O + "/airway_5mm_restack/s0_5mm/oof_scores.csv").set_index("volume")
    s0d = pd.read_csv(O + "/airway_5mm_restack/s0_5mm/dev_scores.csv").set_index("volume")
    P = {k: (pd.read_csv(v + "/oof_scores.csv").set_index("volume"), pd.read_csv(v + "/dev_scores.csv").set_index("volume"))
         for k, v in SRC.items()}
    checks, rows, drows, preds = {}, [], [], []
    for part, seed in (("oof", 1), ("dev", 2)):
        for f, zh in TARGETS.items():
            R = pd.read_csv(DF + f"{part}_pred_{f}.csv").set_index("volume")
            ids = R.index
            y = R.y.values.astype(int)
            # --- cross-checks against 5 mm-lineage label / split files
            assert (L.loc[ids, f].values == y).all(), "label mismatch vs U5_opt6 v6"
            spl = sp.loc[ids]
            assert set(spl.split) == ({"train"} if part == "oof" else {"dev"})
            if part == "oof":
                assert (spl.fold.values == R.fold.values).all()
                for k in P:
                    assert (P[k][0].loc[ids, "fold"].values == R.fold.values).all(), k
            s0 = (s0o if part == "oof" else s0d).loc[ids, f].values
            lg = np.log(np.clip(s0, 1e-6, 1 - 1e-6) / (1 - np.clip(s0, 1e-6, 1 - 1e-6)))
            checks[f"{part}/{f}: max|s0 logit - pred B|"] = float(np.abs(lg - R["B"].values).max())
            checks[f"{part}/{f}: n rows, pos"] = [int(len(ids)), int(y.sum())]
            age = spl.age.values.astype(float)
            checks[f"{part}/{f}: age NaN"] = int(np.isnan(age).sum())
            S = {}
            for num, nm, col in LADDER:
                if col in P:
                    src = P[col][0] if part == "oof" else P[col][1]
                    s = src.loc[ids, f].values.astype(float)
                    assert not np.isnan(s).any(), (col, f, part)
                else:
                    s = R[col].values.astype(float)
                S[nm] = s
            ok = ~np.isnan(age)
            Pm, Nm = (y == 1) & ok, (y == 0) & ok
            W = boot_counts(spl.patient_id.values, NB, seed)
            WP, WN = W[:, Pm], W[:, Nm]
            res = {}
            for num, nm, col in LADDER:
                res[nm] = evaluate(S[nm][Pm], S[nm][Nm], age[Pm], age[Nm], WP, WN)
                r = res[nm]
                rows.append({"疾病": zh, "資料": part, "#": num, "模型": nm, "來源欄": col, "n 陽": int(Pm.sum()), "n 陰": int(Nm.sum()),
                             "AUROC": r["auc"], "AUROC CI 低": np.percentile(r["b_auc"], 2.5), "AUROC CI 高": np.percentile(r["b_auc"], 97.5),
                             "±2歲配對": r["m2"], "±2歲 CI 低": np.percentile(r["b_m2"], 2.5), "±2歲 CI 高": np.percentile(r["b_m2"], 97.5),
                             "5歲層配對": r["bin5"], "5歲層 CI 低": np.nanpercentile(r["b_bin5"], 2.5),
                             "5歲層 CI 高": np.nanpercentile(r["b_bin5"], 97.5)})
                say(part, zh, nm, round(r["auc"], 4), round(r["m2"], 4), round(r["bin5"], 4))
            for a, b in PAIRS:
                ra, rb = res[a], res[b]
                dd = {"疾病": zh, "資料": part, "模型": a, "對照": b}
                for k, kb, lab in (("auc", "b_auc", "AUROC"), ("m2", "b_m2", "±2歲配對"), ("bin5", "b_bin5", "5歲層配對")):
                    dif = ra[kb] - rb[kb]
                    dd[f"Δ {lab}"] = ra[k] - rb[k]
                    dd[f"Δ {lab} CI 低"] = np.nanpercentile(dif, 2.5)
                    dd[f"Δ {lab} CI 高"] = np.nanpercentile(dif, 97.5)
                drows.append(dd)
            pr = pd.DataFrame({"volume": ids, "part": part, "disease": f, "y": y, "age": age, "patient_id": spl.patient_id.values,
                               **{nm: S[nm] for _, nm, _ in LADDER}})
            preds.append(pr)
    pd.DataFrame(rows).to_csv(OUT + "ladder_metrics.csv", index=False)
    pd.DataFrame(drows).to_csv(OUT + "ladder_deltas.csv", index=False)
    pd.concat(preds).to_csv(OUT + "ladder_scores.csv.gz", index=False)
    json.dump(checks, open(OUT + "checks.json", "w"), ensure_ascii=False, indent=1)
    say("checks", checks)


if __name__ == "__main__":
    main()
