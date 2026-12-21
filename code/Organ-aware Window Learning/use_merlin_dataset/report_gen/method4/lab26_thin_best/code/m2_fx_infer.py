#!/usr/bin/env python3
"""Method 2 fracture (stk_B_S5) inference from SAVED weights only (models_m2/fracture_exact/*) + features. No fitting.
usage: python m2_fx_infer.py --model-dir <.../models_m2/fracture_exact> [--split val] [--out probs.csv] [--compare ORIG_allscores.npz]
Features read from paths recorded in features.json (S5 parts, B_unit token parts). Only train/val allowed (test locked)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); sys.path.insert(0, str(M5 / "code/m5mm"))
from s5_common import whitelist  # noqa


def head_logit(x, mu, sd, coef, b):
    z = np.nan_to_num(np.clip((x - mu.astype(np.float32)) / sd.astype(np.float32), -8, 8), nan=0.0).astype(np.float32)
    return z @ coef + b


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", required=True); ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--out", default=None); ap.add_argument("--compare", default=None); a = ap.parse_args()
    D = Path(a.model_dir); F = json.load(open(D / "features.json")); P = json.load(open(D / "platt.json"))
    ids_all, sp = whitelist(M5); ids = np.array([i for i in ids_all if sp[i] == a.split])
    # S5
    S5, lay, Xs, Ps, pid = np.load(D / "s5_lr.npz"), F["s5_layout"], [], [], []
    for p in sorted(Path(F["s5_dir"]).glob("part_*of*.npz")):
        if ".tmp" in p.name: continue
        z = np.load(p); pid += list(z["ids"])
        Xs.append(np.concatenate([z["X"][:, lay[b]["start"]:lay[b]["start"] + lay[b]["n"]].astype(np.float32).reshape(len(z["ids"]), -1) for b in F["s5_blocks"]], 1))
        Ps.append(np.concatenate([np.repeat(z["present"][:, lay[b]["start"]:lay[b]["start"] + lay[b]["n"]], 448, 1) for b in F["s5_blocks"]], 1))
    o = pd.Series(np.arange(len(pid)), index=pid).reindex(ids).values.astype(int); X = np.concatenate(Xs)[o]; Pm = np.concatenate(Ps)[o]; X[~Pm] = np.nan
    s5 = head_logit(X, S5["mu"], S5["sd"], S5["coef"], float(S5["intercept"])); del X, Pm
    # B_unit
    B = np.load(D / "b_unit_lr.npz"); I, XT, MT = [], [], []
    for p in sorted(Path(F["tok_dir"]).glob("p*.npz")):
        if ".tmp" in p.name: continue
        z = np.load(p, allow_pickle=True); assert np.array_equal(z["sel"], B["sel"]); keep = np.isin(z["ids"].astype(str), ids)
        I += [str(i) for i in z["ids"][keep]]; XT.append(z["X"][keep]); MT.append(z["M"][keep])
    o = pd.Series(np.arange(len(I)), index=I).reindex(ids).values.astype(int); XT = np.concatenate(XT)[o]; MT = np.concatenate(MT)[o]
    zs = []
    for u in F["units"]:
        i = u["i"]; ix = B[f"u{i:02d}_tokix"]; x = XT[:, ix].astype(np.float32); x[~MT[:, ix]] = np.nan; x = x.reshape(len(ids), -1)
        s = head_logit(x, B[f"u{i:02d}_mu"], B[f"u{i:02d}_sd"], B[f"u{i:02d}_coef"], float(B[f"u{i:02d}_intercept"])); zs.append((s - B["zmu"][i]) / B["zsd"][i])
    bu = np.nanmean(np.stack(zs, 1), 1)
    # stacker + Platt
    S = np.load(D / "stacker_lr.npz"); Fz = (np.c_[bu, s5] - S["mu"]) / S["sd"]; logit = Fz @ S["coef"] + float(S["intercept"])
    prob = 1 / (1 + np.exp(-(P["a"] * logit + P["b"])))
    out = pd.DataFrame({"study_id": ids, "logit": logit, "prob": prob})
    if (D / "threshold.json").exists():
        T = json.load(open(D / "threshold.json")); out["pred_f1"] = (prob >= T["t_f1_prob"]).astype(int)
    if a.out: assert not Path(a.out).exists(); out.to_csv(a.out, index=False, float_format="%.6f")
    print(f"{a.split}: n={len(ids)} prob mean {prob.mean():.4f}")
    if a.compare:
        from scipy.stats import spearmanr
        from sklearn.metrics import roc_auc_score
        allids = np.array(ids_all); m = pd.Series(np.arange(len(allids)), index=allids).reindex(ids).values
        orig = np.load(a.compare)["stk_B_S5"].astype(float)[m]; k = ~np.isnan(orig)
        y = pd.read_csv(M5 / "oof5_split/labels/labels_cs_fracture_trval.csv").set_index("study_id")["y_cs"].reindex(ids).values.astype(float)
        yb = pd.read_csv(M5 / "lab26_bench14/labels/labels_bench14_trval.csv").set_index("study_id")["fracture"].reindex(ids).values.astype(float)
        ky, kb = ~np.isnan(y), ~np.isnan(yb)
        print(json.dumps(dict(max_abs_diff_vs_orig=float(np.abs(orig[k] - logit[k]).max()), spearman=float(spearmanr(orig[k], logit[k]).correlation),
                              auc_ycs=float(roc_auc_score(y[ky], logit[ky])), auc_bench14=float(roc_auc_score(yb[kb], logit[kb])),
                              auc_orig_bench14=float(roc_auc_score(yb[kb & k], orig[kb & k])), n_lab=int(kb.sum()), n_pos=int(np.nansum(yb)))))


if __name__ == "__main__":
    main()
