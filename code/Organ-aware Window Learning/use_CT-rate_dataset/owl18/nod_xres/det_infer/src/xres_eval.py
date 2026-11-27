#!/usr/bin/env python3
"""nod_xres det_infer: 4-cell table + paired deltas from the per-cell OOF files written by xres_det_cls.py.
cells 1, 3 = results/oof_cell{1,3}.npz (thin);  cells 2, 4 = results/oof_cell{2,4}_refit5.npz (5 mm bases refitted in the same
CPU env; --no-refit5 uses oof_cell{2,4}.npz = nod5 cached bases).  Variants noR4 (detector features only) and R4.
Tasks: 確定 vs 明確否認 (absent) [main], 確定 vs 陰性(含沒提到).  Patient bootstrap 2,000 (seed 0), the SAME weights for every
model, so paired Δ CIs are paired.  Train OOF only.
Pairs (Δ = first - second): 格4 - 格2 (same 5 mm test, detector thin->5 mm), 格3 - 格1 (same thin test), 格1 - 格4 (each detector on
its own resolution), plus 格2 - 格1 and 格3 - 格4 (resolution shift for each detector).
usage: python xres_eval.py [--no-refit5]"""
import argparse
import os
import sys

OUTD = "/media/daikso/Tony/CT-rate/owl18/nod_xres/det_infer"
os.environ["N5_CLS"] = os.path.join(OUTD, "cls")
os.environ["N5_REF"] = "0"
os.environ["N5_EXTRA_ALLOW"] = OUTD
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nod5/src")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import n5_common as C  # noqa: E402

C.install_guard()
N = C.import_helpers()[0]
NB = 2000
NAMES = {1: "格1 d913×薄切", 2: "格2 d913×5 mm", 3: "格3 det5v2×薄切", 4: "格4 det5v2×5 mm"}
PAIRS = [(4, 2), (3, 1), (1, 4), (2, 1), (3, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refit5", action="store_true")
    a = ap.parse_args()
    import torch
    RM = N.C3.RM
    res = os.environ.get("XR_RES", os.path.join(OUTD, "results"))
    Z = C.skeleton()
    Z = dict(Z, cls_v2=Z["cls_v3"])
    tr = np.where(Z["S"] == "train")[0]
    vol = Z["vol"][tr]
    P = {}
    for c in (1, 2, 3, 4):
        f = os.path.join(res, f"oof_cell{c}{'_refit5' if c in (2, 4) and not a.no_refit5 else ''}.npz")
        z = np.load(f, allow_pickle=True)
        assert list(z["vol"]) == list(vol), f"{f}: rows differ"
        P[c] = {v: np.exp(z[v][:, 2]) for v in ("noR4", "R4")}
    c, st = Z["cls_v2"][tr], Z["status"][tr]
    Wb = RM.boot_weights(Z["pid"][tr], NB, 0, torch.device("cpu"))
    rows, drows = [], []
    for tn, sel in (("確定 vs 明確否認（absent）", (c == 2) | (st == "absent")), ("確定 vs 陰性（含沒提到）", (c == 2) | (c == 0))):
        r = np.where(sel & ~np.isnan(c))[0]
        y = (c[r] == 2).astype(float)
        W = Wb[:, torch.from_numpy(r)]
        for v in ("noR4", "R4"):
            B, A = {}, {}
            for k in (1, 2, 3, 4):
                B[k] = np.asarray(RM.wauc_boot(y, P[k][v][r], W))
                A[k] = N.auroc(y, P[k][v][r])
                lo, hi = np.nanpercentile(B[k], [2.5, 97.5])
                rows.append(dict(task=tn, variant=v, cell=NAMES[k], auroc=A[k], lo=lo, hi=hi, n_pos=int(y.sum()), n_neg=int(len(y) - y.sum())))
            for p, q in PAIRS:
                d = B[p] - B[q]
                drows.append(dict(task=tn, variant=v, pair=f"{NAMES[p]} − {NAMES[q]}", d=A[p] - A[q], lo=np.nanpercentile(d, 2.5),
                                  hi=np.nanpercentile(d, 97.5), p_le0=float(np.mean(d <= 0))))
    suf = "_nod5bases" if a.no_refit5 else ""
    R, D = pd.DataFrame(rows), pd.DataFrame(drows)
    R.to_csv(os.path.join(res, f"xres_det_table{suf}.csv"), index=False)
    D.to_csv(os.path.join(res, f"xres_det_delta{suf}.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 12, "display.max_colwidth", 40):
        print(R.round(4)); print(D.round(4))


if __name__ == "__main__":
    main()
