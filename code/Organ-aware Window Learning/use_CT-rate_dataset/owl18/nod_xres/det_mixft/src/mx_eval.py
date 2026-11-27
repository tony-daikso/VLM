#!/usr/bin/env python3
"""nod_xres det_mixft: cells 5, 6 table + paired deltas vs det_infer cells (same rows, same patient bootstrap weights:
RM.boot_weights(pid_train, 2000, seed 0), so the Δ CIs are paired). Cells 1, 3 = det_infer/results/oof_cell{1,3}.npz,
cell 4 = oof_cell4_refit5.npz (5 mm bases refitted in the same env). Pairs (Δ = first − second):
  格6 − 格4 (5 mm test: mixed vs 5 mm-trained), 格5 − 格3 (thin test: mixed vs 5 mm-trained), 格5 − 格1 (thin test: mixed vs d913),
  plus 格6 − 格5 (mixed detector: 5 mm vs thin input). Train OOF only. usage: python mx_eval.py"""
import os
import sys

OUTD = "/media/daikso/Tony/CT-rate/owl18/nod_xres/det_mixft"
XI = "/media/daikso/Tony/CT-rate/owl18/nod_xres/det_infer"
os.environ["N5_CLS"] = os.path.join(OUTD, "cls")
os.environ["N5_REF"] = "0"
os.environ["N5_EXTRA_ALLOW"] = ":".join([OUTD, XI + "/results"])
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nod5/src")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import n5_common as C  # noqa: E402

C.install_guard()
N = C.import_helpers()[0]
NB = 2000
NAMES = {1: "格1 d913×薄切", 3: "格3 det5v2×薄切", 4: "格4 det5v2×5 mm", 5: "格5 det5mix×薄切", 6: "格6 det5mix×5 mm"}
FILES = {1: f"{XI}/results/oof_cell1.npz", 3: f"{XI}/results/oof_cell3.npz", 4: f"{XI}/results/oof_cell4_refit5.npz",
         5: f"{OUTD}/results/oof_cell5.npz", 6: f"{OUTD}/results/oof_cell6.npz"}
PAIRS = [(6, 4), (5, 3), (5, 1), (6, 5)]


def main():
    import torch
    RM = N.C3.RM
    Z = C.skeleton()
    Z = dict(Z, cls_v2=Z["cls_v3"])
    tr = np.where(Z["S"] == "train")[0]
    vol = Z["vol"][tr]
    P = {}
    for k, f in FILES.items():
        if not os.path.exists(f):
            print(f"missing {f} -> cell {k} skipped"); continue
        z = np.load(f, allow_pickle=True)
        assert list(z["vol"]) == list(vol), f"{f}: rows differ"
        P[k] = {v: np.exp(z[v][:, 2]) for v in ("noR4", "R4")}
    c, st = Z["cls_v2"][tr], Z["status"][tr]
    Wb = RM.boot_weights(Z["pid"][tr], NB, 0, torch.device("cpu"))
    rows, drows = [], []
    for tn, sel in (("確定 vs 明確否認（absent）", (c == 2) | (st == "absent")), ("確定 vs 陰性（含沒提到）", (c == 2) | (c == 0))):
        r = np.where(sel & ~np.isnan(c))[0]
        y = (c[r] == 2).astype(float)
        W = Wb[:, torch.from_numpy(r)]
        for v in ("noR4", "R4"):
            B, A = {}, {}
            for k in sorted(P):
                B[k] = np.asarray(RM.wauc_boot(y, P[k][v][r], W)); A[k] = N.auroc(y, P[k][v][r])
                lo, hi = np.nanpercentile(B[k], [2.5, 97.5])
                rows.append(dict(task=tn, variant=v, cell=NAMES[k], auroc=A[k], lo=lo, hi=hi, n_pos=int(y.sum()), n_neg=int(len(y) - y.sum())))
            for p, q in PAIRS:
                if p in P and q in P:
                    d = B[p] - B[q]
                    drows.append(dict(task=tn, variant=v, pair=f"{NAMES[p]} − {NAMES[q]}", d=A[p] - A[q], lo=np.nanpercentile(d, 2.5),
                                      hi=np.nanpercentile(d, 97.5), p_le0=float(np.mean(d <= 0))))
    R, D = pd.DataFrame(rows), pd.DataFrame(drows)
    R.to_csv(f"{OUTD}/results/mx_table.csv", index=False); D.to_csv(f"{OUTD}/results/mx_delta.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 12, "display.max_colwidth", 45):
        print(R.round(4)); print(D.round(4))


if __name__ == "__main__":
    main()
