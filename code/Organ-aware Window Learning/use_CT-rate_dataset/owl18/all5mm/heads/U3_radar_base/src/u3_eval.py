#!/usr/bin/env python3
"""U3 (all5mm): per-class OOF / dev AUROC of the 5 RADAR base models in --out, optionally vs a reference run (--ref).

Writes <out>/auroc_per_class.csv (exp, split, finding, zh, auroc[, ref_auroc, diff]) and <out>/auroc_summary.csv
(exp, split, macro[, ref_macro, max_abs_class_diff, max_abs_score_diff, mean_abs_score_diff]).
Only train (OOF) and dev rows are used; labels outside train/dev are never parsed (radar_models.load_data).
"""
import argparse
import os

import numpy as np
import pandas as pd

import radar_models as RM
from make_labels_split import FINDINGS, ZH
from radar_probe import auroc

EXPS = ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"]


def main():
    E = os.environ.get
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None, help="reference radar_models dir with <exp>/{oof,dev}_scores.csv")
    ap.add_argument("--split", default=E("U3_SPLIT"))
    ap.add_argument("--labels", default=E("U3_LABELS"))
    a = ap.parse_args()
    D = RM.load_data(a, with_feats=False)
    rows, summ = [], []
    for e in EXPS:
        if not os.path.exists(os.path.join(a.out, e, "dev_scores.csv")):
            continue
        for s, idx in (("oof", D.tr), ("dev", D.dv)):
            vols, Y = D.vol[idx], D.Y[idx]
            P = RM.read_scores(os.path.join(a.out, e), s, vols)
            R = RM.read_scores(os.path.join(a.ref, e), s, vols) if a.ref else None
            au = np.array([auroc(Y[:, f], P[:, f]) for f in range(len(FINDINGS))])
            ra = np.array([auroc(Y[:, f], R[:, f]) for f in range(len(FINDINGS))]) if R is not None else None
            for f, n in enumerate(FINDINGS):
                r = {"exp": e, "split": s, "finding": n, "zh": ZH[n], "auroc": au[f]}
                if ra is not None:
                    r.update(ref_auroc=ra[f], diff=au[f] - ra[f])
                rows.append(r)
            m = {"exp": e, "split": s, "macro": au.mean()}
            if ra is not None:
                m.update(ref_macro=ra.mean(), macro_diff=au.mean() - ra.mean(), max_abs_class_diff=np.abs(au - ra).max(),
                         max_abs_score_diff=np.abs(P - R).max(), mean_abs_score_diff=np.abs(P - R).mean())
            summ.append(m)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "auroc_per_class.csv"), index=False, float_format="%.5f")
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(a.out, "auroc_summary.csv"), index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    print(S.to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
