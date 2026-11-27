#!/usr/bin/env python3
"""5 mm vs thin degradation: paired patient bootstrap (same replicate weights, seed 7 OOF / 11 dev; thin s0 metric code) of
<tag A> − <tag B> for every common score column, on the identical case list.  Writes tables/vs_<A>__<B>.csv.
usage: s0_vs.py A_TAG B_TAG"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s0_common5 import *  # noqa: F401,F403


def main():
    ta, tb = sys.argv[1], sys.argv[2]
    out = []
    for key, t in TGT.items():
        prox, _ = proxy_full_train(t)
        for setn, pre, seed in (("OOF", "oof_scores_", 7), ("dev", "dev_scores_", 11)):
            fa, fb = R + f"work/{ta}/{pre}{key}.csv", R + f"work/{tb}/{pre}{key}.csv"
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            A = pd.read_csv(fa, index_col=0); B = pd.read_csv(fb, index_col=0)
            assert list(A.index) == list(B.index) and (A.y.values == B.y.values).all(), "case lists differ"
            d = M.loc[A.index].copy()
            y = A.y.values.astype(float)
            ctx = context(d, y, prox, t["f"])
            W = boot_counts(d.patient_id.values, NB, seed)
            bcol = [c for c in A.columns if c.endswith("（基準）")][0]
            for ca in A.columns:
                if ca in ("y", "fold") or ca not in B.columns or ca == bcol or ca.startswith("只改標籤"):
                    continue
                dd = paired(y, B[ca].values, A[ca].values, ctx, W)
                out.append({"疾病": t["zh"], "set": setn, "模型": ca, f"{ta} AUROC": auroc(y, A[ca].values),
                            f"{tb} AUROC": auroc(y, B[ca].values), **dd})
                say(f"{key} {setn} {ca}: Δ({ta}−{tb}) {dd['ΔAUROC']:+.4f} [{dd['ΔAUROC_lo']:+.4f}, {dd['ΔAUROC_hi']:+.4f}]")
            assert np.allclose(A[bcol].values, B[bcol].values), "baselines differ"
    pd.DataFrame(out).to_csv(R + f"tables/vs_{ta}__{tb}.csv", index=False)
    say("DONE")


if __name__ == "__main__":
    main()
