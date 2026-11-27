#!/usr/bin/env python3
"""J2_contrast evaluation (CPU, small score files only; definitions = I2 i2_eval.py / F f_eval.py, ma5_common md5 9b4c7007..).
usage: j2_eval.py pilot <arm> [<arm> ...]
  train OOF, Spark-host rows (= F pilot_spark / I2 pilot rows, 11,779 labelled).  scores:
    v1 = F pilot_spark (seed 0), v1s1 = I2 pV1s1 (same recipe, seed 1), each J2 arm X;
    ens(v1+v1s1) = mean z-logit (the fair 2-model reference), ens(v1+X).
  deltas (patient-level bootstrap 1,000, same draws for all scores -> paired): X - v1, ens(v1+X) - ens(v1+v1s1), X - v1s1.
-> tables/pilot_<tag>_metrics.csv, tables/pilot_<tag>_delta.csv"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mode = sys.argv[1]
arms = sys.argv[2:]
sys.argv = [sys.argv[0], "pilot"]
src = open(os.path.join(HERE, "src", "i2_eval.py")).read().split("def main():")[0]
exec(src)  # defines HERE(=J2), IN, M, co, SUB, pairs, DB, evaluate, base_rows, attach, read_score, fuse, z
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if mode == "pilot":
    d = base_rows("oof", True)
    miss = {"v1": attach(d, "v1", read_score(IN + "/ref_pilot/oof.csv")), "v1s1": attach(d, "v1s1", read_score(IN + "/ref_v1s1/oof.csv"))}
    for a in arms:
        miss[a] = attach(d, a, read_score(f"{HERE}/runs/{a}/oof.csv"))
    zz = lambda c: ((d[c] - d[c].mean()) / d[c].std()).values
    S = {"v1": d.v1.values, "v1s1": d.v1s1.values, "ens(v1+v1s1)": (zz("v1") + zz("v1s1")) / 2}
    deltas = [("v1s1", "v1")]
    for a in arms:
        S[a] = d[a].values
        S[f"ens(v1+{a})"] = (zz("v1") + zz(a)) / 2
        deltas += [(a, "v1"), (f"ens(v1+{a})", "ens(v1+v1s1)"), (a, "v1s1")]
    if len(arms) >= 2:
        S["ens(v1+" + "+".join(arms) + ")"] = sum(zz(c) for c in ["v1"] + arms) / (1 + len(arms))
        S["ens(v1+v1s1+" + "+".join(arms) + ")"] = sum(zz(c) for c in ["v1", "v1s1"] + arms) / (2 + len(arms))
        deltas.append(("ens(v1+" + "+".join(arms) + ")", "ens(v1+v1s1)"))
    import pandas as pd
    import numpy as np
    sub_sc = ["v1"] + arms
    T, D = evaluate(d, "oof", S, deltas, sub_sc)
    tag = "_".join(arms)
    T.to_csv(f"{HERE}/tables/pilot_{tag}_metrics.csv", index=False); D.to_csv(f"{HERE}/tables/pilot_{tag}_delta.csv", index=False)
    main_m = ["AUROC", "年齡＋肺容積配對", "1:1 配對子集", "kernel 層內"]
    print("missing filled", miss)
    pd.set_option("display.width", 250)
    T["ci"] = T.apply(lambda r: f"{r.auc:.4f} [{r.lo:.4f},{r.hi:.4f}]", axis=1)
    print(T[T.metric.isin(main_m)].pivot_table(index="score", columns="metric", values="ci", aggfunc="first").to_string())
    print(D[D.metric.isin(main_m)].round(4).to_string())
