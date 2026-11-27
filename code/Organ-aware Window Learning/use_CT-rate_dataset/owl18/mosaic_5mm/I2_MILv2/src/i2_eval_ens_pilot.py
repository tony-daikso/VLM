#!/usr/bin/env python3
"""pilot ensembles: z-mean(v1, X) for each pilot arm X vs z-mean(v1, v1-seed1) (= same-recipe 2-seed ensemble, the fair reference).
Same metric / bootstrap definitions as i2_eval.py.  usage: i2_eval_ens_pilot.py <ref_arm> <arm> [<arm> ...]"""
import sys, os
sys.argv = [sys.argv[0], "pilot"] + sys.argv[1:]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "i2_eval.py")).read().split("def main():")[0])
arms = sys.argv[2:]
d = base_rows("oof", True)
attach(d, "v1", read_score(IN + "/ref_pilot/oof.csv"))
for a in arms:
    attach(d, a, read_score(f"{HERE}/runs/{a}/oof.csv"))
zz = lambda c: (d[c] - d[c].mean()) / d[c].std()
S = {"v1": d.v1.values}
for a in arms:
    S[f"ens(v1+{a})"] = ((zz("v1") + zz(a)) / 2).values
ref = f"ens(v1+{arms[0]})"
deltas = [(k, ref) for k in S if k not in (ref, "v1")] + [(k, "v1") for k in S if k != "v1"]
T, D = evaluate(d, "oof", S, deltas, list(S))
T.to_csv(HERE + "/tables/pilot_ens_metrics.csv", index=False); D.to_csv(HERE + "/tables/pilot_ens_delta.csv", index=False)
main_m = ["AUROC", "年齡＋肺容積配對", "1:1 配對子集", "kernel 層內"]
print(T[T.metric.isin(main_m)].pivot_table(index="score", columns="metric", values="auc").round(4).to_string())
print(D[D.metric.isin(main_m)].round(4).to_string())
