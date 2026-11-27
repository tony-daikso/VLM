#!/usr/bin/env python3
"""G 組 補充評估：在 s5(＋年齡＋性別)＋C 組肺密度定量＋B 組小葉殘差 之上，再加 G 偵測頭分數的增益（同 fold cross-fit LR、病人 bootstrap）。
讀 g_eval 存的 work/scores_<tag>.csv.gz（f_B、f_G_*，皆為 OOF／dev 分數）。usage: python g_eval_extra.py --tag pilot --rows subset"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g_common as GC  # noqa: E402
sys.path.insert(0, GC.O + "/mosaic_5mm/shared")
import ma5_common as MC  # noqa: E402
from sklearn.linear_model import LogisticRegression

ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--rows", default="subset"); ap.add_argument("--nboot", type=int, default=1000)
a = ap.parse_args()
GC.install_guard()
S = pd.read_csv(f"{GC.G}/work/scores_{a.tag}.csv.gz", index_col=0)
T = pd.read_csv(GC.O + "/mosaic_5mm/shared/lung5mm_table.csv", index_col="volume_name").loc[S.index]
dens = pd.read_pickle(GC.O + "/mosaic_5mm/C_existing_feats/work/pred_dens.pkl")["f"].reindex(S.index).values
y = T.label.values.astype(float); fold = T.fold.values.astype(float); tr = (T.split == "train").values; dv = (T.split == "dev").values; lab = ~np.isnan(y)
age = T.age.values.astype(float); sexn = (T.sex.values == "M").astype(float); sexn[pd.isna(T.sex.values)] = np.nan; lvol = T.lung_ml_5mm.values
base = [MC.logit(T.s5.values), age, np.nan_to_num(sexn, nan=.5)] if a.rows == "subset" else [MC.logit(T.s5.values)]
N = len(S)


def stack(cols):
    Xs = np.column_stack(cols); mu = np.nanmean(Xs[tr], 0); sd = np.nanstd(Xs[tr], 0) + 1e-9
    Z = np.where(np.isnan((Xs - mu) / sd), 0, (Xs - mu) / sd); out = np.full(N, np.nan)
    for k in list(range(5)) + [-1]:
        aa = tr & lab & ((fold != k) if k >= 0 else True); bb = (tr & (fold == k)) if k >= 0 else dv
        out[bb] = LogisticRegression(C=1.0, max_iter=2000).fit(Z[aa], y[aa]).decision_function(Z[bb])
    return out


cands = [c for c in S.columns if c.startswith("f_G_")]
sc = {"ref": stack(base + [dens] + ([S.f_B.values] if "f_B" in S else []))}
for c in cands:
    sc["ref+" + c[2:]] = stack(base + [dens] + ([S.f_B.values] if "f_B" in S else []) + [S[c].values])
W = MC.boot_counts(T.patient_id.values, a.nboot, 0)
rows = []
for pn, part in (("OOF", tr), ("dev", dv)):
    yy = np.where(part & lab, y, np.nan)
    def fns(s):
        return {"AUROC": lambda w: MC.auroc(yy, s, w), "年齡配對": MC.MatchedAUC(yy, s, [age], [2]), "肺容積配對": MC.MatchedAUC(yy, s, [lvol], [150]),
                "年齡＋肺容積": MC.MatchedAUC(yy, s, [age, lvol], [2, 150]), "年齡＋性別＋肺容積": MC.MatchedAUC(yy, s, [age, lvol], [2, 150], strata=sexn)}
    F0 = fns(sc["ref"]); b0 = {m: np.array([f(w) for w in W]) for m, f in F0.items()}
    for m, f in F0.items():
        rows.append(dict(part=pn, score="ref", metric=m, value=f(None)))
    for k, s in sc.items():
        if k == "ref":
            continue
        for m, f in fns(s).items():
            b = np.array([f(w) for w in W]); lo, hi = MC.ci(b - b0[m])
            rows.append(dict(part=pn, score=k, metric=m, value=f(None), delta=f(None) - F0[m](None), d_lo=lo, d_hi=hi))
R = pd.DataFrame(rows); R.to_csv(f"{GC.G}/tables/eval_{a.tag}_over_dens_B.csv", index=False)
R["s"] = R.apply(lambda r: f"{r.value:.3f}" + (f" Δ{r.delta:+.3f}[{r.d_lo:+.3f},{r.d_hi:+.3f}]" if pd.notna(r.get("delta")) else ""), axis=1)
pd.set_option("display.width", 250)
for pn in ("OOF", "dev"):
    print(pn); print(R[R.part == pn].pivot(index="score", columns="metric", values="s").to_string())
