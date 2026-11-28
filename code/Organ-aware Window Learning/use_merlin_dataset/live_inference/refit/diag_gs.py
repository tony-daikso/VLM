"""gallstones N_U: compare every loader head (from disk) with the stored head val csv, and score the saved stack with the
stored heads vs the refit heads, to locate the 7 val rows that differ."""
import sys, numpy as np, pandas as pd
sys.argv = [sys.argv[0]]
import verify_other as VO
L = VO.L
import gs_feats
ids, Fd, ref, man = VO.build("gallstones_N_U")
r = L.score_batch("gallstones_N_U", Fd); H = r["heads"]
OF, G, RU = VO.OF, VO.G, VO.RU
st = {"chole_logit": (OF + "analysis_absent_gb/scores_val_descriptive.csv", "E3_late"), "E3_late": (OF + "analysis_gallstones/scores_val_descriptive.csv", "E3_late"),
      "g3b_livfb": (G + "gs3b/gs3b_val.csv", "g3b_livfb"), "gbx_r0": (G + "gs5/gbx_val.csv", "gbx_r0"), "gbx_r1": (G + "gs5/gbx_val.csv", "gbx_r1"),
      "gbx_cat": (G + "gs5/gbx_val.csv", "gbx_cat"), "gbn_U": (RU + "gallstones/out/val_scores.csv", "U")}
S = pd.DataFrame({k: pd.read_csv(f).set_index("study_id")[c].reindex(ids).values for k, (f, c) in st.items()})
for k in st: print(k, "head max|d|", np.nanmax(np.abs(S[k].values - H[k].values)), "nan new", int(H[k].isna().sum()), "nan stored", int(S[k].isna().sum()))
M = L._load("gallstones/N_U/stack_N_U.joblib"); feat = Fd["feat"]
d = pd.concat([feat[[c for c in feat.columns if c not in S.columns]], S], axis=1)
s2 = gs_feats.score(M["model"], gs_feats.feats(d, M["sets"])[M["columns"]].fillna(M["medians"]).values)
print("stack with STORED heads max|d|", np.max(np.abs(s2 - ref)), "rows>1e-4", int((np.abs(s2 - ref) > 1e-4).sum()))
print("stack with REFIT heads max|d|", np.max(np.abs(r["raw"] - ref)))
# near-tie scan of the differing rows against the GBM split thresholds
X = gs_feats.feats(d, M["sets"])[M["columns"]].fillna(M["medians"]).values
bad = np.where(np.abs(s2 - ref) > 1e-4)[0]; thr = {}
for it in M["model"]._predictors:
    for p in it:
        nd = p.nodes
        for f_, t in zip(nd["feature_idx"][nd["is_leaf"] == 0], nd["num_threshold"][nd["is_leaf"] == 0]): thr.setdefault(int(f_), set()).add(float(t))
cols = {}; n = 0
for i in bad:
    hit = [M["columns"][j] for j, ts in thr.items() if np.any((np.abs(np.array(sorted(ts)) - X[i, j]) <= 1e-9 * max(1, abs(X[i, j]))) & (np.array(sorted(ts)) != X[i, j]))]
    n += bool(hit)
    for h in hit: cols[h] = cols.get(h, 0) + 1
print("N_U bad", len(bad), "near-tie rows", n, cols)
