"""reproducibility check: xgboost-cpu 2.1.4 on CT-rate, atelectasis booster fold 0 with the ORIGINAL v6 labels vs the
stored v6 xgb OOF (fold 0). Train/dev rows only."""
import os, sys, json
import numpy as np, pandas as pd
A = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel"
sys.path.insert(0, A + "/root_v7atel/opt6")
os.environ.setdefault("OWL_ROOT", A + "/root_v7atel")
import retrain_v7atel as RT
sys.path.append(A + "/pylib_xgb"); import xgboost as xgb
from scipy.stats import pearsonr, spearmanr
D = RT.load_radar(); RM = RT.RM; FINDINGS = RT.FINDINGS
fi = FINDINGS.index("atelectasis"); tr, fold = D.tr, D.fold[D.tr].astype(int)
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl")
y6 = M.loc[D.vol[:D.ntd], "y"].values.astype(np.float32)
m6 = json.load(open(RT.V6 + "/radar_models/xgb/meta.json")); c = dict(m6["chosen"]); r = c.pop("rounds")
cfg = {**RM.XGB_BASE, **c, "nthread": 4}
k = 0; itr, iho = tr[fold != k], tr[fold == k]
pf = RM.PCAFeat().fit(D.W, D.E, D.Pm, itr)
y = y6[itr]; ok = ~np.isnan(y); npos = (y[ok] == 1).sum(); nneg = ok.sum() - npos
w = np.where(~ok, 0.0, np.where(y == 1, ok.sum() / (2 * npos), ok.sum() / (2 * nneg)))
dm = xgb.DMatrix(pf(D.W, D.E, D.Pm, itr), missing=np.nan); dm.set_label(np.nan_to_num(y)); dm.set_weight(w.astype(np.float32))
b = xgb.train(cfg, dm, r)
p = b.predict(xgb.DMatrix(pf(D.W, D.E, D.Pm, iho), missing=np.nan))
o6 = pd.read_csv(RT.V6 + "/radar_models/xgb/oof_scores.csv").set_index("volume").loc[D.vol[iho], "atelectasis"].values
print("fold0 n", len(iho), "pearson", pearsonr(p, o6)[0], "spearman", spearmanr(p, o6)[0], "max abs diff", np.abs(p - o6).max())
