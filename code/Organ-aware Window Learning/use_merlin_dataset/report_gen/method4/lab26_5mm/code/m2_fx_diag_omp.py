# diag: does S5 A_lr full-train refit val score depend on BLAS thread count? (no files written)
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "/mnt/home/tony.tu/Tony/merlin_m4/lab26_5mm/code"); import m2_fx_refit_save as R
from s5_common import whitelist
st = sys.argv[1]; cfg = R.CFG[st]; M5 = R.M5
ids, _ = whitelist(M5); ids = np.array(ids); fo = pd.read_csv(M5 / "oof5/folds.csv").set_index("study_id").reindex(ids); split = fo.split.values
y = pd.read_csv(R.LABELS).set_index("study_id")["y_cs"].reindex(ids).values.astype(float)
X, _ = R.load_s5(cfg["S5DIR"], ids); f = np.where((split == "train") & ~np.isnan(y))[0]; e = np.where(split == "val")[0]
h = R.Head(0.01, "balanced").fit(X, None, y, f); s = h.score(X, None, e); o = np.load(cfg["ORIG"])["A_lr"].astype(float)[e]
print(st, "OMP", os.environ.get("OMP_NUM_THREADS"), "n_iter", h.lr.n_iter_, "max|diff| vs orig", float(np.abs(s - o).max()))
