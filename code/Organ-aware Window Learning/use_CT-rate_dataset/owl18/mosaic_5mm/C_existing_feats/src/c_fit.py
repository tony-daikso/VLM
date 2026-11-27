"""C 組 步驟 2：每個合格特徵集 → 特徵單獨分數 f（train 5-fold OOF，split.csv fold；dev＝全 train 重訓）＋兩種融合：
  fusA（預先指定主分析）：2 特徵 logistic [logit(s5), f]，同 fold cross-fit；dev＝用全部 train OOF 擬合一次。
  fusB（輔助）：同一個特徵模型把 logit(s5) 當額外輸入（HGB 直接加一欄；LR 在 PCA 之後加一欄）。
模型固定、不在 OOF 上挑：表格特徵＝HistGBM（300 iter, lr .05, 15 leaves, min leaf 50, l2 1）；embedding＝標準化→（PCA64）→LR。
用法：python c_fit.py [set ...]（預設全部；已存在的 work/pred_<set>.pkl 會跳過）"""
import os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_common import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

install_guard()
M = pd.read_pickle(W + "/master.pkl")
y = M.y.values; fold = M.fold.values; tr = (M.split == "train").values; dv = (M.split == "dev").values
lab = ~np.isnan(y)
ls5 = logit(M.s5.values)
N = len(M)

SETS = {   # name: (kind, source, model)
    "dens":  ("tab", "F_dens.pkl", "hgb"),
    "lobe5": ("tab", "F_lobe5.pkl", "hgb"),
    "disp":  ("tab", "F_disp.pkl", "hgb"),
    "d117q": ("tab", "F_d117q.pkl", "hgb"),
    "s17":   ("tab", "F_s17.pkl", "lr1"),
    "mil":   ("tab", "F_mil.pkl", "hgb"),
    "owl":   ("emb", "E_owl.npy", "lr_nopca"),
    "radar": ("emb", "E_radar.npy", "lr_pca"),
    "d117e": ("emb", "E_d117e.npy", "lr_pca"),
    "d117x": ("emb", "E_d117x.npy", "lr_pca"),
}


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def load_X(name):
    kind, f, _ = SETS[name]
    if kind == "tab":
        return pd.read_pickle(W + "/" + f).values.astype(np.float32)
    return np.load(W + "/" + f, mmap_mode="r")


class LinPipe:
    """impute(train mean) → standardize → [PCA k → re-standardize] → LR(C)."""

    def __init__(self, C=0.1, k=None):
        self.C, self.k = C, k

    def fit_transform_base(self, X, rows):
        Xt = np.asarray(X[rows], dtype=np.float32)
        self.mu = np.nanmean(Xt, 0); self.sd = np.nanstd(Xt, 0)
        self.mu = np.where(np.isnan(self.mu), 0, self.mu); self.sd = np.where((self.sd < 1e-6) | np.isnan(self.sd), 1, self.sd)
        Zt = self._std(Xt); del Xt
        if self.k:
            self.pca = PCA(self.k, svd_solver="randomized", random_state=0).fit(Zt)
            Zt = self.pca.transform(Zt)
            self.m2 = Zt.mean(0); self.s2 = Zt.std(0) + 1e-6
            Zt = (Zt - self.m2) / self.s2
        return Zt

    def _std(self, Xt):
        Z = (Xt - self.mu) / self.sd
        Z[np.isnan(Z)] = 0.0
        return Z

    def transform(self, X, rows):
        Z = self._std(np.asarray(X[rows], dtype=np.float32))
        if self.k:
            Z = (self.pca.transform(Z) - self.m2) / self.s2
        return Z


def fit_set(name):
    kind, _, mdl = SETS[name]
    X = load_X(name)
    f = np.full(N, np.nan); fb = np.full(N, np.nan)
    info = {}
    splits = [(tr & lab & (fold != k), tr & (fold == k)) for k in range(5)] + [(tr & lab, dv)]
    for si, (a, b) in enumerate(splits):
        t = time.time()
        if mdl == "hgb":
            m = hgb().fit(X[a], y[a]); f[b] = m.decision_function(X[b])
            m2 = hgb().fit(np.c_[X[a], ls5[a]], y[a]); fb[b] = m2.decision_function(np.c_[X[b], ls5[b]])
        else:
            C = {"lr1": 1.0, "lr_nopca": 0.05, "lr_pca": 0.1}[mdl]
            k = 64 if mdl == "lr_pca" else None
            p = LinPipe(C, k)
            Za = p.fit_transform_base(X, a); Zb = p.transform(X, b)
            m = LogisticRegression(C=C, max_iter=3000).fit(Za, y[a]); f[b] = m.decision_function(Zb)
            s_m, s_s = ls5[a].mean(), ls5[a].std()
            m2 = LogisticRegression(C=C, max_iter=3000).fit(np.c_[Za, (ls5[a] - s_m) / s_s], y[a])
            fb[b] = m2.decision_function(np.c_[Zb, (ls5[b] - s_m) / s_s])
        info[f"split{si}_sec"] = round(time.time() - t, 1)
        print(name, si, info[f"split{si}_sec"], flush=True)
    fa = stack2(np.c_[ls5, f])
    return f, fa, fb, info


def stack2(Xs, C=1.0):
    """cross-fitted logistic stack on the same folds; dev = fit on all labelled train OOF."""
    out = np.full(N, np.nan)
    mu = Xs[tr].mean(0); sd = Xs[tr].std(0) + 1e-9
    Z = (Xs - mu) / sd
    Z = np.where(np.isnan(Z), 0.0, Z)
    for k in list(range(5)) + [-1]:
        a = tr & lab & ((fold != k) if k >= 0 else True)
        b = (tr & (fold == k)) if k >= 0 else dv
        m = LogisticRegression(C=C, max_iter=2000).fit(Z[a], y[a])
        out[b] = m.decision_function(Z[b])
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(SETS)
    for n in names:
        fn = f"{W}/pred_{n}.pkl"
        if os.path.exists(fn):
            print("skip", n); continue
        t0 = time.time()
        f, fa, fb, info = fit_set(n)
        pd.DataFrame({"f": f, "fusA": fa, "fusB": fb}, index=M.index).to_pickle(fn)
        info["total_sec"] = round(time.time() - t0, 1)
        json.dump(info, open(f"{W}/pred_{n}.json", "w"))
        print("DONE", n, info["total_sec"], flush=True)
