"""步驟 2：各純 5 mm 特徵集單獨對「肺浸潤」的分數 f（train 5-fold OOF，split.csv fold；dev＝全 train 重訓後只預測一次）。
特徵矩陣讀 mosaic_5mm/C_existing_feats/work（唯讀）＋本資料夾 work/F_band.pkl；s17＝opt6_5mm final 其他 17 類（不含肺浸潤）。
usage: python bf_fit.py [set ...]"""
import os, sys, time, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bf_common import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

install_guard()
os.makedirs(W, exist_ok=True); os.makedirs(MOD, exist_ok=True)
M, S17 = load_master()
vols = M.index.values
mm = pd.read_pickle(MC + "/master.pkl")
assert (mm.index.values == vols).all(), "mosaic C row order differs from split.csv train+dev"
M.to_pickle(W + "/master.pkl")
S17.to_pickle(W + "/S17.pkl")


def tab(name):
    if name in ("band", "hist"):
        return pd.read_pickle(W + f"/F_{name}.pkl").reindex(vols)
    return pd.read_pickle(f"{MC}/F_{name}.pkl").reindex(vols)


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                          l2_regularization=1.0, random_state=0)


def lrpipe(C, pca):
    st = [SimpleImputer(strategy="mean", copy=False), StandardScaler(copy=False)]
    if pca:
        st.append(PCA(n_components=pca, svd_solver="randomized", random_state=0))
    return make_pipeline(*st, LogisticRegression(C=C, max_iter=3000))


QUANT = ("dens", "lobe5", "d117q", "disp", "band")


def get_set(name):
    if name in QUANT + ("mil", "hist"):
        return tab(name).values.astype(np.float32), hgb, "hgb"
    if name == "quant_all":
        X = pd.concat([tab(n).add_prefix(n + ":") for n in QUANT], axis=1)
        return X.values.astype(np.float32), hgb, "hgb"
    if name == "quant_strict":       # 不含 D117-ft（分割模型微調例外）衍生的欄位
        X = pd.concat([tab(n).add_prefix(n + ":") for n in ("dens", "lobe5", "disp")] +
                      [tab("band")[[c for c in tab("band").columns if not c.startswith("q_")]].add_prefix("band:")], axis=1)
        return X.values.astype(np.float32), hgb, "hgb"
    if name == "band_hist":
        X = pd.concat([tab("band").add_prefix("band:"), tab("hist").add_prefix("hist:")], axis=1)
        return X.values.astype(np.float32), hgb, "hgb"
    if name == "agesex":
        return M[["age", "sex"]].values.astype(np.float32), hgb, "hgb"
    if name == "s17":
        return S17.values.astype(np.float32), lambda: lrpipe(1.0, 0), "lr"
    if name == "s17gbm":
        return np.column_stack([S17.values, M[["age", "sex"]].values]).astype(np.float32), hgb, "hgb"
    if name == "owl":
        return np.load(MC + "/E_owl.npy", mmap_mode="r"), lambda: lrpipe(0.05, 0), "lr"
    if name == "radar":
        return np.load(MC + "/E_radar.npy", mmap_mode="r"), lambda: lrpipe(0.1, 64), "lr"
    if name == "d117e":
        return np.load(MC + "/E_d117e.npy", mmap_mode="r"), lambda: lrpipe(0.1, 64), "lr"
    if name == "d117x":
        return np.load(MC + "/E_d117x.npy", mmap_mode="r"), lambda: lrpipe(0.1, 64), "lr"
    raise KeyError(name)


def fit_predict(X, fac, tr_idx, y_tr, te_idx, keep):
    m = fac()
    m.fit(np.asarray(X[tr_idx], np.float32)[:, keep], y_tr)
    return m, logit(m.predict_proba(np.asarray(X[te_idx], np.float32)[:, keep])[:, 1])


SETS = sys.argv[1:] or ["agesex", "s17", "s17gbm", "dens", "lobe5", "d117q", "disp", "band", "quant_all", "quant_strict", "mil",
                        "owl", "radar", "d117e", "d117x"]
y = M.y.values; fold = M.fold.values
is_tr = (M.split == "train").values; is_dev = ~is_tr
lab_tr = is_tr & ~np.isnan(y)
for name in SETS:
    out = W + f"/f_{name}.pkl"
    if os.path.exists(out):
        print("skip", name, flush=True); continue
    t0 = time.time()
    X, fac, kind = get_set(name)
    Xtr = np.asarray(X[np.where(lab_tr)[0]], np.float32)
    keep = np.where(~np.all(np.isnan(Xtr), 0) & (np.nanstd(Xtr, 0) > 0))[0]
    del Xtr
    f = np.full(len(vols), np.nan)
    for k in range(5):
        tr = np.where(lab_tr & (fold != k))[0]; te = np.where(is_tr & (fold == k))[0]
        _, f[te] = fit_predict(X, fac, tr, y[tr], te, keep)
    tr = np.where(lab_tr)[0]; te = np.where(is_dev)[0]
    m, f[te] = fit_predict(X, fac, tr, y[tr], te, keep)
    pickle.dump({"model": m, "keep_cols": keep, "set": name, "n_train": int(len(tr))}, open(MOD + f"/f_{name}.pkl", "wb"))
    oo = lab_tr; dd = is_dev & ~np.isnan(y)
    info = {"set": name, "kind": kind, "dim": int(X.shape[1]), "n_keep": int(len(keep)),
            "oof_auc": wauc(y[oo], f[oo]), "dev_auc": wauc(y[dd], f[dd]), "sec": round(time.time() - t0)}
    pd.DataFrame({"f": f}, index=vols).to_pickle(out)
    json.dump(info, open(W + f"/f_{name}.json", "w"), indent=1)
    print(info, flush=True)
print("DONE", flush=True)
