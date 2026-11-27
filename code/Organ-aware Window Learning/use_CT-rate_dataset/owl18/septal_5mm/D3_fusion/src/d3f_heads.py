"""D3_fusion 步驟 1：各純 5 mm 特徵集的三分類 head（softmax：陰性／灰區／陽性）。
train 5-fold OOF（split.csv fold）；dev＝全 train 重訓後只預測一次（此步不評 dev）。
特徵集與模型設定完全沿用 C_features/src/sc_fit.py（get_set），只把二元改成三分類：
  HGB（dens/lobe5/d117q/disp/mil/quant_all）原生多類；LR（s17/owl/radar/d117e/d117x）multinomial。
不探測：mh5（部分）、nod5。agesex 只當參考不進 ALL。
usage: python d3f_heads.py [set ...]"""
import os, sys, time, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d3f_common import *
install_guard()
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

for d in (W, T, MOD):
    os.makedirs(d, exist_ok=True)
M, labcol = load_master()
vols = M.index.values
M.to_pickle(W + "/master3.pkl")


def s17_matrix():
    # 與 sc_common.load_master 相同來源：redo5mm opt6_5mm final 其他 17 類（純 5 mm）
    so = pd.read_csv(SC.S5_DIR + "/scores_train_oof_prob.csv", index_col="volume")
    sd = pd.read_csv(SC.S5_DIR + "/scores_dev_prob.csv", index_col="volume")
    X = pd.concat([so, sd]).reindex(vols).drop(columns=[SC.FIND])
    return pd.DataFrame(logit(X.values), index=vols, columns=X.columns)


def tab(name):
    return pd.read_pickle(f"{MC}/F_{name}.pkl").reindex(vols)


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                          l2_regularization=1.0, random_state=0)


def lrpipe(C, pca):
    st = [SimpleImputer(strategy="mean", copy=False), StandardScaler(copy=False)]
    if pca:
        st.append(PCA(n_components=pca, svd_solver="randomized", random_state=0))
    return make_pipeline(*st, LogisticRegression(C=C, max_iter=3000))


def get_set(name):
    if name in ("dens", "lobe5", "d117q", "disp", "mil"):
        return tab(name).values.astype(np.float32), hgb, "hgb"
    if name == "quant_all":
        X = pd.concat([tab(n).add_prefix(n + ":") for n in ("dens", "lobe5", "d117q", "disp")], axis=1)
        return X.values.astype(np.float32), hgb, "hgb"
    if name == "agesex":
        return M[["age", "sex"]].values.astype(np.float32), hgb, "hgb"
    if name == "s17":
        return s17_matrix().values.astype(np.float32), lambda: lrpipe(1.0, 0), "lr"
    if name == "owl":
        return np.load(MC + "/E_owl.npy", mmap_mode="r"), lambda: lrpipe(0.05, 0), "lr"
    if name == "radar":
        return np.load(MC + "/E_radar.npy", mmap_mode="r"), lambda: lrpipe(0.1, 64), "lr"
    if name == "d117e":
        return np.load(MC + "/E_d117e.npy", mmap_mode="r"), lambda: lrpipe(0.1, 64), "lr"
    if name == "d117x":
        return np.load(MC + "/E_d117x.npy", mmap_mode="r"), lambda: lrpipe(0.1, 64), "lr"
    raise KeyError(name)


SETS = sys.argv[1:] or ["s17", "mil", "disp", "lobe5", "dens", "d117q", "owl", "radar", "quant_all", "agesex", "d117e", "d117x"]
y3 = M.y3.values; fold = M.fold.values
is_tr = (M.split == "train").values; is_dev = ~is_tr
lab_tr = is_tr & ~np.isnan(y3)
print("label col", labcol, "train counts", pd.Series(y3[is_tr]).value_counts(dropna=False).to_dict(), flush=True)
for name in SETS:
    out = W + f"/h_{name}.pkl"
    if os.path.exists(out):
        print("skip", name, flush=True); continue
    t0 = time.time()
    X, fac, kind = get_set(name)
    Xtr = np.asarray(X[np.where(lab_tr)[0]], np.float32)
    keep = np.where(~np.all(np.isnan(Xtr), 0) & (np.nanstd(Xtr, 0) > 0))[0]   # 不看標籤
    del Xtr
    P = np.full((len(vols), 3), np.nan)
    for k in range(5):
        a = np.where(lab_tr & (fold != k))[0]; b = np.where(is_tr & (fold == k))[0]
        m = fac().fit(np.asarray(X[a], np.float32)[:, keep], y3[a].astype(int))
        assert list(m.classes_) == [0, 1, 2]
        P[b] = m.predict_proba(np.asarray(X[b], np.float32)[:, keep])
    a = np.where(lab_tr)[0]; b = np.where(is_dev)[0]
    m = fac().fit(np.asarray(X[a], np.float32)[:, keep], y3[a].astype(int))
    P[b] = m.predict_proba(np.asarray(X[b], np.float32)[:, keep])
    pickle.dump({"model": m, "keep_cols": keep, "set": name, "classes": ["陰性", "灰區", "陽性"], "n_train": int(len(a))},
                open(MOD + f"/h3_{name}.pkl", "wb"))
    res = pd.DataFrame(P, index=vols, columns=["p_neg", "p_grey", "p_pos"])
    res.to_pickle(out)
    s = lr3(P, POS, NEG)
    info = {"set": name, "kind": kind, "dim": int(X.shape[1]), "n_keep": int(len(keep)), "n_train": int(len(a)),
            "oof_pn": auc_pn(y3, s, is_tr), "oof_pn_op": auc_pn(y3, s, is_tr & (M.op.values == 1)),
            "oof_pg": auc_pg(y3, s, is_tr), "sec": round(time.time() - t0)}
    json.dump(info, open(W + f"/h_{name}.json", "w"), indent=1)
    print(info, flush=True)
print("DONE", flush=True)
