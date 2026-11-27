"""步驟 1：每個灰區變體各訓練一個 3 類 softmax 頭（StandardScaler＋multinomial LR，class_weight=balanced，
輸入＝8 個純 5 mm base logit＝B8 輸入），train 5-fold OOF（split.csv fold，病人分組），C 只用 train OOF 挑；
dev＝全 train 重訓後預測一次並存檔（本步驟不計算任何 dev 指標）。另做二元 B8 參照（現行 D0 標籤）。
usage: python gv_fit.py [canon]   # canon：G_full 改用 D3_main 標準標籤檔"""
import os, sys, json, pickle, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gv_common import *
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

install_guard()
for d in (W, T, MOD, LOGD):
    os.makedirs(d, exist_ok=True)
M, R, A = load_frame()
X = M[BASES].values.astype(float)
assert np.isfinite(X).all()
tr = (M.split == "train").values; dev = ~tr; fold = M.fold.values
Y = {v: variant_labels(M, R, v) for v in VARIANTS}
CANON_USED = False
if len(sys.argv) > 1 and sys.argv[1] == "canon":
    c = pd.read_csv(CANON)
    vc = "volume" if "volume" in c.columns else c.columns[0]
    c = c.set_index(vc).reindex(M.index)
    lc = [k for k in c.columns if k.lower() in ("label3", "y3", "label", "class3", "cls3", "label_3class")]
    assert lc, f"cannot find 3-class column in canonical file: {c.columns.tolist()}"
    raw = c[lc[0]]
    mp = {"陰性": 0, "灰區": 1, "陽性": 2, "neg": 0, "grey": 1, "gray": 1, "pos": 2, 0: 0, 1: 1, 2: 2}
    yc = raw.map(lambda z: mp.get(z, mp.get(str(z).strip().lower(), np.nan)) if pd.notna(z) else np.nan).astype(float).values
    ct = pd.crosstab(pd.Series(Y["G_full"], name="recon"), pd.Series(yc, name="canon"), dropna=False)
    ct.to_csv(T + "/canon_vs_reconstructed_Gfull.csv"); print(ct, flush=True)
    Y["G_full_recon"] = Y["G_full"]; Y["G_full"] = yc; CANON_USED = True
json.dump({"canon_used": CANON_USED}, open(W + "/canon_used.json", "w"))
# 二元參照（D0：present=1，absent+unmentioned=0，uncertain 遮罩）
yb = M.y.values


def fit_mn(Xa, ya, C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(Xa, ya)


def oof3(y3, C):
    lab = tr & ~np.isnan(y3)
    P = np.full((len(y3), 3), np.nan)
    for k in range(5):
        m = fit_mn(X[lab & (fold != k)], y3[lab & (fold != k)].astype(int), C)
        P[tr & (fold == k)] = m.predict_proba(X[tr & (fold == k)])
    return P


def s_pn(P):
    lp = np.log(np.clip(P, 1e-12, 1)); return lp[:, 2] - lp[:, 0]


t0 = time.time()
CS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0]      # 與 D3_main 相同的 C grid
sel = {}
store = {"volume": M.index.values}
for v, y3 in Y.items():
    lab = tr & ~np.isnan(y3)
    best = None
    for C in CS:
        P = oof3(y3, C)
        m = lab & (y3 != 1)
        a = wauc((y3[m] == 2).astype(float), s_pn(P)[m])
        print(v, C, round(a, 4), flush=True)
        if best is None or a > best[1] + 1e-4:
            best = (C, a, P)
    C, a, P = best
    mfull = fit_mn(X[lab], y3[lab].astype(int), C)
    P[dev] = mfull.predict_proba(X[dev])
    pickle.dump({"model": mfull, "inputs": BASES, "variant": v, "grey_reasons": VARIANTS.get(v, "canonical"), "C": C,
                 "classes": {0: "陰性", 1: "灰區", 2: "陽性"}, "n_train": int(lab.sum())}, open(MOD + f"/head3_{v}.pkl", "wb"))
    sel[v] = {"C": C, "oof_pos_vs_neg": a}
    store[f"{v}__y3"] = y3
    for j, nm in enumerate(("p_neg", "p_grey", "p_pos")):
        store[f"{v}__{nm}"] = P[:, j]
# 二元 B8 參照
lab = tr & ~np.isnan(yb)
sb = np.full(len(yb), np.nan)
for k in range(5):
    a_ = lab & (fold != k)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[a_], yb[a_])
    sb[tr & (fold == k)] = m.decision_function(X[tr & (fold == k)])
m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[lab], yb[lab])
sb[dev] = m.decision_function(X[dev])
pickle.dump({"model": m, "inputs": BASES, "labels": "D0 binary"}, open(MOD + "/bin_B8_D0.pkl", "wb"))
store["bin_B8"] = sb
pd.DataFrame(store).set_index("volume").to_pickle(W + "/preds.pkl")
json.dump(sel, open(W + "/c_select.json", "w"), indent=1)
print("DONE", round(time.time() - t0), flush=True)
