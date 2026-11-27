"""D3_fusion 步驟 3（只用 train OOF）：被選設定、a_ALL 與 D3_main 各 arm（A＝B8 三分類、C＝B8＋17 類＋年齡性別）比較，病人層級 bootstrap 1,000 次。
另做：在 D3_main 的 C arm 之上再堆疊本資料夾的特徵 head（C + ALL heads，同 fold cross-fit），檢查「富輸入」是否超過 D3_main 最終 arm。
只讀 D3_main/scores/oof_scores.csv（唯讀）。"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d3f_common import *
install_guard()
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
M = pd.read_pickle(W + "/master3.pkl")
tr = (M.split == "train").values
Mt = M[tr]; vt = Mt.index.values
y3 = Mt.y3.values; fold = Mt.fold.values; op = Mt.op.values; age = Mt.age.values
lab = ~np.isnan(y3)
E = pd.read_csv(D3M + "/scores/oof_scores.csv", index_col=0).reindex(vt)
assert (E.fold.values == fold).all()
PS = pickle.load(open(W + "/pred_stack.pkl", "rb")); idx = pd.Index(PS["vols"]).get_indexer(vt)
P = {k: v[idx] for k, v in PS["P"].items()}
sel = json.load(open(T + "/selection.json"))["chosen"]
SETS = ["s17", "dens", "lobe5", "d117q", "disp", "quant_all", "mil", "owl", "radar", "d117e", "d117x"]
Z = lambda Q: np.column_stack([lr3(Q, GREY, NEG), lr3(Q, POS, NEG)])
PC = E[[f"C_p_{c}" for c in ("neg", "grey", "pos")]].values
PA = E[[f"A_p_{c}" for c in ("neg", "grey", "pos")]].values
H = {s: pd.read_pickle(W + f"/h_{s}.pkl").reindex(vt).values for s in SETS}
X = np.column_stack([Z(PC)] + [Z(H[s]) for s in SETS])
PCA_ = np.full((len(vt), 3), np.nan)
for k in range(5):
    a = lab & (fold != k); b = fold == k
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X[a], y3[a].astype(int)); PCA_[b] = m.predict_proba(X[b])
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X[lab], y3[lab].astype(int))
pickle.dump({"model": m, "name": "mainC_plus_ALL", "note": "train-only fit; no dev (D3_main C has no dev scores here)"}, open(MOD + "/stack_mainC_plus_ALL.pkl", "wb"))
cand = {"D3_main A（B8 三分類）": PA, "D3_main C（B8＋17 類＋年齡性別）": PC, "本資料夾 B8": P["B8"], "a_ALL": P["a_ALL"],
        f"被選 {sel}": P[sel], "D3_main C ＋ ALL heads": PCA_}
BW = boot_weights(Mt.patient.values, 1000, seed=0)
pn = lambda Q: lr3(Q, POS, NEG)
rows = []
for refn in ("D3_main A（B8 三分類）", "D3_main C（B8＋17 類＋年齡性別）"):
    for n, Q in cand.items():
        if n == refn:
            continue
        for key, msk in (("pn", lab), ("pn_op", lab & (op == 1))):
            mm = msk & np.isin(y3, [NEG, POS]); yy = (y3[mm] == POS).astype(float)
            a = pn(Q)[mm]; b = pn(cand[refn])[mm]
            d0 = wauc(yy, a) - wauc(yy, b)
            ds = np.array([wauc(yy, a, w[mm]) - wauc(yy, b, w[mm]) for w in BW])
            rows.append(dict(ref=refn, model=n, metric=key, auc=wauc(yy, a), ref_auc=wauc(yy, b), d=d0,
                             lo=np.percentile(ds, 2.5), hi=np.percentile(ds, 97.5)))
R = pd.DataFrame(rows); R.round(4).to_csv(T + "/vs_D3_main_oof.csv", index=False)
print(R.round(4).to_string())
