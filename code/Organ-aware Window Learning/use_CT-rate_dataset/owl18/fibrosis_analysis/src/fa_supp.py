"""Supplement: (1) atelectasis-wording negatives (linear / plate / subsegmental / band atelectasis written, fibrosis not) and
definitions that move or mask them, with bootstrap CI; (2) training-time label handling tested with a small logistic
(OWL 5-lobe PCA features + 18 current-best logits), train 5-fold OOF / dev.  Writes tables/q4b_*.csv, tables/q8_*.csv"""
import sys, time, re
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
txt = (M.findings + " " + M.impression).str.lower()
band_at = txt.str.contains(r"band[- ]?(like )?atelecta|atelecta\w* (in the form of|as) (a )?(thick |thin |linear )?bands?|band atelecta|"
                           r"bands? of atelecta|linear[- ]band atelecta|band-linear atelecta|linear-band")
lin_at = txt.str.contains(r"linear atelecta|plate[- ]like atelecta|discoid atelecta|subsegmental atelecta")
M["atel_word"] = (band_at | lin_at) & (M.y == 0)
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
OUT = []
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)
neg_all = lambda D: D.y == 0
DEF = [
    ("D0 目前標籤", lambda D: D.y == 1, neg_all),
    ("D8 陰性排除『線狀／板狀／亞節段／帶狀肺塌陷』字眼例", lambda D: D.y == 1, lambda D: (D.y == 0) & ~D.atel_word),
    ("D8b 陽性 對 只有這類肺塌陷字眼的陰性", lambda D: D.y == 1, lambda D: D.atel_word),
    ("D9 合併定義：陽性＋線狀／帶狀肺塌陷 對 其餘陰性", lambda D: (D.y == 1) | D.atel_word, lambda D: (D.y == 0) & ~D.atel_word),
    ("D10 D8 再只留整體正常句以外的陰性（unmentioned 去線狀肺塌陷）", lambda D: D.y == 1, lambda D: (D.neg_type == "unmentioned") & ~D.atel_word),
    ("D11 明顯纖維化 對 D8 陰性", lambda D: (D.y == 1) & (D.grp.isin(["ild", "distort"]) | (D.sev == "重度字眼") | (D.nlobes >= 3)),
     lambda D: (D.y == 0) & ~D.atel_word),
]
for nm, pf, nf in DEF:
    r = {"定義": nm}
    for D, W, tag in [(tr, Wtr, "OOF"), (dv, Wdv, "dev")]:
        P, N = pf(D), nf(D); m = (P | N).values
        y_ = P[m].astype(float).values
        r[f"{tag} n陽性/n陰性"] = f"{int(P.sum())}/{int(N.sum())}"
        r[f"{tag} 最佳"] = auroc(y_, D.s.values[m])
        lo, hi = boot_ci(y_, D.s.values[m], W[:, m]); r[f"{tag} CI"] = f"[{fmt(lo)}, {fmt(hi)}]"
        r[f"{tag} 年齡配對"] = matched_auc(y_, D.s.values[m], D.age.values[m])
    OUT.append(r)
pd.DataFrame(OUT).to_csv(FA + "/tables/q4b_atelectasis_wording_definitions.csv", index=False)
print(md_table(pd.DataFrame(OUT)), flush=True)
print("atel_word negatives train", int(tr.atel_word.sum()), "of", int((tr.y == 0).sum()))

# ---------------- (2) training-time label handling with a small logistic
z = np.load(BK + "/owl_probe/full/cache/emb_matrix.npz")
pos_of = {v: i for i, v in enumerate(z["vol"])}
idx = np.array([pos_of[v] for v in M.index])
E = z["E"][idx][:, :5].astype(np.float32); del z
n = len(M); E = E.reshape(n, 5, -1)
trm = (M.split == "train").values; dvm = (M.split == "dev").values
mu = E[trm].reshape(-1, E.shape[2]).mean(0); sd = E[trm].reshape(-1, E.shape[2]).std(0) + 1e-6
E = (E - mu) / sd
pca = PCA(128, random_state=0).fit(E[trm][::3].reshape(-1, E.shape[2]))
Z = pca.transform(E.reshape(-1, E.shape[2])).reshape(n, -1).astype(np.float32); del E
LG = np.c_[[logit(M["s_" + f].values if f != F else M.s.values) for f in FINDINGS]].T
X = np.c_[Z, LG]
X = StandardScaler().fit(X[trm]).transform(X)
print("features", X.shape, time.time() - t0, flush=True)
y = M.y.values; lab = ~np.isnan(y); fold = M.fold.values; folds = sorted(set(fold[trm]))
age = M.age.values; abin = np.floor(np.nan_to_num(age, nan=50) / 5)


def age_bal(base):
    w = base.copy()
    for b in np.unique(abin):
        m = trm & lab & (abin == b)
        npos = (w[m & (y == 1)]).sum(); nneg = (w[m & (y == 0)]).sum()
        if npos > 0 and nneg > 0:
            w[m & (y == 0)] *= npos / nneg * ((w[trm & lab & (y == 0)]).sum() / max((w[trm & lab & (y == 1)]).sum(), 1))
        elif nneg > 0:
            w[m & (y == 0)] *= 0.1
    return w


one = np.ones(n)
unm = (M.neg_type == "unmentioned").values; mild = ((M.sev == "輕度字眼") & (M.y == 1)).values; atel = M.atel_word.values
marked = ((M.y == 1) & (M.grp.isin(["ild", "distort"]) | (M.sev == "重度字眼") | (M.nlobes >= 3))).values
SCHEMES = {
    "T0 現行標籤": one,
    "T1 unmentioned 降權 0.5": np.where(unm, .5, 1.),
    "T2 年齡平衡權重（每 5 歲層陰陽比相同）": age_bal(one),
    "T3 遮掉線狀／帶狀肺塌陷字眼的陰性": np.where(atel, 0., 1.),
    "T4 輕度字眼陽性降權 0.5": np.where(mild, .5, 1.),
    "T5 T2＋T3": age_bal(np.where(atel, 0., 1.)),
    "T6 只用明顯纖維化當陽性（其餘陽性遮掉）": np.where((y == 1) & ~marked, 0., 1.),
}
EV = {"D0": (lambda D: D.y == 1, lambda D: D.y == 0),
      "D1b 對整體正常句": (lambda D: D.y == 1, lambda D: D.neg_type == "absent_整體正常句"),
      "D5 明顯纖維化": (lambda D: (D.y == 1) & (D.grp.isin(["ild", "distort"]) | (D.sev == "重度字眼") | (D.nlobes >= 3)), lambda D: D.y == 0),
      "D7 單側": (lambda D: (D.y == 1) & D.side.isin(["left", "right"]), lambda D: D.y == 0),
      "D8 陰性去線狀肺塌陷": (lambda D: D.y == 1, lambda D: (D.y == 0) & ~D.atel_word)}
rows = []
for nm, w in list(SCHEMES.items()) + [("參照：現行最佳分數（不重訓）", None)]:
    if w is None:
        p = M.s.values
    else:
        p = np.full(n, np.nan)
        for k in folds + ["dev"]:
            a = trm & lab & (w > 0) & ((fold != k) if k != "dev" else True)
            b = (trm & (fold == k)) if k != "dev" else dvm
            m = LogisticRegression(C=0.01, max_iter=3000).fit(X[a], y[a], sample_weight=w[a]); p[b] = m.decision_function(X[b])
    r = {"訓練方式": nm}
    for tag, sel in [("OOF", trm), ("dev", dvm)]:
        D = M[sel]; pp = p[sel]
        for en, (pf, nf) in EV.items():
            P_, N_ = pf(D).values, nf(D).values; mm = P_ | N_
            r[f"{tag} {en}"] = auroc(P_[mm].astype(float), pp[mm])
        mm = lab[sel]
        r[f"{tag} D0 年齡配對"] = matched_auc(y[sel][mm], pp[mm], age[sel][mm])
        neg = mm & (y[sel] == 0)
        r[f"{tag} 陰性分數-年齡 Spearman"] = pd.Series(pp[neg]).corr(pd.Series(age[sel][neg]), method="spearman")
        young = mm & (age[sel] < 40)
        r[f"{tag} <40 歲內 AUROC"] = auroc(y[sel][young], pp[young])
    rows.append(r)
    print(nm, time.time() - t0, flush=True)
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q8_label_handling.csv", index=False)
print(md_table(R)); print("done", time.time() - t0)
