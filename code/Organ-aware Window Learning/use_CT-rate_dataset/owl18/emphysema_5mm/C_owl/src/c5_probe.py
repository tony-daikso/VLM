"""Part C step 3: label-handling probes for emphysema on 5 mm inputs only.
Features X = [5 mm OWL mean-lobe PCA (128, work/owl5_Z.npy from c5_owl.py) , logit of the 18 opt6 final 5 mm scores] standardised on
train; small logistic (C chosen once on T0 train OOF D0 from {.003,.01,.03,.1} and reused for every T).  Train OOF = split.csv
5 folds (training rows = train minus the held-out fold); dev = refit on all train.
Training-label variants (evaluation labels are NEVER changed):
 T0  current v6 binary (uncertain masked)
 T1  unmentioned negatives weight 0.5          T1b unmentioned negatives with age >=50 weight 0.5
 T2  age-balanced: negatives re-weighted per 5-y bin to the positive age distribution (clip .1-10)
 T3  grey-zone negatives (non-negated emphysem / bulla / cyst / hyperinflation / air-trapping sentence) masked from training
 T4  輕微 positives weight 0.5
 T5a 3-class multinomial (陰性 / 輕微+未寫程度 / 嚴重) score = E[class]
 T5b 2 cumulative heads (any vs 陰性, 嚴重 vs rest) score = sum of logits
 T6  嚴重-only positives (輕微 / 未寫程度 dropped from training)
Eval: D0, D0 age-matched (+-2 y), 嚴重 / 輕微 / 未寫程度 vs 陰性 (+ 嚴重 age-matched); train OOF main + patient bootstrap 1000
(CI + paired delta vs T0); dev direction.  Writes work/probe_scores.pkl, tables/c2_*.csv"""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c5_common import *

t0 = time.time()
M = pd.read_pickle(C5 + "/work/master5.pkl")
Z = np.load(C5 + "/work/owl5_Z.npy")
vol = np.load(C5 + "/work/owl5_vol.npy"); P = np.load(C5 + "/work/owl5_P.npy")
pos_of = {v: i for i, v in enumerate(vol)}
Pr = P[np.array([pos_of[v] for v in M.index])][:, :5]
mean_l = (Z * Pr[..., None]).sum(1) / Pr.sum(1, keepdims=True).clip(1)
L18 = logit(M[["s5_" + f for f in FINDINGS]].values)
X = np.c_[mean_l, L18].astype(np.float64)
n = len(M)
tr = (M.split == "train").values; dv = (M.split == "dev").values
X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-9)
y = M.y.values; lab = ~np.isnan(y); fold = M.fold.values; folds = sorted(set(fold[tr]))
age = M.age.values; sev = M.sev.values.astype(str); st = M.status.values
NEG = sev == "陰性"; SEVR = sev == "嚴重"; MILD = sev == "輕微"; UNS = sev == "未寫程度"
assert ((NEG | SEVR | MILD | UNS) == lab).all(), pd.Series(sev[lab]).value_counts()
print("train counts", {k: int((v & tr).sum()) for k, v in dict(neg=NEG, sev=SEVR, mild=MILD, uns=UNS).items()}, flush=True)


def wts(kind):
    w = np.where(lab, 1.0, 0.0)
    if kind == "T1":
        w[(y == 0) & (st == "unmentioned")] = 0.5
    elif kind == "T1b":
        w[(y == 0) & (st == "unmentioned") & (age >= 50)] = 0.5
    elif kind == "T2":
        b = np.floor(np.nan_to_num(age, nan=-5) / 5)
        for bb in np.unique(b):
            m = b == bb
            pp = ((y == 1) & tr & m).sum() / max(((y == 1) & tr).sum(), 1)
            pn = ((y == 0) & tr & m).sum() / max(((y == 0) & tr).sum(), 1)
            if pn > 0:
                w[m & (y == 0)] = np.clip(pp / pn, .1, 10) if pp > 0 else .1
    elif kind == "T3":
        w[M.grey_neg.values] = 0.0
    elif kind == "T4":
        w[MILD] = 0.5
    elif kind == "T6":
        w[MILD | UNS] = 0.0
    return w


def fit_pred(kind, C, a, b):
    """train rows a, predict rows b -> decision score"""
    if kind in ("T5a", "T5b"):
        c3 = np.where(NEG, 0, np.where(SEVR, 2, 1))
        if kind == "T5a":
            m = LogisticRegression(C=C, max_iter=3000).fit(X[a & lab], c3[a & lab])
            pr = m.predict_proba(X[b]); return pr[:, 1] + 2 * pr[:, 2]
        h1 = LogisticRegression(C=C, max_iter=3000).fit(X[a & lab], (c3[a & lab] >= 1).astype(int))
        h2 = LogisticRegression(C=C, max_iter=3000).fit(X[a & lab], (c3[a & lab] == 2).astype(int))
        return h1.decision_function(X[b]) + h2.decision_function(X[b])
    w = wts(kind); keep = a & lab & (w > 0)
    m = LogisticRegression(C=C, max_iter=3000).fit(X[keep], y[keep], sample_weight=w[keep])
    return m.decision_function(X[b])


def run(kind, C):
    p = np.full(n, np.nan)
    for k in folds:
        p[tr & (fold == k)] = fit_pred(kind, C, tr & (fold != k), tr & (fold == k))
    p[dv] = fit_pred(kind, C, tr, dv)
    return p


# C selection on T0 train OOF D0 only
csel = {}
for C in [.003, .01, .03, .1]:
    p = run("T0", C); csel[C] = auroc(y[tr & lab], p[tr & lab]); print("C", C, csel[C], time.time() - t0, flush=True)
C = max(csel, key=csel.get)
print("chosen C", C, flush=True)

KINDS = ["T0", "T1", "T1b", "T2", "T3", "T4", "T5a", "T5b", "T6"]
NAMES = {"T0": "T0 現行標籤", "T1": "T1 未提及陰性 權重 0.5", "T1b": "T1b ≥50 歲未提及陰性 權重 0.5", "T2": "T2 年齡平衡權重",
         "T3": "T3 灰區陰性遮罩", "T4": "T4 輕微陽性 權重 0.5", "T5a": "T5a 三類 multinomial（期望值）",
         "T5b": "T5b 兩個累積 head（logit 和）", "T6": "T6 只用嚴重當陽性"}
S = pd.DataFrame(index=M.index)
S["s5 現行 5 mm 18 類分數（不重訓）"] = logit(M.s5.values)
for k in KINDS:
    S[NAMES[k]] = run(k, C); print(k, time.time() - t0, flush=True)
S.to_pickle(C5 + "/work/probe_scores.pkl")

EV = {"D0": lab, "嚴重 vs 陰性": NEG | SEVR, "輕微 vs 陰性": NEG | MILD, "未寫程度 vs 陰性": NEG | UNS}
W = boot_counts(M.patient_id.values[tr], 1000, seed=0)
ref = S[NAMES["T0"]].values
rows = []
for col in S.columns:
    r = {"訓練標籤處理": col}
    for en, em in EV.items():
        m = tr & em
        fa = FastAUC(np.where(em[tr], y[tr], np.nan), S[col].values[tr]); fb = FastAUC(np.where(em[tr], y[tr], np.nan), ref[tr])
        bs = np.array([fa(w) for w in W]); bd = np.array([fa(w) - fb(w) for w in W])
        r[f"OOF {en}"] = fa(); r[f"OOF {en} CI"] = f"[{fmt(np.nanpercentile(bs, 2.5))}, {fmt(np.nanpercentile(bs, 97.5))}]"
        r[f"OOF {en} Δ vs T0"] = fa() - fb()
        r[f"OOF {en} Δ CI"] = f"[{np.nanpercentile(bd, 2.5):+.3f}, {np.nanpercentile(bd, 97.5):+.3f}]"
        if en in ("D0", "嚴重 vs 陰性"):
            r[f"OOF {en} 年齡配對"] = matched_auc(y[m], S[col].values[m], age[m])
        md = dv & em
        r[f"dev {en}"] = auroc(y[md], S[col].values[md])
        if en in ("D0", "嚴重 vs 陰性"):
            r[f"dev {en} 年齡配對"] = matched_auc(y[md], S[col].values[md], age[md])
    rows.append(r); print(col, time.time() - t0, flush=True)
R = pd.DataFrame(rows); R.to_csv(C5 + "/tables/c2_label_probes_full.csv", index=False)
short = ["訓練標籤處理"] + [c for c in R.columns if ("CI" not in c)]
short = list(dict.fromkeys(short))
print(md_table(R[short]))
pd.DataFrame([{"C_grid": str(csel), "C": C, "n_feat": X.shape[1], "grey_neg_train": int((M.grey_neg.values & tr).sum()),
               "unmentioned_neg_train": int(((y == 0) & (st == "unmentioned") & tr).sum()),
               "unmentioned_neg_ge50_train": int(((y == 0) & (st == "unmentioned") & (age >= 50) & tr).sum())}]).to_csv(C5 + "/tables/c2_probe_meta.csv", index=False)
print("done", time.time() - t0)
