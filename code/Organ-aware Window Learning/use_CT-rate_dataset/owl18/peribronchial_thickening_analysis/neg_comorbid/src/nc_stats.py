"""Per-finding association with 支氣管周圍增厚 among train (main) / dev (direction):
target = unmentioned negatives with ≥1 other lung label (10 lung labels + fibrotic sequela, as in pt_analyze n_oth);
comparison = all positives.  Score = opt6 final v6 calibrated (master.s).  Labels are not changed; nothing is trained except
small CPU logistic models for adjusted odds ratios (patient-clustered sandwich SE).  Writes tables/nc_findings_train.csv,
tables/nc_findings_dev.csv, work/nc_stats.json"""
import sys, json
import numpy as np, pandas as pd
from sklearn.preprocessing import SplineTransformer
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/neg_comorbid/src")
from pt_common import *
from nc_common import *

M = pd.read_pickle(FA + "/work/master.pkl")
Fl = pd.read_pickle(NC + "/work/nc_flags.pkl").reindex(M.index)
M = M.join(Fl)
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
M["n_oth"] = M[["y_" + f for f in OTH]].fillna(0).sum(1)
KTOP = ["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]
M["kg"] = np.where(M.kernel.isin(KTOP), M.kernel, "other")
THR = json.load(open(FA + "/work/analyze_out.json"))["thr_spec80"]
OUT = {"thr_spec80": THR}


def logit_fit(X, y, cl, ridge=1e-6, it=50):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        g = X.T @ (y - p) - ridge * b
        Hm = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        d = np.linalg.solve(Hm, g); b += d
        if np.abs(d).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    Hi = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1]))
    sc = X * (y - p)[:, None]
    _, inv = np.unique(cl, return_inverse=True)
    G = np.zeros((inv.max() + 1, X.shape[1])); np.add.at(G, inv, sc)
    V = Hi @ (G.T @ G) @ Hi
    return b, np.sqrt(np.diag(V))


def design(D, f, kernel=True, spl=None):
    A = spl.transform(D[["age"]].values)
    cols = [np.ones(len(D)), D[f].values.astype(float), A]
    if kernel:
        cols.append(pd.get_dummies(D.kg).reindex(columns=[k for k in KTOP[1:]] + ["other"], fill_value=0).values.astype(float))
    return np.column_stack(cols)


def run(D, tag):
    D = D[D.age.notna()].copy()
    pos = D[D.y == 1]; negall = D[D.y == 0]
    tg = D[(D.y == 0) & (D.neg_type == "unmentioned") & (D.n_oth > 0)]
    clean = D[(D.y == 0) & (D.neg_type == "unmentioned") & (D.n_oth == 0)]
    C = pd.concat([pos, tg]); yC = C.y.values.astype(float)
    spl = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(C[["age"]].values)
    gap0 = 1 - auroc(D.y.dropna().values, D.loc[D.y.notna(), "s"].values)
    OUT[tag] = {"n_pos": len(pos), "n_neg": len(negall), "n_target": len(tg), "n_unm_clean": len(clean), "gap0": gap0,
                "auc_D0": 1 - gap0, "auc_pos_vs_target": auroc(yC, C.s.values), "fp_target": float((tg.s >= THR).mean()),
                "fp_clean": float((clean.s >= THR).mean()), "auc_pos_vs_clean": auroc(np.r_[np.ones(len(pos)), np.zeros(len(clean))], np.r_[pos.s, clean.s])}
    abin = np.floor(tg.age / 5); fpbin = (tg.s >= THR).groupby(abin).mean()
    rows = []
    for k in KEYS:
        f = "f_" + k
        g = tg[tg[f] == 1]; n = len(g); npk = int(pos[f].sum())
        pp, pt = pos[f].mean(), tg[f].mean()
        a_, b_, c_, d_ = npk, len(pos) - npk, n, len(tg) - n
        if min(a_, b_, c_, d_) == 0:
            a_, b_, c_, d_ = a_ + .5, b_ + .5, c_ + .5, d_ + .5
        cor = (a_ * d_) / (b_ * c_); cse = np.sqrt(1 / a_ + 1 / b_ + 1 / c_ + 1 / d_)
        r = {"key": k, "發現": ZHN[k], "English": ENN[k], "大類": GRP[k],
             "n_目標陰性": n, "佔目標陰性": pt, "其中僅存疑": g["h_" + k].mean() if n else np.nan,
             "n_陽性": npk, "佔陽性": pp, "粗OR": cor, "粗OR_lo": np.exp(np.log(cor) - 1.96 * cse), "粗OR_hi": np.exp(np.log(cor) + 1.96 * cse)}
        if n >= 10 and npk >= 5 and tag == "train":
            for nm, ker in (("年齡校正OR", False), ("年齡kernel校正OR", True)):
                b, se = logit_fit(design(C, f, ker, spl), yC, C.patient_id.values)
                r[nm] = np.exp(b[1]); r[nm + "_lo"] = np.exp(b[1] - 1.96 * se[1]); r[nm + "_hi"] = np.exp(b[1] + 1.96 * se[1])
        if n >= 5:
            yy = np.r_[np.ones(len(pos)), np.zeros(n)]; ss = np.r_[pos.s.values, g.s.values]
            r["AUROC_全陽性對此群"] = auroc(yy, ss)
            r["年齡配對AUROC"] = matched_auc(yy, ss, np.r_[pos.age.values, g.age.values])
            fp = (g.s >= THR).mean(); r["誤判率_spec80"] = fp
            r["誤判率_無此發現"] = (tg[tg[f] == 0].s >= THR).mean()
            r["誤判率O/E_年齡"] = fp / abin[g.index].map(fpbin).mean()
            r["年齡中位數"] = g.age.median(); r["平均分數"] = g.s.mean()
            r["佔D0缺口"] = (n / len(negall)) * (1 - r["AUROC_全陽性對此群"]) / gap0
            r["誤判例數"] = int((g.s >= THR).sum())
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(NC + f"/tables/nc_findings_{tag}.csv", index=False)
    return T


tr = M[M.split == "train"]; dv = M[M.split == "dev"]
Ttr = run(tr, "train"); Tdv = run(dv, "dev")
print(json.dumps(OUT, indent=1, ensure_ascii=False))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
c = ["key", "n_目標陰性", "佔目標陰性", "佔陽性", "粗OR", "年齡校正OR", "年齡kernel校正OR", "年齡kernel校正OR_lo", "年齡kernel校正OR_hi",
     "AUROC_全陽性對此群", "年齡配對AUROC", "誤判率_spec80", "誤判率_無此發現", "誤判率O/E_年齡", "佔D0缺口", "年齡中位數"]
print(Ttr[c].round(3).to_string())
d = Tdv[["key", "n_目標陰性", "佔目標陰性", "佔陽性", "粗OR", "AUROC_全陽性對此群", "誤判率_spec80"]].round(3)
print(d.to_string())
json.dump(OUT, open(NC + "/work/nc_stats.json", "w"), indent=1, ensure_ascii=False)
