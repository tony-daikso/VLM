"""Q3: D_best vs MIL error overlap (train OOF), oracle upper bounds, realistic combinations. Patient bootstrap 1,000."""
import json, sys, time
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/H_error/H1_quant/src")
from h1_common import *
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
guard()
T0 = time.time(); TB = H1 + "/tables/"; NB = 1000
M = pd.read_pickle(H1 + "/work/master_h1.pkl")
TH = json.load(open(ERR + "/thresholds.json"))
tr = M[(M.split == "train") & M.y.notna()].copy()
tr["MIL"] = tr.MIL.fillna(tr.MIL.median())
y = tr.y.values.astype(int); W = boot_counts(tr.patient_id.values, NB, seed=0).astype(np.float64)
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
lgD = np.log(np.clip(tr.D.values, 1e-6, 1 - 1e-6) / (1 - np.clip(tr.D.values, 1e-6, 1 - 1e-6)))
mil = tr.MIL.values
out = {"mil_src": TH["MIL"]["source"], "n_pos": len(pos), "n_neg": len(neg)}
out["spearman_all"] = spearmanr(lgD, mil)[0]
out["spearman_pos"] = spearmanr(lgD[pos], mil[pos])[0]; out["spearman_neg"] = spearmanr(lgD[neg], mil[neg])[0]

# ---- case-level overlap at each model's own sens80 / youden thresholds
cases = []
for k in ("sens80", "youden"):
    cD = cat(y, tr.D.values, TH["D"][k]); cM = cat(y, mil, TH["MIL"][k])
    for side, wrong, idx in (("陽性（FN）", "FN", pos), ("陰性（FP）", "FP", neg)):
        a, b = cD[idx] == wrong, cM[idx] == wrong
        r = {"threshold": k, "side": side, "n": len(idx), "D_wrong": int(a.sum()), "MIL_wrong": int(b.sum()),
             "both": int((a & b).sum()), "D_only": int((a & ~b).sum()), "MIL_only": int((~a & b).sum())}
        r["jaccard"] = r["both"] / max(1, (a | b).sum())
        r["share_of_D_errors_also_MIL"] = r["both"] / max(1, r["D_wrong"])
        # oracle (case correct if either model correct) and bootstrap CI of oracle rate gain vs D
        rate = lambda m_, w_: (w_[idx] * m_).sum() / w_[idx].sum()
        vD, vO = np.zeros(NB + 1), np.zeros(NB + 1)
        for bb in range(NB + 1):
            w = np.ones(len(y)) if bb == 0 else W[bb - 1]
            vD[bb] = 1 - rate(a, w); vO[bb] = 1 - rate(a & b, w)
        nm = "sens" if wrong == "FN" else "spec"
        r[f"D_{nm}"] = vD[0]; r[f"oracle_{nm}"] = vO[0]; r["oracle_gain"] = vO[0] - vD[0]
        r["oracle_gain_lo"], r["oracle_gain_hi"] = ci((vO - vD)[1:])
        cases.append(r)
    # profile of D-only vs MIL-only vs both errors
CS = pd.DataFrame(cases); CS.to_csv(TB + "q3_case_overlap.csv", index=False, float_format="%.5g")
print(CS.to_string(), flush=True)

cD = cat(y, tr.D.values, TH["D"]["sens80"]); cM = cat(y, mil, TH["MIL"]["sens80"])
prof = []
for wrong in ("FP", "FN"):
    a, b = cD == wrong, cM == wrong
    right = "TN" if wrong == "FP" else "TP"
    for nm, msk in (("兩者皆錯", a & b), ("只有 D_best 錯", a & ~b), ("只有 MIL 錯", ~a & b), ("兩者皆對", (cD == right) & (cM == right))):
        X = tr[msk]
        prof.append({"type": wrong, "group": nm, "n": int(msk.sum()), "age_med": X.age.median(), "female%": (X.sex == "F").mean() * 100,
                     "lung_L_med": X.lung_L.median(), "whole_p50_med": X.whole_p50.median(), "R_sd_med": X.h_R_sd.median(),
                     "res_mad_med": X.h_res_mad.median(), "laa950_med": X.whole_laa950.median(),
                     "lung_opacity%": (X.y_lung_opacity == 1).mean() * 100, "emphysema%": (X.y_emphysema == 1).mean() * 100,
                     "covid_kw%": X.rep_covid.mean() * 100, "unmentioned%": (X.status == "unmentioned").mean() * 100,
                     "template%": X.template.mean() * 100})
pd.DataFrame(prof).to_csv(TB + "q3_overlap_profiles.csv", index=False, float_format="%.4g")
print(pd.DataFrame(prof).to_string(), flush=True)

# ---- pair-level overlap: misordered (pos, neg) pairs; oracle pair AUROC = 1 - P(both misorder)
def E(s):
    sp, sn = s[pos][:, None], s[neg][None, :]
    return ((sn > sp).astype(np.float32) + .5 * (sn == sp).astype(np.float32))
ED = E(lgD); EM = E(mil); EB = ED * EM; ES5 = E(np.asarray(tr.s5.values, float))
EB_s5D = ED * ES5
vals = {k: np.zeros(NB + 1) for k in ("D", "MIL", "both", "s5", "both_s5D")}
for bb in range(NB + 1):
    w = np.ones(len(y)) if bb == 0 else W[bb - 1]
    wp, wn = w[pos].astype(np.float32), w[neg].astype(np.float32); den = wp.sum() * wn.sum()
    for k, Em in (("D", ED), ("MIL", EM), ("both", EB), ("s5", ES5), ("both_s5D", EB_s5D)):
        vals[k][bb] = float(wp @ (Em @ wn)) / den
pair = {"D_auc": 1 - vals["D"][0], "MIL_auc": 1 - vals["MIL"][0], "oracle_pair_auc": 1 - vals["both"][0],
        "oracle_gain_vs_D": vals["D"][0] - vals["both"][0], "oracle_gain_vs_D_ci": list(ci((vals["D"] - vals["both"])[1:])),
        "share_D_misordered_also_MIL": vals["both"][0] / vals["D"][0],
        "share_D_misordered_also_MIL_ci": list(ci((vals["both"] / vals["D"])[1:])),
        "indep_expected_both": vals["D"][0] * vals["MIL"][0],
        "s5_D_oracle_pair_auc": 1 - vals["both_s5D"][0], "share_D_misordered_also_s5": vals["both_s5D"][0] / vals["D"][0]}
out["pair"] = pair
print(json.dumps(pair, indent=1), flush=True)
del ED, EM, EB, ES5, EB_s5D

# ---- realistic combinations (train OOF; second level fitted out-of-fold on split.csv folds)
fold = tr.fold.values
zD = (lgD - lgD.mean()) / lgD.std(); zM = (mil - mil.mean()) / mil.std()
comb = {"D_best": lgD, "MIL": mil, "z平均(D,MIL)": zD + zM}
X2 = np.c_[lgD, mil]; st = np.zeros(len(y))
for f in range(5):
    tr_, te_ = fold != f, fold == f
    st[te_] = LogisticRegression(C=1.0).fit(X2[tr_], y[tr_]).decision_function(X2[te_])
comb["LR(D,MIL) OOF"] = st
X3 = np.c_[lgD, mil, lgD * mil]; st3 = np.zeros(len(y))
for f in range(5):
    tr_, te_ = fold != f, fold == f
    st3[te_] = LogisticRegression(C=1.0, max_iter=1000).fit(X3[tr_], y[tr_]).decision_function(X3[te_])
comb["LR(D,MIL,D×MIL) OOF"] = st3
age = tr.age.values.astype(float); lv = tr.lung_raw_ml.values.astype(float)
crow = []; base = {}
for nm, s in comb.items():
    au = np.array([auroc(y, s)] + [auroc(y, s, W[b]) for b in range(NB)])
    MA_ = MatchedAUC(y, s, [age, lv], [2, 150])
    ma = np.array([MA_()] + [MA_(W[b]) for b in range(NB)])
    if nm == "D_best":
        base = {"au": au, "ma": ma}
    r = {"combo": nm, "auroc": au[0], "auroc_lo": ci(au[1:])[0], "auroc_hi": ci(au[1:])[1],
         "matched_age_lung": ma[0], "matched_lo": ci(ma[1:])[0], "matched_hi": ci(ma[1:])[1],
         "d_auroc_vs_D": au[0] - base["au"][0], "d_auroc_lo": ci((au - base["au"])[1:])[0], "d_auroc_hi": ci((au - base["au"])[1:])[1],
         "d_matched_vs_D": ma[0] - base["ma"][0], "d_matched_lo": ci((ma - base["ma"])[1:])[0], "d_matched_hi": ci((ma - base["ma"])[1:])[1]}
    crow.append(r); print(nm, round(au[0], 4), round(ma[0], 4), round(time.time() - T0), flush=True)
CB = pd.DataFrame(crow); CB.to_csv(TB + "q3_combinations.csv", index=False, float_format="%.5g")
# spec at sens80 for LR combo
t = thresholds(y, st)["sens80"]; c = cat(y, st, t)
out["LR_DMIL_spec_at_sens80"] = float((c == "TN").sum() / (y == 0).sum())
out["D_spec_at_sens80"] = TH["D"]["sens80_spec"]
dvp = M[(M.split == "dev") & M.y.notna()]
out["dev_MIL_available"] = bool(dvp.MIL.notna().all())
if out["dev_MIL_available"]:
    l2 = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1.0).fit(X2, y)
    sd = lr.decision_function(np.c_[l2(dvp.D.values), dvp.MIL.values])
    out["dev"] = {"D": auroc(dvp.y, dvp.D), "MIL": auroc(dvp.y, dvp.MIL), "LR(D,MIL)": auroc(dvp.y, sd),
                  "D_matched": MatchedAUC(dvp.y, dvp.D, [dvp.age, dvp.lung_raw_ml], [2, 150])(),
                  "LR_matched": MatchedAUC(dvp.y, sd, [dvp.age, dvp.lung_raw_ml], [2, 150])()}
json.dump(out, open(TB + "q3_overlap_summary.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(out, indent=1, ensure_ascii=False, default=float)); print("done", round(time.time() - T0))
