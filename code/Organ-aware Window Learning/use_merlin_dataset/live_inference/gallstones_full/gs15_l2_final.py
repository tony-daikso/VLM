"""Production head for 膽結石 = gs15_ft 第二層 LR (+CNN) = L2_h15cnn: LR on [official Exp N N_U logit, h15_U, h15_U_org, h15_U_gb3, ft].
Refits it on ALL train rows with the GS1 5-fold OOF (candidate LR_C0.1/0.3/1 picked by train OOF, as gs15_stack.py), saves
every fold model + the full-train model, and reports val once: AUROC [95% CI] (stratified bootstrap), age-matched AUROC,
paired bootstrap delta vs Exp N (.881) and vs the tier0 gs15_ft (.936).  Test never read.
usage: gs15_l2_final.py D(=outputs_final backup) WORK MODELS_OUT"""
import sys, os, json, numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as auc
D, W, MO = sys.argv[1:4]; os.makedirs(MO, exist_ok=True); NB = 2000
L = pd.read_csv(f"{D}/gallbladder_sludge/labels_trval_sludge.csv"); assert set(L.split) <= {"train", "val"}
age = pd.read_csv(f"{D}/analysis_absent_gb/labels_trval.csv"); age = age[age.split.isin(["train", "val"])][["study_id", "Age"]]
fold = pd.read_csv(f"{D}/analysis_absent_gb/oof_train.csv")[["study_id", "fold"]]
off_t = pd.read_csv(f"{D}/region_units/gallstones/stack/oof_train.csv")[["study_id", "N_U"]].rename(columns={"N_U": "nu_off"})
off_v = pd.read_csv(f"{D}/region_units/gallstones/stack/val_scores.csv")[["study_id", "N_U"]].rename(columns={"N_U": "nu_off"})
hd = pd.read_csv(f"{W}/out/oof_train.csv"); hv = pd.read_csv(f"{W}/out/val_scores.csv")
HC = ["U", "U_org", "U_gb3"]; hd = hd.rename(columns={c: "h15_" + c for c in HC}); hv = hv.rename(columns={c: "h15_" + c for c in HC})
ct = pd.read_csv(f"{W}/cnn_full/oof_train.csv"); cv_ = pd.read_csv(f"{W}/cnn_full/val_scores.csv")
COLS = ["nu_off", "h15_U", "h15_U_org", "h15_U_gb3", "cnn"]
T = L[L.split == "train"].merge(fold, on="study_id", how="left").merge(age, on="study_id", how="left").merge(off_t, on="study_id", how="left") \
    .merge(hd[["study_id", "fold"] + ["h15_" + c for c in HC]].rename(columns={"fold": "f2"}), on="study_id", how="left").merge(ct[["study_id", "cnn"]], on="study_id", how="left")
V = L[L.split == "val"].merge(age, on="study_id", how="left").merge(off_v, on="study_id", how="left") \
    .merge(hv[["study_id"] + ["h15_" + c for c in HC]], on="study_id", how="left").merge(cv_[["study_id", "cnn"]], on="study_id", how="left")
_ord = pd.read_csv(f"{D}/analysis_gallstones/labels_trval.csv")["study_id"].reset_index().set_index("study_id")["index"]
T = T[T.y_gs.notna()].assign(_o=lambda d: d.study_id.map(_ord)).sort_values("_o").reset_index(drop=True)
V = V[V.y_gs.notna()].assign(_o=lambda d: d.study_id.map(_ord)).sort_values("_o").reset_index(drop=True)
assert (T.f2.isna() | (T.f2 == T.fold)).all(), "fold mismatch"
y, yv = T.y_gs.values.astype(int), V.y_gs.values.astype(int)
miss = {c: [int(T[c].isna().sum()), int(V[c].isna().sum())] for c in COLS}
print("train", len(T), "pos", y.sum(), "val", len(V), "pos", yv.sum(), "missing tr/val", miss, flush=True)
def LR(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
CANDS = {"LR_C0.1": 0.1, "LR_C0.3": 0.3, "LR_C1": 1.0}
res = {}; oofs = {}; fms = {}
for cn, C in CANDS.items():
    s = np.zeros(len(T)); fm = {}
    for k in sorted(T.fold.unique()):
        tr, te = T.fold.values != k, T.fold.values == k
        med = T.loc[tr, COLS].median(); m = LR(C).fit(T.loc[tr, COLS].fillna(med), y[tr]); s[te] = m.decision_function(T.loc[te, COLS].fillna(med))
        fm[int(k)] = dict(model=m, medians=med, columns=COLS)
    oofs[cn] = s; fms[cn] = fm; res[cn] = float(auc(y, s))
best = max(res, key=res.get); print("cand OOF", res, "best", best, flush=True)
med = T[COLS].median(); m = LR(CANDS[best]).fit(T[COLS].fillna(med), y)
so = oofs[best]; sv = m.decision_function(V[COLS].fillna(med)); thr = float(np.quantile(so[y == 0], .9))
for k, d in fms[best].items(): joblib.dump(d | {"cand": best, "fold": k}, f"{MO}/l2_fold{k}.joblib")
joblib.dump(dict(model=m, medians=med, columns=COLS, cand=best, thr_spec90_trainoof=thr, cv=res,
                 note="input columns: nu_off = Exp N N_U score (region_units/gallstones/stack/stack_N_U.joblib); h15_* = mean of 2 final-seed probe heads; cnn = mean of 2 final-seed gs15_ft encoder heads"), f"{MO}/l2_final.joblib")
pd.DataFrame({"study_id": T.study_id, "fold": T.fold, "y": y, "L2_full": so}).to_csv(f"{W}/l2_oof_train.csv", index=False)
pd.DataFrame({"study_id": V.study_id, "y": yv, "L2_full": sv, "nu_off": V.nu_off}).to_csv(f"{W}/l2_val_scores.csv", index=False)

def bidx(yy, rng):
    i1, i0 = np.where(yy == 1)[0], np.where(yy == 0)[0]; return np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
EDGES = (0, 30, 40, 50, 60, 70, 80, 200)
def agem(yy, s, ag):
    b = pd.cut(pd.Series(np.asarray(ag, float)), EDGES, right=False).values; num = den = 0.0
    for g in pd.unique(b[~pd.isna(b)]):
        mm = (b == g); n1, n0 = yy[mm].sum(), (1 - yy[mm]).sum()
        if n1 and n0: num += auc(yy[mm], s[mm]) * n1 * n0; den += n1 * n0
    return num / den
def ci(yy, s, f=lambda yy, s, ix: auc(yy, s), n=NB):
    rng = np.random.default_rng(0); v = [f(yy[ix], s[ix], ix) for ix in (bidx(yy, rng) for _ in range(n))]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def dlt(yy, a, b, f=lambda yy, s, ix: auc(yy, s), n=NB):
    rng = np.random.default_rng(0); d = []
    for _ in range(n):
        ix = bidx(yy, rng); d.append(f(yy[ix], b[ix], ix) - f(yy[ix], a[ix], ix))
    d = np.array(d); return dict(mean=float(d.mean()), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_le0=float((d <= 0).mean()))
agev = V.Age.values; fa = lambda yy, s, ix: agem(yy, s, agev[ix])
t0 = pd.read_csv(f"{D}/gallstones15_ft/stack_tier0/val_scores.csv")[["study_id", "L2_h15cnn"]]
V2 = V[["study_id"]].assign(full=sv, nu=V.nu_off.values, y=yv).merge(t0, on="study_id", how="left")
assert V2.L2_h15cnn.notna().all() and len(V2) == len(V)
st = lambda s: float((s[yv == 1] > np.quantile(s[yv == 0], .9)).mean())
R = dict(selected_cand=best, cv=res, n_train=int(len(T)), pos_train=int(y.sum()), n_val=int(len(V)), pos_val=int(yv.sum()), missing=miss,
         train_oof=float(auc(y, so)), train_oof_age=agem(y, so, T.Age.values),
         val=float(auc(yv, sv)), val_ci=ci(yv, sv), val_age=agem(yv, sv, agev), val_age_ci=ci(yv, sv, fa, n=500),
         val_sens90=st(sv), val_sens90_trthr=float((sv[yv == 1] > thr).mean()),
         expN_val=float(auc(yv, V.nu_off.values)), expN_val_age=agem(yv, V.nu_off.values, agev),
         tier0_val=float(auc(yv, V2.L2_h15cnn.values)), tier0_val_age=agem(yv, V2.L2_h15cnn.values, agev),
         d_vs_expN=dlt(yv, V.nu_off.values, sv), d_age_vs_expN=dlt(yv, V.nu_off.values, sv, fa, n=500),
         d_vs_tier0=dlt(yv, V2.L2_h15cnn.values, sv), d_age_vs_tier0=dlt(yv, V2.L2_h15cnn.values, sv, fa, n=500),
         corr_full_tier0_val=float(np.corrcoef(sv, V2.L2_h15cnn.values)[0, 1]),
         heads_val={c: float(auc(yv[V[c].notna().values], V[c].dropna())) for c in COLS},
         heads_oof={c: float(auc(y[T[c].notna().values], T[c].dropna())) for c in COLS})
json.dump(R, open(f"{W}/l2_final_summary.json", "w"), indent=1); print(json.dumps(R, indent=1), flush=True); print("L2_FINAL_DONE", flush=True)
