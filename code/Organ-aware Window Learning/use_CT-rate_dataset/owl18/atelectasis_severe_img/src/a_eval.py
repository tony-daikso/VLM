"""Step A evaluation: lobe-level quantitative features vs / fused with the current atelectasis scores (severe atelectasis).
Baselines: s_old = opt6 final v6 calibrated (master.pkl s); R3 = atel3 three-class head v7_greyb (P(severe); P(mild)+P(severe) for S2).
Labels: atel3 v1 (0 neg incl. grey / 1 mild / 2 severe / NaN); pleural effusion = v6 y_pleural_effusion (report label, only used to
define S1b / subgroups, never as a model input).
Fusion: train 5-fold OOF on split.csv folds (patient-grouped); dev = refit on all train, scored once (direction only).
Metrics: S1 severe vs neg, S1b severe vs neg excluding every case with effusion, S2 mild vs neg, S3 severe vs mild;
patient bootstrap 1000 (OOF seed 0 / dev seed 1), age-matched +-2 y, paired delta vs both baselines.
test_locked / official valid are never read (features exist only for train/dev).
usage: python a_eval.py [--quick]"""
import sys, json, argparse, time, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import Parallel, delayed
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import auroc, boot_counts, fmt, logit  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--nb", type=int, default=1000)
ap.add_argument("--feats", default="lobe_feats.jsonl")
A = ap.parse_args()
W = "/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img"
AR = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel/atel3"
LOBES = ["LUL", "LLL", "RUL", "RML", "RLL"]
PASSIVE = {"detail type＝passive_compressive", "字眼：被動／壓迫性"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
L = pd.read_csv(AR + "/labels_atel3_v1.csv", index_col="volume")
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").reindex(L.index)
L["pe"] = M.y_pleural_effusion.values; L["status"] = M.status.values; L["s_old"] = M.s.values
P7 = pd.read_csv(AR + "/work/probs_v7_greyb.csv", index_col="volume").reindex(L.index)
L["r3_p0"], L["r3_p1"], L["r3_p2"] = P7.p0_neg.values, P7.p1_mild.values, P7.p2_severe.values
rows = []
for l in open(W + "/work/" + A.feats):
    try:
        d = json.loads(l)
    except Exception:
        continue
    if "error" not in d:
        rows.append(d)
F = pd.DataFrame(rows).set_index("volume").drop(columns=["sec"], errors="ignore").astype(float)
n_err = sum(1 for l in open(W + "/work/" + A.feats) if '"error"' in l)
log("features", F.shape, "errors", n_err, "labels", len(L))
miss = L.index.difference(F.index)
L = L.loc[L.index.intersection(F.index)]
F = F.loc[L.index]
trm = (L.split == "train").values; dvm = (L.split == "dev").values
log("train", trm.sum(), "dev", dvm.sum(), "missing features", len(miss))

# ------------------------------------------------------------------ derived features (label-free normalisation: train-wide medians)
eps = 1e-6
D = pd.DataFrame(index=F.index)
vol = F[[f"{l}_vol" for l in LOBES]].values
tot = vol.sum(1); Lv = vol[:, :2].sum(1); Rv = vol[:, 2:].sum(1)
D["lung_vol"] = tot; D["L_vol"] = Lv; D["R_vol"] = Rv
D["LR_ratio_abslog"] = np.abs(np.log((Lv + eps) / (Rv + eps)))
D["LR_ratio_log"] = np.log((Lv + eps) / (Rv + eps))
fr = vol / (tot[:, None] + eps)
ips = np.c_[vol[:, :2] / (Lv[:, None] + eps), vol[:, 2:] / (Rv[:, None] + eps)]
med_fr = np.nanmedian(fr[trm], 0); med_ips = np.nanmedian(ips[trm], 0)
rel = fr / med_fr; reli = ips / med_ips
for i, l in enumerate(LOBES):
    D[f"{l}_frac"] = fr[:, i]; D[f"{l}_ipsfrac"] = ips[:, i]; D[f"{l}_rel"] = rel[:, i]; D[f"{l}_ipsrel"] = reli[:, i]
    for k in ["mean", "med", "p05", "p25", "p75", "p95", "sd", "f500", "f100", "f950", "fsolid", "postf500", "cz", "cy", "cx", "ez"]:
        D[f"{l}_{k}"] = F[f"{l}_{k}"]
    D[f"{l}_solidcc_frac"] = F[f"{l}_solidcc"] / (F[f"{l}_vol"] + eps)
    D[f"{l}_solidcc_ml"] = F[f"{l}_solidcc"]
    D[f"{l}_d100_ml"] = F[f"{l}_d100"]
D["rel_min"] = rel.min(1); D["ipsrel_min"] = reli.min(1)
D["rel_min_lobe"] = rel.argmin(1).astype(float)
for k in ["f500", "f100", "fsolid", "solidcc_frac", "solidcc_ml", "p75", "mean", "postf500", "d100_ml"]:
    m = D[[f"{l}_{k}" for l in LOBES]].values
    s = np.sort(m, 1)
    D[f"max_{k}"] = s[:, -1]; D[f"2nd_{k}"] = s[:, -2]; D[f"maxminusmed_{k}"] = s[:, -1] - np.median(m, 1)
# 'collapsed lobe' composite: density of the smallest (relative) lobe and smallness of the densest lobe
f100 = D[[f"{l}_f100" for l in LOBES]].values; fs = D[[f"{l}_fsolid" for l in LOBES]].values
D["f100_of_smallest"] = f100[np.arange(len(D)), rel.argmin(1)]
D["rel_of_densest"] = rel[np.arange(len(D)), np.nan_to_num(fs, nan=-1).argmax(1)]
D["collapse_idx_max"] = np.nanmax(fs * np.clip(1.5 - rel, 0, None), 1)
D["solid_total_ml"] = sum(F[f"{l}_solid"] for l in LOBES)
D["d100_total_ml"] = sum(F[f"{l}_d100"] for l in LOBES)
for c in ["thorax_width_mm", "trachea_xoff", "heart_xoff", "esoph_xoff", "aorta_xoff", "mediast_mid_xoff", "base_R_minus_L_mm",
          "height_R_minus_L_mm", "liver_top_minus_Rbase_mm", "heart_ml", "trachea_ml"]:
    D[c] = F[c] if c in F else np.nan
for c in ["trachea_xoff", "heart_xoff", "mediast_mid_xoff", "base_R_minus_L_mm", "height_R_minus_L_mm"]:
    D[c + "_abs"] = D[c].abs()
for s in "LR":
    D[f"lung_hull_ratio_{s}"] = F[f"lung_hull_ratio_{s}"]
    D[f"hulldense_{s}_ml"] = F[f"hulldense_{s}_ml"]
    D[f"hulldense_{s}_frac"] = F[f"hulldense_{s}_ml"] / (F[f"hull_{s}_ml"] + eps)
D["hulldense_max_frac"] = D[["hulldense_L_frac", "hulldense_R_frac"]].max(1)
D["lung_hull_ratio_min"] = D[["lung_hull_ratio_L", "lung_hull_ratio_R"]].min(1)
D = D.replace([np.inf, -np.inf], np.nan)
FEATS = list(D.columns)
log("derived features", len(FEATS))

# ------------------------------------------------------------------ metrics helpers


class AgeM:
    """exact +-tol matched AUROC for many bootstrap weight vectors (copied from atel3_train.py)."""

    def __init__(self, y, s, age, tol=2):
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age)
        self.idx = np.where(ok)[0]
        y, s, age = y[ok], s[ok], age[ok].astype(int)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.g = []
        for a in np.unique(age[pos]):
            p = pos[age[pos] == a]; n = neg[np.abs(age[neg] - a) <= tol]
            if len(n):
                n = n[np.argsort(s[n], kind="mergesort")]; sn = s[n]
                self.g.append((p, n, np.searchsorted(sn, s[p], "left"), np.searchsorted(sn, s[p], "right")))

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]
        num = den = 0.0
        for p, n, lo, hi in self.g:
            cw = np.r_[0.0, np.cumsum(w[n])]; wp = w[p]
            num += (wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += wp.sum() * cw[-1]
        return num / den if den else np.nan


def targets(d):
    a3 = d.atel3.values; nope = d.pe.values != 1
    lobar = ~d.reason.isin(PASSIVE).values
    return {
        "S1": ("嚴重 對 陰性", "sev", np.where(a3 == 2, 1, np.where(a3 == 0, 0, np.nan))),
        "S1b": ("嚴重 對 陰性，排除有積液者", "sev", np.where((a3 == 2) & nope, 1, np.where((a3 == 0) & nope, 0, np.nan))),
        "S1b_lobar": ("無積液肺葉性嚴重 對 無積液陰性", "sev", np.where((a3 == 2) & nope & lobar, 1, np.where((a3 == 0) & nope, 0, np.nan))),
        "S1b_passive": ("無積液被動／壓迫性嚴重 對 無積液陰性", "sev", np.where((a3 == 2) & nope & ~lobar, 1, np.where((a3 == 0) & nope, 0, np.nan))),
        "S2": ("不嚴重 對 陰性", "any", np.where(a3 == 1, 1, np.where(a3 == 0, 0, np.nan))),
        "S3": ("嚴重 對 不嚴重", "sev", np.where(a3 == 2, 1, np.where(a3 == 1, 0, np.nan))),
    }


# ------------------------------------------------------------------ single features (train, direction-corrected on S1b)
Lt, Ld = L[trm], L[dvm]
Tt, Td = targets(Lt), targets(Ld)
age_t, age_d = Lt.age.values.astype(float), Ld.age.values.astype(float)
sf = []
for c in FEATS:
    v = D.loc[Lt.index, c].values.astype(float)
    if np.isnan(v).mean() > .2:
        continue
    vv = np.where(np.isnan(v), np.nanmedian(v), v)
    y = Tt["S1b"][2]; a = auroc(y, vv); sg = 1 if a >= .5 else -1
    r = {"特徵": c, "方向": "高→嚴重" if sg > 0 else "低→嚴重"}
    for m in ("S1b", "S1b_lobar", "S1", "S3"):
        r[m] = auroc(Tt[m][2], sg * vv)
    r["S1b 年齡配對"] = AgeM(Tt["S1b"][2], sg * vv, age_t)()
    vd = D.loc[Ld.index, c].values.astype(float); vd = np.where(np.isnan(vd), np.nanmedian(v), vd)
    r["dev S1b"] = auroc(Td["S1b"][2], sg * vd)
    sf.append(r)
SF = pd.DataFrame(sf).sort_values("S1b", ascending=False)
SF.to_csv(W + "/tables/a1_single_feature_auc.csv", index=False, float_format="%.4f")
log("single features top 25\n" + SF.head(25).to_string())
# reference: baselines on the same metrics
for nm, s in (("s_old", Lt.s_old.values), ("R3 P(severe)", Lt.r3_p2.values)):
    log("baseline", nm, {m: round(auroc(Tt[m][2], s), 4) for m in Tt})

# ------------------------------------------------------------------ fusion models (OOF on train folds, dev = full refit)
fold = L.fold.values.astype(int)
a3 = L.atel3.values
base_cols = {"r3": np.c_[np.log(L.r3_p0.values + 1e-6), np.log(L.r3_p1.values + 1e-6), np.log(L.r3_p2.values + 1e-6)],
             "old": logit(L.s_old.values)[:, None]}
Xlobe = D[FEATS].values.astype(np.float32)


def lr_pipe(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=4000))


def gbm(multi=True):
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=.04, max_depth=3, min_samples_leaf=40, l2_regularization=2.0,
                                          class_weight="balanced", random_state=0)


def prep_lr(X, ref):
    """clip to train 0.5/99.5 pct, impute median (all from ref rows, label-free)"""
    lo, hi = np.nanpercentile(ref, .5, 0), np.nanpercentile(ref, 99.5, 0); med = np.nanmedian(ref, 0)
    X = np.clip(X, lo, hi)
    return np.where(np.isnan(X), med, X)


def run_model(name, X, kind, fitmask, ycls, C=0.1):
    """returns probs [n, k] for all rows (OOF on train, full-refit on dev) and the full model."""
    P = np.full((len(L), 3 if ycls == "3" else 2), np.nan)
    if kind == "lr":
        X = prep_lr(X, X[trm])
    yy = a3.copy() if ycls == "3" else (a3 == 2).astype(float)

    def fit(sel):
        m = lr_pipe(C) if kind == "lr" else gbm()
        return m.fit(X[sel], yy[sel].astype(int))
    jobs = [trm & fitmask & (fold != k) for k in range(5)] + [trm & fitmask]
    ms = Parallel(n_jobs=6)(delayed(fit)(s) for s in jobs)
    for k in range(5):
        sel = trm & (fold == k); P[sel] = ms[k].predict_proba(X[sel])
    P[dvm] = ms[5].predict_proba(X[dvm])
    return P, ms[5]


lab3 = ~np.isnan(a3)
lab_sn = np.isin(a3, [0, 2])
nope_all = L.pe.values != 1
MODELS = {}
specs = [
    # name, X, kind, fit rows, target, C
    ("lobe_only_gbm3", Xlobe, "gbm", lab3, "3", None),
    ("r3+lobe_gbm3", np.c_[base_cols["r3"], base_cols["old"], Xlobe], "gbm", lab3, "3", None),
    ("r3+lobe_lr3", np.c_[base_cols["r3"], base_cols["old"], Xlobe], "lr", lab3, "3", 0.05),
    ("r3+lobe_gbm_sev_vs_neg", np.c_[base_cols["r3"], base_cols["old"], Xlobe], "gbm", lab_sn, "2", None),
    ("r3+lobe_gbm_noPE_sev_vs_neg", np.c_[base_cols["r3"], base_cols["old"], Xlobe], "gbm", lab_sn & nope_all, "2", None),
    ("r3_only_lr3(ref)", np.c_[base_cols["r3"], base_cols["old"]], "lr", lab3, "3", 1.0),
]
if A.quick:
    specs = specs[:2]
for nm, X, kind, fm, yc, C in specs:
    t = time.time()
    P, full = run_model(nm, X, kind, fm, yc, C if C else 0.1)
    MODELS[nm] = (P, full, yc)
    if yc == "3":
        sev, anyp = P[:, 2], P[:, 1] + P[:, 2]
    else:
        sev = anyp = P[:, 1]
    L[f"m_{nm}_sev"] = sev; L[f"m_{nm}_any"] = anyp
    Lt_, T_ = L[trm], targets(L[trm])
    log(f"{nm} ({time.time() - t:.0f}s)", {m: round(auroc(T_[m][2], (Lt_[f'm_{nm}_sev'] if T_[m][1] == 'sev' else Lt_[f'm_{nm}_any']).values), 4) for m in T_})



# ------------------------------------------------------------------ nested two-level stack: lobe-only GBMs -> LR stacker with baselines
def lobe_models_fit(sel):
    g3 = gbm().fit(Xlobe[sel & lab3], a3[sel & lab3].astype(int))
    sb = sel & lab_sn & nope_all
    g2 = gbm().fit(Xlobe[sb], (a3[sb] == 2).astype(int))
    return g3, g2


def lobe_scores(ms, rows):
    g3, g2 = ms
    p3 = g3.predict_proba(Xlobe[rows]); p2 = g2.predict_proba(Xlobe[rows])[:, 1]
    return np.c_[logit(p3[:, 2]), logit(p3[:, 1] + p3[:, 2]), logit(p2)]


def stack_fold(outer_sel):
    """inner 4-fold OOF lobe scores on outer_sel rows, lobe models refit on outer_sel; returns (inner scores, full lobe models)."""
    inner = np.full((len(L), 3), np.nan)
    ks = sorted(set(fold[outer_sel]))
    ims = [lobe_models_fit(outer_sel & (fold != j)) for j in ks]
    for j, m in zip(ks, ims):
        r = outer_sel & (fold == j); inner[r] = lobe_scores(m, r)
    return inner, lobe_models_fit(outer_sel)


def stk_X(lob, rows):
    return np.c_[base_cols["r3"][rows], base_cols["old"][rows], lob]


if not A.quick:
    t = time.time()
    outs = Parallel(n_jobs=6)(delayed(stack_fold)(trm & (fold != k)) for k in range(5)) + [None]
    outs[5] = stack_fold(trm)
    Pst = np.full((len(L), 3), np.nan); LOBS = np.full((len(L), 3), np.nan)
    stackers = {}
    for k in range(6):
        inner, lm = outs[k]
        fitr = (trm & (fold != k) if k < 5 else trm) & lab3
        st = lr_pipe(1.0).fit(stk_X(inner[fitr], fitr), a3[fitr].astype(int))
        rows = (trm & (fold == k)) if k < 5 else dvm
        lob = lobe_scores(lm, rows); LOBS[rows] = lob
        Pst[rows] = st.predict_proba(stk_X(lob, rows))
        stackers[k] = (lm, st)
    nm = "stack_r3+lobeGBM"
    MODELS[nm] = (Pst, stackers[5], "3")
    L[f"m_{nm}_sev"] = Pst[:, 2]; L[f"m_{nm}_any"] = Pst[:, 1] + Pst[:, 2]
    for j, c in enumerate(["lobeG3_sev", "lobeG3_any", "lobeG2_noPE"]):
        L[f"m_{c}_sev"] = 1 / (1 + np.exp(-LOBS[:, j])); L[f"m_{c}_any"] = L[f"m_{c}_sev"]
        MODELS[c] = (None, None, "2")
    st5 = stackers[5][1]
    log("stacker coefs (r3 logp0,p1,p2, old, lobe sev, lobe any, lobe noPE):", np.round(st5[-1].coef_, 3).tolist())
    Lt_, T_ = L[trm], targets(L[trm])
    log(f"{nm} ({time.time() - t:.0f}s)", {m: round(auroc(T_[m][2], (Lt_[f'm_{nm}_sev'] if T_[m][1] == 'sev' else Lt_[f'm_{nm}_any']).values), 4) for m in T_})

# save fused models + scores (weights rule)
with open(W + "/models/a_fusion_models.pkl", "wb") as fh:
    pickle.dump({"feats": FEATS, "med_fr": med_fr, "med_ips": med_ips,
                 "models": {k: v[1] for k, v in MODELS.items()},
                 "inputs": "baseline cols = [log r3 p0,p1,p2 (atel3 v7_greyb), logit s_old (opt6 final v6)] + FEATS (derived from lobe_feats.jsonl)",
                 "lr_prep": "clip train 0.5/99.5 pct + median impute (recomputed from train rows)"}, fh)
L.filter(regex="^m_|^s_old$|^r3_p").assign(split=L.split).to_csv(W + "/work/a_scores.csv", float_format="%.6f")

# ------------------------------------------------------------------ full metrics with bootstrap
SC = {"old": ("s_old", "s_old"), "r3": ("r3_p2", None)}
L["r3_any"] = L.r3_p1 + L.r3_p2
SC["r3"] = ("r3_p2", "r3_any")
for nm in MODELS:
    SC[nm] = (f"m_{nm}_sev", f"m_{nm}_any")
out = []
recall = []
for split, msk, seed in (("OOF", trm, 0), ("dev", dvm, 1)):
    d = L[msk]; T = targets(d); age = d.age.values.astype(float)
    Wb = boot_counts(d.patient_id.values, A.nb, seed)
    for mid, (nm, key, y) in T.items():
        boots = {}
        r0 = {"split": split, "指標": mid, "名稱": nm, "陽性": int(np.nansum(y == 1)), "陰性": int(np.nansum(y == 0))}
        for mk, (cs, ca) in SC.items():
            s = d[cs if key == "sev" else ca].values
            am = AgeM(y, s, age)
            b_a = np.array([auroc(y, s, w) for w in Wb]); b_m = np.array([am(w) for w in Wb])
            boots[mk] = (b_a, b_m)
            out.append({**r0, "模型": mk, "AUROC": auroc(y, s), "CI": tuple(np.nanpercentile(b_a, [2.5, 97.5])),
                        "年齡配對": am(), "年齡配對CI": tuple(np.nanpercentile(b_m, [2.5, 97.5]))})
        for mk in SC:
            if mk in ("old", "r3"):
                continue
            for ref in ("old", "r3"):
                for i, tag in ((0, ""), (1, "年齡配對")):
                    dd = boots[mk][i] - boots[ref][i]
                    out.append({**r0, "模型": mk, "Δ對": ref + tag, "Δ": np.nanmean(dd), "ΔCI": tuple(np.nanpercentile(dd, [2.5, 97.5]))})
        log("metrics", split, mid)
    # recall of no-effusion severe (all / lobar / passive) at fixed specificity on no-effusion negatives
    nope = d.pe.values != 1
    negs = (d.atel3.values == 0) & nope
    for spec in (0.90, 0.95):
        for mk, (cs, ca) in SC.items():
            s = d[cs].values
            thr = np.nanquantile(s[negs], spec)
            for g, gm in (("無積液嚴重（全部）", (d.atel3.values == 2) & nope),
                          ("無積液肺葉性嚴重", (d.atel3.values == 2) & nope & ~d.reason.isin(PASSIVE).values),
                          ("無積液被動／壓迫性嚴重", (d.atel3.values == 2) & nope & d.reason.isin(PASSIVE).values)):
                recall.append({"split": split, "特異度": spec, "模型": mk, "組": g, "n": int(gm.sum()),
                               "召回": float((s[gm] > thr).mean()), "召回例數": int((s[gm] > thr).sum())})
R = pd.DataFrame(out); R.to_pickle(W + "/work/a_metrics.pkl")
RC = pd.DataFrame(recall); RC.to_csv(W + "/tables/a3_recall_lobar.csv", index=False, float_format="%.4f")


def ci(x):
    return f"[{fmt(x[0])}, {fmt(x[1])}]"


def dci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]".replace("0.", ".")


Ra = R[R["Δ對"].isna()] if "Δ對" in R else R
tab = Ra.assign(AUROC_s=lambda x: [f"{fmt(a)} {ci(c)}" for a, c in zip(x.AUROC, x.CI)],
                AM_s=lambda x: [f"{fmt(a)} {ci(c)}" for a, c in zip(x["年齡配對"], x["年齡配對CI"])])
tab[["split", "指標", "名稱", "陽性", "陰性", "模型", "AUROC_s", "AM_s"]].rename(columns={"AUROC_s": "AUROC [CI]", "AM_s": "年齡配對 [CI]"}) \
    .to_csv(W + "/tables/a2_metrics.csv", index=False)
Rd = R[R["Δ對"].notna()]
Rd.assign(Δs=lambda x: [f"{a:+.3f} {dci(c)}".replace("0.", ".") for a, c in zip(x["Δ"], x["ΔCI"])])[
    ["split", "指標", "模型", "Δ對", "Δs"]].to_csv(W + "/tables/a2_deltas.csv", index=False)
log("done")
print(tab[tab.split == "OOF"][["指標", "模型", "AUROC_s", "AM_s"]].to_string())
print(RC[(RC.split == "OOF")].to_string())
