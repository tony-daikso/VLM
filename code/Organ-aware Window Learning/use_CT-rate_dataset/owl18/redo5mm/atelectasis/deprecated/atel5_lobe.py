#!/usr/bin/env python3
"""5 mm redo, atelectasis: lobe-feature models ALONE on the simulated 5 mm features vs the thin-slice features (CPU).
Labels = atel3 v2 (labels_atel3_v2.csv, unchanged).  Features: thin = atelectasis_severe_img/work/lobe_feats.jsonl,
5 mm = redo5mm/atelectasis/work/lobe_feats_5mm.jsonl; same derived-feature code (a_eval.py block, executed verbatim, label-free
train-median normalisation computed per feature set).  Models = the step-A / stack-v2 lobe GBMs (same params):
  lobeG3 : HistGB 3-class on all labelled rows (grey = 0)       -> P(severe), P(any)
  lobeG2 : HistGB severe vs negative on no-effusion rows
split.csv 5-fold OOF; dev = full-train refit (direction only).  Metrics S1, S1a, S1b, lobar, S2, S3; patient bootstrap 1000,
age-matched +-2 y, paired delta 5 mm - thin.  Writes redo5mm/atelectasis/{tables,work,models}.  test_locked never read."""
import json, os, pickle, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.simplefilter("ignore")
AT = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel/atel3"
SI = "/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img"
R5 = "/media/daikso/Tony/CT-rate/owl18/redo5mm/atelectasis"
sys.path.insert(0, AT + "/src"); sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
import atel3_train as A3  # noqa: E402
from at_common import auroc, boot_counts, fmt, logit  # noqa: E402

for d in ("tables", "work", "models"):
    os.makedirs(f"{R5}/{d}", exist_ok=True)
NB = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


L = pd.read_csv(AT + "/labels_atel3_v2.csv", index_col="volume")
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").reindex(L.index)
vols = L.index; N = len(L)
trm = (L.split == "train").values; dvm = (L.split == "dev").values
fold = np.where(L.fold.isna(), -1, L.fold).astype(int)
y = L.atel3.values.astype(float)
nope = (M.y_pleural_effusion != 1).values
PAS = {"detail type＝passive_compressive", "字眼：被動／壓迫性"}
src = open(SI + "/src/a_eval.py").read()
BLK = src[src.index("# ------------------------------------------------------------------ derived features"):src.index("FEATS = list(D.columns)")]


def derived(path):
    rows = []
    for l in open(path):
        try:
            d = json.loads(l)
        except Exception:
            continue
        if "error" not in d:
            rows.append(d)
    F = pd.DataFrame(rows).set_index("volume").drop(columns=["sec"], errors="ignore").astype(float).reindex(vols)
    ns = {"np": np, "pd": pd, "F": F, "trm": trm, "LOBES": ["LUL", "LLL", "RUL", "RML", "RLL"]}
    exec(BLK, ns)
    return ns["D"], int(F.isna().all(1).sum())


def gbm():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=.04, max_depth=3, min_samples_leaf=40, l2_regularization=2.0,
                                          class_weight="balanced", random_state=0)


def fit_lobe(X, sel):
    lab3 = ~np.isnan(y); sb = np.isin(y, [0, 2]) & nope
    return gbm().fit(X[sel & lab3], y[sel & lab3].astype(int)), gbm().fit(X[sel & sb], (y[sel & sb] == 2).astype(int))


def run(X):
    jobs = [trm & (fold != k) for k in range(5)] + [trm]
    ms = Parallel(n_jobs=6)(delayed(fit_lobe)(X, s) for s in jobs)
    P3 = np.full((N, 3), np.nan); P2 = np.full(N, np.nan)
    for i, rr in enumerate([trm & (fold == k) for k in range(5)] + [dvm]):
        g3, g2 = ms[i]; P3[rr] = g3.predict_proba(X[rr]); P2[rr] = g2.predict_proba(X[rr])[:, 1]
    return P3, P2, ms


feats = {}
for tag, path in (("薄切", SI + "/work/lobe_feats.jsonl"), ("5 mm", R5 + "/work/lobe_feats_5mm.jsonl")):
    D, nmiss = derived(path)
    log(tag, "features", D.shape, "rows missing", nmiss)
    feats[tag] = D
assert list(feats["薄切"].columns) == list(feats["5 mm"].columns)
FEATS = list(feats["薄切"].columns)
RES = {}
for tag, D in feats.items():
    P3, P2, ms = run(D.values.astype(np.float32))
    RES[tag] = (P3, P2)
    pickle.dump({"models_folds_then_full": ms, "features": FEATS, "source": tag}, open(f"{R5}/models/lobe_gbm_{'5mm' if tag == '5 mm' else 'thin'}_v2.pkl", "wb"))
    log(tag, "fitted")
pd.DataFrame({"thin_g3_p2": RES["薄切"][0][:, 2], "thin_g3_any": RES["薄切"][0][:, 1] + RES["薄切"][0][:, 2], "thin_g2": RES["薄切"][1],
              "t5_g3_p2": RES["5 mm"][0][:, 2], "t5_g3_any": RES["5 mm"][0][:, 1] + RES["5 mm"][0][:, 2], "t5_g2": RES["5 mm"][1],
              "split": L.split.values}, index=vols).loc[trm | dvm].to_csv(f"{R5}/work/lobe_scores_thin_vs_5mm.csv", float_format="%.6f")

# single features (train, S1 / lobar, direction-corrected on S1), thin vs 5 mm
LOBAR = (~L.reason.isin(PAS).values) & (L.v2_change.fillna("").values == "")
a = y[trm]; npe = nope[trm]
yS1 = np.where(a == 2, 1, np.where(a == 0, 0, np.nan)); yLb = np.where((a == 2) & npe & LOBAR[trm], 1, np.where((a == 0) & npe, 0, np.nan))
yS1b = np.where((a == 2) & npe, 1, np.where((a == 0) & npe, 0, np.nan))
sf = []
for c in FEATS:
    r = {"特徵": c}
    for tag, D in feats.items():
        v = D[c].values[trm].astype(float); v = np.where(np.isnan(v), np.nanmedian(v), v)
        s = 1 if auroc(yS1, v) >= .5 else -1
        r[f"{tag} S1"] = auroc(yS1, s * v); r[f"{tag} S1b"] = auroc(yS1b, s * v); r[f"{tag} 肺葉性"] = auroc(yLb, s * v)
    sf.append(r)
SF = pd.DataFrame(sf); SF["Δ 肺葉性"] = SF["5 mm 肺葉性"] - SF["薄切 肺葉性"]
SF.sort_values("薄切 肺葉性", ascending=False).to_csv(f"{R5}/tables/lobe_single_thin_vs_5mm.csv", index=False, float_format="%.4f")


class AgeM(A3.AgeM):
    pass


def targets(msk):
    a = y[msk]; npe = nope[msk]; lob = LOBAR[msk]; st = M.status.values[msk]
    return [("S1", "sev", np.where(a == 2, 1, np.where(a == 0, 0, np.nan))),
            ("S1a", "sev", np.where(a == 2, 1, np.where((a == 0) & (st == "absent"), 0, np.nan))),
            ("S1b", "sev", np.where((a == 2) & npe, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("lobar", "sev", np.where((a == 2) & npe & lob, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("S2", "any", np.where(a == 1, 1, np.where(a == 0, 0, np.nan))),
            ("S3", "sev", np.where(a == 2, 1, np.where(a == 1, 0, np.nan)))]


SCO = {}
for tag, (P3, P2) in RES.items():
    SCO[f"肺葉 GBM 三類（{tag}）"] = (P3[:, 2], P3[:, 1] + P3[:, 2])
    SCO[f"肺葉 GBM 無積液二元（{tag}）"] = (P2, P2)
PAIRS = [("肺葉 GBM 三類（5 mm）", "肺葉 GBM 三類（薄切）"), ("肺葉 GBM 無積液二元（5 mm）", "肺葉 GBM 無積液二元（薄切）")]
out = []
for split, msk, seed in (("OOF", trm, 0), ("dev", dvm, 1)):
    age = L.age.values[msk].astype(float); Wb = boot_counts(L.patient_id.values[msk], NB, seed)
    for mid, key, yy in targets(msk):
        boots = {}
        for mk, (ss, sa) in SCO.items():
            s = (ss if key == "sev" else sa)[msk]
            am = AgeM(yy, s, age); ba = np.array([auroc(yy, s, w) for w in Wb]); bm = np.array([am(w) for w in Wb]); boots[mk] = (ba, bm)
            out.append({"split": split, "指標": mid, "陽性": int(np.nansum(yy == 1)), "陰性": int(np.nansum(yy == 0)), "模型": mk,
                        "AUROC": auroc(yy, s), "CI": tuple(np.nanpercentile(ba, [2.5, 97.5])), "年齡配對": am(),
                        "年齡配對CI": tuple(np.nanpercentile(bm, [2.5, 97.5]))})
        for a_, b_ in PAIRS:
            for i, tg in ((0, ""), (1, " 年齡配對")):
                dd = boots[a_][i] - boots[b_][i]
                out.append({"split": split, "指標": mid, "模型": f"{a_} − {b_}{tg}", "Δ值": float(np.nanmean(dd)), "ΔCI": tuple(np.nanpercentile(dd, [2.5, 97.5]))})
        log("metrics", split, mid)
R = pd.DataFrame(out); R.to_pickle(f"{R5}/work/metrics_lobe_thin_vs_5mm.pkl")


def ci(x):
    return f"[{fmt(x[0])}, {fmt(x[1])}]"


def dci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]".replace("0.", ".")


Ra = R[R["Δ值"].isna()].copy()
Ra["AUROC [CI]"] = [f"{fmt(v)} {ci(c)}" for v, c in zip(Ra.AUROC, Ra.CI)]
Ra["年齡配對 [CI]"] = [f"{fmt(v)} {ci(c)}" for v, c in zip(Ra["年齡配對"], Ra["年齡配對CI"])]
Ra[["split", "指標", "陽性", "陰性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_csv(f"{R5}/tables/lobe_metrics_thin_vs_5mm.csv", index=False)
Rd = R[R["Δ值"].notna()].copy()
Rd["Δ [CI]"] = [f"{v:+.3f} {dci(c)}".replace("0.", ".") for v, c in zip(Rd["Δ值"], Rd["ΔCI"])]
Rd[["split", "指標", "模型", "Δ [CI]"]].to_csv(f"{R5}/tables/lobe_deltas_thin_vs_5mm.csv", index=False)
pd.set_option("display.width", 250)
print(Ra[["split", "指標", "陽性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_string())
print(Rd[["split", "指標", "模型", "Δ [CI]"]].to_string())
print(SF.sort_values("薄切 肺葉性", ascending=False).head(15).round(3).to_string())
log("done")
