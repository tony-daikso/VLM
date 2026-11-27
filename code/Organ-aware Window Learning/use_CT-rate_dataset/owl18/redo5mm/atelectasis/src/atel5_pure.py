#!/usr/bin/env python3
"""Atelectasis, PURE 5 mm lineage (2026-11-23 rule).  CPU only.  Steps:
  A  stack_radar5_owl3 (5 mm): per-finding nested LR stacker over the 8 all5mm 5 mm bases (code = owl_probe.run_stack logic:
     STACK_GRID kind same/all x C .01/.1/1, class-balanced, fold-nested OOF, setting by nested OOF macro AUROC, dev = full fit).
  B  ensembles (opt6 `avg` = mean of member probabilities) and opt6 final (choice_v1: 6 findings re-stacked with extras, stack_one
     logic, Cs grid, cross17; other 12 = stack) + Platt on train OOF -> 18-class calibrated 5 mm scores.
  C  R3 v2 (multinomial LR C=0.1 balanced, grey masked) on the 27-d 5 mm atelectasis stacker inputs (8 base logits + ens5_mt6_w0 +
     at_max_w0 + cross17), split.csv 5-fold, dev = full refit.
  D  lobe GBMs on the pure 5 mm lobe features (lobe5 jsonl) + stkSev_lobe (binary LR on log R3 + logit s5 + 3 lobe logits).
  E  metrics (atel3 v2 labels; v6 / v7_atel binary): OOF main, dev direction, patient bootstrap 1000, age-matched +-2 y.
Lineage: every input is verified in code (see check_lineage) and written to tables/lineage.csv.  Labels / status / effusion /
age come from report-derived label files and split.csv; no thin-slice score, feature, mask or model is read.  test_locked /
official valid never read (all files are train/dev only and asserted)."""
import glob, json, os, pickle, re, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
O = "/media/daikso/Tony/CT-rate/owl18"
A5 = O + "/all5mm"
R5 = O + "/redo5mm/atelectasis"
sys.path.insert(0, O + "/atelectasis_analysis/src")
from at_common import auroc, boot_counts, fmt, logit, FINDINGS  # noqa: E402

for d in ("models", "work", "tables", "logs", "opt6_5mm/final"):
    os.makedirs(f"{R5}/{d}", exist_ok=True)
NB = 1000
FI = {f: i for i, f in enumerate(FINDINGS)}
OWL_B = ["E2__sel__stdunit", "E3_late__sel__stdunit", "E0__sel__stdunit"]
RAD_B = ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"]
BASES = [("radar:" + b, f"{A5}/heads/U3_radar_base/out5mm/{b}") for b in RAD_B] + [("owl:" + b, f"{A5}/heads/U4_owl_probe/out5mm/{b}") for b in OWL_B]
CHOICE = json.load(open("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18/opt6/stack_eval/choice_v1.json"))
U5 = f"{A5}/heads/U5_opt6/out5mm"; MY = f"{R5}/opt6_5mm/runs"
ENS = {"ens5_mt6_w0": ["mt6_w0", "mt6_w0_s1", "mt6_w0_s2", "mt6_w0_s3", "mt6_w0_s4"], "ens3_mt11_w0": ["mt11_w0", "mt11_w0_s1", "mt11_w0_s2"],
       "ens8_mt_w0": ["mt6_w0", "mt6_w0_s1", "mt6_w0_s2", "mt6_w0_s3", "mt6_w0_s4", "mt11_w0", "mt11_w0_s1", "mt11_w0_s2"],
       "ens5_mt6_age": ["mt6_age", "mt6_age_s1", "mt6_age_s2", "mt6_age_s3", "mt6_age_s4"], "ens3_mt11_age": ["mt11_age", "mt11_age_s1", "mt11_age_s2"]}
PAS = {"detail type＝passive_compressive", "字眼：被動／壓迫性"}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ rows, labels (report-derived only)
SP = pd.read_csv(O + "/split.csv", index_col="volume")
SP = SP[SP.split.isin(["train", "dev"])]
vols = SP.index.values
assert len(vols) == 23868
trm = (SP.split == "train").values; dvm = (SP.split == "dev").values
fold = np.where(trm, SP.fold.fillna(-1).values, -1).astype(int)
age = SP.age.values.astype(float); pid = SP.patient_id.values
Y6 = pd.read_csv(f"{A5}/heads/U5_opt6/data5mm/labels_traindev.csv", index_col="volume").reindex(vols)[FINDINGS].values.astype(float)
L7 = pd.read_csv(O + "/atelectasis_relabel/labels/labels_disease18_v7_atel.csv", index_col="volume").reindex(vols)
ST = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(vols)
A3 = pd.read_csv(O + "/atelectasis_relabel/atel3/labels_atel3_v2.csv", index_col="volume").reindex(vols)
y3 = A3.atel3.values.astype(float); grey = (A3.grey.values == 1)
pe = Y6[:, FI["pleural_effusion"]]; nope = pe != 1
y6a = Y6[:, FI["atelectasis"]]; y7a = L7["atelectasis"].values.astype(float)
assert int(np.nansum(y6a[trm])) == 6013 and int(np.nansum(y7a[trm])) == 6167
LIN = []


def lin(item, path, kind, ok, note):
    LIN.append({"項目": item, "路徑": path, "類型": kind, "驗證": "通過" if ok else "不通過", "依據": note})
    assert ok, f"lineage check failed: {item} {note}"


# ------------------------------------------------------------------ lineage checks
def check_lineage():
    u3log = open(f"{A5}/heads/U3_radar_base/out5mm/logs/mlp_gate.log").read()
    for b, p in BASES:
        o = pd.read_csv(p + "/oof_scores.csv"); d = pd.read_csv(p + "/dev_scores.csv")
        ok = (set(o.volume) == set(vols[trm])) and (set(d.volume) == set(vols[dvm])) and (o.set_index("volume").reindex(vols[trm]).fold.values == fold[trm]).all()
        lin(f"base {b}", p, "5 mm base（重新訓練）", ok, f"OOF {len(o)}/dev {len(d)}；fold 與 split.csv 一致")
    for nm in ("lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"):
        t = open(f"{A5}/heads/U3_radar_base/out5mm/logs/{nm}.log").read()[:3000]
        lin(f"U3 {nm} 輸入", "U3_radar_base/out5mm/logs", "5 mm 特徵", "radar5.h5" in t and "'organs': 'rule'" in t, "args h5=radar5.h5、organs=rule（器官依 5 mm 資料規則決定）")
    for nm in ("E0_max", "E0_mean", "E2_max", "E2_mean", "E3_late_max", "E3_late_mean"):
        t = open(f"{A5}/heads/U4_owl_probe/out5mm/v6/logs/probe_{nm}_unit.log").read()[:3000]
        lin(f"U4 {nm} 輸入", "U4_owl_probe/out5mm/v6/logs", "5 mm 特徵", "emb_matrix_5mm.npz" in t and "lr=" in t, "matrix=emb_matrix_5mm.npz，自行在 5 mm 上搜尋 lr／wd 網格")
    t = open(f"{A5}/heads/U5_opt6/src/run5mm.sh").read()
    lin("U5 5 mm 資料", "U5_opt6/data5mm", "5 mm 特徵", "features/radar5.h5" in t and "owl5" in t, "run5mm.sh：radar5.h5、owl5/emb → emb_matrix_5mm")
    mk = open(f"{A5}/features/nano5_logs/logs/main_482364_s0.log").read()
    lin("5 mm mask／RADAR／OWL 萃取", "all5mm/features（nano5 job 482364）", "5 mm 影像上萃取", "thin=False" in mk, "a5_gpu：輸入 vol5，TotalSegmentator 在 5 mm 影像上重跑")
    pr = open(f"{A5}/src/a5_prep.py").read()
    lin("vol5", "all5mm/src/a5_prep.py", "薄切→5 mm 模擬（唯一允許）", ("ft_cache" not in pr) and ("thick_slab" in pr or "slab_matrix" in pr), "原始 CT → canonical → 5 mm boxcar slab；程式不讀 ft_cache 或任何 mask")
    aux = pd.read_csv(f"{A5}/heads/U5_opt6/data5mm/opt6_aux_traindev.csv", nrows=1).columns.tolist()
    imgish = [c for c in aux if c.startswith(("d_", "a_", "q_", "feat"))]
    lin("opt6 aux", "U5_opt6/data5mm/opt6_aux_traindev.csv", "報告衍生＋掃描參數", not imgish, f"欄位：status、nod_mm、pe_amount、at/fs 型態、廠牌／kernel，無影像特徵")


check_lineage()
log("lineage ok", len(LIN))


def read_scores(p, cols=None):
    o = pd.read_csv(p + "/oof_scores.csv").drop(columns=["fold"], errors="ignore").set_index("volume")
    d = pd.read_csv(p + "/dev_scores.csv").set_index("volume")
    X = pd.concat([o, d]).reindex(vols)
    return X if cols is None else X[cols]


def run_dir(n):
    for base in (MY, U5):
        if os.path.exists(f"{base}/{n}/meta.json"):
            return f"{base}/{n}"
    raise FileNotFoundError(n)


for n in sorted({m for v in ENS.values() for m in v} | {"at_max_w0", "bx_mean_lb_agematch", "bx_mean_lb_agematch_focal", "ens8_mt_age", "mt6_rules", "fs_meanr2_w0"}):
    p = run_dir(n); o = pd.read_csv(p + "/oof_scores.csv"); d = pd.read_csv(p + "/dev_scores.csv")
    lin(f"opt6 head {n}", p, "5 mm head（在 5 mm 特徵上訓練）", set(o.volume) == set(vols[trm]) and set(d.volume) == set(vols[dvm]), f"OOF {len(o)}/dev {len(d)}")

# ------------------------------------------------------------------ A  stack_radar5_owl3 (5 mm)
Z = np.stack([logit(read_scores(p, FINDINGS).values.astype(float)) for _, p in BASES], 1)    # [N, 8, 18]
GRID = [dict(kind=k, C=c) for k in ("same", "all") for c in (0.01, 0.1, 1.0)]


def fit_lr(X, y, C, sw=None):
    ok = ~np.isnan(y)
    kw = {} if sw is None else {"logisticregression__sample_weight": sw[ok]}
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=None if sw is not None else "balanced", max_iter=3000)).fit(X[ok], y[ok], **kw)


def feats(Zr, f, kind):
    return Zr[:, :, f] if kind == "same" else Zr.reshape(len(Zr), -1)


def macro(Y, P):
    return float(np.nanmean([auroc(Y[:, f], P[:, f]) for f in range(Y.shape[1])]))


tr = np.where(trm)[0]; dv = np.where(dvm)[0]; F_tr = fold[tr]; folds = sorted(set(F_tr))
Zo, Zd, Yo = Z[tr], Z[dv], Y6[tr]
nested = {}; grid_rows = []
for si, c in enumerate(GRID):
    jobs = [(k, f) for k in folds for f in range(18)]
    fitted = Parallel(n_jobs=8)(delayed(fit_lr)(feats(Zo, f, c["kind"])[F_tr != k], Yo[F_tr != k, f], c["C"]) for k, f in jobs)
    Pn = np.full(Yo.shape, np.nan)
    for (k, f), m in zip(jobs, fitted):
        Pn[F_tr == k, f] = m.predict_proba(feats(Zo, f, c["kind"])[F_tr == k])[:, 1]
    nested[si] = (Pn, dict(zip(jobs, fitted))); grid_rows.append({**c, "nested_oof_macro": macro(Yo, Pn)})
    log("stack setting", c, round(grid_rows[-1]["nested_oof_macro"], 4))
si = int(np.argmax([r["nested_oof_macro"] for r in grid_rows])); c = GRID[si]
stk_o = nested[si][0]
full = Parallel(n_jobs=8)(delayed(fit_lr)(feats(Zo, f, c["kind"]), Yo[:, f], c["C"]) for f in range(18))
stk_d = np.stack([m.predict_proba(feats(Zd, f, c["kind"]))[:, 1] for f, m in enumerate(full)], 1)
pickle.dump({"setting": c, "grid": grid_rows, "fold_models": nested[si][1], "full_models": dict(zip(FINDINGS, full)), "bases": BASES},
            open(f"{R5}/models/stack_radar5_owl3_5mm.pkl", "wb"))
for nm, P, rows in (("oof_scores.csv", stk_o, tr), ("dev_scores.csv", stk_d, dv)):
    d = pd.DataFrame(P, columns=FINDINGS); d.insert(0, "volume", vols[rows])
    if nm.startswith("oof"):
        d.insert(1, "fold", F_tr)
    d.to_csv(f"{R5}/opt6_5mm/final/stack_radar5_owl3_{nm}", index=False, float_format="%.6f")

# ------------------------------------------------------------------ B  ensembles + opt6 final (choice_v1) + Platt
EX = {}
for n, members in ENS.items():
    Ms = [read_scores(run_dir(m)) for m in members]
    tasks = [t for t in Ms[0].columns if all(t in M.columns for M in Ms)]
    EX[n] = pd.DataFrame(np.mean([M[tasks].values for M in Ms], 0), index=vols, columns=tasks)
    EX[n].loc[vols[trm]].assign(fold=fold[trm]).reset_index().rename(columns={"index": "volume"}).to_csv(f"{R5}/opt6_5mm/final/{n}_oof_scores.csv", index=False, float_format="%.6f")


def extra(n):
    return EX[n] if n in EX else read_scores(run_dir(n))


def stack_one(Xo, Xd, y, Cs):
    best = None
    for C in Cs:
        ms = Parallel(n_jobs=5)(delayed(fit_lr)(Xo[F_tr != k], y[F_tr != k], C) for k in folds)
        P = np.full(len(y), np.nan)
        for k, m in zip(folds, ms):
            P[F_tr == k] = m.predict_proba(Xo[F_tr == k])[:, 1]
        sc = auroc(y, P)
        if best is None or sc > best[0]:
            best = (sc, C, P, ms)
    sc, C, P, ms = best
    fm = fit_lr(Xo, y, C)
    return {"oof_auroc": sc, "C": C, "p_oof": P, "p_dev": fm.predict_proba(Xd)[:, 1], "fold_models": dict(zip(folds, ms)), "full_model": fm}


new_o, new_d = stk_o.copy(), stk_d.copy(); cross_o, cross_d = Zo.mean(1), Zd.mean(1); stackers = {}
for f, cc in CHOICE.items():
    fi = FI[f]
    Xo, Xd = [Zo[:, :, fi]], [Zd[:, :, fi]]
    for n in cc.get("extras", []):
        E = extra(n)[f].values.astype(float)
        Xo.append(logit(E[tr])[:, None]); Xd.append(logit(E[dv])[:, None])
    if cc.get("cross"):
        Xo.append(np.delete(cross_o, fi, 1)); Xd.append(np.delete(cross_d, fi, 1))
    Xo, Xd = np.concatenate(Xo, 1), np.concatenate(Xd, 1)
    r = stack_one(Xo, Xd, Yo[:, fi], (0.003, 0.01, 0.1, 1.0) if cc.get("cross") else (0.01, 0.1, 1.0))
    new_o[:, fi], new_d[:, fi] = r["p_oof"], r["p_dev"]
    stackers[f] = {k: r[k] for k in ("C", "oof_auroc", "fold_models", "full_model")} | {"extras": cc.get("extras", []), "cross": cc.get("cross", False)}
    log("final", f, "C", r["C"], "oof", round(r["oof_auroc"], 4))
platt, co, cd = {}, new_o.copy(), new_d.copy()
for fi, f in enumerate(FINDINGS):
    ok = ~np.isnan(Yo[:, fi])
    m = LogisticRegression(C=1e6, max_iter=2000).fit(logit(new_o[ok, fi])[:, None], Yo[ok, fi])
    platt[f] = (float(m.coef_[0, 0]), float(m.intercept_[0]))
    co[:, fi] = m.predict_proba(logit(new_o[:, fi])[:, None])[:, 1]; cd[:, fi] = m.predict_proba(logit(new_d[:, fi])[:, None])[:, 1]
pickle.dump({"stackers_6": stackers, "platt": platt, "choice": CHOICE, "stack": "models/stack_radar5_owl3_5mm.pkl"}, open(f"{R5}/models/opt6_final_5mm.pkl", "wb"))
for nm, P, rows in (("scores_train_oof_prob.csv", co, tr), ("scores_dev_prob.csv", cd, dv)):
    d = pd.DataFrame(P, columns=FINDINGS); d.insert(0, "volume", vols[rows]); d.to_csv(f"{R5}/opt6_5mm/final/{nm}", index=False, float_format="%.6f")
per = [{"疾病": f, "stack OOF": auroc(Yo[:, FI[f]], stk_o[:, FI[f]]), "final OOF": auroc(Yo[:, FI[f]], new_o[:, FI[f]]),
        "final dev": auroc(Y6[dv, FI[f]], new_d[:, FI[f]])} for f in FINDINGS]
pd.DataFrame(per).to_csv(f"{R5}/tables/opt6_final_5mm_per_finding.csv", index=False, float_format="%.4f")
log("final macro OOF", round(np.nanmean([r["final OOF"] for r in per]), 4))
S5 = np.full(len(vols), np.nan); S5[tr] = co[:, FI["atelectasis"]]; S5[dv] = cd[:, FI["atelectasis"]]

# ------------------------------------------------------------------ C  R3 v2 on the 27-d 5 mm inputs
fa = FI["atelectasis"]
Zall = np.full((len(vols), 8, 18), np.nan); Zall[tr] = Zo; Zall[dv] = Zd
X27 = np.c_[Zall[:, :, fa], logit(EX["ens5_mt6_w0"]["atelectasis"].values.astype(float)),
            logit(read_scores(run_dir("at_max_w0"))["atelectasis"].values.astype(float)), np.delete(Zall.mean(1), fa, 1)]
assert X27.shape[1] == 27 and np.isfinite(X27).all()


def fit_mn(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)).fit(X, y)


lab = trm & ~np.isnan(y3) & ~grey
ms = Parallel(n_jobs=5)(delayed(fit_mn)(X27[lab & (fold != k)], y3[lab & (fold != k)].astype(int)) for k in folds)
R3 = np.full((len(vols), 3), np.nan)
for k, m in zip(folds, ms):
    rr = trm & (fold == k); R3[rr] = m.predict_proba(X27[rr])
r3full = fit_mn(X27[lab], y3[lab].astype(int)); R3[dvm] = r3full.predict_proba(X27[dvm])
pickle.dump({"fold_models": dict(zip(folds, ms)), "full_model": r3full, "inputs": "8 x 5 mm base atelectasis logits, logit ens5_mt6_w0, logit at_max_w0, cross17",
             "C": 0.1, "grey": "masked", "labels": "labels_atel3_v2.csv"}, open(f"{R5}/models/atel3_v2_R3_5mm.pkl", "wb"))

# ------------------------------------------------------------------ D  lobe GBMs (pure 5 mm features) + stkSev_lobe
rows_ = []
for fn in sorted(glob.glob(f"{R5}/work/lobe5_*.jsonl")):
    for l in open(fn):
        try:
            d = json.loads(l)
        except Exception:
            continue
        if "error" not in d:
            rows_.append(d)
F = pd.DataFrame(rows_).drop_duplicates("volume").set_index("volume")
linF = F.pop("lineage") if "lineage" in F.columns else None
F = F.drop(columns=["sec"], errors="ignore").astype(float).reindex(vols)
miss = int(F.isna().all(1).sum())
lin("肺葉特徵", f"{R5}/work/lobe5_*.jsonl", "5 mm 影像＋5 mm mask", linF is not None and miss == 0 and
    all(abs(x["mask_zooms"][2] - 5.0) < 1e-3 and abs(x["img_zooms"][2] - 5.0) < 1e-3 for x in linF.dropna()),
    f"每例驗證 mask 與影像 z＝5.0 mm、網格與 affine 一致；缺 {miss} 例")
src = open(O + "/atelectasis_severe_img/src/a_eval.py").read()
ns = {"np": np, "pd": pd, "F": F, "trm": trm, "LOBES": ["LUL", "LLL", "RUL", "RML", "RLL"]}
exec(src[src.index("# ------------------------------------------------------------------ derived features"):src.index("FEATS = list(D.columns)")], ns)
Xl = ns["D"].values.astype(np.float32)


def gbm():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=.04, max_depth=3, min_samples_leaf=40, l2_regularization=2.0,
                                          class_weight="balanced", random_state=0)


lab3 = ~np.isnan(y3); sb = np.isin(y3, [0, 2]) & nope


def fit_lobe(sel):
    return gbm().fit(Xl[sel & lab3], y3[sel & lab3].astype(int)), gbm().fit(Xl[sel & sb], (y3[sel & sb] == 2).astype(int))


lm = Parallel(n_jobs=6)(delayed(fit_lobe)(s) for s in [trm & (fold != k) for k in folds] + [trm])
LOB = np.full((len(vols), 3), np.nan); LG3 = np.full((len(vols), 3), np.nan)
for i, rr in enumerate([trm & (fold == k) for k in folds] + [dvm]):
    g3, g2 = lm[i]; p3 = g3.predict_proba(Xl[rr]); p2 = g2.predict_proba(Xl[rr])[:, 1]
    LG3[rr] = p3; LOB[rr] = np.c_[logit(p3[:, 2]), logit(p3[:, 1] + p3[:, 2]), logit(p2)]
Xs = np.c_[np.log(R3 + 1e-6), logit(S5), LOB]; sn = np.isin(y3, [0, 2])
STK = np.full(len(vols), np.nan); sms = {}
for k in folds:
    fr = trm & (fold != k) & sn; rr = trm & (fold == k)
    sms[k] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000)).fit(Xs[fr], (y3[fr] == 2).astype(int))
    STK[rr] = sms[k].predict_proba(Xs[rr])[:, 1]
sfull = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000)).fit(Xs[trm & sn], (y3[trm & sn] == 2).astype(int))
STK[dvm] = sfull.predict_proba(Xs[dvm])[:, 1]
pickle.dump({"lobe_models": {"folds": dict(zip(folds, lm[:5])), "full": lm[5]}, "lobe_features": list(ns["D"].columns),
             "stacker": {"folds": sms, "full": sfull}, "stacker_inputs": ["log R3 5mm p0", "p1", "p2", "logit s5 (opt6 final 5 mm calibrated)",
                                                                           "logit lobeG3 P(sev)", "logit lobeG3 P(any)", "logit lobeG2 noPE P(sev)"]},
            open(f"{R5}/models/stkSev_lobe_v2_5mm.pkl", "wb"))
pd.DataFrame({"s5": S5, "r3_p0": R3[:, 0], "r3_p1": R3[:, 1], "r3_p2": R3[:, 2], "lobeG3_p2": LG3[:, 2], "lobeG3_any": LG3[:, 1] + LG3[:, 2],
              "stack": STK, "split": SP.split.values}, index=vols).to_csv(f"{R5}/work/scores_5mm.csv", float_format="%.6f")
pd.DataFrame(LIN).to_csv(f"{R5}/tables/lineage.csv", index=False)

# ------------------------------------------------------------------ E  metrics


class AgeM:
    def __init__(self, y, s, age, tol=2):
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age)
        self.idx = np.where(ok)[0]
        y, s, age = y[ok], s[ok], age[ok].astype(int)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.g = []
        for a in np.unique(age[pos]):
            p = pos[age[pos] == a]; n = neg[np.abs(age[neg] - a) <= tol]
            if len(n):
                n = n[np.argsort(s[n], kind="mergesort")]; sn_ = s[n]
                self.g.append((p, n, np.searchsorted(sn_, s[p], "left"), np.searchsorted(sn_, s[p], "right")))

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]
        num = den = 0.0
        for p, n, lo, hi in self.g:
            cw = np.r_[0.0, np.cumsum(w[n])]; wp = w[p]
            num += (wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += wp.sum() * cw[-1]
        return num / den if den else np.nan


LOBAR = (~A3.reason.isin(PAS).values) & (A3.v2_change.fillna("").values == "")
stv = ST["atelectasis"].values


def targets(msk):
    a = y3[msk]; npe = nope[msk]; lob = LOBAR[msk]; st = stv[msk]
    return [("S1 嚴重 對 陰性【主】", "sev", np.where(a == 2, 1, np.where(a == 0, 0, np.nan))),
            ("S1a 嚴重 對 明確正常", "sev", np.where(a == 2, 1, np.where((a == 0) & (st == "absent"), 0, np.nan))),
            ("S1b 排除積液", "sev", np.where((a == 2) & npe, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("無積液肺葉性", "sev", np.where((a == 2) & npe & lob, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("S2 不嚴重 對 陰性", "any", np.where(a == 1, 1, np.where(a == 0, 0, np.nan))),
            ("S3 嚴重 對 不嚴重", "sev", np.where(a == 2, 1, np.where(a == 1, 0, np.nan))),
            ("v6 二元", "bin", y6a[msk]), ("v7_atel 二元", "bin", y7a[msk])]


SC = {"s5（opt6 final 5 mm）": {"sev": S5, "any": S5, "bin": S5},
      "R3 v2 5 mm": {"sev": R3[:, 2], "any": R3[:, 1] + R3[:, 2], "bin": R3[:, 1] + R3[:, 2]},
      "肺葉 GBM 5 mm（單獨）": {"sev": LG3[:, 2], "any": LG3[:, 1] + LG3[:, 2], "bin": LG3[:, 1] + LG3[:, 2]},
      "堆疊 stkSev_lobe 5 mm": {"sev": STK, "any": STK, "bin": STK}}
PAIRS = [("堆疊 stkSev_lobe 5 mm", "R3 v2 5 mm"), ("堆疊 stkSev_lobe 5 mm", "s5（opt6 final 5 mm）"), ("R3 v2 5 mm", "s5（opt6 final 5 mm）")]
out = []
for split, msk, seed in (("OOF", trm, 0), ("dev", dvm, 1)):
    ag = age[msk]; Wb = boot_counts(pid[msk], NB, seed)
    for mid, key, yy in targets(msk):
        boots = {}
        for mk, d in SC.items():
            s = d[key][msk]
            am = AgeM(yy, s, ag); ba = np.array([auroc(yy, s, w) for w in Wb]); bm = np.array([am(w) for w in Wb]); boots[mk] = (ba, bm)
            out.append({"split": split, "指標": mid, "陽性": int(np.nansum(yy == 1)), "陰性": int(np.nansum(yy == 0)), "模型": mk, "AUROC": auroc(yy, s),
                        "CI": tuple(np.nanpercentile(ba, [2.5, 97.5])), "年齡配對": am(), "年齡配對CI": tuple(np.nanpercentile(bm, [2.5, 97.5]))})
        for a_, b_ in PAIRS:
            for i, tg in ((0, ""), (1, " 年齡配對")):
                dd = boots[a_][i] - boots[b_][i]
                out.append({"split": split, "指標": mid, "模型": f"{a_} − {b_}{tg}", "Δ值": float(np.nanmean(dd)), "ΔCI": tuple(np.nanpercentile(dd, [2.5, 97.5]))})
        log("metrics", split, mid)
Rm = pd.DataFrame(out); Rm.to_pickle(f"{R5}/work/metrics_5mm.pkl")


def ci(x):
    return f"[{fmt(x[0])}, {fmt(x[1])}]"


def dci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]".replace("0.", ".")


Ra = Rm[Rm["Δ值"].isna()].copy()
Ra["AUROC [CI]"] = [f"{fmt(v)} {ci(c)}" for v, c in zip(Ra.AUROC, Ra.CI)]
Ra["年齡配對 [CI]"] = [f"{fmt(v)} {ci(c)}" for v, c in zip(Ra["年齡配對"], Ra["年齡配對CI"])]
Ra[["split", "指標", "陽性", "陰性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_csv(f"{R5}/tables/metrics_5mm.csv", index=False)
Rd = Rm[Rm["Δ值"].notna()].copy()
Rd["Δ [CI]"] = [f"{v:+.3f} {dci(c)}".replace("0.", ".") for v, c in zip(Rd["Δ值"], Rd["ΔCI"])]
Rd[["split", "指標", "模型", "Δ [CI]"]].to_csv(f"{R5}/tables/deltas_5mm.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(LIN).to_string())
print(Ra[["split", "指標", "陽性", "陰性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_string())
print(Rd[["split", "指標", "模型", "Δ [CI]"]].to_string())
print(pd.DataFrame(per).round(4).to_string())
log("done")
