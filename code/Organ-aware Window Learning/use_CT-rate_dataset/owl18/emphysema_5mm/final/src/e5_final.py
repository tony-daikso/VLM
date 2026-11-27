#!/usr/bin/env python3
"""肺氣腫 OFFICIAL 5 mm model, stage 2: stacking (fold-nested), selection on train OOF only, evaluation, final save.

Stacker = logistic (C = 1) on [logit s5, logit GBM (, T5b)].  OOF of the stacker for outer fold k is trained on the NESTED inner
OOF base scores of folds != k (base learners never saw fold k nor the row they score); final stacker = fitted on the outer
5-fold OOF base scores of all train and applied to the full-train base learners on dev (dev predicted once).
Selection rules (decided before any dev number is computed, train OOF only):
  D0     : F_D = [s5, gbm_D0].  F_Da (gbm with age/sex) replaces it only if BOTH OOF AUROC and OOF age-matched AUROC are higher.
           F_D_T5b replaces the chosen one only if paired ΔAUROC 95% CI lower bound > 0.
  嚴重    : best OOF 嚴重-vs-陰性 AUROC of F_S = [s5, gbm_sev] and F_S2 = [s5, gbm_D0, gbm_sev]; its +T5b version replaces it only if
           paired ΔAUROC CI lower bound > 0.
Metrics: AUROC, age-matched (±2 y, = radar_probe.matched_auc), age+sex-matched (±2 y and same sex), each with patient-cluster
bootstrap 1000 (count weights) CI and paired Δ vs s5 (CI).  Tasks: D0, 嚴重/輕微/未寫程度 vs 陰性.
Writes final/scores/*, final/tables/*, final/models/emph5_official.joblib, final/final_config.json.

USER DECISION 2026-11-24: the official D0 model must NOT use age/sex.  The train-OOF rule above picked F_Da_nk (GBM with age+sex);
it is overridden to F_D_nk = [s5, gbm_D0_nk] (no age/sex input).  The rule's own pick is still recorded in selection.json; the
previous official is kept as models/emph5_official_with_agesex.joblib (+ archive_F_Da_nk_with_agesex_20261124/)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import json, sys, time
import numpy as np, pandas as pd, joblib, sklearn
from scipy import sparse
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e5_lib import *

O = "/media/daikso/Tony/CT-rate/owl18"
E5 = O + "/emphysema_5mm"; B = E5 + "/B_quant"; FN = E5 + "/final"
OPT6 = O + "/redo5mm/atelectasis/opt6_5mm/final"
FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
            "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
            "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
ZH = {"medical_material": "醫療器材", "arterial_wall_calcification": "動脈壁鈣化", "cardiomegaly": "心臟肥大",
      "pericardial_effusion": "心包膜積液", "coronary_artery_wall_calcification": "冠狀動脈鈣化", "hiatal_hernia": "食道裂孔疝氣",
      "lymphadenopathy": "淋巴結腫大", "emphysema": "肺氣腫", "atelectasis": "肺塌陷", "lung_nodule": "肺結節",
      "lung_opacity": "肺部混濁", "pulmonary_fibrotic_sequela": "肺纖維化後遺症", "pleural_effusion": "肋膜積液",
      "mosaic_attenuation_pattern": "馬賽克灌注", "peribronchial_thickening": "支氣管周圍增厚", "consolidation": "肺實質化",
      "bronchiectasis": "支氣管擴張", "interlobular_septal_thickening": "小葉間隔增厚"}
NB = 1000
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)


M = pd.read_csv(B + "/work/meta.csv", index_col=0)
ids = M.index.values; N = len(ids)
bs = np.load(FN + "/work/base_scores.npz", allow_pickle=True)
assert (bs["ids"] == ids).all()
NAMES = list(bs["names"]); fold = bs["fold"]
OUT = {h: bs["outer"][i] for i, h in enumerate(NAMES)}
INN = {h: bs["inner"][i] for i, h in enumerate(NAMES)}
FIN = {h: bs["final"][i] for i, h in enumerate(NAMES)}
CP = joblib.load(FN + "/work/components.joblib")
tr = (M.split == "train").values; dv = (M.split == "dev").values
L18 = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
so = pd.read_csv(OPT6 + "/scores_train_oof_prob.csv", index_col=0); sd = pd.read_csv(OPT6 + "/scores_dev_prob.csv", index_col=0)
S18 = pd.concat([so[FINDINGS], sd[FINDINGS]]).reindex(ids)
s5 = M.s5.values.astype(float)
assert np.allclose(S18.emphysema.values, s5)
age = M.age.values.astype(float); sex = M.sex.to_numpy(object); pid = M.patient_id.to_numpy(object)
sexn = M.sex.map({"M": 1.0, "F": 0.0}).to_numpy(float)
yD = M.emph_binary.values.astype(float); sev = M.severity.to_numpy(object)
yS = np.where(sev == "嚴重", 1.0, np.where(sev == "陰性", 0.0, np.nan))
labD, labS = ~np.isnan(yD), ~np.isnan(yS)

# ------------------------------------------------------------------ nested stacking
FUS = {}
for x in ("", "_nk"):                          # _nk = GBMs without kgroup / manufacturer columns (audit fix 5)
    FUS.update({"F_D" + x: (["s5", "gbm_D0" + x], "D0"), "F_Da" + x: (["s5", "gbm_D0_age" + x], "D0"),
                "F_D_T5b" + x: (["s5", "gbm_D0" + x, "T5b"], "D0"), "F_S" + x: (["s5", "gbm_sev" + x], "sev"),
                "F_S2" + x: (["s5", "gbm_D0" + x, "gbm_sev" + x], "sev"), "F_S_T5b" + x: (["s5", "gbm_sev" + x, "T5b"], "sev"),
                "F_S2_T5b" + x: (["s5", "gbm_D0" + x, "gbm_sev" + x, "T5b"], "sev")})
QC = bs["qc"].astype(bool); kgv = M.kgroup.to_numpy(object)
TASKY = {"D0": (yD, labD), "sev": (yS, labS)}


def Zof(cols, base):
    """base: dict name->N array of base scores; s5 always the given OOF/dev score."""
    return np.column_stack([logit(s5) if c == "s5" else (base[c] if c == "T5b" else logit(base[c])) for c in cols])


SC = {h: np.where(dv, FIN[h], OUT[h]) for h in NAMES}            # base learners: train = OOF, dev = final refit
SC["s5"] = s5
FINAL_LR = {}
for nm, (cols, task) in FUS.items():
    y, lab = TASKY[task]
    sc = np.full(N, np.nan)
    for k in range(5):
        fit = tr & (fold != k) & lab; pr = tr & (fold == k)
        Zi = Zof(cols, {h: INN[h][k] for h in NAMES})
        assert not np.isnan(Zi[fit]).any()
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Zi[fit], y[fit])
        sc[pr] = lr.predict_proba(Zof(cols, OUT)[pr])[:, 1]
    fit = tr & lab
    Zo = Zof(cols, OUT); Zf = Zof(cols, FIN)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Zo[fit], y[fit])
    sc[dv] = lr.predict_proba(Zf[dv])[:, 1]
    FINAL_LR[nm] = {"inputs": cols, "task": task, "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
                    "train_rows": int(fit.sum()), "input_transform": "logit(prob) for s5 / gbm_*, raw decision score for T5b"}
    SC[nm] = sc
    log("stack", nm, "coef", np.round(lr.coef_[0], 3), "int", round(float(lr.intercept_[0]), 3))
assert all(not np.isnan(SC[k][tr | dv]).any() for k in SC)

# ------------------------------------------------------------------ evaluation helpers
rng = np.random.default_rng(20261124)
W = np.zeros((NB, N), np.float32)
for msk in (tr, dv):
    _, inv = np.unique(pid[msk], return_inverse=True); ng = inv.max() + 1
    cnt = np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng) for _ in range(NB)]).astype(np.float32)
    W[:, msk] = cnt[:, inv]


def auc_w(y, s, Wb):
    """weighted AUROC for every row of Wb (Wb: (b, n)); ties = 0.5."""
    o = np.argsort(s, kind="mergesort"); ss = s[o]; yy = y[o].astype(np.float32)
    st = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
    Wo = Wb[:, o]
    negw = np.add.reduceat(Wo * (1 - yy), st, axis=1); posw = np.add.reduceat(Wo * yy, st, axis=1)
    below = np.cumsum(negw, 1) - negw + .5 * negw
    return (posw * below).sum(1) / (posw.sum(1) * negw.sum(1))


def pairs(y, a, sx=None, tol=2.0):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    PI, NJ = [], []
    for i in range(0, len(pos), 512):
        c = pos[i:i + 512]
        near = np.abs(a[c][:, None] - a[neg][None]) <= tol
        if sx is not None:
            near &= (sx[c][:, None] == sx[neg][None])          # numeric sex; NaN never equal
        ii, jj = np.nonzero(near); PI.append(c[ii]); NJ.append(neg[jj])
    return np.concatenate(PI), np.concatenate(NJ)


class Matched:
    def __init__(self, y, a, sx, Wb):
        self.pi, self.nj = pairs(y, a, sx)
        self.n = len(y); self.WT = np.ascontiguousarray(Wb.T)
        self.den = self._num(np.ones(len(self.pi), np.float32))

    def _num(self, v):
        A = sparse.csr_matrix((v, (self.pi, self.nj)), shape=(self.n, self.n))
        R = A.T @ self.WT
        return (self.WT * R).sum(0)

    def __call__(self, s):
        v = (s[self.pi] > s[self.nj]).astype(np.float32) + .5 * (s[self.pi] == s[self.nj]).astype(np.float32)
        return float(v.mean()), self._num(v) / self.den


def within_auc(y, s, g, min_pos=5):
    """pooled within-kernel-group AUROC (pairs only inside the same kgroup), weighted by #pairs - shortcut-free view."""
    num = den = 0.0
    for k in np.unique(g):
        m = g == k; npos, nneg = (y[m] == 1).sum(), (y[m] == 0).sum()
        if npos < min_pos or nneg < min_pos:
            continue
        num += auc_w(y[m], s[m], np.ones((1, m.sum()), np.float32))[0] * npos * nneg; den += npos * nneg
    return num / den if den else np.nan


def pct(v):
    return np.nanpercentile(v, [2.5, 97.5])


TASKS = {"D0 有/無肺氣腫": (yD, labD), "嚴重 vs 陰性": (yS, labS),
         "輕微 vs 陰性": (np.where(sev == "輕微", 1.0, np.where(sev == "陰性", 0.0, np.nan)), None),
         "未寫程度 vs 陰性": (np.where(sev == "未寫程度", 1.0, np.where(sev == "陰性", 0.0, np.nan)), None)}
MODELS = ["s5"] + NAMES + list(FUS)
BASED = {"s5": "s5（opt6 final 5 mm 18 類分數，現行）", "gbm_D0": "GBM 定量（D0 訓練）", "gbm_D0_age": "GBM 定量+年齡性別（D0 訓練）",
         "gbm_sev": "GBM 定量（嚴重 vs 陰性 訓練）", "T5b": "T5b（Part C 嚴重 head，5 mm OWL+18 類）",
         "F_D": "融合 s5+GBM_D0", "F_Da": "融合 s5+GBM_D0(含年齡性別)", "F_D_T5b": "融合 s5+GBM_D0+T5b",
         "F_S": "嚴重 head：s5+GBM_嚴重", "F_S2": "嚴重 head：s5+GBM_D0+GBM_嚴重", "F_S_T5b": "嚴重 head：s5+GBM_嚴重+T5b",
         "F_S2_T5b": "嚴重 head：s5+GBM_D0+GBM_嚴重+T5b", "simple_D0": "簡單 logistic 備援（s5+5 個定量特徵）"}
DISP = {k: (BASED[k[:-3]] + "［無 kernel/廠牌特徵］" if k.endswith("_nk") else BASED[k]) for k in MODELS}
BOOT = {}; WK = {}
rows = []


def evaluate(spl, smask, models):
    for tn, (y, _) in TASKS.items():
        m = smask & ~np.isnan(y); yy = y[m]; Wb = W[:, m]
        MA = Matched(yy, age[m], None, Wb); MS = Matched(yy, age[m], sexn[m], Wb)
        ref = {}
        for mo in models:
            s = SC[mo][m]
            a0 = auc_w(yy, s, np.ones((1, len(yy)), np.float32))[0]; ab = auc_w(yy, s, Wb)
            ma, mab = MA(s); msx, msb = MS(s)
            BOOT[(spl, tn, mo)] = (a0, ab, ma, mab, msx, msb); WK[(spl, tn, mo)] = within_auc(yy, s, kgv[m])
            if mo == "s5":
                ref = BOOT[(spl, tn, mo)]
            r = {"split": spl, "任務": tn, "模型": DISP[mo], "key": mo, "陽/陰": f"{int(yy.sum())}/{int((yy == 0).sum())}",
                 "AUROC": a0, "CI lo": pct(ab)[0], "CI hi": pct(ab)[1],
                 "Δ vs s5": a0 - ref[0], "Δ lo": pct(ab - ref[1])[0], "Δ hi": pct(ab - ref[1])[1],
                 "年齡配對 AUROC": ma, "年齡配對 CI lo": pct(mab)[0], "年齡配對 CI hi": pct(mab)[1],
                 "年齡配對 Δ vs s5": ma - ref[2], "年齡配對 Δ lo": pct(mab - ref[3])[0], "年齡配對 Δ hi": pct(mab - ref[3])[1],
                 "年齡+性別配對 AUROC": msx, "年齡+性別配對 Δ vs s5": msx - ref[4],
                 "年齡+性別配對 Δ lo": pct(msb - ref[5])[0], "年齡+性別配對 Δ hi": pct(msb - ref[5])[1],
                 "核內 AUROC": WK[(spl, tn, mo)], "核內 Δ vs s5": WK[(spl, tn, mo)] - WK[(spl, tn, "s5")]}
            rows.append(r)
        log(spl, tn, "pairs age", len(MA.pi), "age+sex", len(MS.pi))


evaluate("train 5-fold OOF", tr, MODELS)
evaluate("dev", dv, MODELS)
T = pd.DataFrame(rows)


def delta(spl, tn, a, b):
    A, Bb = BOOT[(spl, tn, a)], BOOT[(spl, tn, b)]
    return A[0] - Bb[0], pct(A[1] - Bb[1]), A[2] - Bb[2], pct(A[3] - Bb[3])


# ------------------------------------------------------------------ selection (train OOF only)
OO = "train 5-fold OOF"; TD = "D0 有/無肺氣腫"; TSV = "嚴重 vs 陰性"
sel = {}


def dl(spl, tn, a, b):
    d = delta(spl, tn, a, b)
    return {"ΔAUROC": float(d[0]), "CI": list(map(float, d[1])), "Δ年齡配對": float(d[2]), "年齡配對 CI": list(map(float, d[3])),
            "Δ核內": float(WK[(spl, tn, a)] - WK[(spl, tn, b)])}


def kernel_rule(tn, a, b):
    """keep the kgroup/manufacturer GBM columns only if they help OOF (Δ CI lo > 0) AND help within-kernel AUROC (not a shortcut)."""
    d = dl(OO, tn, a, b)
    return d["CI"][0] > 0 and d["Δ核內"] > 0, d


# kgroup/manufacturer GBM columns: deployed default WITHOUT them (robust agent + audit fix 5; ≈ same gain, no institutional
# shortcut, transportable).  The with-category variant is evaluated and reported as a comparison only.
keepD, sel["D0_kernel_rule (F_D − F_D_nk)"] = kernel_rule(TD, "F_D", "F_D_nk"); xD = "_nk"
a_D, a_Da = BOOT[(OO, TD, "F_D" + xD)], BOOT[(OO, TD, "F_Da" + xD)]
d0 = ("F_Da" + xD) if (a_Da[0] > a_D[0] and a_Da[2] > a_D[2]) else ("F_D" + xD)
sel["D0_age_rule (F_Da − F_D)"] = {**dl(OO, TD, "F_Da" + xD, "F_D" + xD), "chosen": d0}
sel["D0_T5b_rule (F_D_T5b − F_D)"] = dl(OO, TD, "F_D_T5b" + xD, "F_D" + xD)
if d0 == "F_D" + xD and sel["D0_T5b_rule (F_D_T5b − F_D)"]["CI"][0] > 0:
    d0 = "F_D_T5b" + xD
rule_d0 = d0
USER_D0 = "F_D_nk"            # user decision 2026-11-24: official D0 without age/sex (overrides the train-OOF age rule)
OLD_D0 = "F_Da_nk"            # previous official (age+sex), kept for comparison only
assert not any("age" in c for c in FUS[USER_D0][0])
d0 = USER_D0
sel["D0_age_rule (F_Da − F_D)"]["chosen_by_rule"] = rule_d0
sel["D0_age_rule (F_Da − F_D)"]["chosen"] = d0
sel["official_D0"] = d0
sel["official_D0_decision"] = ("chosen by user decision 2026-11-24: no age/sex input; F_D_nk = s5 + gbm_D0_nk; "
                               f"train-OOF rule pick {rule_d0} (uses age+sex) superseded, kept as models/emph5_official_with_agesex.joblib")
keepS, sel["sev_kernel_rule (F_S − F_S_nk)"] = kernel_rule(TSV, "F_S", "F_S_nk"); xS = "_nk"
sel["kernel_category_policy"] = "deployed = no kgroup/manufacturer columns (_nk); with-category = comparison only"
core = "F_S2" if BOOT[(OO, TSV, "F_S2" + xS)][0] > BOOT[(OO, TSV, "F_S" + xS)][0] else "F_S"
sel["sev_base"] = {"F_S": BOOT[(OO, TSV, "F_S" + xS)][0], "F_S2": BOOT[(OO, TSV, "F_S2" + xS)][0], "chosen_base": core + xS}
sel["sev_T5b_rule (+T5b − base)"] = dl(OO, TSV, core + "_T5b" + xS, core + xS)
sv = (core + "_T5b" + xS) if sel["sev_T5b_rule (+T5b − base)"]["CI"][0] > 0 else core + xS
sel["official_severe"] = sv
sel["severe_head_vs_D0_model_on_嚴重"] = dl(OO, TSV, sv, d0)
sel["kernel_vs_nokernel_all"] = {f"{spl} {tn} {a}−{a}_nk": dl(spl, tn, a, a + "_nk") for spl in (OO, "dev") for tn in (TD, TSV)
                                 for a in ("gbm_D0", "gbm_sev", "F_D", "F_S")}
sel["new_vs_old_official_D0 (F_D_nk − F_Da_nk)"] = {spl: dl(spl, TD, d0, OLD_D0) for spl in (OO, "dev")}
sel["dev_check (reported only)"] = {k: dl("dev", tn, a, b) for k, tn, a, b in (("D0 F_Da−F_D", TD, "F_Da" + xD, "F_D" + xD),
                                                                            ("D0 F_D_T5b−F_D", TD, "F_D_T5b" + xD, "F_D" + xD),
                                                                            ("嚴重 +T5b", TSV, core + "_T5b" + xS, core + xS))}
log("selection", json.dumps(sel, ensure_ascii=False, default=float))
# mask-QC sensitivity (audit fix 3): same models, flagged scans excluded from evaluation (models unchanged, trained on all)
alt = lambda k: k[:-3] if k.endswith("_nk") else k + "_nk"
qcm = list(dict.fromkeys(["s5", d0, alt(d0), OLD_D0, sv, alt(sv), "simple_D0"]))
n0 = len(rows)
evaluate("train OOF 排除 mask-QC", tr & ~QC, qcm)
evaluate("dev 排除 mask-QC", dv & ~QC, qcm)
TQ = pd.DataFrame(rows[n0:]); TQ.to_csv(FN + "/tables/eval_qc_excluded.csv", index=False)
T = pd.DataFrame(rows[:n0])
qc_sev = {s_: M.severity[QC & (M.split == s_).values].value_counts().to_dict() for s_ in ("train", "dev")}
T["官方"] = T.key.map({d0: "★ D0 官方（無年齡性別，11-24 使用者決定）", sv: "★ 嚴重 官方", OLD_D0: "舊 D0 官方（含年齡性別，11-24 停用）"}).fillna("")
T.to_csv(FN + "/tables/eval_all.csv", index=False)

# ------------------------------------------------------------------ final model assembly + inference-path check on dev
need = set(FUS[d0][0]) | set(FUS[sv][0])
model = {"name": "CT-RATE 肺氣腫 OFFICIAL 5 mm model (s5 + 5 mm lung-density quant)", "created": time.strftime("%Y-%m-%d %H:%M"),
         "kernel_levels": CP["kernel_levels"], "kgroup_levels": CP["kgroup_levels"], "manu_levels": CP["manu_levels"],
         "gbm": {h: CP["components"][h] for h in NAMES if h != "T5b" and h in need},
         "fusion": {k: FINAL_LR[k] for k in (d0, sv)}, "official": {"D0": d0, "severe": sv},
         "base_cols": BASE_COLS, "gbm_params": GBM_PARAMS, "sklearn": sklearn.__version__,
         "uses_age_sex": bool(any(CP["components"][h]["use_age"] for h in need if h in CP["components"] and h != "T5b")),
         "decision": sel["official_D0_decision"]}
assert not model["uses_age_sex"], "official model must not use age/sex (user decision 2026-11-24)"
if "T5b" in need:
    model["T5b"] = CP["components"]["T5b"]
model["simple"] = CP["components"]["simple_D0"]       # secondary artifact: simple logistic fallback (D0)
model["deployment_requirement"] = ("per-kernel young-normal calibration: every new scanner/kernel needs >= 20 young (<40 y) scans with a "
                                   "whole-normal report sentence -> e5_lib.calibrate_new_kernel(); uncalibrated kernels fall back to "
                                   "base -950 HU (LOKO: Bl56f uncalibrated -.010 vs s5, calibrated +.013). Mask-QC flagged scans "
                                   "(median HU > -500 or lung < 1 L / > 9.5 L) must be reviewed.")
joblib.dump(CP["components"]["simple_D0"], FN + "/models/emph5_simple_fallback.joblib", compress=3)
thf = CP["components"][FUS[d0][0][1]]["kernel_thresholds"]
json.dump(thf, open(FN + "/models/kernel_thresholds_final.json", "w"), ensure_ascii=False, indent=1)
joblib.dump(model, FN + "/models/emph5_official.joblib", compress=3)
# full model zoo (all candidate stackers + all base learners) for reproducibility
joblib.dump({"components": CP["components"], "stackers": FINAL_LR, "kernel_levels": CP["kernel_levels"],
             "kgroup_levels": CP["kgroup_levels"], "manu_levels": CP["manu_levels"]}, FN + "/models/emph5_all_candidates.joblib", compress=3)
Xb = pd.read_csv(B + "/work/features_5mm.csv.gz", index_col=0).reindex(ids)
z = np.load(FN + "/work/hist4.npz", allow_pickle=True)
Hd = Hist(z["hw"][dv], z["hs"][dv], z["hu"][dv], z["hsu"][dv])
mdl = joblib.load(FN + "/models/emph5_official.joblib")
res = predict(mdl, Xb[dv], Hd, M.kernel.to_numpy(object)[dv], M.manu.to_numpy(object)[dv], s5[dv],      # no age / sex passed
              extra={"T5b": FIN["T5b"][dv]} if "T5b" in need else None)
chk = {"D0": float(np.abs(res.official_D0.values - SC[d0][dv]).max()), "severe": float(np.abs(res.official_severe.values - SC[sv][dv]).max()),
       "simple": float(np.abs(res.fallback_simple_D0.values - SC["simple_D0"][dv]).max()),
       "qc_flag": int((res.mask_qc_flag.values != QC[dv]).sum())}
log("inference-path check max|diff| on dev", chk)
assert max(chk.values()) < 1e-9

# ------------------------------------------------------------------ score files
SCdf = pd.DataFrame({c: SC[c] for c in MODELS}, index=ids)
SCdf.insert(0, "mask_qc_flag", QC)
SCdf.insert(0, "official_severe", SC[sv]); SCdf.insert(0, "official_D0", SC[d0])
meta = M[["patient_id", "split", "fold", "emph_binary", "severity", "age", "sex", "kgroup"]]
pd.concat([meta, SCdf], axis=1)[tr].to_csv(FN + "/scores/emph5_scores_train_oof.csv", index_label="volume")
pd.concat([meta, SCdf], axis=1)[dv].to_csv(FN + "/scores/emph5_scores_dev.csv", index_label="volume")
S18n = S18.copy(); S18n["emphysema"] = SC[d0]
S18n[tr].to_csv(FN + "/scores/18class_with_emph_quant_train_oof.csv", index_label="volume", float_format="%.6f")
S18n[dv].to_csv(FN + "/scores/18class_with_emph_quant_dev.csv", index_label="volume", float_format="%.6f")

# ------------------------------------------------------------------ 18-class macro before / after
rows = []
for spl, smask in (("train 5-fold OOF", tr), ("dev", dv)):
    per_b = {"before": [], "after": []}; per = {"before": [], "after": []}
    for f in FINDINGS:
        y = L18[f].values.astype(float); m = smask & ~np.isnan(y)
        for tag, S in (("before", S18), ("after", S18n)):
            s = S[f].values[m]
            per[tag].append(auc_w(y[m], s, np.ones((1, m.sum()), np.float32))[0]); per_b[tag].append(auc_w(y[m], s, W[:, m]))
        rows.append({"split": spl, "疾病": ZH[f], "key": f, "n 陽": int(np.nansum(y[m])), "AUROC 原 s5": per["before"][-1],
                     "AUROC 新": per["after"][-1], "Δ": per["after"][-1] - per["before"][-1]})
    mb, ma = np.mean(per["before"]), np.mean(per["after"])
    bb, ba = np.mean(per_b["before"], 0), np.mean(per_b["after"], 0)
    rows.append({"split": spl, "疾病": "18 類 macro", "key": "macro", "n 陽": np.nan, "AUROC 原 s5": mb, "AUROC 新": ma, "Δ": ma - mb,
                 "原 CI": f"[{pct(bb)[0]:.4f}, {pct(bb)[1]:.4f}]", "新 CI": f"[{pct(ba)[0]:.4f}, {pct(ba)[1]:.4f}]",
                 "Δ CI": f"[{pct(ba - bb)[0]:+.4f}, {pct(ba - bb)[1]:+.4f}]"})
MAC = pd.DataFrame(rows)
MAC.to_csv(FN + "/tables/macro18_before_after.csv", index=False)
log("macro\n", MAC[MAC.key.isin(["macro", "emphysema"])].round(4).to_string())

# ------------------------------------------------------------------ tables / config
th = thf
pd.DataFrame({"kgroup": CP["kgroup_levels"], "young_normal_n_train": [th["n_ref"][k] for k in CP["kgroup_levels"]],
              "T_k_raw": [th["T_raw"][k] for k in CP["kgroup_levels"]], "T_k_smoothed": [th["T_sm"][k] for k in CP["kgroup_levels"]],
              "p15_shift_raw": [th["p15_shift"][k] for k in CP["kgroup_levels"]],
              "p15_shift_smoothed": [th["p15e_shift"][k] for k in CP["kgroup_levels"]]}).to_csv(FN + "/models/kernel_thresholds_final.csv", index=False)
pd.DataFrame([{"stacker": k, **v} for k, v in FINAL_LR.items()]).to_csv(FN + "/tables/stacker_coefficients.csv", index=False)
json.dump(sel, open(FN + "/tables/selection.json", "w"), ensure_ascii=False, indent=1, default=float)
head = T[T.key.isin(["s5", d0, sv, alt(d0), alt(sv), OLD_D0])][["split", "任務", "key", "陽/陰", "AUROC", "CI lo", "CI hi", "Δ vs s5", "Δ lo", "Δ hi", "年齡配對 AUROC",
                                       "年齡配對 Δ vs s5", "年齡+性別配對 AUROC", "年齡+性別配對 Δ vs s5"]]
cfg = {"task": "CT-RATE 肺氣腫 OFFICIAL 5 mm model = s5 (opt6 final 5 mm 18-class score) + 5 mm lung-density quant",
       "five_mm_only": "images all5mm vol5 (5 mm boxcar) + 5 mm lung masks; lineage asserted per row (z spacing 5.0, dirs); no thin product read",
       "inputs": {"features": B + "/work/features_5mm.csv.gz (label-free columns only)", "hist": B + "/work/hist/<id>.npz",
                  "meta_labels": B + "/work/meta.csv", "s5": OPT6, "labels": O + "/labels_disease18.csv",
                  "severity": O + "/emphysema_severity/emphysema_severity_labels.csv", "folds": O + "/split.csv",
                  "T5b_features": E5 + "/C_owl/work/owl5_Z.npy",
                  "hist_regions": "whole, s_whole, upper, s_upper"},
       "fold_safety": "kernel thresholds / Perc15 shifts refit on young(<40y) 整體正常句 negatives of the fitting rows in every outer + "
                      "inner fold and the final fit; GBM hyper-params fixed (B_quant); stacker trained on nested inner-OOF base scores",
       "kernel_group_rule": "kgroup = kernel string if >=100 train scans else 其他 (levels frozen from train). Per-kernel young-normal "
                            "threshold / Perc15 shift fitted only if the kgroup has >=20 young(<40 y) 整體正常句 negatives in the fitting rows; "
                            "kgroup 其他 (pooled minority kernels) ALWAYS uses base -950 HU and no Perc15 shift (fold n<20, all-train n=21 - "
                            "fixed so OOF and final model agree); unseen kernels at inference -> 其他",
       "neg_type_source": "final/work/neg_type.csv rebuilt by e5_negtype.py from labels_disease18_status.csv + full_v6 quotes "
                          "(em_build.py L139 logic); emphysema_analysis/work/master.pkl NOT read (agreement with B meta 100%)",
       "mask_qc": {"rule": "whole-lung median HU > -500 or lung volume < 1 L or > 9.5 L (audit fix 3)",
                   "n": {"train": int((QC & tr).sum()), "dev": int((QC & dv).sum())}, "by_severity": qc_sev,
                   "handling": "kept in training and scoring (no label information used); output column mask_qc_flag; "
                               "evaluation repeated with flagged scans excluded (tables/eval_qc_excluded.csv); at deployment flagged "
                               "scans should be reviewed / mask re-run, their quant part is unreliable"},
       "deployment_requirement": model["deployment_requirement"],
       "kernel_threshold_artifact": FN + "/models/kernel_thresholds_final.{csv,json} (full-train refit; p_ref + pooled medians included)",
       "added_feature": "upper_laa950_ec (upper-lobe σ1 mm smoothed LAA with the smoothed per-kernel threshold; robust agent)",
       "secondary_artifact_simple_fallback": {"path": FN + "/models/emph5_simple_fallback.joblib (also inside emph5_official.joblib['simple'])",
                                              "features": SIMPLE_FEATS + ["logit_s5"]},
       "feature_selection": "none; fixed B_quant label-free feature list; dev permutation importance (gbm_importance_dev.csv) never used",
       "kernel_manufacturer_features": {"rule": "kgroup/manufacturer GBM columns kept only if OOF ΔAUROC CI lo > 0 AND within-kernel AUROC improves",
                                        "D0_keep": bool(keepD), "severe_keep": bool(keepS)},
       "gbm_params": GBM_PARAMS, "stacker": "LogisticRegression(C=1)", "selection": sel,
       "official": {"D0": d0, "D0_inputs": FUS[d0][0], "severe": sv, "severe_inputs": FUS[sv][0], "uses_age_sex": False,
                    "decision": sel["official_D0_decision"], "previous_official_D0": OLD_D0,
                    "previous_official_model": FN + "/models/emph5_official_with_agesex.joblib",
                    "previous_outputs_archive": FN + "/archive_F_Da_nk_with_agesex_20261124/"},
       "n": {"train": int(tr.sum()), "dev": int(dv.sum()), "train_D0_pos_neg": [int(np.nansum(yD[tr])), int((yD[tr] == 0).sum())]},
       "headline": head.to_dict("records"),
       "macro18": MAC[MAC.key == "macro"].to_dict("records"),
       "models": {"official": FN + "/models/emph5_official.joblib", "all_candidates": FN + "/models/emph5_all_candidates.joblib"},
       "inference": "src/e5_lib.py predict(model, base_features, Hist(hw, hs, hu, hsu), kernel, manufacturer, s5[, extra]) - official model needs NO age/sex",
       "inference_check_dev_maxabs": chk, "test_locked_opened": False, "official_valid_opened": False,
       "sklearn": sklearn.__version__, "minutes_stage2": (time.time() - t00) / 60}
json.dump(cfg, open(FN + "/final_config.json", "w"), ensure_ascii=False, indent=1, default=float)
pd.set_option("display.width", 250)
log("headline\n", T[T.key.isin(["s5", d0, sv, alt(d0), alt(sv), OLD_D0, "gbm_D0", "gbm_D0_nk", "gbm_sev", "gbm_sev_nk", "simple_D0"])][["split", "任務", "key", "AUROC", "CI lo", "CI hi", "Δ vs s5", "Δ lo", "Δ hi", "年齡配對 AUROC", "年齡配對 Δ vs s5",
                     "年齡配對 Δ lo", "年齡配對 Δ hi", "年齡+性別配對 Δ vs s5", "年齡+性別配對 Δ lo", "年齡+性別配對 Δ hi"]].round(4).to_string())
log("done")
