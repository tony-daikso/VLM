#!/usr/bin/env python3
"""Lung-nodule deep dive: zero-shot HoloCT-8B vs pure-5 mm RADAR refs on CT-RATE dev (2,384, simulated 5 mm). CPU only.
Patient bootstrap 1000 (seed 0, at_common.boot_counts); age-matched AUROC = atel5_pure.py AgeM (|age diff| <= 2 y, ties 0.5).
Reads only holoct_eval dev files; test_locked / official valid never read. No thin-slice-derived model is read."""
import os, sys
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
H = O + "/holoct_eval"
OUT = H + "/results_nodule"
sys.path.insert(0, O + "/atelectasis_analysis/src")
from at_common import auroc, boot_counts  # noqa: E402

NB, SEED = 1000, 0
os.makedirs(OUT, exist_ok=True)


class AgeM:  # verbatim from redo5mm/atelectasis/src/atel5_pure.py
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


# ---------------------------------------------------------------- data
L = pd.read_csv(H + "/data_dev5mm/dev_labels.csv")
ids = [l.strip() for l in open(H + "/ids_dev.txt") if l.strip()]
assert len(L) == 2384 and set(L.case_id) == set(ids)
assert all(c.startswith("train_") for c in L.case_id), "dev must come from official train only"
L = L.set_index("case_id")
vols = L.index.values

S = pd.read_csv(H + "/holoct_scores/scores_all.csv")
S = S[S.disease == "lung_nodule"].pivot(index="case_id", columns="template", values="score").reindex(vols)
assert S.notna().all().all()
R = pd.read_csv(H + "/ref_radar5mm/ref_scores.csv").set_index("volume").reindex(vols)
OP = pd.read_csv(H + "/ref_radar5mm/ref_opt6_final_5mm.csv").set_index("volume").reindex(vols)
LR = pd.read_csv(H + "/ref_radar_probe/out/lr_full/dev_scores.csv").set_index("volume").reindex(vols)

MODELS = {
    "HoloCT holo_binary": S["holo_binary"].values,
    "HoloCT ask_yn": S["ask_yn"].values,
    "HoloCT mean": S[["holo_binary", "ask_yn"]].mean(1).values,
    "R4-5mm R4_B (P確定)": R["R4_B"].values,
    "R4-5mm R4_A (P任何)": R["R4_A"].values,
    "opt6-final-5mm": OP["lung_nodule"].values,
    "RADAR_LR": LR["lung_nodule"].values,
}
for k, v in MODELS.items():
    assert np.isfinite(v).all(), k

cls = L.nod_cls_v3.values
neg_t = L.nod_neg_type.fillna("").values
deny = L.nod_absent_deny_nodule.astype(bool).values
dva = L.nod_y_dva_v3.values.astype(float)
mm = L.nod_largest_mm.values.astype(float)
age = L.age.values.astype(float)
pid = L.patient_id.values
v6 = L.lung_nodule.values.astype(float)
NaN = np.nan

absent = (cls == 0) & (neg_t == "absent")
assert (absent == (dva == 0)).all()
TASKS = [
    ("T1", "確定 vs absent（nod_y_dva_v3）", dva),
    ("T2", "確定 vs absent_deny_nodule", np.where(cls == 2, 1, np.where(deny & (cls == 0), 0, NaN))),
    ("T3", "確定 vs 全部陰性", np.where(cls == 2, 1, np.where(cls == 0, 0, NaN))),
    ("T4", "(確定+可能) vs 陰性", np.where(np.isin(cls, [1, 2]), 1, np.where(cls == 0, 0, NaN))),
    ("T5", "v6 二元 lung_nodule", v6),
]
assert (deny <= absent).all()

W = boot_counts(pid, NB, SEED).astype(float)  # [NB, n]


def ci(a):
    return np.nanpercentile(a, [2.5, 97.5])


def eval_auc(y, s):
    am = AgeM(y, s, age)
    pt, pa = auroc(y, s), am()
    bt = np.array([auroc(y, s, w) for w in W]); ba = np.array([am(w) for w in W])
    return pt, bt, pa, ba, len(am.idx)


# ---------------------------------------------------------------- 1 + 4: T1-T5 and paired delta
rows, boots = [], {}
for tk, tn, y in TASKS:
    for mk, s in MODELS.items():
        pt, bt, pa, ba, nage = eval_auc(y, s)
        boots[(tk, mk)] = (bt, ba)
        lo, hi = ci(bt); alo, ahi = ci(ba)
        rows.append(dict(task=tk, task_name=tn, model=mk, n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()),
                         auroc=pt, lo=lo, hi=hi, age_matched=pa, am_lo=alo, am_hi=ahi, n_age=nage))
        print(tk, mk, f"{pt:.4f} [{lo:.3f},{hi:.3f}] age {pa:.4f}", flush=True)
T = pd.DataFrame(rows); T.to_csv(OUT + "/auroc_T1_T5.csv", index=False)

drows = []
for tk, tn, y in TASKS:
    for a in ("HoloCT mean", "HoloCT holo_binary", "HoloCT ask_yn"):
        for b in ("R4-5mm R4_B (P確定)",):
            for kind, j in (("AUROC", 0), ("age-matched", 1)):
                pa_ = T[(T.task == tk) & (T.model == a)].iloc[0]; pb_ = T[(T.task == tk) & (T.model == b)].iloc[0]
                col = "auroc" if j == 0 else "age_matched"
                d = pa_[col] - pb_[col]
                bd = boots[(tk, a)][j] - boots[(tk, b)][j]
                lo, hi = ci(bd)
                p2 = min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))
                drows.append(dict(task=tk, a=a, b=b, metric=kind, delta=d, lo=lo, hi=hi, p_boot_2sided=p2))
D = pd.DataFrame(drows); D.to_csv(OUT + "/delta_vs_R4B.csv", index=False)

# ---------------------------------------------------------------- 2: size bins vs absent negatives
BINS = [
    ("確定 5–<8 mm", (cls == 2) & (mm >= 5) & (mm < 8)),
    ("確定 8–<10 mm", (cls == 2) & (mm >= 8) & (mm < 10)),
    ("確定 10–<20 mm", (cls == 2) & (mm >= 10) & (mm < 20)),
    ("確定 ≥20 mm", (cls == 2) & (mm >= 20)),
    ("確定 未寫大小", (cls == 2) & np.isnan(mm)),
    ("可能 全部", cls == 1),
    ("可能 有寫大小（<5 mm）", (cls == 1) & ~np.isnan(mm)),
    ("可能 未寫大小", (cls == 1) & np.isnan(mm)),
]
assert sum(m.sum() for m, in [(b[1],) for b in BINS[:5]]) == (cls == 2).sum()
brows = []
for bn, m in BINS:
    y = np.where(m, 1, np.where(absent, 0, NaN))
    for mk, s in MODELS.items():
        pt, bt, pa, ba, nage = eval_auc(y, s)
        lo, hi = ci(bt); alo, ahi = ci(ba)
        brows.append(dict(bin=bn, model=mk, n_pos=int(m.sum()), n_neg=int(absent.sum()), auroc=pt, lo=lo, hi=hi,
                          age_matched=pa, am_lo=alo, am_hi=ahi, mean_age_pos=float(np.nanmean(age[m]))))
    print("bin", bn, int(m.sum()), flush=True)
B = pd.DataFrame(brows); B.to_csv(OUT + "/size_bins_vs_absent.csv", index=False)


# ---------------------------------------------------------------- 3: operating points on T1
def opts(y, s, w=None):
    ok = ~np.isnan(y)
    y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else w[ok]
    o = np.argsort(-s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    # thresholds at unique score values: predict positive if score >= t
    _, first = np.unique(-s, return_index=True)
    last = np.r_[first[1:], len(s)] - 1
    tp = np.cumsum(w * y)[last]; fp = np.cumsum(w * (1 - y))[last]
    P, N = (w * y).sum(), (w * (1 - y)).sum()
    tpr = np.r_[0.0, tp / P]; fpr = np.r_[0.0, fp / N]
    out = {}
    for sp in (0.80, 0.90):
        out[f"sens@spec{sp:.2f}"] = tpr[fpr <= 1 - sp + 1e-12].max()
    out["spec@sens0.90"] = (1 - fpr[tpr >= 0.90 - 1e-12]).max()
    return out


y1 = dva
orows = []
for mk, s in MODELS.items():
    pt = opts(y1, s)
    bs = [opts(y1, s, w) for w in W]
    r = dict(model=mk)
    for k, v in pt.items():
        lo, hi = ci(np.array([b[k] for b in bs]))
        r[k] = v; r[k + "_lo"] = lo; r[k + "_hi"] = hi
    orows.append(r)
OPT = pd.DataFrame(orows); OPT.to_csv(OUT + "/operating_points_T1.csv", index=False)

# ---------------------------------------------------------------- 5: qualitative (labels + metadata only)
hm = MODELS["HoloCT mean"]
rk = lambda s: pd.Series(s).rank(pct=True).values  # percentile within all 2384 dev
Q = pd.DataFrame({"case_id": vols, "age": age, "sex": L.sex.values, "nod_cls_v3_zh": L.nod_cls_v3_zh.values,
                  "nod_subtype_v3": L.nod_subtype_v3.values, "nod_largest_mm": mm, "nod_neg_type": neg_t,
                  "absent_deny_nodule": deny, "holo_mean": hm, "holo_binary": MODELS["HoloCT holo_binary"],
                  "ask_yn": MODELS["HoloCT ask_yn"], "holo_mean_pctile": rk(hm),
                  "R4_B": MODELS["R4-5mm R4_B (P確定)"], "R4_B_pctile": rk(MODELS["R4-5mm R4_B (P確定)"])})
for c in [c for c in L.columns if c.startswith("status_")]:
    pass
fn = Q[cls == 2].sort_values("holo_mean").head(10).assign(kind="確定_HoloCT最低")
fp = Q[absent].sort_values("holo_mean", ascending=False).head(10).assign(kind="absent_HoloCT最高")
# a few co-finding statuses (report-derived labels) to explain errors
co = ["status_lung_opacity", "status_emphysema", "status_atelectasis", "status_pulmonary_fibrotic_sequela",
      "status_consolidation", "status_bronchiectasis", "status_lymphadenopathy", "status_pleural_effusion"]
co = [c for c in co if c in L.columns]
QQ = pd.concat([fn, fp])
QQ = QQ.join(L[co], on="case_id")
QQ.to_csv(OUT + "/qualitative_top10.csv", index=False)
# group context
ctx = dict(age_pos=float(np.nanmean(age[cls == 2])), age_absent=float(np.nanmean(age[absent])),
           age_all=float(np.nanmean(age)), mm_pos_median=float(np.nanmedian(mm[cls == 2])))
co_rates = {c: dict(fn10=float((fn.join(L[[c]], on="case_id")[c] == "present").mean()),
                    fp10=float((fp.join(L[[c]], on="case_id")[c] == "present").mean()),
                    pos_all=float((L[c].values[cls == 2] == "present").mean()),
                    absent_all=float((L[c].values[absent] == "present").mean())) for c in co}
pd.DataFrame(co_rates).T.to_csv(OUT + "/qualitative_cofinding_rates.csv")
# correlation of HoloCT with age within absent / 確定
from scipy.stats import spearmanr  # noqa: E402
cor = {k: dict(absent=spearmanr(s[absent], age[absent])[0], pos=spearmanr(s[cls == 2], age[cls == 2])[0],
               all=spearmanr(s, age)[0]) for k, s in MODELS.items()}
pd.DataFrame(cor).T.to_csv(OUT + "/score_age_spearman.csv")
pd.Series(ctx).to_csv(OUT + "/qualitative_context.csv")
# template agreement
print("spearman holo_binary vs ask_yn:", spearmanr(MODELS["HoloCT holo_binary"], MODELS["HoloCT ask_yn"])[0])
print("spearman holo_mean vs R4_B:", spearmanr(hm, MODELS["R4-5mm R4_B (P確定)"])[0])
print("score stats:\n", pd.DataFrame({k: MODELS[k] for k in list(MODELS)[:3]}).describe())
print("DONE")
