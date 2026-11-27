#!/usr/bin/env python3
"""Cross-resolution check (user-requested, 2026-11-27): zero-shot HoloCT-8B lung nodule on ORIGINAL THIN CT-RATE input vs the
existing simulated-5 mm run, same 2,384 dev cases, same labels, same statistics as results_nodule/src/nodule_deep.py
(patient bootstrap 1000 seed 0 via at_common.boot_counts, AgeM |age diff| <= 2 y, ties 0.5).  PAIRED delta thin - 5mm on the
SAME bootstrap weight rows.  CPU only.  Reads only holoct_eval dev files; test_locked / official valid never read.
Thin numbers are for this comparison only (thin input is not the project standard)."""
import os, sys
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
H = O + "/holoct_eval"
X = H + "/thin_xres"
OUT = X + "/results"
sys.path.insert(0, O + "/atelectasis_analysis/src")
from at_common import auroc, boot_counts  # noqa: E402

NB, SEED = 1000, 0
os.makedirs(OUT, exist_ok=True)


class AgeM:  # verbatim from nodule_deep.py (= redo5mm/atelectasis/src/atel5_pure.py)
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


L = pd.read_csv(H + "/data_dev5mm/dev_labels.csv")
ids = [l.strip() for l in open(H + "/ids_dev.txt") if l.strip()]
assert len(L) == 2384 and set(L.case_id) == set(ids)
assert all(c.startswith("train_") for c in L.case_id)
L = L.set_index("case_id")
vols = L.index.values


def load(path):
    S = pd.read_csv(path)
    S = S[S.disease == "lung_nodule"].pivot(index="case_id", columns="template", values="score").reindex(vols)
    assert S.notna().all().all(), path
    return S


S5 = load(H + "/holoct_scores/scores_all.csv")
ST = load(X + "/scores/scores_all.csv")
MODELS = {
    "5mm holo_binary": S5["holo_binary"].values, "5mm ask_yn": S5["ask_yn"].values,
    "5mm mean": S5[["holo_binary", "ask_yn"]].mean(axis=1).values,
    "thin holo_binary": ST["holo_binary"].values, "thin ask_yn": ST["ask_yn"].values,
    "thin mean": ST[["holo_binary", "ask_yn"]].mean(axis=1).values,
}
cls = L.nod_cls_v3.values
neg_t = L.nod_neg_type.fillna("").values
deny = L.nod_absent_deny_nodule.astype(bool).values
dva = L.nod_y_dva_v3.values.astype(float)
mm = L.nod_largest_mm.values.astype(float)
age = L.age.values.astype(float)
pid = L.patient_id.values
NaN = np.nan
absent = (cls == 0) & (neg_t == "absent")
assert (absent == (dva == 0)).all()
TASKS = [
    ("T1", "確定 vs absent", dva),
    ("T2", "確定 vs absent_deny_nodule", np.where(cls == 2, 1, np.where(deny & (cls == 0), 0, NaN))),
    ("T3", "確定 vs 全部陰性", np.where(cls == 2, 1, np.where(cls == 0, 0, NaN))),
    ("T4", "(確定+可能) vs 陰性", np.where(np.isin(cls, [1, 2]), 1, np.where(cls == 0, 0, NaN))),
]
W = boot_counts(pid, NB, SEED).astype(float)


def ci(a):
    return np.nanpercentile(a, [2.5, 97.5])


def eval_auc(y, s):
    am = AgeM(y, s, age)
    return auroc(y, s), np.array([auroc(y, s, w) for w in W]), am(), np.array([am(w) for w in W])


def p2(bd):
    return min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))


# ---- reproduction check: 5mm numbers must equal results_nodule/auroc_T1_T5.csv
ref = pd.read_csv(H + "/results_nodule/auroc_T1_T5.csv")
rows, boots = [], {}
for tk, tn, y in TASKS:
    for mk, s in MODELS.items():
        pt, bt, pa, ba = eval_auc(y, s)
        boots[(tk, mk)] = (bt, ba)
        lo, hi = ci(bt); alo, ahi = ci(ba)
        rows.append(dict(task=tk, task_name=tn, model=mk, n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()),
                         auroc=pt, lo=lo, hi=hi, age_matched=pa, am_lo=alo, am_hi=ahi))
        print(tk, mk, f"{pt:.4f} [{lo:.3f},{hi:.3f}] age {pa:.4f}", flush=True)
T = pd.DataFrame(rows); T.to_csv(OUT + "/auroc_T1_T4_thin_vs_5mm.csv", index=False)
for tk, *_ in TASKS:
    for a, b in (("5mm mean", "HoloCT mean"), ("5mm holo_binary", "HoloCT holo_binary"), ("5mm ask_yn", "HoloCT ask_yn")):
        x = T[(T.task == tk) & (T.model == a)].iloc[0]; r = ref[(ref.task == tk) & (ref.model == b)].iloc[0]
        for c in ("auroc", "lo", "hi", "age_matched", "am_lo", "am_hi"):
            assert abs(x[c] - r[c]) < 1e-9, (tk, a, c, x[c], r[c])
print("5mm reproduction vs results_nodule: exact", flush=True)

drows = []
for tk, tn, y in TASKS:
    for v in ("mean", "holo_binary", "ask_yn"):
        a, b = "thin " + v, "5mm " + v
        for kind, j, col in (("AUROC", 0, "auroc"), ("age-matched", 1, "age_matched")):
            d = T[(T.task == tk) & (T.model == a)].iloc[0][col] - T[(T.task == tk) & (T.model == b)].iloc[0][col]
            bd = boots[(tk, a)][j] - boots[(tk, b)][j]
            lo, hi = ci(bd)
            drows.append(dict(task=tk, variant=v, metric=kind, delta_thin_minus_5mm=d, lo=lo, hi=hi, p_boot_2sided=p2(bd)))
D = pd.DataFrame(drows); D.to_csv(OUT + "/paired_delta_thin_minus_5mm.csv", index=False)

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
brows = []
for bn, m in BINS:
    y = np.where(m, 1, np.where(absent, 0, NaN))
    res = {}
    for v in ("5mm mean", "thin mean"):
        res[v] = eval_auc(y, MODELS[v])
    (p5, b5, a5, ba5), (pt_, bt_, at_, bat) = res["5mm mean"], res["thin mean"]
    bd, bda = bt_ - b5, bat - ba5
    brows.append(dict(bin=bn, n_pos=int(m.sum()), n_neg=int(absent.sum()),
                      auroc_5mm=p5, lo_5mm=ci(b5)[0], hi_5mm=ci(b5)[1], am_5mm=a5,
                      auroc_thin=pt_, lo_thin=ci(bt_)[0], hi_thin=ci(bt_)[1], am_thin=at_,
                      delta=pt_ - p5, d_lo=ci(bd)[0], d_hi=ci(bd)[1], d_p=p2(bd),
                      delta_am=at_ - a5, dam_lo=ci(bda)[0], dam_hi=ci(bda)[1], dam_p=p2(bda)))
    print("bin", bn, int(m.sum()), flush=True)
pd.DataFrame(brows).to_csv(OUT + "/size_bins_thin_vs_5mm.csv", index=False)

# ---- top misses: how do they change
h5, ht = MODELS["5mm mean"], MODELS["thin mean"]
rk = lambda s: pd.Series(s).rank(pct=True).values
Q = pd.DataFrame({"case_id": vols, "age": age, "sex": L.sex.values, "nod_cls_v3_zh": L.nod_cls_v3_zh.values,
                  "nod_largest_mm": mm, "absent_deny_nodule": deny, "holo5_mean": h5, "holo5_pctile": rk(h5),
                  "thin_mean": ht, "thin_pctile": rk(ht)})
co = ["status_lung_opacity", "status_consolidation", "status_pulmonary_fibrotic_sequela", "status_emphysema",
      "status_atelectasis", "status_pleural_effusion"]
co = [c for c in co if c in L.columns]
Q = Q.join(L[co], on="case_id")
pos, neg = Q[cls == 2], Q[absent]
fn5, fnT = pos.sort_values("holo5_mean").head(10), pos.sort_values("thin_mean").head(10)
fp5, fpT = neg.sort_values("holo5_mean", ascending=False).head(10), neg.sort_values("thin_mean", ascending=False).head(10)
pd.concat([fn5.assign(kind="確定_5mm最低10"), fnT.assign(kind="確定_thin最低10"),
           fp5.assign(kind="absent_5mm最高10"), fpT.assign(kind="absent_thin最高10")]).to_csv(OUT + "/top_misses_thin_vs_5mm.csv", index=False)
ov = {}
for k in (10, 20, 50):
    ov[f"FN overlap top{k}"] = len(set(pos.nsmallest(k, "holo5_mean").case_id) & set(pos.nsmallest(k, "thin_mean").case_id))
    ov[f"FP overlap top{k}"] = len(set(neg.nlargest(k, "holo5_mean").case_id) & set(neg.nlargest(k, "thin_mean").case_id))
from scipy.stats import spearmanr  # noqa: E402
ov["spearman thin vs 5mm mean (all)"] = spearmanr(h5, ht)[0]
ov["spearman thin holo_binary vs ask_yn"] = spearmanr(MODELS["thin holo_binary"], MODELS["thin ask_yn"])[0]
ov["median score 5mm"] = float(np.median(h5)); ov["median score thin"] = float(np.median(ht))
ov["mean thin-5mm (確定)"] = float((ht - h5)[cls == 2].mean()); ov["mean thin-5mm (absent)"] = float((ht - h5)[absent].mean())
ov["mean thin-5mm (可能)"] = float((ht - h5)[cls == 1].mean())
pd.Series(ov).to_csv(OUT + "/top_miss_overlap.csv")
print(pd.Series(ov).to_string())

# ---- subgroup: native in-plane pixel < 0.6 mm (the 5 mm files had an extra 2x2 in-plane bin there; thin input did not)
qc = pd.read_csv(H + "/logs/convert_qc.csv").set_index("case_id").reindex(vols)
px = qc.raw_zooms.str.split("x").str[0].astype(float).values
srows = []
for gname, g in (("native px < 0.6 mm (5mm file 2x2-binned)", px < 0.6), ("native px >= 0.6 mm", px >= 0.6)):
    for tk, tn, y in (TASKS[0], TASKS[3]):
        yy = np.where(g, y, NaN)
        b5 = np.array([auroc(yy, h5, w) for w in W]); bt = np.array([auroc(yy, ht, w) for w in W])
        srows.append(dict(group=gname, n_cases=int(g.sum()), task=tk, n_pos=int((yy == 1).sum()), n_neg=int((yy == 0).sum()),
                          auroc_5mm=auroc(yy, h5), auroc_thin=auroc(yy, ht), delta=auroc(yy, ht) - auroc(yy, h5),
                          d_lo=ci(bt - b5)[0], d_hi=ci(bt - b5)[1], d_p=p2(bt - b5)))
pd.DataFrame(srows).to_csv(OUT + "/subgroup_inplane_bin.csv", index=False)
print(pd.DataFrame(srows).to_string())
print("DONE")
