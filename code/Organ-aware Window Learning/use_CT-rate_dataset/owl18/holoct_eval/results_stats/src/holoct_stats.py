#!/usr/bin/env python3
"""HoloCT-8B zero-shot vs our models on CT-RATE dev (2,384, simulated 5 mm). CPU only.
1 paired patient-level bootstrap (B=2000, one shared resample) of dAUROC, two-sided p, Holm over 18 per comparison; macro.
2 age-matched AUROC (AgeM, +-2 y, ties 0.5; definition of redo5mm/atelectasis/src/atel5_pure.py) with CI, per disease + macro.
3 exploratory late fusion: fixed 50/50 rank average HoloCT + opt6 (no weights fit on dev).
Reads dev only. test_locked / official valid never read.  Writes only under holoct_eval/results_stats/."""
import sys, time
import numpy as np, pandas as pd
from scipy.stats import rankdata

H = "/media/daikso/Tony/CT-rate/owl18/holoct_eval"
OUT = H + "/results_stats"
O = "/media/daikso/Tony/CT-rate/owl18"
sys.path.insert(0, O + "/atelectasis_analysis/src")
from at_common import auroc as auroc_ref, boot_counts, matched_auc, FINDINGS, ZH  # noqa: E402

B, SEED, TOL = 2000, 20261123, 2
t0 = time.time()
LOGF = open(OUT + "/run.log", "w")


def log(*a):
    m = f"[{time.time() - t0:7.1f}s] " + " ".join(map(str, a)); print(m, flush=True); LOGF.write(m + "\n"); LOGF.flush()


# ------------------------------------------------------------------ data
ids = open(H + "/ids_dev.txt").read().split()
assert len(ids) == 2384 and len(set(ids)) == 2384
sp = pd.read_csv(O + "/split.csv").set_index("volume").loc[ids]
assert (sp.split == "dev").all(), "non-dev case in ids_dev"
age = sp.age.values.astype(float); assert not np.isnan(age).any()
pid = np.array([c.rsplit("_", 2)[0] for c in ids]); assert (pid == sp.patient_id.values).all()
L = pd.read_csv(O + "/labels_disease18_v6_1.csv").set_index("volume").loc[ids]
Y = L[FINDINGS].values.astype(float)  # blank = uncertain -> NaN, masked per disease

sc = pd.read_csv(H + "/holoct_scores/scores_all.csv", usecols=["case_id", "template", "disease", "score"])
assert sc.score.notna().all() and set(sc.case_id) == set(ids)
piv = sc.pivot_table(index="case_id", columns=["template", "disease"], values="score", aggfunc="first")
hb = piv["holo_binary"].loc[ids, FINDINGS].values; hy = piv["ask_yn"].loc[ids, FINDINGS].values
assert not np.isnan(hb).any() and not np.isnan(hy).any()


def ref(path, ln_col=None):
    d = pd.read_csv(H + "/" + path); d = d.rename(columns={d.columns[0]: "case_id"}).set_index("case_id").loc[ids]
    if ln_col:
        d["lung_nodule"] = d[ln_col]
    v = d[FINDINGS].values.astype(float); assert not np.isnan(v).any(); return v


M = {"HoloCT": (hb + hy) / 2, "HoloCT_bin": hb,
     "RADAR_LR": ref("ref_radar_probe/out/lr_full/dev_scores.csv"),
     "RADAR-5mm": ref("ref_radar5mm/ref_scores.csv", ln_col="R4_A"),
     "opt6": ref("ref_radar5mm/ref_opt6_final_5mm.csv")}


def rank01(x):
    return np.column_stack([rankdata(x[:, j]) / len(x) for j in range(x.shape[1])])


M["Fusion(HoloCT+opt6)"] = 0.5 * rank01(M["HoloCT"]) + 0.5 * rank01(M["opt6"])
M["Fusion(HoloCT_bin+opt6)"] = 0.5 * rank01(M["HoloCT_bin"]) + 0.5 * rank01(M["opt6"])
NAMES = list(M)
log("data ok", {k: v.shape for k, v in M.items()})

W = boot_counts(pid, B, SEED).astype(np.float64)  # [B, n], one shared patient resample for all models
log("boot", W.shape, "patients", len(np.unique(pid)))


# ------------------------------------------------------------------ vectorised metrics over bootstrap rows
def auroc_W(y, s, Wm):
    ok = ~np.isnan(y); y, s, Wm = y[ok], s[ok], Wm[:, ok]
    o = np.argsort(s, kind="mergesort"); s, y, Wm = s[o], y[o], Wm[:, o]
    st = np.r_[0, np.where(np.diff(s) != 0)[0] + 1]
    ng = np.add.reduceat(Wm * (1 - y), st, axis=1); pg = np.add.reduceat(Wm * y, st, axis=1)
    below = np.cumsum(ng, 1) - ng + .5 * ng
    den = pg.sum(1) * ng.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (pg * below).sum(1) / den, np.nan)


def agem_W(y, s, a, Wm, tol=TOL):
    ok = ~np.isnan(y); y, s, a, Wm = y[ok], s[ok], a[ok].astype(int), Wm[:, ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = np.zeros(len(Wm)); den = np.zeros(len(Wm))
    for g in np.unique(a[pos]):
        p = pos[a[pos] == g]; n = neg[np.abs(a[neg] - g) <= tol]
        if not len(n):
            continue
        n = n[np.argsort(s[n], kind="mergesort")]; sn = s[n]
        lo, hi = np.searchsorted(sn, s[p], "left"), np.searchsorted(sn, s[p], "right")
        cw = np.concatenate([np.zeros((len(Wm), 1)), np.cumsum(Wm[:, n], 1)], 1); wp = Wm[:, p]
        num += (wp * (cw[:, lo] + .5 * (cw[:, hi] - cw[:, lo]))).sum(1); den += wp.sum(1) * cw[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


# self-check against project reference implementations
one = np.ones((1, len(ids)))
for j in (0, 9, 17):
    for k in ("HoloCT", "opt6"):
        a1 = auroc_W(Y[:, j], M[k][:, j], one)[0]; a2 = auroc_ref(Y[:, j], M[k][:, j])
        m1 = agem_W(Y[:, j], M[k][:, j], age, one)[0]; m2 = matched_auc(Y[:, j], M[k][:, j], age)
        assert abs(a1 - a2) < 1e-9 and abs(m1 - m2) < 1e-9, (j, k, a1, a2, m1, m2)
w0 = W[3]
assert abs(auroc_W(Y[:, 9], M["HoloCT"][:, 9], W[3:4])[0] - auroc_ref(Y[:, 9], M["HoloCT"][:, 9], w0)) < 1e-9
log("self-check vs at_common.auroc / matched_auc ok")

# ------------------------------------------------------------------ point + bootstrap
PT = {"auc": {}, "agem": {}}; BT = {"auc": {}, "agem": {}}
for k in NAMES:
    PT["auc"][k] = np.array([auroc_W(Y[:, j], M[k][:, j], one)[0] for j in range(18)])
    PT["agem"][k] = np.array([agem_W(Y[:, j], M[k][:, j], age, one)[0] for j in range(18)])
    BT["auc"][k] = np.column_stack([auroc_W(Y[:, j], M[k][:, j], W) for j in range(18)])  # [B,18]
    BT["agem"][k] = np.column_stack([agem_W(Y[:, j], M[k][:, j], age, W) for j in range(18)])
    log("boot done", k)
np.savez_compressed(OUT + "/boot_arrays.npz", **{f"{m}|{k}": BT[m][k] for m in BT for k in BT[m]})


def pboot(d):
    d = d[~np.isnan(d)]; nb = len(d)
    return min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (nb + 1))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj


npos = np.nansum(Y == 1, 0).astype(int); nneg = np.nansum(Y == 0, 0).astype(int)
CMP = [(h, r) for h in ("HoloCT", "HoloCT_bin") for r in ("RADAR_LR", "RADAR-5mm", "opt6")] + \
      [("Fusion(HoloCT+opt6)", "opt6"), ("Fusion(HoloCT+opt6)", "HoloCT"), ("Fusion(HoloCT_bin+opt6)", "opt6")]
rows = []
for metric in ("auc", "agem"):
    for a, b in CMP:
        dB = BT[metric][a] - BT[metric][b]; dP = PT[metric][a] - PT[metric][b]
        ps = [pboot(dB[:, j]) for j in range(18)]; ph = holm(ps)
        for j, f in enumerate(FINDINGS):
            lo, hi = np.nanpercentile(dB[:, j], [2.5, 97.5])
            rows.append(dict(metric=metric, A=a, B=b, disease=f, zh=ZH[f], n_pos=npos[j], n_neg=nneg[j], auc_A=PT[metric][a][j],
                             auc_B=PT[metric][b][j], delta=dP[j], ci_lo=lo, ci_hi=hi, p=ps[j], p_holm=ph[j],
                             sig_holm=bool(ph[j] < .05), direction=("勝" if dP[j] > 0 else "負") if ph[j] < .05 else ""))
        mB = np.nanmean(BT[metric][a], 1) - np.nanmean(BT[metric][b], 1)
        lo, hi = np.nanpercentile(mB, [2.5, 97.5]); pm = pboot(mB)
        rows.append(dict(metric=metric, A=a, B=b, disease="MACRO", zh="巨集平均（18 類）", n_pos=np.nan, n_neg=np.nan,
                         auc_A=PT[metric][a].mean(), auc_B=PT[metric][b].mean(), delta=PT[metric][a].mean() - PT[metric][b].mean(),
                         ci_lo=lo, ci_hi=hi, p=pm, p_holm=np.nan, sig_holm=bool(pm < .05),
                         direction=("勝" if PT[metric][a].mean() > PT[metric][b].mean() else "負") if pm < .05 else ""))
D = pd.DataFrame(rows)
D[D.metric == "auc"].drop(columns="metric").to_csv(OUT + "/delta_auroc.csv", index=False, float_format="%.5f")
D[D.metric == "agem"].drop(columns="metric").to_csv(OUT + "/delta_agematched_auroc.csv", index=False, float_format="%.5f")

ar = []
for k in NAMES:
    for metric, lab in (("auc", "AUROC"), ("agem", "AgeM")):
        bb = BT[metric][k]
        for j, f in enumerate(FINDINGS):
            lo, hi = np.nanpercentile(bb[:, j], [2.5, 97.5])
            ar.append(dict(model=k, metric=lab, disease=f, zh=ZH[f], n_pos=npos[j], n_neg=nneg[j], value=PT[metric][k][j], ci_lo=lo, ci_hi=hi))
        lo, hi = np.nanpercentile(np.nanmean(bb, 1), [2.5, 97.5])
        ar.append(dict(model=k, metric=lab, disease="MACRO", zh="巨集平均（18 類）", n_pos=np.nan, n_neg=np.nan, value=PT[metric][k].mean(), ci_lo=lo, ci_hi=hi))
A = pd.DataFrame(ar)
A.to_csv(OUT + "/auroc_and_agematched_with_ci.csv", index=False, float_format="%.5f")
log("tables written")
