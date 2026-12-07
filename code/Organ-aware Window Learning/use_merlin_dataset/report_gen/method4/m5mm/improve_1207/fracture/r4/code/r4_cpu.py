#!/usr/bin/env python3
"""R4-style RADAR 5 mm probes + stacking for cs_fracture. Train OOF on fixed folds.csv; val touched once at the end for the selected scheme."""
import glob, json, sys, time
import numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); R = M5 / "fracture_improve/r4"; O = R / "cpu"
NJ = int(sys.argv[1]) if len(sys.argv) > 1 else 16
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
ids = np.array(sorted(l.strip() for l in open(M5 / "lists/ids_trval.txt") if l.strip()))
lab = pd.read_csv(M5 / "oof5_split/labels/labels_cs_fracture_trval.csv").set_index("study_id").reindex(ids)
fo = pd.read_csv(M5 / "oof5/folds.csv").set_index("study_id").reindex(ids)
split = lab.split.values; fold = fo.fold.values.astype(int); y = lab.y_cs.values.astype(float)
assert (split == fo.split.values).all()
tr = split == "train"; va = split == "val"
# ---- load / cache radar matrix
cache = O / "radar_mat.npz"
if not cache.exists():
    paths = {Path(p).stem: p for p in glob.glob(str(R / "full/s*/radar/*.npz"))}
    miss = [i for i in ids if i not in paths]; assert not miss, f"missing {len(miss)}"
    W = np.zeros((len(ids), 256), np.float32); Og = np.zeros((len(ids), 36, 256), np.float16); P = np.zeros((len(ids), 36), bool)
    for k, i in enumerate(ids):
        z = np.load(paths[i]); W[k] = z["whole_emb"]; Og[k] = z["organ_emb"]; P[k] = z["organ_present"]
    assert np.isfinite(W).all() and np.isfinite(Og.astype(np.float32)).all()
    np.savez(cache, W=W, Og=Og, P=P, ids=ids)
z = np.load(cache); W, Og, P = z["W"], z["Og"].astype(np.float32), z["P"]
log("radar", W.shape, Og.shape, "present mean", P.sum(1).mean())
BONE = [4, 9, 13, 14, 25, 26, 27, 33, 34, 35]
def fs(name):
    if name == "W": return W, None
    org = list(range(36)) if name == "ALL" else BONE
    return np.concatenate([W, Og[:, org].reshape(len(ids), -1)], 1), np.concatenate([np.ones((len(ids), 256), bool), np.repeat(P[:, org], 256, 1)], 1)
def prep(X, M, fit):
    X = X.copy()
    if M is not None: X[~M] = np.nan
    mu = np.nanmean(X[fit], 0); sd = np.nanstd(X[fit], 0) + 1e-6
    X = (X - mu) / sd; X[np.isnan(X)] = 0
    return X.astype(np.float32)
def lr(C): return LogisticRegression(C=C, class_weight="balanced", max_iter=300)
def fit_pred(X, yy, trn, tst, C):
    m = lr(C).fit(X[trn], yy[trn]); return m.decision_function(X[tst])
def oof_val(X, yy, C):
    """train 5-fold OOF logits + val logits from full-train refit (no val labels used)."""
    lab_ok = ~np.isnan(yy); out = np.full(len(ids), np.nan)
    jobs = [(k, tr & (fold != k) & lab_ok, tr & (fold == k)) for k in range(5)] + [(-1, tr & lab_ok, va)]
    res = Parallel(n_jobs=min(NJ, 6))(delayed(fit_pred)(X, yy, a, b, C) for _, a, b in jobs)
    for (_, _, b), r in zip(jobs, res): out[b] = r
    return out
def A(yy, s, m):
    k = m & ~np.isnan(yy) & ~np.isnan(s); return roc_auc_score(yy[k], s[k])
def boot_ci(yy, s, m, n=1000, seed=0, ref=None):
    k = np.where(m & ~np.isnan(yy) & ~np.isnan(s))[0]; yk = yy[k]; rng = np.random.RandomState(seed)
    pos, neg = np.where(yk == 1)[0], np.where(yk == 0)[0]; v = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        a = roc_auc_score(yk[i], s[k][i]); v.append(a - roc_auc_score(yk[i], ref[k][i]) if ref is not None else a)
    return np.percentile(v, [2.5, 97.5])
# ---- 1. RADAR probes for cs_fracture (C chosen on train OOF only)
rows = []; head = {}
for name in ["W", "BONE", "ALL"]:
    X0, M0 = fs(name); X = prep(X0, M0, tr)
    best = None
    for C in [0.0003, 0.001, 0.003, 0.01]:
        s = oof_val(X, y, C); a = A(y, s, tr); rows.append((name, C, a)); log("probe", name, C, "OOF %.4f" % a)
        if best is None or a > best[0]: best = (a, C, s)
    head[name] = best[2]; log("best", name, best[1], best[0])
pd.DataFrame(rows, columns=["set", "C", "oof_auc"]).to_csv(O / "probe_grid_oof.csv", index=False)
np.savez(O / "radar_cs_scores.npz", **head)
# ---- 2. R4-style 14-disease RADAR heads (ALL set, fixed C=0.003); logits OOF/val
L14 = pd.read_csv(M5 / "oof5/labels14_trval.csv").set_index("study_id").reindex(ids)
dis = [c for c in L14.columns if c not in ("split",)]
X, _ = None, None
X0, M0 = fs("ALL"); XA = prep(X0, M0, tr)
d14 = {}
for d in dis:
    yy = L14[d].values.astype(float)
    if np.nansum(yy[tr]) < 20: continue
    d14[d] = oof_val(XA, yy, 0.003); log("disease", d, "OOF %.3f" % A(yy, d14[d], tr))
np.savez(O / "radar_d14_scores.npz", **d14)
# ---- 3. stacking (cross-fit over folds.csv; stacker features = OOF logits)
s5 = pd.read_csv(M5 / "oof5_split/scores_cs_fracture_trval.csv").set_index("study_id").reindex(ids).cs_fracture.values
B = np.load(M5 / "fracture_improve/head/scores/B_unit_C0.01_mean.npy")
bestR = max(head, key=lambda n: A(y, head[n], tr)); Rcs = head[bestR]; D = np.c_[[d14[k] for k in d14]].T
log("best radar single-head set:", bestR)
def stack(cols, C=0.1):
    F = np.c_[cols].T if not isinstance(cols, np.ndarray) else cols
    F = np.asarray(F, float); ok = ~np.isnan(F).any(1) & ~np.isnan(y)
    mu, sd = np.nanmean(F[tr], 0), np.nanstd(F[tr], 0) + 1e-6; F = (F - mu) / sd
    out = np.full(len(ids), np.nan)
    for k in range(5):
        m = lr(C).fit(F[tr & ok & (fold != k)], y[tr & ok & (fold != k)]); out[tr & (fold == k)] = m.decision_function(F[tr & (fold == k)])
    m = lr(C).fit(F[tr & ok], y[tr & ok]); outv = np.full(len(ids), np.nan); outv[va] = m.decision_function(F[va])
    return out, outv
schemes = {
 "base_S5": [s5], "base_Bunit": [B],
 "R_only(%s)" % bestR: [Rcs], "R4_Rcs+14": np.c_[Rcs, D],
 "S5+R": [s5, Rcs], "S5+R4(Rcs+14)": np.c_[s5, Rcs, D],
 "B+R": [B, Rcs], "B+R4(Rcs+14)": np.c_[B, Rcs, D], "B+S5+R": [B, s5, Rcs], "B+S5+R4": np.c_[B, s5, Rcs, D],
}
res = []; oofs = {}; valsc = {}
for nm, cols in schemes.items():
    if nm.startswith("base_"):
        o = (s5 if nm == "base_S5" else B).copy(); o[~tr] = np.nan; v = None
    else: o, v = stack(cols)
    oofs[nm] = o; valsc[nm] = v
    a = A(y, o, tr); lo, hi = boot_ci(y, o, tr)
    refB = B.copy(); refB[~tr] = np.nan
    dlo, dhi = boot_ci(y, o, tr, ref=refB) if nm != "base_Bunit" else (np.nan, np.nan)
    res.append(dict(scheme=nm, oof=a, lo=lo, hi=hi, d_vs_Bunit=a - A(y, refB, tr), dlo=dlo, dhi=dhi)); log(nm, "OOF %.4f [%.3f,%.3f]" % (a, lo, hi))
res = pd.DataFrame(res); res.to_csv(O / "stack_oof.csv", index=False)
# complementarity
cm = pd.DataFrame({"S5": s5, "Bunit": B, "Rcs": Rcs})[tr].rank().corr(); cm.to_csv(O / "rank_corr_oof.csv")
log("rank corr\n", cm)
# ---- 4. val once for the selected RADAR-containing scheme (best train OOF)
cand = res[~res.scheme.str.startswith("base_")].sort_values("oof", ascending=False)
sel = cand.scheme.iloc[0]; v = valsc[sel]; lo, hi = boot_ci(y, v, va)
base = {}
for nm, s in (("base_S5", s5), ("base_Bunit", B)): base[nm] = A(y, s, va)
vr = dict(selected=sel, val_auc=A(y, v, va), lo=lo, hi=hi, val_S5=base["base_S5"], val_Bunit=base["base_Bunit"],
          d_vs_Bunit_ci=list(boot_ci(y, v, va, ref=np.where(va, B, np.nan))))
json.dump(vr, open(O / "val_selected.json", "w"), indent=1); log("VAL", vr)
pd.DataFrame({"study_id": ids, "split": split, "sel_score": np.where(tr, oofs[sel], v)}).to_csv(O / "scores_selected.csv", index=False)
