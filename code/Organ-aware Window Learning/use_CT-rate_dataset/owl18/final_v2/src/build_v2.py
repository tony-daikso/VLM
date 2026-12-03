#!/usr/bin/env python3
"""final_v2: replace 5 diseases by MIL-stacked + Platt (train-OOF fit) probabilities; other 13 columns copied bit-exact.
Uses results/oof_scores_*.csv & dev_scores_*.csv of mil_5dz (stack logits).  Does not retrain anything; dev is only transformed with params fit on train OOF."""
import sys, os, json, pickle, hashlib
T = "/mnt/shared/p01/Tony/ctrate_5mm_retest"; M = T + "/mil_5dz"; R = M + "/results"; I = T + "/inputs"; O = T + "/final_v2"
sys.path.insert(0, T + "/pylib")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
src = open(T + "/src/eval5mm.py").read().rsplit("\nmain()", 1)[0]
src = src.replace("B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))", f"B = \"{T}\"")
exec(compile(src, "eval5mm_funcs", "exec"))
DIS = {"lymphadenopathy": "M", "pericardial_effusion": "P", "consolidation": "L",
       "coronary_artery_wall_calcification": "C", "arterial_wall_calcification": "C"}
EXCL = ["train_5174_a_1", "train_9792_a_1"]
L = pd.read_csv(I + "/labels_traindev.csv").set_index("volume"); S = pd.read_csv(I + "/split_used.csv").set_index("volume")
oo = pd.read_csv(I + "/scores_train_oof_prob.csv"); dd = pd.read_csv(I + "/scores_dev_prob.csv")
new_o, new_d = oo.copy(), dd.copy(); oo_i, dd_i = oo.set_index("volume"), dd.set_index("volume")
info, params, fb = {}, {}, {}
fro = json.load(open(R + "/frozen_arm.json"))
for d in DIS:
    so = pd.read_csv(f"{R}/oof_scores_{d}.csv", index_col=0); sd = pd.read_csv(f"{R}/dev_scores_{d}.csv", index_col=0)
    y = L.loc[so.index, d].values.astype(float); ok = ~np.isnan(y)
    pm = LogisticRegression(C=1e6, max_iter=2000).fit(so["stack"].values[ok][:, None], y[ok])   # same recipe as opt6 final Platt (ctrate_xres/src/final.py)
    a, b = float(pm.coef_[0, 0]), float(pm.intercept_[0])
    pr = lambda z: 1 / (1 + np.exp(-(a * z + b)))
    for part, s, new in (("oof", so, new_o), ("dev", sd, new_d)):
        m = new.volume.isin(s.index).values
        new.loc[m, d] = pr(s.loc[new.volume[m], "stack"].values)
        fb[(d, part)] = new.volume[~m].tolist()
    params[d] = dict(platt_coef=a, platt_intercept=b, n_fit=int(ok.sum()), stacker_final=fro[d])
new_o.to_csv(O + "/scores_train_oof_prob_v2.csv", index=False, float_format="%.6f"); new_d.to_csv(O + "/scores_dev_prob_v2.csv", index=False, float_format="%.6f")
# per-fold stacker coefs (refit exactly as stack_eval, deterministic)
from sklearn.preprocessing import StandardScaler
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
perfold = {}
for d, g in DIS.items():
    m = pd.read_csv(f"{M}/runs/{g}/oof.csv").set_index("volume"); ids = [i for i in m.index if i in oo_i.index and i not in EXCL]
    X = np.c_[m.loc[ids, "logit_" + d].values, lg(oo_i.loc[ids, d].values)]; y = L.loc[ids, d].values.astype(float); fo = S.loc[ids, "fold"].values; lab = ~np.isnan(y)
    perfold[d] = {}
    for k in range(5):
        tr = lab & (fo != k); sc = StandardScaler().fit(X[tr]); lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(sc.transform(X[tr]), y[tr].astype(int))
        perfold[d][k] = dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
    # check: reproduces stored stack OOF
    so = pd.read_csv(f"{R}/oof_scores_{d}.csv", index_col=0); rec = np.full(len(ids), np.nan)
    for k in range(5):
        f = perfold[d][k]; te = fo == k; rec[te] = ((X[te] - f["mean"]) / f["scale"]) @ np.array(f["coef"]) + f["intercept"]
    params[d]["perfold_reproduce_maxabs"] = float(np.nanmax(np.abs(rec - so.loc[ids, "stack"].values)))
    params[d]["perfold"] = perfold[d]
json.dump(params, open(O + "/stacker_platt_params.json", "w"), indent=1)
pickle.dump(dict(params=params, DIS=DIS, recipe="z=[mil_logit, logit(clip(base_prob,1e-6))]; StandardScaler+LR(C=1,balanced) -> stack logit; Platt: LR(C=1e6) on stack logit, fit on train OOF; p=sigmoid(a*z+b)"), open(O + "/stacker_platt_params.pkl", "wb"))
json.dump({f"{k[0]}|{k[1]}": v for k, v in fb.items()}, open(O + "/fallback_ids.json", "w"), indent=1)

# ---------------- verification
V = {}
f13 = [c for c in oo.columns if c != "volume" and c not in DIS]
V["a_13_bitwise"] = {}
for nm, a_, b_ in (("oof", oo, new_o), ("dev", dd, new_d)):
    rd = pd.read_csv(O + f"/scores_{"train_oof" if nm=="oof" else "dev"}_prob_v2.csv")
    V["a_13_bitwise"][nm] = dict(shape_equal=bool(rd.shape == a_.shape), volume_equal=bool((rd.volume == a_.volume).all()),
        cols_equal_order=bool(list(rd.columns) == list(a_.columns)), all13_equal=bool(all(np.array_equal(rd[c].values, a_[c].values) for c in f13)))
    # raw text compare of the 13 columns
def pt(s, y, age):
    k = ~np.isnan(y) & ~np.isnan(age); s, y, age = s[k], y[k], age[k]; P, N = y == 1, y == 0
    e = evaluate(s[P], s[N], age[P], age[N], np.ones((1, P.sum()), np.float32), np.ones((1, N.sum()), np.float32))
    return dict(auroc=e["auc"], m2=e["m2"], bin5=e["bin5"])
def ece(p, y, nb=15):
    k = ~np.isnan(y); p, y = p[k], y[k]; bi = np.minimum((p * nb).astype(int), nb - 1); e = 0
    for b in range(nb):
        m = bi == b
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)
def brier(p, y):
    k = ~np.isnan(y); return float(np.mean((p[k] - y[k]) ** 2))
tabs, cal = {}, {}
for d in DIS:
    for nm, old, new, sp, sfile in (("oof", oo_i, new_o.set_index("volume"), "train", f"{R}/oof_scores_{d}.csv"), ("dev", dd_i, new_d.set_index("volume"), "dev", f"{R}/dev_scores_{d}.csv")):
        st = pd.read_csv(sfile, index_col=0); ids = st.index.values
        y = L.loc[ids, d].values.astype(float); age = S.loc[ids, "age"].values.astype(float)
        r = dict(n=len(ids), old=pt(old.loc[ids, d].values, y, age), new=pt(new.loc[ids, d].values, y, age), stack_ref=pt(st["stack"].values, y, age), base_ref=pt(st["base"].values, y, age))
        r["auroc_diff_new_vs_stackeval"] = abs(r["new"]["auroc"] - r["stack_ref"]["auroc"])
        tabs[f"{d}|{nm}"] = r
        # calibration on MIL-covered ids; old = original prob
        cal[f"{d}|{nm}"] = dict(brier_old=brier(old.loc[ids, d].values, y), brier_new=brier(new.loc[ids, d].values, y), ece_old=ece(old.loc[ids, d].values, y), ece_new=ece(new.loc[ids, d].values, y))
V["bc_metrics"] = tabs; V["d_calibration"] = cal
# e) 18-class mean AUROC on all rows (full files), sklearn rank AUROC
e = {}
for nm, old, new in (("oof", oo, new_o), ("dev", dd, new_d)):
    o_, n_, ch = [], [], []
    for c in [c for c in oo.columns if c != "volume"]:
        y = L.loc[old.volume, c].values.astype(float); k = ~np.isnan(y)
        ao, an = roc_auc_score(y[k], old[c].values[k]), roc_auc_score(y[k], new[c].values[k]); o_.append(ao); n_.append(an); ch.append(c)
    e[nm] = dict(old_mean=float(np.mean(o_)), new_mean=float(np.mean(n_)), per={c: [a, b] for c, a, b in zip(ch, o_, n_)})
V["e_mean18"] = e
json.dump(V, open(O + "/verification.json", "w"), indent=1)
print(json.dumps({"a": V["a_13_bitwise"], "e": {k: (v["old_mean"], v["new_mean"]) for k, v in e.items()}}, indent=1))
for k, r in tabs.items(): print(k, r["n"], "old", {a: round(b, 4) for a, b in r["old"].items()}, "new", {a: round(b, 4) for a, b in r["new"].items()}, "diff_vs_stackeval %.2e" % r["auroc_diff_new_vs_stackeval"])
for k, r in cal.items(): print(k, {a: round(b, 4) for a, b in r.items()})
print("fallback", {k: v for k, v in fb.items() if v and len(v) < 10}, {k: len(v) for k, v in fb.items()})
print({d: params[d]["perfold_reproduce_maxabs"] for d in DIS})
