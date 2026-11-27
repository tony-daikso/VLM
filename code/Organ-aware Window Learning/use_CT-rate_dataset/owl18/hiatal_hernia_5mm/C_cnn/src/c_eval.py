#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm C：CNN 單獨、與 5 mm 基準融合（fold 內 LR）、大小分層。train 5-fold OOF 為主，dev 只看方向。
usage: python c_eval.py --work DIR --runs s0 [s1 s2] --base CSV(volume,score[,split]) --out DIR
"""
import argparse, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--base", required=True); ap.add_argument("--base-col", default="score"); ap.add_argument("--base-id", default="case_id")
ap.add_argument("--out", required=True); ap.add_argument("--nboot", type=int, default=1000); ap.add_argument("--nboot-matched", type=int, default=200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s); y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else np.asarray(w, float)[ok]
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


def matched(y, p, age, tol=2.0):
    y = np.asarray(y, float); p = np.asarray(p, float); age = np.asarray(age, float)
    ok = ~np.isnan(y) & ~np.isnan(age) & ~np.isnan(p); y, p, age = y[ok], p[ok], age[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; num = den = 0.0
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]; near = np.abs(age[c][:, None] - age[neg][None]) <= tol
        d = p[c][:, None] - p[neg][None]
        num += ((d > 0) & near).sum() + .5 * ((d == 0) & near).sum(); den += near.sum()
    return num / den


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def boot_w(pid, n, seed=0):
    rng = np.random.default_rng(seed); _, inv = np.unique(np.asarray(pid), return_inverse=True); ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n)]).astype(np.float32)


def f3(x):
    return "–" if x is None or not np.isfinite(x) else (f"{x:+.3f}" if False else f"{x:.3f}").replace("0.", ".", 1)


def d3(x):
    return f"{x:+.3f}".replace("0.", ".", 1)


M = pd.read_csv(f"{a.work}/master.csv")
meta = pd.read_csv(f"{a.work}/crops_meta.csv")
assert (meta.volume == M.volume).all()
# CNN score = mean over seeds (and fold models for dev)
oofs, devs = [], []
for r in a.runs:
    s = pd.read_csv(f"{a.work}/cnn/{r}/scores_f0_1_2_3_4.csv").set_index("volume").reindex(M.volume)
    oofs.append(s.oof.values); devs.append(s.dev.values)
M["cnn"] = np.where(M.split == "train", np.nanmean(oofs, 0), np.nanmean(devs, 0))
B = pd.read_csv(a.base).set_index(a.base_id)
M["base"] = B[a.base_col].reindex(M.volume).values
M["flag"] = meta.flag.values
ok = M.y.notna() & M.cnn.notna() & M.base.notna()
print("rows used", int(ok.sum()), "missing cnn", int(M.cnn.isna().sum()), "missing base", int(M.base.isna().sum()))
M = M[ok].reset_index(drop=True)
tr = (M.split == "train").values; dv = (M.split == "dev").values

# fusion: LR on [logit base, logit cnn]; OOF = fold-wise refit on other folds' OOF rows; dev = fit on all train
X = np.c_[logit(M.base), logit(M.cnn)]
M["fused"] = np.nan
for k in range(5):
    fit = tr & (M.fold != k).values; app = tr & (M.fold == k).values
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X[fit], M.y[fit])
    M.loc[app, "fused"] = lr.predict_proba(X[app])[:, 1]
lr = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], M.y[tr])
M.loc[dv, "fused"] = lr.predict_proba(X[dv])[:, 1]
coef = dict(zip(["base", "cnn"], lr.coef_[0].round(3).tolist()))

rows = []
for part, msk in [("OOF", tr), ("dev", dv)]:
    d = M[msk]; Wb = boot_w(d.patient_id.values, a.nboot, seed=1 if part == "OOF" else 2)
    y = d.y.values
    ab = auroc(y, d.base); bb = np.array([auroc(y, d.base, w) for w in Wb])
    for col, name in [("base", "5 mm 基準"), ("cnn", "裂孔局部 CNN 單獨"), ("fused", "基準＋CNN（LR）")]:
        s = d[col].values; v = auroc(y, s); vb = np.array([auroc(y, s, w) for w in Wb])
        ci = np.percentile(vb, [2.5, 97.5]); dl = np.percentile(vb - bb, [2.5, 97.5])
        mv = matched(y, s, d.age.values)
        rows.append(dict(part=part, model=name, n=len(d), pos=int(y.sum()), auroc=v, ci_lo=ci[0], ci_hi=ci[1],
                         matched=mv, d_auroc=v - ab, d_lo=dl[0], d_hi=dl[1], d_matched=mv - matched(y, d.base, d.age.values)))
R = pd.DataFrame(rows)


def boot_idx(pid, n, seed):
    rng = np.random.default_rng(seed); u, inv = np.unique(np.asarray(pid), return_inverse=True)
    rows_of = pd.Series(np.arange(len(inv))).groupby(inv).apply(np.array).values
    for _ in range(n):
        yield np.concatenate(rows_of[rng.integers(0, len(u), len(u))])


# patient-bootstrap CI of the age-matched delta (fewer replicates: matched AUROC is O(pos x neg))
mrows = []
for part, msk in [("OOF", tr), ("dev", dv)]:
    d = M[msk].reset_index(drop=True); y = d.y.values; ag = d.age.values
    ds = {c: [] for c in ["cnn", "fused"]}
    for ix in boot_idx(d.patient_id.values, a.nboot_matched, 7):
        mb = matched(y[ix], d.base.values[ix], ag[ix])
        for c in ds:
            ds[c].append(matched(y[ix], d[c].values[ix], ag[ix]) - mb)
    for c, name in [("cnn", "裂孔局部 CNN 單獨"), ("fused", "基準＋CNN（LR）")]:
        lo, hi = np.percentile(ds[c], [2.5, 97.5])
        R.loc[(R.part == part) & (R.model == name), ["dm_lo", "dm_hi"]] = [lo, hi]
R.to_csv(f"{a.out}/fusion.csv", index=False)

# per fold
pf = []
for k in range(5):
    d = M[tr & (M.fold == k).values]
    pf.append(dict(fold=k, n=len(d), pos=int(d.y.sum()), **{c: auroc(d.y, d[c]) for c in ["base", "cnn", "fused"]},
                   **{c + "_matched": matched(d.y, d[c], d.age) for c in ["base", "cnn", "fused"]}))
PF = pd.DataFrame(pf); PF.to_csv(f"{a.out}/per_fold.csv", index=False)

# size strata (positives of a group vs all negatives)
ZS = {"small": "小", "moderate": "中", "large": "大", "nosize": "未寫大小"}
st = []
for part, msk in [("OOF", tr), ("dev", dv)]:
    d = M[msk]; neg = d[d.y == 0]
    for g in ["small", "nosize", "moderate", "large"]:
        p = d[(d.y == 1) & (d.sizeg == g)]
        if len(p) < 5:
            continue
        dd = pd.concat([p, neg])
        st.append(dict(part=part, size=ZS.get(g, g), npos=len(p), **{c: auroc(dd.y, dd[c]) for c in ["base", "cnn", "fused"]},
                       **{c + "_matched": matched(dd.y, dd[c], dd.age) for c in ["base", "cnn", "fused"]}))
    for g in sorted(d.typeg.dropna().unique()):
        p = d[(d.y == 1) & (d.typeg == g)]
        if len(p) < 5:
            continue
        dd = pd.concat([p, neg])
        st.append(dict(part=part, size="型別:" + str(g), npos=len(p), **{c: auroc(dd.y, dd[c]) for c in ["base", "cnn", "fused"]},
                       **{c + "_matched": matched(dd.y, dd[c], dd.age) for c in ["base", "cnn", "fused"]}))
ST = pd.DataFrame(st); ST.to_csv(f"{a.out}/size_strata.csv", index=False)

# crop-anchor flag strata (OOF)
fl = []
for g, d in M[tr].groupby("flag"):
    fl.append(dict(flag=g, n=len(d), pos=int(d.y.sum()), cnn=auroc(d.y, d.cnn) if d.y.nunique() == 2 else np.nan,
                   base=auroc(d.y, d.base) if d.y.nunique() == 2 else np.nan))
pd.DataFrame(fl).to_csv(f"{a.out}/flag_strata.csv", index=False)

# per-seed CNN alone
ps = []
for r, o, dvv in zip(a.runs, oofs, devs):
    s = pd.Series(np.where(pd.read_csv(f"{a.work}/master.csv").split == "train", o, dvv), index=pd.read_csv(f"{a.work}/master.csv").volume)
    s = s.reindex(M.volume).values
    ps.append(dict(run=r, oof=auroc(M.y[tr], s[tr]), oof_matched=matched(M.y[tr], s[tr], M.age[tr]),
                   dev=auroc(M.y[dv], s[dv]), dev_matched=matched(M.y[dv], s[dv], M.age[dv])))
PS = pd.DataFrame(ps); PS.to_csv(f"{a.out}/per_seed.csv", index=False)

M[["volume", "split", "fold", "y", "base", "cnn", "fused"]].to_csv(f"{a.out}/scores_all.csv", index=False)
json.dump(dict(lr_coef_dev_fit=coef, runs=a.runs, base=a.base), open(f"{a.out}/eval_meta.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(R.round(4).to_string()); print(PF.round(4).to_string()); print(ST.round(4).to_string()); print(pd.DataFrame(fl).to_string())
print(PS.round(4).to_string()); print(coef)
