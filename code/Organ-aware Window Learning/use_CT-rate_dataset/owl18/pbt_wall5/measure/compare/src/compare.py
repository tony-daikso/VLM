#!/usr/bin/env python3
"""pbt_wall/compare — unified paired comparison + gate verdict for 支氣管周圍增厚 routes (PLAN.md §4 D1, §5 G1–G3).

Routes (any number, all compared on ONE case set, paired by patient bootstrap):
  * H·B (current best, pbt3/train3 final_config.json, score H_B_p)            = baseline for every Δ
  * score CSV  (standard format: volume, split, fold, score_pbt, score_bronchiectasis, variant)
        fused=1 -> the score is used as is (it already contains H·B)
        fused=0 -> compare.py stacks it with H·B:  LR([logit H·B, t(score)]) per split.csv fold  (= "<name>+HB")
  * feature table (CSV/parquet with `volume`, or a dir of per-case JSON {"volume","status","feat":{...}})
        -> LR([logit H·B, features]) per split.csv fold, median-impute + standardise + C chosen by inner GroupKFold
           (all fitted INSIDE the outer training folds; outer test fold never seen)  (= "<name>+HB")
  bronchiectasis (支擴) is stacked the same way on the H·B-era 支擴 score (master.pkl s_bronchiectasis) with the original
  18-class label y_bronchiectasis.

Metrics (train OOF, L1 確定 vs 陰性; definitions identical to pbt3/eval_existing/src/pbt3_eval.py — its metric-helper
block is exec'd verbatim, exactly like train3/src/as_paired.py):
  AUROC, 年齡配對 (±2 y), kernel 層內 (minp 20), 肺病數配對 (noth 0..5+, minp 5), 年齡+肺病數配對,
  proxy 十分位層內 (P3 = LR on the other 17 model scores + age, 5-fold by split.csv fold, deciles over FULL train L1 rows,
  exactly as as_paired.py; deciles are a per-case property so they are identical for every case set; minp 10),
  spec .80 單純確定敏感度 (threshold = 80th pct of the score on the case set's train 陰性),
  支擴 AUROC + 年齡配對 (y_bronchiectasis 1 vs 0).
  Paired patient bootstrap (pt_common.boot_counts) for Δ vs H·B and route-vs-route Δ (G2, D1).

Protocol: train OOF only by default.  --final adds dev (direction only; never changes the verdict).
test_locked is never read: master.pkl holds train/dev only, label rows outside it are dropped right after loading,
route rows whose split is not train/dev (or volume starts with 'test') are dropped right after loading.

usage: compare.py --tag TAG --cases FILE|all_train [--registry routes.tsv] [--discover] [--upper] [--final] [--nboot 1000]
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *  # noqa: F401,F403  auroc, matched_auc, boot_counts, logit, fmt, F, FINDINGS, LUNG10, FA, AGE_TOL
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
O18 = "/media/daikso/Tony/CT-rate/owl18"
PW = O18 + "/pbt_wall"
CMP = O18 + "/pbt_wall5/measure/compare"   # pbt_wall5 copy: only the output root changed (use --registry, no --discover)
T3 = O18 + "/pbt3/train3"
EVAL_SRC = O18 + "/pbt3/eval_existing/src/pbt3_eval.py"
_src = open(EVAL_SRC).read()
exec(_src[_src.index("# ---------- metric helpers"):_src.index("BOOT = {}")])  # strata_auc, matched_counts, age_noth_matched

# ---------------------------------------------------------------- gates (PLAN.md §5, pre-registered; do not edit after results)
GATE = dict(G1_dAUC=0.010, G1_dProxy=0.015, G2_dProxy=0.005, G3_dAUC=0.020, STOP_dAUC=0.005, D1_dProxy=0.010,
            S0_prior_dProxy=0.005, MIN_POS=30, MIN_NEG=30, SMALL_POS=100)
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
MET = ["AUROC", "年齡配對", "kernel層內", "肺病數配對", "年齡+肺病數配對", "proxy十分位層內"]
BXM = ["支擴AUROC", "支擴年齡配對"]
ROLE_ZH = {"hb": "H·B（現行最佳）", "measure": "量測", "a1": "A1", "s0": "S0 凍結嵌入", "upper": "上限參考", "val": "驗證",
           "other": "其他"}
STD_COLS = {"volume", "split", "fold", "score_pbt"}
FUSED_RE = r"(?i)(hb|fused|stack|融合)"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ================================================================ base frame
def load_base(final):
    cfg = json.load(open(T3 + "/final_config.json"))
    M = pd.read_pickle(FA + "/work/master.pkl")
    assert set(M.split.unique()) <= {"train", "dev"} and not M.index.str.startswith("test").any()
    L = pd.read_csv(cfg["label_file"], index_col="volume")
    n_all = len(L)
    L = L[L.index.isin(M.index)]  # train/dev only; anything else dropped unread-for-analysis
    log(f"labels {cfg['label_done']['version']}: rows {n_all} -> train/dev {len(L)}")
    S = pd.read_csv(T3 + "/oof/scores_train_oof_and_dev.csv", index_col=0)
    D = pd.DataFrame(index=M.index)
    for c in ("split", "fold", "patient_id", "age"):
        D[c] = M[c]
    D["kernel"] = M.kernel.astype(str)
    OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
    D["n_oth"] = M[["y_" + f for f in OTH]].fillna(0).sum(1)
    D["noth_b"] = D.n_oth.clip(upper=5)
    D["iso"] = D.n_oth == 0
    c = pd.to_numeric(L.y3_L1.reindex(M.index), errors="coerce")
    D["L1"] = c
    D["y"] = np.where(c == 2, 1.0, np.where(c == 0, 0.0, np.nan))
    D["ybx"] = pd.to_numeric(M.y_bronchiectasis, errors="coerce")
    D["HB"] = S[cfg["best_score_id"]].reindex(M.index)
    D["HBbx"] = M.s_bronchiectasis
    assert D.HB.notna().all() and D.HBbx.notna().all()
    oth17 = [f for f in FINDINGS if f != F]
    for f in FINDINGS:  # true report-derived labels, used ONLY by the --upper reference rows
        D["lab_" + f] = M["y_" + f].fillna(0).values
    # proxy deciles exactly as train3/src/as_paired.py (full train, L1 確定 vs 陰性)
    tr = (D.split == "train") & D.y.notna()
    X = np.c_[logit(M.loc[tr, ["s_" + f for f in oth17]].values), M.loc[tr, "age"].fillna(50).values[:, None] / 50]
    y = D.y[tr].values.astype(int); fo = D.fold[tr].values
    P3 = np.full(len(y), np.nan)
    for k in np.unique(fo):
        mm = fo == k
        P3[mm] = LogisticRegression(max_iter=3000).fit(X[~mm], y[~mm]).predict_proba(X[mm])[:, 1]
    D["dec"] = np.nan
    D.loc[tr, "dec"] = pd.qcut(pd.Series(P3).rank(method="first"), 10, labels=False).values
    if final:  # dev deciles: P3 refit on all train, cut points from train OOF P3 (dev = direction only)
        dv = (D.split == "dev") & D.y.notna()
        Xd = np.c_[logit(M.loc[dv, ["s_" + f for f in oth17]].values), M.loc[dv, "age"].fillna(50).values[:, None] / 50]
        pd_ = LogisticRegression(max_iter=3000).fit(X, y).predict_proba(Xd)[:, 1]
        cuts = np.quantile(P3, np.linspace(0, 1, 11)[1:-1])
        D.loc[dv, "dec"] = np.searchsorted(cuts, pd_, side="right")
    return D, cfg


def load_cases(spec, D):
    if spec == "all_train":
        ids = D.index[D.split == "train"]
    else:
        ids = pd.Index([l.strip() for l in open(spec) if l.strip() and not l.startswith("#")]).drop_duplicates()
    n0 = len(ids)
    nt = int(ids.str.startswith("test").sum())
    ids = ids[ids.isin(D.index)]
    return ids, dict(case_file=spec, n_listed=n0, n_test_dropped=nt, n_in_master=len(ids))


# ================================================================ route inputs
def tfm(x):
    x = np.asarray(x, float)
    return logit(x) if np.nanmin(x) >= 0 and np.nanmax(x) <= 1 else x


def read_route_rows(df, D, final, tag):
    df = df.copy()
    n0 = len(df)
    df["volume"] = df.volume.astype(str)
    keep = df.split.isin(["train", "dev"]) & ~df.volume.str.startswith("test")
    df = df[keep]
    if not final:
        df = df[df.split == "train"]
    if n0 - keep.sum():
        log(f"  [{tag}] dropped {n0 - keep.sum()} rows with split not train/dev (never used)")
    df = df[df.volume.isin(D.index)]
    if df.volume.duplicated().any():
        raise SystemExit(f"[{tag}] duplicated volume rows")
    df = df.set_index("volume")
    bad_split = (df.split != D.split.reindex(df.index)).sum()
    trn = df.split == "train"
    bad_fold = (df.fold[trn].astype(int) != D.fold.reindex(df.index[trn]).astype(int)).sum()
    if bad_split or bad_fold:
        raise SystemExit(f"[{tag}] split mismatch {bad_split} / fold mismatch {bad_fold} vs split.csv -> OOF not aligned, refusing")
    return df


def load_score_csv(path, D, final):
    df = pd.read_csv(path)
    miss = STD_COLS - set(df.columns)
    if miss:
        raise SystemExit(f"{path}: missing standard columns {miss}")
    if "variant" not in df:
        df["variant"] = os.path.splitext(os.path.basename(path))[0]
    if "score_bronchiectasis" not in df:
        df["score_bronchiectasis"] = np.nan
    out = {}
    for v, g in df.groupby(df.variant.astype(str)):
        out[v] = read_route_rows(g, D, final, f"{os.path.basename(path)}:{v}")[["score_pbt", "score_bronchiectasis"]]
    return out


def load_wide(path, variant, D, final):
    """adapter for wide OOF tables (one column per model, e.g. s0_eval/work/oof_scores_thickening.csv):
    path = 'pbt.csv[;bx.csv]', variant = 'pbt column[;bx column]'.  Needs volume (index) + fold; split taken from master;
    fold must equal split.csv fold.  A sibling dev_scores_* file is used only with --final."""
    paths = path.split(";"); cols = variant.split(";")
    out = None
    for i, (pth, col) in enumerate(zip(paths, cols)):
        parts = [pth] + ([pth.replace("oof_scores_", "dev_scores_")] if final and "oof_scores_" in pth else [])
        frames = []
        for q in parts:
            if not os.path.exists(q):
                continue
            w = pd.read_csv(q, index_col=0)
            w.index = w.index.astype(str)
            w = w[w.index.isin(D.index) & ~w.index.str.startswith("test")]
            mf = D.fold.reindex(w.index)
            w["fold"] = w["fold"].fillna(mf) if "fold" in w else mf
            frames.append(pd.DataFrame({"volume": w.index, "split": D.split.reindex(w.index).values,
                                        "fold": w.fold.values, "s": w[col].values}))
        df = read_route_rows(pd.concat(frames), D, final, f"{os.path.basename(pth)}:{col}")
        s_ = df.s.rename("score_pbt" if i == 0 else "score_bronchiectasis")
        out = s_.to_frame() if out is None else out.join(s_, how="outer")
    if "score_bronchiectasis" not in out:
        out["score_bronchiectasis"] = np.nan
    return {cols[0]: out}


def load_feature_table(path, D, final, regex=None):
    if os.path.isdir(path):
        rows = []
        for f in sorted(glob.glob(os.path.join(path, "*.json"))):
            try:
                j = json.load(open(f))
            except Exception:
                continue
            if j.get("status", "ok") != "ok" or not isinstance(j.get("feat"), dict):
                continue
            rows.append({"volume": j.get("volume", os.path.basename(f)[:-5]),
                         **{k: v for k, v in j["feat"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)}})
        X = pd.DataFrame(rows)
    elif path.endswith(".parquet"):
        X = pd.read_parquet(path)
    else:
        X = pd.read_csv(path)
    if X.empty:
        return None
    if "volume" not in X:
        X = X.rename(columns={X.columns[0]: "volume"})
    X["volume"] = X.volume.astype(str)
    X = X[~X.volume.str.startswith("test") & X.volume.isin(D.index)]
    X = X[D.split.reindex(X.volume).isin(["train", "dev"] if final else ["train"]).values]
    X = X.drop_duplicates("volume").set_index("volume")
    X = X.drop(columns=[c for c in ("split", "fold", "patient_id", "variant") if c in X], errors="ignore")
    X = X.apply(pd.to_numeric, errors="coerce")
    if regex:
        X = X[[c for c in X.columns if re.search(regex, c)]]
    X = X.loc[:, (X.notna().mean() >= .5) & (X.nunique() > 1)]  # unsupervised column filter (no labels used)
    return X


# ================================================================ stacking (strict OOF on split.csv folds)
class ColSel:
    """'H·B only' candidate: keep column 0 (logit H·B) only."""

    def __init__(self, m):
        self.m = m

    def predict_proba(self, X):
        return self.m.predict_proba(X[:, :1])


def fit_lr(X, y, groups, inner):
    """inner=True: candidates = LR(C) for C in C_GRID on all columns, plus 'H·B only' (column 0) — chosen by inner
    GroupKFold AUROC inside the outer training fold (so useless features fall back to H·B instead of adding noise)."""
    def pipe(C):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    if not inner:
        return pipe(1.0).fit(X, y), 1.0
    gkf = GroupKFold(n_splits=3)
    best, bc = -1, C_GRID[0]
    for C in C_GRID + ([] if inner == "noHB" else ["HB_only"]):
        pr = np.full(len(y), np.nan)
        for a, b in gkf.split(X, y, groups):
            if len(np.unique(y[a])) < 2:
                continue
            Xa, Xb = (X[a][:, :1], X[b][:, :1]) if C == "HB_only" else (X[a], X[b])
            pr[b] = pipe(1.0 if C == "HB_only" else C).fit(Xa, y[a]).predict_proba(Xb)[:, 1]
        ok = ~np.isnan(pr)
        sc = auroc(y[ok], pr[ok]) if ok.sum() > 10 else -1
        if sc > best + 1e-9:
            best, bc = sc, C
    if bc == "HB_only":
        return ColSel(pipe(1.0).fit(X[:, :1], y)), bc
    return pipe(bc).fit(X, y), bc


def stack(Dc, X, ycol, inner):
    """OOF stack on case-set rows Dc (index aligned with X rows).  Training rows: split=train, fold!=k, label not NaN
    (L1 可能 masked).  Prediction: train fold k (all rows incl. 可能); dev rows (if present) from an all-train fit."""
    X = np.asarray(X, float)
    y = Dc[ycol].values
    tr = (Dc.split == "train").values
    fo = Dc.fold.values
    grp = Dc.patient_id.values
    out = np.full(len(Dc), np.nan)
    Cs = []
    for k in np.unique(fo[tr]):
        fit = tr & (fo != k) & ~np.isnan(y)
        prd = tr & (fo == k)
        if len(np.unique(y[fit])) < 2:
            continue
        m, C = fit_lr(X[fit], y[fit].astype(int), grp[fit], inner)
        out[prd] = m.predict_proba(X[prd])[:, 1]
        Cs.append(C)
    dv = (Dc.split == "dev").values
    if dv.any():
        fit = tr & ~np.isnan(y)
        m, C = fit_lr(X[fit], y[fit].astype(int), grp[fit], inner)
        out[dv] = m.predict_proba(X[dv])[:, 1]
    return pd.Series(out, index=Dc.index), Cs


# ================================================================ metrics on a fixed case set (+ bootstrap)
class Pairs:
    """pos x neg age-matched pair matrices -> weighted 年齡配對 / 年齡+肺病數配對 for bootstrap replicates.
    Unweighted value is asserted equal to the verbatim pt_common.matched_auc / pbt3_eval.age_noth_matched."""

    def __init__(self, y, age, nb=None):
        ok = ~np.isnan(age)
        self.pos = np.where((y == 1) & ok)[0]
        self.neg = np.where((y == 0) & ok)[0]
        near = np.abs(age[self.pos][:, None] - age[self.neg][None]) <= AGE_TOL
        self.N = {"age": near.astype(np.float32)}
        if nb is not None:
            self.N["age_noth"] = (near & (nb[self.pos][:, None] == nb[self.neg][None])).astype(np.float32)

    def cmp(self, s):
        d = s[self.pos][:, None] - s[self.neg][None]
        return (d > 0).astype(np.float32) + np.float32(.5) * (d == 0)

    def point(self, s, key):
        C = self.cmp(s); N = self.N[key]
        den = N.sum(dtype=np.float64)
        return float((C * N).sum(dtype=np.float64) / den) if den else np.nan

    def boot(self, s, key, W):
        CN = self.cmp(s) * self.N[key]
        wp, wn = W[:, self.pos], W[:, self.neg]
        num = ((wp @ CN) * wn).sum(1, dtype=np.float64)
        den = ((wp @ self.N[key]) * wn).sum(1, dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den


class Ctx:
    def __init__(self, Dc, W, label):
        self.label = label
        self.idx = Dc.index
        y = Dc.y.values
        self.mp = ~np.isnan(y)
        self.y = y[self.mp]
        d = Dc[self.mp]
        self.kern = d.kernel.values; self.nb = d.noth_b.values; self.dec = d.dec.values
        self.age = d.age.values.astype(float); self.iso = d.iso.values.astype(bool)
        self.Wp = W[:, self.mp]
        self.P = Pairs(self.y, self.age, self.nb)
        self.ok = ~np.isnan(self.age)
        yb = Dc.ybx.values
        self.mb = ~np.isnan(yb)
        self.yb = yb[self.mb]; self.ageb = Dc.age.values[self.mb].astype(float)
        self.Wb = W[:, self.mb]
        self.Pb = Pairs(self.yb, self.ageb)
        self.cache = {}
        self.n = dict(n確定=int((self.y == 1).sum()), n陰性=int((self.y == 0).sum()),
                      n單純確定=int(((self.y == 1) & self.iso).sum()),
                      n支擴陽=int((self.yb == 1).sum()), n支擴陰=int((self.yb == 0).sum()))
        assert not np.isnan(self.dec).any(), "proxy decile missing on scored rows"

    def metrics(self, key, s_pbt, s_bx, boot=True):
        if key in self.cache:
            return self.cache[key]
        s = np.asarray(s_pbt, float)[self.mp]
        y, ok = self.y, self.ok
        r = {"AUROC": auroc(y, s), "年齡配對": matched_auc(y[ok], s[ok], self.age[ok])}
        r["kernel層內"], r["kernel涵蓋"] = strata_auc(y, s, self.kern, minp=20, minn=20)
        r["肺病數配對"], _ = strata_auc(y, s, self.nb, minp=5, minn=5)
        r["年齡+肺病數配對"] = age_noth_matched(y[ok], s[ok], self.age[ok], self.nb[ok])
        r["proxy十分位層內"], r["proxy涵蓋"] = strata_auc(y, s, self.dec, minp=10, minn=10)
        # self-check of the bootstrap pair matrices against the verbatim definitions
        assert abs(self.P.point(s, "age") - r["年齡配對"]) < 1e-6, "年齡配對 mismatch"
        assert abs(self.P.point(s, "age_noth") - r["年齡+肺病數配對"]) < 1e-6 or np.isnan(r["年齡+肺病數配對"])
        tr_neg = s[y == 0]
        thr = np.quantile(tr_neg, .80)
        pi = (y == 1) & self.iso
        r["spec80_單純確定敏感度"] = float((s[pi] >= thr).mean()) if pi.any() else np.nan
        r["spec80_單純確定命中"] = int((s[pi] >= thr).sum())
        r["spec80_確定敏感度"] = float((s[y == 1] >= thr).mean())
        B = {}
        if boot:
            B["AUROC"] = np.array([auroc(y, s, w) for w in self.Wp])
            B["年齡配對"] = self.P.boot(s, "age", self.Wp)
            B["kernel層內"] = np.array([strata_auc(y, s, self.kern, w, 20, 20)[0] for w in self.Wp])
            B["肺病數配對"] = np.array([strata_auc(y, s, self.nb, w, 5, 5)[0] for w in self.Wp])
            B["年齡+肺病數配對"] = self.P.boot(s, "age_noth", self.Wp)
            B["proxy十分位層內"] = np.array([strata_auc(y, s, self.dec, w, 10, 10)[0] for w in self.Wp])
            r["AUROC_lo"], r["AUROC_hi"] = np.nanpercentile(B["AUROC"], [2.5, 97.5])
        sb = None if s_bx is None else np.asarray(s_bx, float)[self.mb]
        if sb is not None and not np.isnan(sb).any() and len(np.unique(self.yb)) == 2:
            r["支擴AUROC"] = auroc(self.yb, sb)
            okb = ~np.isnan(self.ageb)
            r["支擴年齡配對"] = matched_auc(self.yb[okb], sb[okb], self.ageb[okb])
            if boot:
                B["支擴AUROC"] = np.array([auroc(self.yb, sb, w) for w in self.Wb])
                B["支擴年齡配對"] = self.Pb.boot(sb, "age", self.Wb)
        else:
            r["支擴AUROC"] = r["支擴年齡配對"] = np.nan
        self.cache[key] = (r, B)
        return r, B


def delta(a, b):
    """a, b = (point dict, boot dict) on the SAME Ctx -> Δ(a-b) + percentile CI."""
    (ra, Ba), (rb, Bb) = a, b
    out = {}
    for k in MET + BXM:
        if pd.isna(ra.get(k)) or pd.isna(rb.get(k)):
            out["Δ" + k] = out["Δ" + k + "_lo"] = out["Δ" + k + "_hi"] = np.nan
            continue
        out["Δ" + k] = ra[k] - rb[k]
        if k in Ba and k in Bb:
            dd = Ba[k] - Bb[k]
            dd = dd[np.isfinite(dd)]
            out["Δ" + k + "_lo"], out["Δ" + k + "_hi"] = np.percentile(dd, [2.5, 97.5]) if len(dd) else (np.nan, np.nan)
    out["Δspec80_單純確定命中(例)"] = ra["spec80_單純確定命中"] - rb["spec80_單純確定命中"]
    return out


# ================================================================ registry / discovery
def read_registry(path):
    if not path or not os.path.exists(path):
        return []
    R = []
    for ln in open(path):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        p = ln.rstrip("\n").split("\t")
        if p[0] == "name":
            continue
        p += [""] * (8 - len(p))
        R.append(dict(name=p[0], role=p[1] or "other", kind=p[2], path=p[3], variant=p[4] or None,
                      fused=p[5].strip() == "1" if p[5].strip() else None, primary=p[6].strip() == "1",
                      feat_regex=p[7] or None, src="registry"))
    return R


def discover(reg):
    taken = {os.path.realpath(r["path"]) for r in reg}
    R = []
    for role, d in (("s0", PW + "/s0_eval"), ("a1", PW + "/a1_pilot"), ("measure", PW + "/measure")):
        if not os.path.isdir(d):
            continue
        for f in sorted(glob.glob(d + "/**/*.csv", recursive=True)):
            if os.path.realpath(f) in taken or "/logs/" in f:
                continue
            try:
                cols = set(pd.read_csv(f, nrows=0).columns)
            except Exception:
                continue
            if STD_COLS <= cols:
                R.append(dict(name=f"{role}:{os.path.splitext(os.path.basename(f))[0]}", role=role, kind="score", path=f,
                              variant=None, fused=None, primary=False, feat_regex=None, src="discover"))
        if role == "measure":
            tabs = [f for f in sorted(glob.glob(d + "/tables/*feat*.csv")) if os.path.realpath(f) not in taken
                    and "volume" in pd.read_csv(f, nrows=0).columns and not STD_COLS <= set(pd.read_csv(f, nrows=0).columns)]
            tabs += [f for f in sorted(glob.glob(d + "/tables/*feat*.parquet")) if os.path.realpath(f) not in taken]
            if not tabs and os.path.isdir(d + "/work/feat") and os.path.realpath(d + "/work/feat") not in taken:
                tabs = [d + "/work/feat"]
            for f in tabs:
                R.append(dict(name=f"measure:{os.path.basename(f.rstrip('/'))}", role="measure", kind="feature", path=f,
                              variant=None, fused=False, primary=False, feat_regex=None, src="discover"))
    return R


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--registry", default=CMP + "/routes.tsv")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--upper", action="store_true")
    ap.add_argument("--final", action="store_true", help="also evaluate dev (direction only; verdict stays OOF)")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--no-gates", action="store_true")
    a = ap.parse_args()
    out = f"{CMP}/tables/{a.tag}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    D, cfg = load_base(a.final)
    ids, cinfo = load_cases(a.cases, D)
    sets = ["train"] + (["dev"] if a.final else [])
    Dc = D.loc[ids]
    Dc = Dc[Dc.split.isin(sets)]
    log("case set", cinfo, {s: int((Dc.split == s).sum()) for s in sets})

    # ---------------- build routes -> gate scores (pbt, bx) on the case set
    reg = read_registry(a.registry)
    routes = reg + (discover(reg) if a.discover else [])
    SC = {}   # name -> dict(role, pbt Series, bx Series|None, info)
    COV = []

    def add(name, role, pbt, bx, info):
        pbt = pbt.reindex(Dc.index); bxs = None if bx is None else bx.reindex(Dc.index)
        SC[name] = dict(role=role, pbt=pbt, bx=bxs, info=info)

    add("H·B", "hb", Dc.HB, Dc.HBbx, dict(kind="baseline", src=cfg["stacker"]))
    FEATS = {}
    for r in routes:
        log("route", r)
        if r["kind"] in ("score", "wide"):
            if not os.path.exists(r["path"].split(";")[0]):
                COV.append(dict(route=r["name"], role=r["role"], status="檔案不存在", path=r["path"])); continue
            V = load_score_csv(r["path"], D, a.final) if r["kind"] == "score" else load_wide(r["path"], r["variant"], D, a.final)
            for v, df in V.items():
                if r["variant"] and r["kind"] == "score" and v != r["variant"]:
                    continue
                nm = r["name"] if (len(V) == 1 or r["variant"]) else f"{r['name']}[{v}]"
                fused = r["fused"] if r["fused"] is not None else bool(re.search(FUSED_RE, v))
                df = df.reindex(Dc.index).dropna(how="all")
                sub = Dc.loc[df.index]
                cov = dict(route=nm, role=r["role"], kind="score", variant=v, fused=fused, path=r["path"], primary=r["primary"],
                           n_case_set=len(Dc), n_covered=len(sub), n確定=int((sub.y == 1).sum()), n陰性=int((sub.y == 0).sum()),
                           has_bx=bool(df.score_bronchiectasis.notna().any()))
                if cov["n確定"] < GATE["MIN_POS"] or cov["n陰性"] < GATE["MIN_NEG"]:
                    COV.append({**cov, "status": "輸出不足（<30 確定或陰性）"}); continue
                COV.append({**cov, "status": "ok"})
                bxv = df.score_bronchiectasis if cov["has_bx"] else None
                if fused:
                    add(nm, r["role"], df.score_pbt, bxv, cov)
                    FEATS[nm] = pd.DataFrame({"s": tfm(df.score_pbt.dropna().values)}, index=df.score_pbt.dropna().index)
                else:
                    add(nm + "（單獨）", r["role"] + "_raw", df.score_pbt, bxv, cov)
                    ip = df.score_pbt.dropna().index
                    sp, _ = stack(sub.loc[ip], np.c_[logit(sub.loc[ip, "HB"].values), tfm(df.score_pbt[ip].values)], "y", inner=False)
                    sb = None
                    if bxv is not None:
                        ib = bxv.dropna().index
                        sb, _ = stack(sub.loc[ib], np.c_[logit(sub.loc[ib, "HBbx"].values), tfm(bxv[ib].values)], "ybx", inner=False)
                    add(nm + "+HB", r["role"], sp, sb, {**cov, "stack": "LR C=1 [logit H·B, t(score)]"})
                    FEATS[nm + "+HB"] = pd.DataFrame({"s": tfm(df.score_pbt.dropna().values)}, index=df.score_pbt.dropna().index)
        elif r["kind"] == "feature":
            if not os.path.exists(r["path"]):
                COV.append(dict(route=r["name"], role=r["role"], status="檔案不存在", path=r["path"])); continue
            X = load_feature_table(r["path"], D, a.final, r["feat_regex"])
            X = None if X is None else X.reindex(Dc.index).dropna(how="all")
            sub = Dc.loc[[] if X is None else X.index]
            cov = dict(route=r["name"] + "+HB", role=r["role"], kind="feature", path=r["path"], primary=r["primary"],
                       n_case_set=len(Dc), n_covered=len(sub), n確定=int((sub.y == 1).sum()), n陰性=int((sub.y == 0).sum()),
                       n_feat=0 if X is None else X.shape[1], has_bx=True)
            if X is None or cov["n確定"] < GATE["MIN_POS"] or cov["n陰性"] < GATE["MIN_NEG"]:
                COV.append({**cov, "status": "輸出不足（<30 確定或陰性）"}); continue
            COV.append({**cov, "status": "ok"})
            sp, Cs = stack(sub, np.c_[logit(sub.HB.values), X.values], "y", inner=True)
            sb, Cb = stack(sub, np.c_[logit(sub.HBbx.values), X.values], "ybx", inner=True)
            log(f"  [{r['name']}] inner-CV choice per outer fold: 增厚 {Cs}  支擴 {Cb}")
            COV[-1]["inner_choice_pbt"] = str(Cs); COV[-1]["inner_choice_bx"] = str(Cb)
            add(r["name"] + "+HB", r["role"], sp, sb, {**cov, "stack": "LR [logit H·B, feats], inner-CV C", "C_pbt": Cs, "C_bx": Cb})
            so, _ = stack(sub, X.values, "y", inner="noHB")
            add(r["name"] + "（單獨）", r["role"] + "_raw", so, None, cov)
            FEATS[r["name"] + "+HB"] = X
        else:
            raise SystemExit(f"unknown kind {r['kind']}")

    # ---------------- upper reference: H·B + the other 17 TRUE labels (no image)
    if a.upper:
        oth = ["lab_" + f for f in FINDINGS if f != F]                 # 17 others for 增厚
        othb = ["lab_" + f for f in FINDINGS if f != "bronchiectasis"]  # 17 others for 支擴 (incl. v6 增厚)
        Lb = Dc
        info = dict(kind="upper", note="用到其他 17 類真實標籤（報告衍生），不是可部署的模型")
        p, _ = stack(Dc, Dc[oth].values, "y", inner=False)
        pb, _ = stack(Dc, Lb[othb].values, "ybx", inner=False)
        add("上限參考：17 類真實標籤 proxy（不看影像）", "upper", p, pb, info)
        p, _ = stack(Dc, np.c_[logit(Dc.HB.values), Dc[oth].values], "y", inner=False)
        pb, _ = stack(Dc, np.c_[logit(Dc.HBbx.values), Lb[othb].values], "ybx", inner=False)
        add("上限參考：H·B＋17 類 proxy", "upper", p, pb, info)
        ag = Dc.age.fillna(50).values[:, None] / 50
        p, _ = stack(Dc, np.c_[logit(Dc.HB.values), Dc[oth].values, ag], "y", inner=False)
        pb, _ = stack(Dc, np.c_[logit(Dc.HBbx.values), Lb[othb].values, ag], "ybx", inner=False)
        add("上限參考：H·B＋17 類 proxy＋年齡", "upper", p, pb, info)

    # ---------------- combined route for D1: A1 + 量測 + H·B (needs both)
    def primary(role):
        c = [n for n, v in SC.items() if v["role"] == role]
        if not c:
            return None, None
        pr = [n for n in c if v_info(n).get("primary")]
        if pr:
            return pr[0], "registry primary"
        if len(c) == 1:
            return c[0], "唯一"
        return c, "多個（以 OOF Δproxy 挑選，樂觀）"

    def v_info(n):
        return SC[n]["info"]

    pm, _ = primary("measure"); pa, _ = primary("a1")
    if isinstance(pm, str) and isinstance(pa, str) and pm in FEATS and pa in FEATS:
        common = Dc.index.intersection(SC[pm]["pbt"].dropna().index).intersection(SC[pa]["pbt"].dropna().index)
        sub = Dc.loc[common]
        if (sub.y == 1).sum() >= GATE["MIN_POS"] and (sub.y == 0).sum() >= GATE["MIN_NEG"]:
            Xm = FEATS[pm].reindex(common).values; Xa = FEATS[pa].reindex(common).values
            sp, _ = stack(sub, np.c_[logit(sub.HB.values), Xa, Xm], "y", inner=True)
            add("A1＋量測＋H·B", "combo", sp, None, dict(kind="combo", n_covered=len(sub)))

    # ---------------- evaluate: every route vs H·B on its own coverage (paired), per split
    CTX = {}

    def ctx_for(index, setn):
        key = (setn, hash(tuple(sorted(index))))
        if key not in CTX:
            d = Dc.loc[index]
            d = d[d.split == setn]
            W = boot_counts(d.patient_id.values, a.nboot, 0 if setn == "train" else 1)
            CTX[key] = Ctx(d, W, setn)
        return CTX[key]

    def score_on(name, ctx):
        v = SC[name]
        p = v["pbt"].reindex(ctx.idx).values
        b = None if v["bx"] is None else v["bx"].reindex(ctx.idx).values
        return ctx.metrics(name, p, b)

    ROWS, DROWS = [], []
    for setn in sets:
        lab = "OOF" if setn == "train" else "dev"
        for nm, v in SC.items():
            cov_idx = v["pbt"].dropna().index
            if v["bx"] is not None:  # rows with only a 支擴 score (e.g. L1 可能) still count for the 支擴 metrics
                xb = v["bx"].dropna().index
                cov_idx = cov_idx.union(xb[Dc.y.reindex(xb).isna().values])
            cov_idx = cov_idx[(Dc.split.reindex(cov_idx) == setn).values]
            if Dc.loc[cov_idx].y.notna().values.sum() and v["pbt"].reindex(cov_idx)[Dc.y.reindex(cov_idx).notna().values].isna().any():
                cov_idx = cov_idx[v["pbt"].reindex(cov_idx).notna().values | Dc.y.reindex(cov_idx).isna().values]
            if len(cov_idx) == 0:
                continue
            ctx = ctx_for(cov_idx, setn)
            if ctx.n["n確定"] < 5 or ctx.n["n陰性"] < 5:
                continue
            r, B = score_on(nm, ctx)
            rb, Bb = score_on("H·B", ctx)
            full = len(cov_idx) == int((Dc.split == setn).sum())
            ROWS.append({"set": lab, "route": nm, "role": v["role"], "覆蓋": "全部" if full else f"{len(cov_idx)}/{int((Dc.split == setn).sum())}",
                         **ctx.n, **{k: r.get(k) for k in ["AUROC", "AUROC_lo", "AUROC_hi"] + MET[1:] + BXM +
                                     ["kernel涵蓋", "proxy涵蓋", "spec80_單純確定敏感度", "spec80_單純確定命中", "spec80_確定敏感度"]}})
            if nm != "H·B":
                d = delta((r, B), (rb, Bb))
                DROWS.append({"set": lab, "route": nm, "role": v["role"], "比較對象": "H·B（同一批病例）", "n確定": ctx.n["n確定"],
                              "n陰性": ctx.n["n陰性"], "H·B_AUROC(同集)": rb["AUROC"], "H·B_proxy十分位層內(同集)": rb["proxy十分位層內"],
                              "H·B_支擴AUROC(同集)": rb["支擴AUROC"], **d})
            log(f"{lab} {nm}: AUROC {r['AUROC']:.4f} proxy {r['proxy十分位層內']:.4f} n={ctx.n}")
    R = pd.DataFrame(ROWS); DL = pd.DataFrame(DROWS)

    # ---------------- route-vs-route (G2: A1 vs S0; D1: A1+量測 vs 量測), paired on the intersection
    PROWS = []

    def pair(a_, b_, why, setn="train"):
        if a_ not in SC or b_ not in SC:
            return None
        idx = SC[a_]["pbt"].dropna().index.intersection(SC[b_]["pbt"].dropna().index)
        idx = idx[Dc.split.reindex(idx) == setn]
        if len(idx) == 0:
            return None
        ctx = ctx_for(idx, setn)
        if ctx.n["n確定"] < 5:
            return None
        d = delta(score_on(a_, ctx), score_on(b_, ctx))
        row = {"set": "OOF" if setn == "train" else "dev", "A": a_, "B": b_, "用途": why, "n確定": ctx.n["n確定"], "n陰性": ctx.n["n陰性"], **d}
        PROWS.append(row)
        return row

    # pick primaries (OOF Δproxy if ambiguous)
    def pick(role):
        c, how = primary(role)
        if c is None or isinstance(c, str):
            return c, how
        sub = DL[(DL.set == "OOF") & DL.route.isin(c)] if not DL.empty else DL
        return (sub.sort_values("Δproxy十分位層內").route.iloc[-1] if len(sub) else None), how

    P = {role: pick(role) for role in ("measure", "a1", "s0")}
    g2 = pair(P["a1"][0], P["s0"][0], "G2：A1 必須贏凍結") if P["a1"][0] and P["s0"][0] else None
    d1 = pair("A1＋量測＋H·B", P["measure"][0], "D1：A1＋量測 vs 只用量測") if P["measure"][0] and "A1＋量測＋H·B" in SC else None
    if P["a1"][0] and P["measure"][0]:
        pair(P["a1"][0], P["measure"][0], "參考：A1 vs 量測（同一批病例）")
    if a.final:
        for setn in ("dev",):
            if P["a1"][0] and P["s0"][0]:
                pair(P["a1"][0], P["s0"][0], "G2（dev，只看方向）", setn)
    PR = pd.DataFrame(PROWS)

    # ---------------- gates
    def drow(name):
        if DL.empty:
            return None
        x = DL[(DL.set == "OOF") & (DL.route == name)]
        return None if x.empty else x.iloc[0]

    def g1(d):
        return bool(d["ΔAUROC"] >= GATE["G1_dAUC"] and d["ΔAUROC_lo"] > 0 and d["Δproxy十分位層內"] >= GATE["G1_dProxy"]
                    and d["Δproxy十分位層內_lo"] > 0)

    def g3(d):
        if pd.isna(d.get("Δ支擴AUROC")):
            return None
        return bool(d["Δ支擴AUROC"] >= GATE["G3_dAUC"] and d["Δ支擴AUROC_lo"] > 0 and d["Δ支擴年齡配對"] > 0)

    V = {"gates_thresholds": GATE, "primary": {k: list(v) for k, v in P.items()}}
    txt = []
    dm = drow(P["measure"][0]) if P["measure"][0] else None
    da = drow(P["a1"][0]) if P["a1"][0] else None
    ds = drow(P["s0"][0]) if P["s0"][0] else None
    meas = None if dm is None else g1(dm)
    V["measure"] = None if dm is None else dict(route=P["measure"][0], G1式過閘=meas, G3=g3(dm), n確定=int(dm["n確定"]),
                                                 ΔAUROC=dm["ΔAUROC"], Δproxy=dm["Δproxy十分位層內"])
    if ds is not None:
        V["s0"] = dict(route=P["s0"][0], Δproxy=ds["Δproxy十分位層內"], Δproxy_lo=ds["Δproxy十分位層內_lo"],
                       A1先驗下修=bool(ds["Δproxy十分位層內"] <= GATE["S0_prior_dProxy"]), G1式=g1(ds), G3式=g3(ds))
    a1 = None
    if da is not None:
        G1 = g1(da); G3 = g3(da)
        G2 = None if g2 is None else bool(g2["Δproxy十分位層內"] >= GATE["G2_dProxy"])
        stop = bool((da["ΔAUROC"] < GATE["STOP_dAUC"] or not da["Δproxy十分位層內_lo"] > 0) and not G3)
        a1 = bool(G1 and G2) if G2 is not None else (False if not G1 else None)
        V["a1"] = dict(route=P["a1"][0], G1=G1, G2=G2, G3=G3, 停損=stop, A1過閘=a1, n確定=int(da["n確定"]))
    # D1 table
    if meas is None or (da is None):
        dec = "未判定：" + "、".join(x for x, ok in (("量測", meas is not None), ("A1", da is not None)) if not ok) + " 尚無可比較的輸出"
        if meas is not None and da is None:
            dec += f"（量測目前 {'過' if meas else '沒過'}閘）"
        if da is not None and meas is None:
            dec += f"（A1 目前 {'過' if a1 else ('沒過' if a1 is False else 'G2 未判定')}閘）"
    elif a1 is None:
        dec = "未判定：A1 的 G2 需要 S0 輸出"
    elif meas and not a1:
        dec = "只做量測＋融合，A1 停止"
    elif meas and a1:
        if d1 is None:
            dec = "量測與 A1 都過閘；D1 需要 A1＋量測 與 量測 的同批病例配對（目前交集不足）"
        elif d1["Δproxy十分位層內"] >= GATE["D1_dProxy"] and d1["Δproxy十分位層內_lo"] > 0:
            dec = "全量 A1＋C1"
        else:
            dec = "只做量測（便宜）"
    elif (not meas) and a1:
        dec = "全量 A1（不加 C1，或把 C1 換成 Dataset117 wall 的簡化壁厚）"
    else:
        dec = "結論：在報告標籤下這一類已碰到天花板；停止，改談標籤定義（例如只用 clear）"
    if V.get("a1") and V["a1"]["G3"] and not V["a1"]["A1過閘"]:
        dec += "；但 A1 支擴頭過 G3 → 全量 A1 仍值得做（PLAN §4-4）"
    if V.get("a1") and V["a1"]["停損"]:
        dec += "；A1 觸發停損條件（G1 主 Δ<+.005 或 proxy Δ CI 跨 0，且 G3 沒過）"
    V["D1_決策"] = dec
    if a.no_gates:
        V["D1_決策"] = "（此次執行為驗證，不做閘門判定）"

    # ---------------- write
    COVd = pd.DataFrame(COV)
    R.to_csv(out + "/metrics.csv", index=False); DL.to_csv(out + "/delta_vs_HB.csv", index=False)
    PR.to_csv(out + "/pairwise.csv", index=False); COVd.to_csv(out + "/coverage.csv", index=False)
    meta = dict(tag=a.tag, time=time.strftime("%Y-%m-%d %H:%M"), case_info=cinfo, sets=sets, nboot=a.nboot,
                label=cfg["label_done"]["version"] + " y3_L1", baseline=cfg["best_score_id"], verdict=V,
                n_train=int((Dc.split == "train").sum()), test_locked="never read", dev_used=a.final)
    json.dump(meta, open(out + "/gates.json", "w"), ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    write_md(out, meta, R, DL, PR, COVd, V)
    log(f"done in {time.time() - t0:.0f}s -> {out}")


def ci(d, k):
    v = d.get("Δ" + k)
    if pd.isna(v):
        return "–"
    lo, hi = d.get("Δ" + k + "_lo"), d.get("Δ" + k + "_hi")
    s = f"{v:+.3f}"
    if pd.notna(lo):
        s += f" [{lo:+.3f}, {hi:+.3f}]"
    return s


def write_md(out, meta, R, DL, PR, COVd, V):
    L = [f"# 支氣管周圍增厚：路線配對比較（{meta['tag']}）", "",
         f"- 時間 {meta['time']}；病例集 `{meta['case_info']['case_file']}`（列出 {meta['case_info']['n_listed']}，在 train/dev 內 "
         f"{meta['case_info']['n_in_master']}；本次使用 train {meta['n_train']} 例）",
         f"- 標籤 {meta['label']}（確定 vs 陰性，可能不計分）；支擴用原 18 類標籤；基準 H·B = `{meta['baseline']}`",
         f"- train OOF 為判定依據；配對病人 bootstrap {meta['nboot']} 次；dev {'有評估（只看方向，不改判定）' if meta['dev_used'] else '未使用'}；test_locked 未讀",
         "- 指標定義：pbt3_eval.py 的 metric-helper 區塊原樣執行（與 as_paired.py 相同）；proxy 十分位 = 全 train 的 P3 十分位",
         ""]
    if not COVd.empty:
        L += ["## 各路線輸出覆蓋", "", "| 路線 | 角色 | 類型 | 覆蓋/病例集 | n確定 | n陰性 | 狀態 |", "|---|---|---|---|---|---|---|"]
        for _, c in COVd.iterrows():
            L.append(f"| {c.get('route')} | {c.get('role')} | {c.get('kind', '')} | {c.get('n_covered', '–')}/{c.get('n_case_set', '–')} | "
                     f"{c.get('n確定', '–')} | {c.get('n陰性', '–')} | {c.get('status')} |")
        L.append("")
    for st in R.set.unique() if len(R) else []:
        d = R[R.set == st]
        L += [f"## {st}：各分數（每列在自己覆蓋的病例上）", "",
              "| 分數 | 覆蓋 | n確定/陰性 | AUROC [95% CI] | 年齡配對 | kernel層內 | 肺病數配對 | 年齡+肺病數配對 | proxy十分位層內 | 單純確定 spec.80 敏感度 | 支擴 AUROC | 支擴年齡配對 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in d.iterrows():
            L.append(f"| {r.route} | {r['覆蓋']} | {r.n確定}/{r.n陰性} | {fmt(r.AUROC)} [{fmt(r.AUROC_lo)}, {fmt(r.AUROC_hi)}] | {fmt(r['年齡配對'])} | "
                     f"{fmt(r['kernel層內'])} | {fmt(r['肺病數配對'])} | {fmt(r['年齡+肺病數配對'])} | {fmt(r['proxy十分位層內'])} | "
                     f"{fmt(r['spec80_單純確定敏感度'])} ({r['spec80_單純確定命中']}/{r['n單純確定']}) | {fmt(r['支擴AUROC'])} | {fmt(r['支擴年齡配對'])} |")
        L.append("")
        dd = DL[DL.set == st] if len(DL) else DL
        if len(dd):
            L += [f"## {st}：Δ vs H·B（同一批病例配對，[95% CI]）", "",
                  "| 分數 | n確定 | ΔAUROC | Δ年齡配對 | Δkernel層內 | Δ肺病數配對 | Δ年齡+肺病數配對 | Δproxy十分位層內 | Δ單純確定命中(例) | Δ支擴AUROC | Δ支擴年齡配對 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for _, r in dd.iterrows():
                L.append(f"| {r.route} | {r.n確定} | " + " | ".join(ci(r, k) for k in MET) +
                         f" | {int(r['Δspec80_單純確定命中(例)']):+d} | {ci(r, '支擴AUROC')} | {ci(r, '支擴年齡配對')} |")
            L.append("")
    if len(PR):
        L += ["## 路線之間（同一批病例配對）", "", "| 用途 | A | B | set | n確定 | ΔAUROC | Δproxy十分位層內 | Δ肺病數配對 | Δ支擴AUROC |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in PR.iterrows():
            L.append(f"| {r['用途']} | {r.A} | {r.B} | {r.set} | {r.n確定} | {ci(r, 'AUROC')} | {ci(r, 'proxy十分位層內')} | {ci(r, '肺病數配對')} | {ci(r, '支擴AUROC')} |")
        L.append("")
    g = V["gates_thresholds"]
    L += ["## 閘門判定（PLAN.md §5，只看 train OOF）", "",
          f"- G1（增厚）：主 ΔAUROC ≥ +{g['G1_dAUC']:.3f} 且 CI>0，且 proxy 十分位層內 Δ ≥ +{g['G1_dProxy']:.3f} 且 CI>0（量測路線用同一門檻）",
          f"- G2：A1 堆疊 − S0（H·B＋凍結嵌入）proxy 十分位層內 Δ ≥ +{g['G2_dProxy']:.3f}",
          f"- G3（支擴）：Δ支擴AUROC ≥ +{g['G3_dAUC']:.2f} 且 CI>0，且 Δ支擴年齡配對 > 0",
          f"- 停損：G1 主 Δ < +{g['STOP_dAUC']:.3f} 或 proxy Δ CI 跨 0，且 G3 沒過；D1 兩者都過時看 A1＋量測 − 量測 proxy Δ ≥ +{g['D1_dProxy']:.2f}（CI>0）",
          "", "```", json.dumps({k: v for k, v in V.items() if k != "gates_thresholds"}, ensure_ascii=False, indent=1, default=str), "```", "",
          f"**D1 決策建議：{V['D1_決策']}**", ""]
    small = [r for r in (V.get("measure"), V.get("a1")) if r and r.get("n確定", 999) < g["SMALL_POS"]]
    if small:
        L.append(f"> 注意：{', '.join(r['route'] for r in small)} 的配對集確定 < {g['SMALL_POS']} 例，CI 很寬，判定以保守解讀。")
    if (R.role == "upper").any() if len(R) else False:
        L += ["", "> 上限參考列用到其他 17 類的**真實標籤**（報告衍生、不看影像），只代表標籤天花板，不是可部署模型。"]
    open(out + "/summary.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
