#!/usr/bin/env python3
"""Method 2 (no RADAR) fracture = stk_B_S5 on arm fracture_ycs (labels y_cs), full-train refit + SAVE every component.
Recipe copied verbatim from lab26_5mm/code/lab26_heads.py (5mm) / lab26_thin_best/code/heads.py (thin):
  A_lr  (S5) = Head(C=0.01,'balanced') on S5 blocks SPEC['fracture'].blocks
  B_unit     = 40 per-unit Head(C=0.01,'balanced') on B_unit tokens; each unit score z-scored by TRAIN-OOF mean/sd; nanmean
  stk_B_S5   = LR(C=0.1,'balanced',max_iter=300) on [B_unit, A_lr] train-OOF scores, z-scored by train stats; final model fit on all train OOF
  Platt      = LR(C=1e6) on train-OOF stk_B_S5 logit vs y (lab26_post rule); thresholds (5mm only) = lab26_post F1 / Youden over 197 train-OOF quantiles
Base models deployed = full-train fits (= the 'val_refit' scores in the original); stacker/z-stats/Platt use train OOF (as original).
Only train/val (whitelist); test never opened. Existing files only read; output dir must not already contain files."""
import argparse, json, sys, time, hashlib, warnings, resource
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); sys.path.insert(0, str(M5 / "code/m5mm"))
from s5b_heads import Head  # noqa
from s5_common import whitelist, SPEC  # noqa
warnings.filterwarnings("ignore")
CFG = {"5mm": dict(S5DIR=M5 / "oof5/s5feat", TOKDIR=M5 / "fracture_improve/head/tok", TOKMETA=M5 / "feat5/token_meta.csv",
                   OUT=M5 / "lab26_5mm/models_m2/fracture", ORIG=M5 / "lab26_5mm/cand/fracture_ycs_allscores.npz", NOTION=0.823, THR=True,
                   recipe="lab26_5mm/code/lab26_heads.py"),
       "thin": dict(S5DIR=M5 / "thin26/root/oof5/s5feat", TOKDIR=M5 / "lab26_thin_best/tok", TOKMETA=M5 / "thin26/root/feat5/token_meta.csv",
                    OUT=M5 / "lab26_thin_best/models_m2/fracture", ORIG=M5 / "lab26_thin_best/cand/fracture_ycs_allscores.npz", NOTION=0.830, THR=False,
                    recipe="lab26_thin_best/code/heads.py")}
BLOCKS = SPEC["fracture"]["blocks"]
LABELS = M5 / "oof5_split/labels/labels_cs_fracture_trval.csv"; BENCH = M5 / "lab26_bench14/labels/labels_bench14_trval.csv"


def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
def auc(y, s):
    k = ~np.isnan(y) & ~np.isnan(s); return roc_auc_score(y[k], s[k]) if k.sum() and y[k].min() != y[k].max() else np.nan
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def load_s5(S5DIR, ids):
    lay = json.load(open(S5DIR / "blocks.json"))["blocks"]; Xs, Ps, pid = [], [], []
    for p in sorted(S5DIR.glob("part_*of*.npz")):
        if ".tmp" in p.name: continue
        z = np.load(p); pid += list(z["ids"])
        xs = [z["X"][:, lay[b]["start"]:lay[b]["start"] + lay[b]["n"]].astype(np.float32) for b in BLOCKS]
        ps = [z["present"][:, lay[b]["start"]:lay[b]["start"] + lay[b]["n"]] for b in BLOCKS]
        Xs.append(np.concatenate([x.reshape(len(x), -1) for x in xs], 1)); Ps.append(np.concatenate([np.repeat(pp, 448, 1) for pp in ps], 1))
    X = np.concatenate(Xs); P = np.concatenate(Ps); o = pd.Series(np.arange(len(pid)), index=pid).reindex(ids).values
    assert not np.isnan(o.astype(float)).any(); o = o.astype(int); X = X[o]; P = P[o]; X[~P] = np.nan
    return X, {b: lay[b] for b in BLOCKS}


def load_tok(TOKDIR, TOKMETA, ids):
    I, X, Mk = [], [], []
    for p in sorted(TOKDIR.glob("p*.npz")):
        if ".tmp" in p.name: continue
        z = np.load(p, allow_pickle=True); I += [str(i) for i in z["ids"]]; X.append(z["X"]); Mk.append(z["M"]); sel = z["sel"]
    X = np.concatenate(X); Mk = np.concatenate(Mk); o = pd.Series(np.arange(len(I)), index=I).reindex(ids).values.astype(int); X = X[o]; Mk = Mk[o]
    tm = pd.read_csv(TOKMETA).set_index("tok").loc[sel].reset_index()
    units = [("bone3", u) for u in pd.unique(tm[tm.group == "bone3"].unit)] + [("rib3", u) for u in pd.unique(tm[tm.group == "rib3"].unit)] + \
            [("ru_pelvis_fx", u) for u in pd.unique(tm[tm.group == "ru_pelvis_fx"].unit)] + [("organ3", "lumbar_spine")]
    return X, Mk, sel, tm, units


def unit_x(X, Mk, tm, g, u):
    ix = np.where((tm.group == g) & (tm.unit == u))[0]; x = X[:, ix].astype(np.float32); x[~Mk[:, ix]] = np.nan; return ix, x.reshape(len(X), -1)


def cand_with_model(x, y, split, fold, C=0.01, threads=None):
    if threads:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=threads): return cand_with_model(x, y, split, fold, C)
    """= run_cand(Head(C,'balanced')) (5 OOF folds + full-train refit scoring val) and returns the full-train Head."""
    n = len(y); s = np.full(n, np.nan); trl = (split == "train") & ~np.isnan(y)
    for k in range(5):
        f = np.where(trl & (fold != k))[0]; e = np.where((split == "train") & (fold == k))[0]; s[e] = Head(C, "balanced").fit(x, None, y, f).score(x, None, e)
    f = np.where(trl)[0]; e = np.where(split == "val")[0]; h = Head(C, "balanced").fit(x, None, y, f); s[e] = h.score(x, None, e)
    return s, dict(mu=h.mu.astype(np.float64), sd=h.sd.astype(np.float64), coef=h.lr.coef_[0].astype(np.float64), intercept=float(h.lr.intercept_[0]), C=C)


def main():
    global T0
    ap = argparse.ArgumentParser(); ap.add_argument("--setting", required=True, choices=list(CFG)); ap.add_argument("--nj", type=int, default=16)
    ap.add_argument("--out", default=None, help="override output dir (must be new/empty)")
    ap.add_argument("--s5-threads", type=int, default=3, help="BLAS threads for S5 LR (original: OMP=3)")
    ap.add_argument("--unit-threads", type=int, default=2, help="BLAS threads per B_unit worker (original: loky 16 cpu // 6 jobs = 2)"); a = ap.parse_args()
    cfg = CFG[a.setting]; T0 = time.time(); OUT = Path(a.out) if a.out else cfg["OUT"]
    import os; print("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS"), "(original lab26 fracture runs used 3; S5 LR is thread-count sensitive)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); assert not any(OUT.iterdir()), f"{OUT} not empty: refusing to overwrite"
    ids, _ = whitelist(M5); ids = np.array(ids)
    fo = pd.read_csv(M5 / "oof5/folds.csv").set_index("study_id").reindex(ids); fold = fo.fold.values.astype(int); split = fo.split.values
    assert set(split) <= {"train", "val"}
    y = pd.read_csv(LABELS).set_index("study_id")["y_cs"].reindex(ids).values.astype(float)
    tr = split == "train"; va = split == "val"
    # ---- S5 (A_lr)
    XA, lay = load_s5(cfg["S5DIR"], ids); log("S5", XA.shape)
    sA, mA = cand_with_model(XA, y, split, fold, threads=a.s5_threads); del XA; log("A_lr train-OOF", f"{auc(y[tr], sA[tr]):.4f}", "val", f"{auc(y[va], sA[va]):.4f}")
    # ---- B_unit
    X, Mk, sel, tm, units = load_tok(cfg["TOKDIR"], cfg["TOKMETA"], ids); log("tok", X.shape, "units", len(units)); assert len(units) == 40
    jobs = [unit_x(X, Mk, tm, g, u) for g, u in units]; del X, Mk
    res = Parallel(n_jobs=a.nj)(delayed(cand_with_model)(x, y, split, fold, 0.01, a.unit_threads) for _, x in jobs); log("B_unit units done")
    SU = [r[0] for r in res]; zmu = np.array([np.nanmean(s[tr]) for s in SU]); zsd = np.array([np.nanstd(s[tr]) + 1e-9 for s in SU])
    B = np.nanmean(np.stack([(s - m) / d for s, m, d in zip(SU, zmu, zsd)], 1), 1)
    log("B_unit train-OOF", f"{auc(y[tr], B[tr]):.4f}", "val", f"{auc(y[va], B[va]):.4f}")
    # ---- stacker (= stack_scores, C=0.1)
    F = np.c_[B, sA].astype(float); ok = tr & ~np.isnan(y) & ~np.isnan(F).any(1)
    fmu, fsd = np.nanmean(F[tr], 0), np.nanstd(F[tr], 0) + 1e-6; Fz = (F - fmu) / fsd
    mk = lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=300)
    stk = np.full(len(y), np.nan)
    for k in range(5):
        m = mk().fit(Fz[ok & (fold != k)], y[ok & (fold != k)].astype(int)); e = tr & (fold == k); stk[e] = m.decision_function(Fz[e])
    m2 = mk().fit(Fz[ok], y[ok].astype(int)); v = va & ~np.isnan(Fz).any(1); stk[v] = m2.decision_function(Fz[v])
    # ---- Platt (lab26_post: train OOF) + thresholds (5mm only)
    t = tr & ~np.isnan(y) & ~np.isnan(stk)
    pl = LogisticRegression(C=1e6, max_iter=1000).fit(stk[t][:, None], y[t].astype(int)); pa, pb = float(pl.coef_[0, 0]), float(pl.intercept_[0])
    prob = lambda x: 1 / (1 + np.exp(-(pa * x + pb)))
    thr = None
    if cfg["THR"]:
        def met(yy, p, th):
            pr = p >= th; tp = (pr & (yy == 1)).sum(); fp = (pr & (yy == 0)).sum(); fn = (~pr & (yy == 1)).sum(); tn = (~pr & (yy == 0)).sum()
            return dict(sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1))
        ptr, ytr = prob(stk[t]), y[t]; best = (-1, 0); yj = (-1, 0)
        for th in np.quantile(ptr, np.linspace(0.01, 0.99, 197)):
            mm = met(ytr, ptr, th)
            if mm["f1"] > best[0]: best = (mm["f1"], th)
            if mm["sens"] + mm["spec"] - 1 > yj[0]: yj = (mm["sens"] + mm["spec"] - 1, th)
        thr = dict(rule="lab26_post: max F1 (t_f1) / max Youden (t_youden) over 197 quantiles (1%..99%) of Platt prob on train OOF, labels y_cs",
                   t_f1_prob=float(best[1]), t_youden_prob=float(yj[1]), train_f1=float(best[0]),
                   t_f1_logit=float((np.log(best[1] / (1 - best[1])) - pb) / pa), t_youden_logit=float((np.log(yj[1] / (1 - yj[1])) - pb) / pa))
    # ---- verification vs original stored scores
    O = np.load(cfg["ORIG"]); ver = {}
    for nm, s in (("A_lr", sA), ("B_unit", B), ("stk_B_S5", stk)):
        o = O[nm].astype(float); kk = va & ~np.isnan(o) & ~np.isnan(s)
        ver[nm] = dict(val_max_abs_diff=float(np.abs(o[kk] - s[kk]).max()), val_spearman=float(spearmanr(o[kk], s[kk]).correlation),
                       val_auc_orig_ycs=float(auc(y[va], o[va])), val_auc_refit_ycs=float(auc(y[va], s[va])))
        kt = tr & ~np.isnan(o) & ~np.isnan(s); ver[nm]["trainoof_max_abs_diff"] = float(np.abs(o[kt] - s[kt]).max())
    yb = pd.read_csv(BENCH).set_index("study_id")["fracture"].reindex(ids).values.astype(float)
    ver["stk_B_S5"]["val_auc_refit_bench14"] = float(auc(yb[va], stk[va])); ver["stk_B_S5"]["val_auc_orig_bench14"] = float(auc(yb[va], O["stk_B_S5"].astype(float)[va]))
    ver["stk_B_S5"]["bench14_vs_ycs_val_label_mismatch"] = int(np.nansum(np.abs(yb[va] - y[va])))
    ver["stk_B_S5"]["train_oof_auc"] = float(auc(y[tr], stk[tr])); ver["notion"] = cfg["NOTION"]
    log(json.dumps(ver, indent=1))
    # ---- save
    np.savez(OUT / "s5_lr.npz", mu=mA["mu"], sd=mA["sd"], coef=mA["coef"], intercept=mA["intercept"], C=mA["C"])
    U = {}
    for i, ((g, u), (ix, _), (_, mdl)) in enumerate(zip(units, jobs, res)):
        U[f"u{i:02d}_tokix"] = ix; U[f"u{i:02d}_mu"] = mdl["mu"]; U[f"u{i:02d}_sd"] = mdl["sd"]; U[f"u{i:02d}_coef"] = mdl["coef"]; U[f"u{i:02d}_intercept"] = mdl["intercept"]
    np.savez(OUT / "b_unit_lr.npz", zmu=zmu, zsd=zsd, sel=sel, **U)
    np.savez(OUT / "stacker_lr.npz", mu=fmu, sd=fsd, coef=m2.coef_[0], intercept=float(m2.intercept_[0]), C=0.1, inputs=np.array(["B_unit", "S5"]))
    json.dump(dict(a=pa, b=pb, note="p = 1/(1+exp(-(a*logit+b))); fit LR(C=1e6) on train-OOF stk_B_S5 logit, labels y_cs"), open(OUT / "platt.json", "w"), indent=1)
    if thr: json.dump(thr, open(OUT / "threshold.json", "w"), indent=1)
    feat = dict(s5_dir=str(cfg["S5DIR"]), s5_blocks=BLOCKS, s5_layout=lay, s5_dim=int(len(mA["mu"])), s5_note="per block: X[:, start:start+n] (n tokens x 448), flattened in block order; absent token slot -> NaN",
                tok_dir=str(cfg["TOKDIR"]), token_meta=str(cfg["TOKMETA"]), tok_sel=[int(s) for s in sel],
                units=[dict(i=i, group=g, unit=u, n_tok=int(len(jobs[i][0])), tok_cols=[int(c) for c in jobs[i][0]]) for i, (g, u) in enumerate(units)],
                unit_note="unit x = tok X[:, tok_cols] (float16->float32), masked M==0 -> NaN, reshape (N, n_tok*448)")
    json.dump(feat, open(OUT / "features.json", "w"), indent=1)
    man = dict(setting=a.setting, disease="fracture (clinically significant, y_cs)", method="method 2 (no RADAR)", model="stk_B_S5", arm="fracture_ycs",
               labels=str(LABELS) + " :: y_cs", recipe=cfg["recipe"] + " fracture_extras()/stack_scores()",
               components=dict(S5="s5_lr.npz: Head(C=0.01, balanced): z=(clip((x-mu)/sd,-8,8), NaN->0); logit=z@coef+intercept",
                               B_unit="b_unit_lr.npz: 40 units same Head(C=0.01); unit logit z-scored by (zmu,zsd) from train-OOF; B=nanmean over units",
                               stacker="stacker_lr.npz: LR(C=0.1,balanced) on ([B_unit,S5]-mu)/sd; fit on train-OOF base scores; output logit",
                               platt="platt.json", threshold="threshold.json (5mm only)" if thr else "none (thin: not required)", features="features.json"),
               n_train=int(tr.sum()), n_train_labelled=int((tr & ~np.isnan(y)).sum()), n_train_pos=int(np.nansum(y[tr])),
               n_val=int(va.sum()), n_val_labelled=int((va & ~np.isnan(y)).sum()), n_val_pos=int(np.nansum(y[va])),
               blas_threads=dict(s5=a.s5_threads, unit=a.unit_threads), verification=ver, python_versions=dict(numpy=np.__version__, sklearn=__import__("sklearn").__version__),
               created=time.strftime("%Y-%m-%d %H:%M:%S"), test_opened=False)
    man["files_md5"] = {p.name: md5(p) for p in sorted(OUT.iterdir())}
    json.dump(man, open(OUT / "manifest.json", "w"), indent=1)
    ru = resource.getrusage(resource.RUSAGE_SELF); rc = resource.getrusage(resource.RUSAGE_CHILDREN)
    log("saved", OUT, f"wall {time.time()-T0:.0f}s cpu_self {ru.ru_utime+ru.ru_stime:.0f}s cpu_children {rc.ru_utime+rc.ru_stime:.0f}s maxrss_self {ru.ru_maxrss/1e6:.1f}GB")


if __name__ == "__main__":
    main()
