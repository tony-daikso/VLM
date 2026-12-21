#!/usr/bin/env python3
"""lab26_thin_best METHOD-2 (no RADAR) refit + SAVE weights.  User-authorised refit (12-21), method 2 only, thin input (26-class head thin exemption 12-18).
Recipe copied from lab26_thin_best/code/heads.py (same candidate definitions, hyper-parameters, folds, labels, feature loaders - imported, not re-implemented).
Per arm: the method-2 candidate named in lab26_bench14/out/thin_infer14.csv (old 14, models trained on 32B labels, selected on bench14 train OOF)
or lab26_thin_best/out/thin_new12_final.csv (new 12).  For every component model: 5-fold OOF (folds = oof5/folds.csv) + full-train fit (saved).
Blend = mean of z-scored component scores (z stats = train OOF mean/sd, as heads.py).  Platt a,b = LR(C=1e6) on train OOF final score vs training labels.
generalized_edema: Q features include upstream ascites / pleural_effusion stk_A_R_Qhgb scores (method-1 stacks, contain RADAR+) -> those upstream stacks
are refit and saved too (models_m2/generalized_edema/upstream_*).  fracture is NOT handled here.  Output only to lab26_thin_best/models_m2/ (new).
Test never read (whitelist train/val only).  Existing cand/ out/ scores/ are only read."""
import argparse, json, re, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); TB = M5 / "lab26_thin_best"; B14 = M5 / "lab26_bench14"
sys.path.insert(0, str(TB / "code"))
import heads as H  # noqa  (recipe source)
from heads import Head  # noqa
warnings.filterwarnings("ignore")
OUTM = TB / "models_m2"
PARTS = {"blend_A_Qhgb": ("A_lr", "Q_hgb"), "blend_B_Qhgb": ("B_lr", "Q_hgb"), "blend_T1_Qhgb": ("T1_lr", "Q_hgb")}
UPSTREAM = {"stack_ascites_s5": "ascites", "stack_pleural_oof": "pleural_effusion"}   # heads.py generalized_edema Q columns (order matters)
T0 = time.time()


def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def m2_table():
    o = pd.read_csv(B14 / "out/thin_infer14.csv"); n = pd.read_csv(TB / "out/thin_new12_final.csv")
    t = {r.arm: dict(cand=r.method2_cand, notion_auc=float(r.m2_auc), group="old14", eval_labels="bench14") for r in o.itertuples() if r.arm != "fracture"}
    t.update({r.arm: dict(cand=r.method2_cand, notion_auc=float(r.m2_auc), group="new12", eval_labels="32B") for r in n.itertuples()})
    for a, v in t.items(): assert ":" not in v["cand"], (a, v)   # all method-2 picks come from the same-key arm
    return t


def auc(y, s):
    k = ~np.isnan(y) & ~np.isnan(s); return roc_auc_score(y[k], s[k]) if k.sum() and len(np.unique(y[k])) == 2 else np.nan


def meas_cols(ids, spec):
    """column names for heads.get_meas (same logic, names only)."""
    cols = []
    for fn, c in spec.get("measure", []):
        df = pd.read_csv(H.MEASDIR / fn, nrows=5)
        cols += [x for x in df.columns if x != "study_id" and (re.search(c, x) if isinstance(c, str) else x in c)]
    names = list(dict.fromkeys(cols))
    for a_, b_ in spec.get("diff", []):
        if a_ in names and b_ in names: names.append(f"{a_}-{b_}")
    return names


class Ctx:
    """features / labels for one arm, exactly as heads.main builds them."""
    def __init__(s, d, ids, split, fold, q_base):
        s.d = d; y, _ = H.load_labels(d, ids); q = q_base.copy(); scope = np.ones(len(ids), bool)
        if d == "prostate_enlargement":
            md = pd.read_csv(M5 / "m4_5mm/inputs/metadata.csv").drop_duplicates("study id").set_index("study id").Gender.reindex(ids)
            scope = np.where(md == "Male", True, np.where(md == "Female", False, q["prostate_vol"].values > 0)); y = np.where(scope, y, np.nan)
        s.y, s.scope, s.q = y, scope, q; s.spec = H.SPEC.get(H.SRC[d], {})
        s.ids, s.split, s.fold = ids, split, fold; s._xa = s._mt = s._xr = None

    def XA(s):
        if s._xa is None: s._xa = H.get_s5(s.ids, H.BL[s.d])
        return s._xa

    def Mt(s):
        if s._mt is None: s._mt = H.get_meas(s.ids, s.spec)
        return s._mt

    def Xr(s):
        if s._xr is None: s._xr = H.get_radar(s.ids, s.d)
        return s._xr

    def comp(s, nm):
        """-> (factory, X, M, feature description)  -- same definitions as heads.main cands."""
        Qm = s.q.values.astype(np.float32); Z = np.zeros((len(s.ids), 1), np.float32)
        xa = dict(source="s5", blocks=H.BL[s.d]); qd = dict(source="q", columns=list(s.q.columns))
        if nm == "A_lr": return (lambda: Head(0.01, "balanced")), s.XA(), None, dict(X=xa, M=None, C=0.01)
        if nm == "A_lr_C0.003": return (lambda: Head(0.003, "balanced")), s.XA(), None, dict(X=xa, M=None, C=0.003)
        if nm == "B_lr": return (lambda: Head(0.01, "balanced")), s.XA(), Qm, dict(X=xa, M=qd, C=0.01)
        if nm == "T1_lr":
            assert H.SRC[s.d] in H.OLD14
            mc = meas_cols(s.ids, s.spec); assert len(mc) == s.Mt().shape[1], (len(mc), s.Mt().shape)
            return (lambda: Head(0.01, "balanced")), s.XA(), s.Mt(), dict(X=xa, M=dict(source="meas", spec_key=H.SRC[s.d], columns=mc), C=0.01)
        if nm == "Q_hgb": return H.HGB, Z, Qm, dict(X=None, M=qd)
        if nm == "R_lr" or nm.startswith("R_lr_C"):
            C = 0.01 if nm == "R_lr" else float(nm.split("_C")[1])
            return (lambda: Head(C, "balanced")), s.Xr(), None, dict(X=dict(source="radar", organs=H.RO[s.d]), M=None, C=C)
        raise KeyError(nm)


def fit_comp(mk, X, M, y, split, fold, scope, nj):
    """heads.run_cand, but also returns the full-train model."""
    n = len(y); s = np.full(n, np.nan); trl = (split == "train") & ~np.isnan(y) & scope
    jobs = [(np.where(trl & (fold != k))[0], np.where((split == "train") & (fold == k) & scope)[0]) for k in range(5)] + [(np.where(trl)[0], np.where((split == "val") & scope)[0])]
    def one(f, e):
        m = mk().fit(X, M, y, f); return m, m.score(X, M, e)
    res = Parallel(n_jobs=nj)(delayed(one)(f, e) for f, e in jobs)
    for (f, e), (_, r) in zip(jobs, res): s[e] = r
    return s, res[-1][0]


def save_model(m, path):
    if isinstance(m, H.HGB):
        joblib.dump(m.m, str(path) + ".joblib"); return Path(str(path) + ".joblib").name
    d = dict(C=m.C, mu=m.mu, sd=m.sd, coef=m.lr.coef_.ravel(), intercept=m.lr.intercept_)
    if hasattr(m, "mm"): d.update(mm=m.mm, msd=m.msd)
    np.savez_compressed(str(path) + ".npz", **d); return Path(str(path) + ".npz").name


def zstat(s, split):
    t = (split == "train") & ~np.isnan(s); return float(s[t].mean()), float(s[t].std() + 1e-9)


def run_stack(ctx, cols_names, outdir, prefix, nj, C=0.1):
    """heads.stack_scores with saved component models + stacker."""
    y, split, fold, scope = ctx.y, ctx.split, ctx.fold, ctx.scope; comps, cols = {}, []
    for nm in cols_names:
        mk, X, M, desc = ctx.comp(nm); s, m = fit_comp(mk, X, M, y, split, fold, scope, nj); f = save_model(m, outdir / f"{prefix}{nm}")
        comps[nm] = dict(file=f, **desc); cols.append(s); log(prefix, nm, "train OOF", round(auc(y[split == "train"], s[split == "train"]), 4))
    F = np.c_[tuple(cols)].astype(float); tr = (split == "train") & scope; ok = tr & ~np.isnan(y) & ~np.isnan(F).any(1)
    mu, sd = np.nanmean(F[tr], 0), np.nanstd(F[tr], 0) + 1e-6; F = (F - mu) / sd
    mk = lambda: LogisticRegression(C=C, class_weight="balanced", max_iter=300); out = np.full(len(y), np.nan)
    for k in range(5):
        m = mk().fit(F[ok & (fold != k)], y[ok & (fold != k)].astype(int)); e = tr & (fold == k); out[e] = m.decision_function(F[e])
    m = mk().fit(F[ok], y[ok].astype(int)); v = (split == "val") & scope & ~np.isnan(F).any(1); out[v] = m.decision_function(F[v])
    np.savez_compressed(outdir / f"{prefix}stacker.npz", mu=mu, sd=sd, coef=m.coef_.ravel(), intercept=m.intercept_, C=C)
    return out, dict(type="stack", components=cols_names, component_models=comps, stacker=f"{prefix}stacker.npz",
                     stacker_recipe="LR C=0.1 balanced on z-scored component logits; train rows = 5-fold cross-fit, val = fit on all train OOF")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); ap.add_argument("--nj", type=int, default=6)
    ap.add_argument("--cand", default=None, help="override method-2 candidate (e.g. generalized_edema pure OWL A_lr_C0.003)")
    ap.add_argument("--out-name", default=None, help="output subfolder (default = arm)"); a = ap.parse_args(); d = a.arm
    T = m2_table(); assert d in T, d; info = dict(T[d]); cand = a.cand or info["cand"]
    if a.cand:
        assert a.cand in ("A_lr", "A_lr_C0.003"), "override limited to pure-OWL candidates"
        ab = pd.read_csv(TB / "cand" / f"{d}.csv").set_index("cand")
        info["notion_auc"] = float(ab.val_auc_report_only[a.cand]); info["override"] = True
    ids, _ = H.whitelist(M5); ids = np.array(ids)
    fo = pd.read_csv(M5 / "oof5/folds.csv").set_index("study_id").reindex(ids); fold = fo.fold.values.astype(int); split = fo.split.values
    assert set(split) <= {"train", "val"}
    outdir = OUTM / (a.out_name or d); outdir.mkdir(parents=True, exist_ok=True)
    q_base = H.get_q(ids); man = dict(arm=d, method2_cand=cand, group=info["group"], notion_m2_auc=info["notion_auc"], eval_labels=info["eval_labels"],
                                      train_labels=("osteo_hu y110 (osteoporosis_5mm/labels_5mm_trval.csv)" if d == "osteo_hu" else "Qwen3-32B labels25 (runs5/labels25/labels25_all.jsonl)"),
                                      q_log1p_tokens=["_vol", "_ml", "_zext", "_xext", "_yext", "_area", "ccal", "avc_", "kid_", "_vox"], q_base_columns=list(q_base.columns))
    ctx = Ctx(d, ids, split, fold, q_base); upstream_scores = {}
    if d == "generalized_edema" and not a.cand:
        man["upstream"] = {}
        for col, u in UPSTREAM.items():
            cu = Ctx(u, ids, split, fold, q_base); ct = pd.read_csv(TB / "cand" / f"{u}.csv").set_index("cand")
            assert ct.index[ct.selected][0] == "stk_A_R_Qhgb", u
            rk = max([k for k in ct.index if k == "R_lr" or k.startswith("R_lr_C")], key=lambda k: ct.train_oof_auc[k])   # heads.py rk rule (saved train OOF)
            s_u, mu_ = run_stack(cu, ["A_lr", rk, "Q_hgb"], outdir, f"upstream_{u}__", a.nj)
            ref = pd.read_csv(TB / "scores" / f"{u}.csv").logit.values.astype(float); k = ~np.isnan(ref) & ~np.isnan(s_u)
            mu_.update(arm=u, q_column=col, radar_branch=rk, contains_RADAR=True, train_labels="Qwen3-32B labels25",
                       repro_vs_scores_csv=dict(max_abs_diff=float(np.abs(ref[k] - s_u[k]).max()), spearman=float(spearmanr(ref[k], s_u[k])[0])))
            s_u = np.round(s_u, 6)   # heads.py read these from scores/<u>.csv written with %.6f -> same rounding (LR tol=1e-3 is sensitive to it)
            mu_["rounding"] = "upstream logit rounded to 6 decimals (as scores csv float_format %.6f) before entering Q"
            man["upstream"][col] = mu_; upstream_scores[col] = s_u; ctx.q[col] = s_u; log("upstream", u, mu_["repro_vs_scores_csv"])
        man["upstream_note"] = ("Q 特徵含上游腹水/肋膜積液 stk_A_R_Qhgb 分數（方法一堆疊，含 RADAR+，RADAR 權重含 Merlin 微調）；Notion 標＊。"
                                "train 端用上游堆疊的 cross-fit 分數，val 端用上游全 train 模型分數；上游元件與 stacker 均已存在本資料夾 upstream_*。")
    y, scope = ctx.y, ctx.scope
    parts = PARTS.get(cand, (cand,)); comp_scores, comps = {}, {}
    for nm in parts:
        mk, X, M, desc = ctx.comp(nm); s, m = fit_comp(mk, X, M, y, split, fold, scope, a.nj)
        comps[nm] = dict(file=save_model(m, outdir / nm), **desc); comp_scores[nm] = s
        log(d, nm, "train OOF", round(auc(y[split == "train"], s[split == "train"]), 4))
    if len(parts) > 1:
        zs = {nm: zstat(comp_scores[nm], split) for nm in parts}
        final = np.mean([(comp_scores[nm] - zs[nm][0]) / zs[nm][1] for nm in parts], 0)
        for nm in parts: comps[nm].update(z_mean=zs[nm][0], z_sd=zs[nm][1])
        man["model"] = dict(type="blend", components=list(parts), component_models=comps, rule="mean over components of (score - z_mean)/z_sd; z stats = train OOF")
    else:
        final = comp_scores[parts[0]]; man["model"] = dict(type="single", components=list(parts), component_models=comps)
    tr = (split == "train") & ~np.isnan(y) & ~np.isnan(final)
    pl = LogisticRegression(C=1e6, max_iter=1000).fit(final[tr][:, None], y[tr].astype(int))
    man["platt"] = dict(a=float(pl.coef_[0, 0]), b=float(pl.intercept_[0]), fit="LR C=1e6 on train OOF final logit vs training labels; prob = 1/(1+exp(-(a*logit+b)))")
    man["threshold"] = None; man["threshold_note"] = "薄切不算 F1 門檻（使用者指示），未存門檻"
    if a.cand:   # pure-OWL override: F1 threshold as new12_final.evaluate (train OOF Platt prob, 197 quantiles)
        pt = 1 / (1 + np.exp(-(man["platt"]["a"] * final[tr] + man["platt"]["b"]))); yt = y[tr]; best = (-1, 0)
        for t in np.quantile(pt, np.linspace(0.01, 0.99, 197)):
            pr = pt >= t; tp = (pr & (yt == 1)).sum(); f1 = 2 * tp / max(2 * tp + (pr & (yt == 0)).sum() + (~pr & (yt == 1)).sum(), 1)
            if f1 > best[0]: best = (f1, t)
        man["threshold"] = float(best[1]); man["threshold_note"] = "F1 門檻（train OOF Platt 機率上 197 分位點掃描，同 new12_final.py）"
        man["pure_note"] = "完全不含 RADAR：只用 OWL token 區塊（不用量化特徵，故不含上游腹水/肋膜積液分數）；使用者 12-21 決定全身水腫方法二改用此模型"
    if d == "prostate_enlargement": man["scope"] = "Male only; Gender missing -> TS prostate_vol>0 (m4_5mm/inputs/metadata.csv + qfeat prostate_vol)"
    # ---- verification vs saved scores ----
    z = np.load(TB / "cand" / f"{d}_allscores.npz"); ref = z[cand].astype(float); va = split == "val"; trs = split == "train"
    def cmp(mask):
        k = mask & ~np.isnan(ref) & ~np.isnan(final); return dict(n=int(k.sum()), max_abs_diff=float(np.abs(ref[k] - final[k]).max()), spearman=float(spearmanr(ref[k], final[k])[0]))
    if info["eval_labels"] == "bench14":
        ye = pd.read_csv(B14 / "labels/labels_bench14_trval.csv").set_index("study_id")[d].reindex(ids).values.astype(float)
    else: ye = y
    man["verify"] = dict(val=cmp(va), train_oof=cmp(trs), val_auc_repro=auc(ye[va], final[va]), val_auc_saved=auc(ye[va], ref[va]),
                         val_auc_notion=info["notion_auc"], val_n=int((va & ~np.isnan(ye) & ~np.isnan(final)).sum()))
    man["verify"]["diff_vs_notion"] = man["verify"]["val_auc_repro"] - info["notion_auc"]
    for nm in parts:
        if nm in z.files:
            r = z[nm].astype(float); k = va & ~np.isnan(r) & ~np.isnan(comp_scores[nm])
            man["verify"][f"component_{nm}_val_max_abs_diff"] = float(np.abs(r[k] - comp_scores[nm][k]).max())
    np.savez_compressed(outdir / "refit_scores.npz", final=final.astype(np.float32), **{f"comp_{k}": v.astype(np.float32) for k, v in comp_scores.items()},
                        **{f"up_{k}": v.astype(np.float32) for k, v in upstream_scores.items()}, split=split, note=np.array("row order = lists/ids_trval.txt"))
    man.update(row_order="lists/ids_trval.txt (whitelist, train+val only)", folds="oof5/folds.csv", recipe_source="lab26_thin_best/code/heads.py",
               feature_files=dict(s5=str(H.S5DIR), q=str(H.QDIR), meas=str(H.MEASDIR), radar=str(H.RADAR)), created=time.strftime("%Y-%m-%d %H:%M"),
               seconds=round(time.time() - T0))
    json.dump(man, open(outdir / "manifest.json", "w"), indent=1, ensure_ascii=False, default=float)
    log(d, cand, json.dumps(man["verify"], default=float))


if __name__ == "__main__":
    main()
