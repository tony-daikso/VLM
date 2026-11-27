#!/usr/bin/env python3
"""馬賽克衰減 B 組 evaluation: 5 mm lobular heterogeneity features alone and fused with the current 5 mm best score (opt6_5mm final).
CPU, sklearn only.  test_locked / official valid never opened (guard).  Inputs:
  work/feat_*.jsonl (mh5_extract.py, pure 5 mm lineage; re-checked here: z = 5.0 mm image + mask, same grid, mask md5 == CT-rate
  all5mm copy (work/mask_md5_ct.csv, computed on CT-rate), image inside all5mm/vol5*)
  ../shared/subset_cases.csv (A 組: label, fold, pair, age, sex), ../shared/lung_volume*.csv if present (else own 5 mm lung_ml)
  opt6_5mm final scores_train_oof_prob.csv / scores_dev_prob.csv (mosaic_attenuation_pattern) = s5
Protocol: train = 5-fold OOF by subset fold (all model fitting inside the training folds; s5 for train is itself OOF);
  dev = model fitted on all train rows, applied once.  Gain = AUROC(fused) - AUROC(s5) on the same rows; patient-cluster bootstrap 1000.
  Matched AUROCs: A 組 1:1 age/sex pairs (pair concordance); generic age +-2 y and lung volume +-10 % matched pos-neg pairs.
usage: python mh5_analyze.py [--tier core|all]"""
import argparse, glob, json, os, sys, time, warnings
import numpy as np, pandas as pd

warnings.simplefilter("ignore")
FORBID = ("test_locked", "valid_fixed", "/CTDATA", "/owl18/masks/", "mosaic_attenuation_analysis")


def _audit(ev, args):
    if ev == "open" and args and isinstance(args[0], str) and any(f in args[0] for f in FORBID):
        raise PermissionError(f"guard: {args[0]}")


sys.addaudithook(_audit)
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = "/media/daikso/Tony/CT-rate/owl18"
OPT6 = O + "/redo5mm/atelectasis/opt6_5mm/final"
D = "mosaic_attenuation_pattern"
NB = 1000
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:6.1f}s]", *a, flush=True)


def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s); y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else np.asarray(w, float)[ok]
    if len(y) == 0 or y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    d = posw.sum() * negw.sum()
    return float((posw * below).sum() / d) if d > 0 else np.nan


def matched_auc(y, p, cov, tol, rel=False):
    """AUROC over pos-neg pairs whose covariate differs by <= tol (relative if rel)."""
    y = np.asarray(y, float); p = np.asarray(p, float); c = np.asarray(cov, float)
    ok = ~np.isnan(y) & ~np.isnan(c) & ~np.isnan(p); y, p, c = y[ok], p[ok], c[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.0
    for i in range(0, len(pos), 256):
        q = pos[i:i + 256]
        dc = np.abs(c[q][:, None] - c[neg][None, :])
        m = dc <= (tol * c[q][:, None] if rel else tol)
        dp = p[q][:, None] - p[neg][None, :]
        num += ((dp > 0) * m).sum() + .5 * ((dp == 0) * m).sum(); den += m.sum()
    return num / den if den else np.nan


def pair_conc(df, col):
    """A 組 1:1 age/sex pairs: P(case score > control score)."""
    g = df.dropna(subset=[col]).groupby("pair_id")
    v = []
    for _, x in g:
        if len(x) == 2 and x.label.nunique() == 2:
            a = x.loc[x.label == 1, col].iloc[0]; b = x.loc[x.label == 0, col].iloc[0]
            v.append(1.0 if a > b else .5 if a == b else 0.0)
    return float(np.mean(v)) if v else np.nan


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


GROUPS = {
    "G1_全肺密度與容積": lambda c: c in ("lung_ml", "lung_mean", "lung_p10", "lung_p50", "lung_p90", "laa950", "laa856", "par_mean",
                                  "par_sd", "par_p10", "par_p50", "par_p90", "vess_frac", "air_frac", "par_frac", "ap_slope", "res_mad"),
    "G2_殘差異質性_全肺": lambda c: c.startswith("R_") and c.count("_") == 1,
    "G3_小葉對比_雙峰_區域差": lambda c: c in ("L_sd", "L8_sd", "S8_sd", "S8_bimod", "reg_med_sd", "lobe_mean_range"),
    "G4_殘差_分葉分區": lambda c: (c.startswith("R_") and c.count("_") == 2) or (c.startswith("L_") and c.endswith("_sd") and c not in ("L_sd",))
                             or (c.startswith("S8_") and c.endswith("_mean")),
    "G5_血管比": lambda c: c.startswith("v_"),
    "G6_低高衰減叢集": lambda c: c.startswith("cl"),
}


def feat_cols(df):
    skip = {"volume", "sx", "sy", "sz", "nz", "sec", "host", "lineage", "grid_mm", "n_blocks", "Tv", "Tres", "lung_er_frac"}
    return [c for c in df.columns if c not in skip and df[c].dtype != object]


def group_of(c):
    for g, f in GROUPS.items():
        if f(c):
            return g
    return "other"


def make_lr(C):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def make_hgb():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0,
                                          random_state=0)


def fit_pred(tr, dv, cols, kind, C=0.05):
    """OOF on train (subset fold), dev prediction from the all-train fit."""
    oof = np.full(len(tr), np.nan)
    for k in sorted(tr.fold.unique()):
        a = (tr.fold != k).values; b = ~a
        m = make_lr(C) if kind == "lr" else make_hgb()
        m.fit(tr.loc[a, cols].values, tr.label.values[a]); oof[b] = m.predict_proba(tr.loc[b, cols].values)[:, 1]
    m = make_lr(C) if kind == "lr" else make_hgb()
    m.fit(tr[cols].values, tr.label.values)
    return oof, m.predict_proba(dv[cols].values)[:, 1], m


def boot_delta(df, a, b, nb=NB, seed=0):
    """patient-cluster bootstrap of AUROC(a) - AUROC(b) (and of each)."""
    rng = np.random.default_rng(seed)
    pid = df.patient_id.values; up, inv = np.unique(pid, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(up))]
    y = df.label.values; sa = df[a].values; sb = df[b].values
    out = []
    for _ in range(nb):
        s = rng.integers(0, len(up), len(up))
        ii = np.concatenate([idx_by[j] for j in s])
        out.append(auroc(y[ii], sa[ii]) - auroc(y[ii], sb[ii]))
    out = np.array(out)
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5)), float((out <= 0).mean())


def evaluate(df, col, lv):
    y = df.label.values
    return {"AUROC": auroc(y, df[col]), "配對一致率(A組年齡性別1:1)": pair_conc(df, col),
            "年齡±2y配對AUROC": matched_auc(y, df[col], df.age, 2.0),
            "肺容積±10%配對AUROC": matched_auc(y, df[col], df[lv], 0.10, rel=True)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tier", default="all"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    T = B + "/tables" + (f"/{a.tag}" if a.tag else ""); os.makedirs(T, exist_ok=True)
    rows = []
    for fp in sorted(glob.glob(B + "/work/feat_*.jsonl")):
        for l in open(fp):
            d = json.loads(l); d["_file"] = os.path.basename(fp); rows.append(d)
    raw = pd.DataFrame(rows)
    err = raw[raw.get("error").notna()] if "error" in raw else raw.iloc[:0]
    ok = raw[raw.get("error").isna()] if "error" in raw else raw
    ok = ok.drop_duplicates("volume", keep="last")
    err = err[~err.volume.isin(ok.volume)].drop_duplicates("volume", keep="last")
    sub = pd.read_csv(B + "/../shared/subset_cases.csv").rename(columns={"volume_name": "volume"})
    assert not sub.volume.str.startswith(("valid", "test")).any()
    if a.tier == "core":
        sub = sub[sub.tier == "core"]
    # ---------------- lineage re-check
    lin = pd.DataFrame(list(ok.lineage)); lin["volume"] = ok.volume.values; lin["host"] = ok.host.values
    chk = {}
    chk["n_rows"] = len(lin)
    chk["img_z_5mm"] = int(sum(abs(z[2] - 5.0) < 1e-3 for z in lin.img_zooms))
    chk["mask_z_5mm"] = int(sum(abs(z[2] - 5.0) < 1e-3 for z in lin.mask_zooms))
    chk["same_grid"] = int(lin.same_grid.sum())
    chk["img_in_all5mm_vol5"] = int(lin.img.str.contains("/all5mm/vol5").sum())
    chk["mask_all5mm_or_md5copy"] = int(lin["mask"].str.contains("/all5mm/features/masks|/nod5/masks5|/B_hetero/work/masks_from_ct_all5mm").sum())
    chk["npz_sim_T5"] = int((lin.sim_T_mm == 5.0).sum()); chk["nii_no_sim_record"] = int(lin.sim_T_mm.isna().sum())
    md5f = B + "/work/mask_md5_ct.csv"
    if os.path.exists(md5f):
        mm = pd.read_csv(md5f).set_index("volume").md5
        sp = lin[lin.host != "ctrate"]
        chk["spark_mask_md5_checked"] = int(sp.volume.isin(mm.index).sum())
        chk["spark_mask_md5_equal_ct_all5mm"] = int((sp.mask_md5.values == sp.volume.map(mm).values).sum())
    chk["extract_errors"] = int(len(err)); chk["errors"] = err[["volume", "error"]].to_dict("records")[:20]
    sec = ok.sec.astype(float)
    chk["sec_per_case_median"] = float(sec.median()); chk["sec_per_case_mean"] = float(sec.mean())
    chk["sec_by_host"] = ok.groupby("host").sec.median().round(2).to_dict()
    json.dump(chk, open(T + "/lineage_check.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("lineage", {k: v for k, v in chk.items() if k != "errors"})
    bad = len(lin) - min(chk["img_z_5mm"], chk["mask_z_5mm"], chk["same_grid"], chk["img_in_all5mm_vol5"], chk["mask_all5mm_or_md5copy"])
    assert bad == 0, "lineage failure"
    if "spark_mask_md5_equal_ct_all5mm" in chk:
        assert chk["spark_mask_md5_equal_ct_all5mm"] == chk["spark_mask_md5_checked"] == (lin.host != "ctrate").sum(), "mask md5 mismatch"
    # ---------------- table
    F = ok.drop(columns=["lineage", "_file", "error"], errors="ignore")
    df = sub.merge(F, on="volume", how="inner")
    s_tr = pd.read_csv(OPT6 + "/scores_train_oof_prob.csv", usecols=["volume", D]).rename(columns={D: "s5"})
    s_dv = pd.read_csv(OPT6 + "/scores_dev_prob.csv", usecols=["volume", D]).rename(columns={D: "s5"})
    s5 = pd.concat([s_tr.assign(s5_src="train_oof"), s_dv.assign(s5_src="dev")])
    df = df.merge(s5, on="volume", how="left")
    assert ((df.split == "train") == (df.s5_src == "train_oof")).all(), "s5 source / split mismatch"
    df["s5_logit"] = logit(df.s5)
    # lung volume for matching: A 組 shared table if present, else own 5 mm TS lung_ml
    lvf = sorted(glob.glob(B + "/../shared/lung_vol*.csv"))
    lv = "lung_ml"; lvsrc = "B 組自算（5 mm TS 肺葉 mask，未侵蝕）"
    if lvf:
        x = pd.read_csv(lvf[0]); vc = [c for c in x.columns if "vol" in c.lower() and c.lower() not in ("volume", "volume_name")]
        if vc:
            x = x.rename(columns={x.columns[0]: "volume"})[["volume", vc[0]]].rename(columns={vc[0]: "lv_A"})
            df = df.merge(x, on="volume", how="left")
            if df.lv_A.notna().mean() > .9:
                lv = "lv_A"; lvsrc = f"A 組 {os.path.basename(lvf[0])}:{vc[0]}"
    log("rows", len(df), "of subset", len(sub), "| lung volume source:", lvsrc)
    cols = feat_cols(F)
    cols = [c for c in cols if df[c].notna().mean() > 0.8]
    tr = df[df.split == "train"].reset_index(drop=True); dv = df[df.split == "dev"].reset_index(drop=True)
    log("train", len(tr), tr.label.mean().round(3), "dev", len(dv), dv.label.mean().round(3), "features", len(cols))
    # ---------------- single features (direction fixed on train)
    sf = []
    for c in cols:
        at = auroc(tr.label, tr[c]); sgn = 1 if at >= .5 else -1
        sf.append({"feature": c, "group": group_of(c), "dir": "+" if sgn > 0 else "-", "train_AUROC": max(at, 1 - at),
                   "dev_AUROC": auroc(dv.label, sgn * dv[c]), "train_age2y": matched_auc(tr.label, sgn * tr[c], tr.age, 2.0),
                   "train_lv10pct": matched_auc(tr.label, sgn * tr[c], tr[lv], .1, True),
                   "corr_s5_train": float(pd.Series(tr[c]).corr(tr.s5_logit, method="spearman"))})
    sf = pd.DataFrame(sf).sort_values("train_AUROC", ascending=False)
    sf.round(4).to_csv(T + "/single_features.csv", index=False)
    log("top single\n", sf.head(12).round(3).to_string())
    # ---------------- models
    res = {}
    res["s5"] = (tr.s5_logit.values, dv.s5_logit.values)
    for kind, C in (("lr", 0.05), ("hgb", None)):
        o, d_, _ = fit_pred(tr, dv, cols, kind, C or .05); res[f"feat_{kind}"] = (o, d_)
        o, d_, _ = fit_pred(tr, dv, cols + ["s5_logit"], kind, C or .05); res[f"fuse_{kind}"] = (o, d_)
    # nested stack: feature-only OOF score (inner folds) + s5 logit -> 2-input LR (robust, few params)
    from sklearn.linear_model import LogisticRegression
    inner = np.full(len(tr), np.nan)
    for k in sorted(tr.fold.unique()):
        a_ = (tr.fold != k).values
        sub_tr = tr[a_].reset_index(drop=True)
        oo, _, mfull = fit_pred(sub_tr, tr[~a_], cols, "lr")
        z = np.c_[logit(oo), sub_tr.s5_logit]; st = LogisticRegression(C=1.0).fit(z, sub_tr.label)
        inner[~a_] = st.predict_proba(np.c_[logit(mfull.predict_proba(tr.loc[~a_, cols].values)[:, 1]), tr.s5_logit[~a_]])[:, 1]
    oo_all, dv_feat, _ = fit_pred(tr, dv, cols, "lr")
    st = LogisticRegression(C=1.0).fit(np.c_[logit(oo_all), tr.s5_logit], tr.label)
    res["stack2_lr"] = (inner, st.predict_proba(np.c_[logit(dv_feat), dv.s5_logit])[:, 1])
    res["stack2_coef"] = st.coef_.ravel().tolist()
    for k, (o, d_) in [(k, v) for k, v in res.items() if k != "stack2_coef"]:
        tr[k] = o; dv[k] = d_
    mods = [k for k in res if k != "stack2_coef"]
    tab = []
    for k in mods:
        for nm, x in (("train_OOF", tr), ("dev", dv)):
            e = evaluate(x, k, lv); e.update(model=k, set=nm, n=len(x)); tab.append(e)
    tab = pd.DataFrame(tab)[["model", "set", "n", "AUROC", "配對一致率(A組年齡性別1:1)", "年齡±2y配對AUROC", "肺容積±10%配對AUROC"]]
    tab.round(4).to_csv(T + "/models_auroc.csv", index=False)
    log("models\n", tab.round(4).to_string())
    # ---------------- gains with patient bootstrap
    gains = []
    for k in [m for m in mods if m.startswith(("fuse", "stack"))]:
        for nm, x in (("train_OOF", tr), ("dev", dv)):
            lo, hi, p = boot_delta(x, k, "s5")
            gains.append({"model": k, "set": nm, "base_s5": auroc(x.label, x.s5_logit), "fused": auroc(x.label, x[k]),
                          "gain": auroc(x.label, x[k]) - auroc(x.label, x.s5_logit), "CI95_lo": lo, "CI95_hi": hi, "P(gain<=0)": p,
                          "pair_gain": pair_conc(x, k) - pair_conc(x, "s5_logit"),
                          "lv_matched_gain": matched_auc(x.label, x[k], x[lv], .1, True) - matched_auc(x.label, x.s5_logit, x[lv], .1, True)})
    gains = pd.DataFrame(gains); gains.round(4).to_csv(T + "/fusion_gain_bootstrap.csv", index=False)
    log("gains\n", gains.round(4).to_string())
    # ---------------- feature-group contribution (LR fusion; OOF and dev)
    gl = {g: [c for c in cols if group_of(c) == g] for g in list(GROUPS) + ["other"]}
    gt = []
    base_o, base_d = auroc(tr.label, tr.s5_logit), auroc(dv.label, dv.s5_logit)
    full_o, full_d = auroc(tr.label, tr.fuse_lr), auroc(dv.label, dv.fuse_lr)
    for g, cs in gl.items():
        if not cs:
            continue
        o, d_, _ = fit_pred(tr, dv, cs + ["s5_logit"], "lr"); fo, fd = auroc(tr.label, o), auroc(dv.label, d_)
        o2, d2, _ = fit_pred(tr, dv, cs, "lr"); ao, ad = auroc(tr.label, o2), auroc(dv.label, d2)
        rest = [c for c in cols if c not in cs]
        o3, d3, _ = fit_pred(tr, dv, rest + ["s5_logit"], "lr")
        gt.append({"group": g, "n_feat": len(cs), "alone_OOF": ao, "alone_dev": ad, "s5+group_gain_OOF": fo - base_o,
                   "s5+group_gain_dev": fd - base_d, "drop_group_loss_OOF": full_o - auroc(tr.label, o3),
                   "drop_group_loss_dev": full_d - auroc(dv.label, d3)})
    gt = pd.DataFrame(gt).sort_values("s5+group_gain_OOF", ascending=False); gt.round(4).to_csv(T + "/group_contribution.csv", index=False)
    log("groups\n", gt.round(4).to_string())
    # LR coefficients (all-train fit, standardized)
    _, _, m = fit_pred(tr, dv, cols + ["s5_logit"], "lr")
    coef = pd.DataFrame({"feature": cols + ["s5_logit"], "std_coef": m[-1].coef_.ravel()})
    coef["group"] = coef.feature.map(lambda c: "s5" if c == "s5_logit" else group_of(c))
    coef.reindex(coef.std_coef.abs().sort_values(ascending=False).index).round(4).to_csv(T + "/fuse_lr_coef.csv", index=False)
    # per-case scores (subset only; small)
    keep = ["volume", "patient_id", "split", "fold", "label", "pair_id", "age", "sex", "tier", lv, "s5"] + mods
    pd.concat([tr[keep], dv[keep]]).round(5).to_csv(T + "/scores_subset.csv.gz", index=False)
    json.dump({"tier": a.tier, "n_train": len(tr), "n_dev": len(dv), "n_features": len(cols), "lung_volume_source": lvsrc,
               "stack2_coef[feat_logit,s5_logit]": res["stack2_coef"], "sec": time.time() - t00},
              open(T + "/run_meta.json", "w"), ensure_ascii=False, indent=1)
    log("done")


if __name__ == "__main__":
    main()
