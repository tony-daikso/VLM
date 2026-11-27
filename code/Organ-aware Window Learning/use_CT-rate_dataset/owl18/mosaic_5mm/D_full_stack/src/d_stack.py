#!/usr/bin/env python3
"""馬賽克衰減 D 階段：全量 (train 21,484 + dev 2,384) 小葉異質性特徵 + 肺密度定量 + s5 的固定 LR 堆疊，完全巢狀 cross-fit。
Pure 5 mm lineage:
  heterogeneity  : D_full_stack/work/feat_full_*.jsonl (mh5_extract.py = B_hetero code; vol5 + all5mm 5 mm TS mask, per-row lineage
                   re-checked here incl. mask md5 vs CT-rate all5mm copy for every row read on Spark)
  lung density   : C_existing_feats/work/F_dens.pkl (= emphysema_5mm B_quant eq5_extract, lineage verified by C 組 23,868/23,868)
  s5             : redo5mm/atelectasis/opt6_5mm/final (train OOF / dev); labels, folds, age, sex, lung_ml_5mm: A 組 shared/lung5mm_table.csv
Protocol (fixed, pre-specified; nothing chosen on OOF except the final 'best' = highest train-OOF age+lung matched AUROC):
  first level f_set = HistGBM (C 組 config: 300 iter, lr .05, 15 leaves, min leaf 50, l2 1) per feature set, decision_function;
  sensitivity f_het_lr = median impute -> standardise -> LR(C=.05).
  outer folds k = split.csv fold 0..4 (+ 'dev' = all train): training rows A = labelled train with fold != k.
    f for A rows = inner OOF over A's own folds (no row ever scored by a model that saw it), f for held-out rows = fit on all A.
    stacker = standardise -> LR(C=1) on [logit s5, f_*, (age, male, sex_missing)] fitted on A, applied to held-out rows.
  dev = only direction.  Patient-cluster bootstrap 1000 (A 組 boot_counts) for every metric and every gain.
  Matched AUROCs with A 組 ma5_common.MatchedAUC: age +-2 y, lung volume +-150 mL, age +-2 & lung +-150; plus plain AUROC on the
  A 組 1:1 age+sex+lung-volume matched pairs subset (shared/lungvol_age_sex_matched_pairs.csv).
test_locked / official valid never opened (guard).  CPU only.
usage: python d_stack.py [--nboot 1000] [--only-lineage]"""
import argparse, glob, json, os, sys, time, warnings
import numpy as np, pandas as pd

warnings.simplefilter("ignore")
O = "/media/daikso/Tony/CT-rate/owl18"
SH = O + "/mosaic_5mm/shared"
sys.path.insert(0, SH)
import ma5_common as MC  # noqa: E402

MC.guard()
FORBID2 = ("/CTDATA", "/owl18/masks/", "mosaic_attenuation_analysis", "test_locked", "valid_fixed")


def _audit(ev, args):
    if ev == "open" and args and isinstance(args[0], str) and any(f in args[0] for f in FORBID2):
        raise PermissionError("D guard: " + args[0])


sys.addaudithook(_audit)
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, T, MD = D + "/work", D + "/tables", D + "/models"
for d in (T, MD, SH + "/scores"):
    os.makedirs(d, exist_ok=True)
CF = O + "/mosaic_5mm/C_existing_feats/work/F_dens.pkl"
R5F = O + "/redo5mm/atelectasis/opt6_5mm/final"
FIND = "mosaic_attenuation_pattern"
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ heterogeneity feature groups (= B_hetero mh5_analyze.GROUPS)
def group_of(c):
    if c.startswith("R_") and c.count("_") == 1:
        return "G2"
    if (c.startswith("R_") and c.count("_") == 2) or (c.startswith("L_") and c.endswith("_sd") and c != "L_sd") or \
            (c.startswith("S8_") and c.endswith("_mean")):
        return "G4"
    return "other"


def load_het():
    rows = []
    for fp in sorted(glob.glob(W + "/feat_full_*.jsonl")):
        if fp.endswith("_seed.jsonl"):
            continue
        for l in open(fp):
            d = json.loads(l)
            if "error" not in d:
                rows.append(d)
    F = pd.DataFrame(rows).drop_duplicates("volume", keep="last").set_index("volume")
    return F


def lineage(F):
    lin = pd.DataFrame(list(F.lineage), index=F.index); lin["host"] = F.host
    c = {"n_rows": len(lin)}
    c["img_z_5mm"] = int(sum(abs(z[2] - 5) < 1e-3 for z in lin.img_zooms))
    c["mask_z_5mm"] = int(sum(abs(z[2] - 5) < 1e-3 for z in lin.mask_zooms))
    c["same_grid"] = int(lin.same_grid.sum())
    c["img_in_all5mm_vol5"] = int(lin.img.str.contains("/all5mm/vol5").sum())
    c["mask_5mm_ts"] = int(lin["mask"].str.contains("/all5mm/features/masks|/nod5/masks5|/B_hetero/work/masks_from_ct_all5mm").sum())
    c["npz_sim_T5"] = int((lin.sim_T_mm == 5.0).sum()); c["nii_no_sim_record"] = int(lin.sim_T_mm.isna().sum())
    mm = pd.read_csv(W + "/mask_md5_all5mm_ct.csv", index_col="volume").md5
    sp = lin[lin.host != "ctrate"]
    c["spark_rows"] = len(sp)
    c["spark_mask_md5_equal_ct_all5mm"] = int((sp.mask_md5.values == mm.reindex(sp.index).values).sum())
    ct = lin[lin.host == "ctrate"]
    c["ct_mask_md5_equal_all5mm"] = int((ct.mask_md5.values == mm.reindex(ct.index).values).sum())
    c["sec_median"] = float(F.sec.median()); c["sec_mean"] = float(F.sec.mean())
    c["by_host_n"] = lin.host.value_counts().to_dict()
    n = len(lin)
    ok = all(c[k] == n for k in ("img_z_5mm", "mask_z_5mm", "same_grid", "img_in_all5mm_vol5", "mask_5mm_ts")) and \
        c["spark_mask_md5_equal_ct_all5mm"] == len(sp) and c["ct_mask_md5_equal_all5mm"] == len(ct)
    c["ALL_PASS"] = bool(ok)
    return c


# ------------------------------------------------------------------ models
def hgb():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def lrpipe(C):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def first_level(kind):
    return hgb() if kind == "hgb" else lrpipe(0.05)


def score1(m, X):
    return m.decision_function(X)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--nboot", type=int, default=1000); ap.add_argument("--only-lineage", action="store_true")
    ap.add_argument("--dry", action="store_true", help="debug run: tables -> tables/dry, no shared scores / model / lineage assert")
    a = ap.parse_args()
    global T
    if a.dry:
        T = T + "/dry"; os.makedirs(T, exist_ok=True)
    F = load_het()
    chk = lineage(F)
    json.dump(chk, open(T + "/lineage_check.json", "w"), indent=1, ensure_ascii=False)
    log("lineage", chk)
    assert chk["ALL_PASS"] or a.dry, "lineage failure"
    if a.only_lineage:
        return
    L = pd.read_csv(SH + "/lung5mm_table.csv", index_col="volume_name")
    assert not L.index.str.startswith(("valid", "test")).any()
    s_o = pd.read_csv(R5F + "/scores_train_oof_prob.csv", index_col="volume")[FIND]
    s_d = pd.read_csv(R5F + "/scores_dev_prob.csv", index_col="volume")[FIND]
    s5 = pd.concat([s_o, s_d]).reindex(L.index)
    assert np.allclose(s5.values, L.s5.values, atol=1e-5), "s5 mismatch with A 組 table"
    assert set(s_o.index) == set(L.index[L.split == "train"])
    miss = L.index.difference(F.index)
    log("het rows", len(F), "missing", len(miss))
    # missingness must not carry label information (the dry run on a partial, positive-enriched set gave a spurious .97):
    # require >= 99.5 % coverage and report missing-vs-label
    lab_m = L.label.reindex(miss)
    log("missing rows by label", lab_m.value_counts(dropna=False).to_dict())
    assert a.dry or len(miss) <= 0.005 * len(L), f"too many rows without heterogeneity features: {len(miss)}"
    Fh = F.reindex(L.index)
    hcols = [c for c in Fh.columns if group_of(c) in ("G2", "G4") and Fh[c].dtype != object]
    g2 = [c for c in hcols if group_of(c) == "G2"]; g4 = [c for c in hcols if group_of(c) == "G4"]
    Xd = pd.read_pickle(CF).reindex(L.index)
    log("features: het", len(hcols), "(G2", len(g2), "G4", len(g4), ") dens", Xd.shape[1])
    y = L.label.values.astype(float); split = L.split.values; fold = L.fold.values.astype(int)
    tr = split == "train"; dv = split == "dev"; lab = ~np.isnan(y)
    ls5 = MC.logit(L.s5.values)
    age = L.age.values.astype(float); male = (L.sex == "M").values.astype(float); sexna = L.sex.isna().values.astype(float)
    SETS = {"dens": (Xd.values.astype(np.float32), "hgb"), "het": (Fh[hcols].values.astype(np.float32), "hgb"),
            "het_lr": (Fh[hcols].values.astype(np.float32), "lr"), "het_g2": (Fh[g2].values.astype(np.float32), "hgb"),
            "het_g4": (Fh[g4].values.astype(np.float32), "hgb")}
    SPECS = {"a_s5": [], "b_s5+密度": ["dens"], "c_s5+異質性": ["het"], "d_s5+密度+異質性": ["dens", "het"],
             "c_lr_s5+異質性(LR)": ["het_lr"], "d_lr_s5+密度+異質性(LR)": ["dens", "het_lr"],
             "c_g2_s5+G2": ["het_g2"], "c_g4_s5+G4": ["het_g4"]}
    for k in ["a_s5", "b_s5+密度", "c_s5+異質性", "d_s5+密度+異質性"]:
        SPECS["e" + k[0] + "_" + k[2:] + "+年齡性別"] = SPECS[k] + ["@agesex"]
    N = len(L); out = {s: np.full(N, np.nan) for s in SPECS}; fout = {s: np.full(N, np.nan) for s in SETS}
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    final = {}
    for outer in [0, 1, 2, 3, 4, -1]:
        A = tr & lab & ((fold != outer) if outer >= 0 else True)
        Bm = (tr & (fold == outer)) if outer >= 0 else dv
        inner = {}; held = {}
        for s, (X, kind) in SETS.items():
            fi = np.full(N, np.nan)
            for j in sorted(set(fold[A])):
                aa = A & (fold != j); bb = A & (fold == j)
                m = first_level(kind).fit(X[aa], y[aa]); fi[bb] = score1(m, X[bb])
            m = first_level(kind).fit(X[A], y[A]); fh = score1(m, X[Bm])
            inner[s] = fi; held[s] = fh; fout[s][Bm] = fh
            if outer == -1:
                final[s] = m
        log("outer", outer, "first level done")
        a_med = np.nanmedian(age[A])
        for sp_, comps in SPECS.items():
            def design(rows, use_inner):
                cols = [ls5[rows]]
                for c in comps:
                    if c == "@agesex":
                        ag = np.where(np.isnan(age[rows]), a_med, age[rows])
                        cols += [ag, male[rows], sexna[rows]]
                    else:
                        cols.append(inner[c][rows] if use_inner else held[c])
                return np.c_[tuple(cols)]
            XA = design(A, True); XB = design(Bm, False)
            sc = StandardScaler().fit(XA); st = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(XA), y[A])
            out[sp_][Bm] = st.predict_proba(sc.transform(XB))[:, 1]
            if outer == -1:
                final["stack:" + sp_] = (sc, st, comps, a_med)
    S = pd.DataFrame(out, index=L.index)
    S.insert(0, "split", split); S.insert(1, "fold", fold); S.insert(2, "label", y)
    for s in SETS:
        S["f_" + s] = fout[s]
    S.round(6).to_csv((T if a.dry else W) + "/scores_all_specs.csv.gz")
    # ------------------------------------------------------------------ evaluation
    P = pd.read_csv(SH + "/lungvol_age_sex_matched_pairs.csv")
    inpair = L.index.isin(P.volume_name)
    lv = L.lung_ml_5mm.values.astype(float); pid = L.patient_id.values
    res, gains = [], []
    COMP = [("b_s5+密度", "a_s5"), ("c_s5+異質性", "a_s5"), ("d_s5+密度+異質性", "a_s5"), ("d_s5+密度+異質性", "b_s5+密度"),
            ("c_lr_s5+異質性(LR)", "a_s5"), ("d_lr_s5+密度+異質性(LR)", "b_s5+密度"), ("c_g2_s5+G2", "a_s5"), ("c_g4_s5+G4", "a_s5"),
            ("ea_s5+年齡性別", "a_s5"), ("eb_s5+密度+年齡性別", "ea_s5+年齡性別"), ("ec_s5+異質性+年齡性別", "ea_s5+年齡性別"),
            ("ed_s5+密度+異質性+年齡性別", "ea_s5+年齡性別"), ("ed_s5+密度+異質性+年齡性別", "eb_s5+密度+年齡性別"),
            ("ed_s5+密度+異質性+年齡性別", "a_s5")]
    for setname, rows0 in (("train_OOF", tr & lab), ("dev", dv & lab)):
        idx = np.where(rows0)[0]
        yy = y[idx]
        W_ = MC.boot_counts(pid[idx], a.nboot, seed=0)
        pr = inpair[idx]
        met = {}
        for sp_ in SPECS:
            s = S[sp_].values[idx]
            ma = {"AUROC": None,
                  "年齡±2y配對": MC.MatchedAUC(yy, s, [age[idx]], [2]),
                  "肺容積±150mL配對": MC.MatchedAUC(yy, s, [lv[idx]], [150]),
                  "年齡+肺容積配對": MC.MatchedAUC(yy, s, [age[idx], lv[idx]], [2, 150])}
            pt = {}; bt = {}
            for nm, o in ma.items():
                if o is None:
                    pt[nm] = MC.auroc(yy, s); bt[nm] = np.array([MC.auroc(yy, s, w) for w in W_])
                else:
                    pt[nm] = o(); bt[nm] = np.array([o(w) for w in W_])
            nm = "A組1:1年齡性別肺容積配對子集AUROC"
            pt[nm] = MC.auroc(yy[pr], s[pr]); bt[nm] = np.array([MC.auroc(yy[pr], s[pr], w[pr]) for w in W_])
            met[sp_] = (pt, bt)
            r = {"model": sp_, "set": setname, "n": len(idx), "n_pos": int(yy.sum())}
            for k_, v in pt.items():
                lo, hi = MC.ci(bt[k_]); r[k_] = v; r[k_ + "_CI"] = f"[{lo:.3f}, {hi:.3f}]"
            res.append(r); log(setname, sp_, {k_: round(v, 4) for k_, v in pt.items()})
        for f_, b_ in COMP:
            for k_ in met[f_][0]:
                d = met[f_][1][k_] - met[b_][1][k_]; lo, hi = MC.ci(d)
                gains.append({"set": setname, "fused": f_, "base": b_, "metric": k_, "base_val": met[b_][0][k_],
                              "fused_val": met[f_][0][k_], "gain": met[f_][0][k_] - met[b_][0][k_], "CI95_lo": lo, "CI95_hi": hi,
                              "P(gain<=0)": float(np.mean(d[np.isfinite(d)] <= 0))})
    R = pd.DataFrame(res); G = pd.DataFrame(gains)
    R.round(4).to_csv(T + "/metrics_all_specs.csv", index=False); G.round(4).to_csv(T + "/gains_bootstrap.csv", index=False)
    # ------------------------------------------------------------------ best (pre-specified rule) + shared scores + refit model
    rt = R[R.set == "train_OOF"].set_index("model")
    main_specs = [k for k in SPECS if k[0] in "abcde" and "_lr" not in k and "_g" not in k[:4]]
    best = rt.loc[main_specs, "年齡+肺容積配對"].idxmax()
    log("best (train OOF age+lung matched):", best)
    if a.dry:
        return
    for nm, m_ in (("oof", tr), ("dev", dv)):
        pd.DataFrame({"volume_name": L.index[m_], "split": split[m_], "fold": fold[m_], "score": S[best].values[m_]}).to_csv(
            SH + f"/scores/D_best_{nm}.csv", index=False, float_format="%.6f")
    import joblib, sklearn
    comps = SPECS[best]
    need = [c for c in comps if c != "@agesex"]
    bundle = {"spec": best, "components": comps, "first_level": {c: final[c] for c in need}, "stacker": final["stack:" + best],
              "het_columns": hcols, "dens_columns": list(Xd.columns), "sklearn": sklearn.__version__}
    joblib.dump(bundle, MD + "/D_best_refit_full_train.joblib")
    cfg = {"best_spec": best, "selection_rule": "highest train 5-fold OOF age(+-2 y)+lung volume(+-150 mL) matched AUROC among a-e",
           "components": comps, "inputs": {"s5": R5F + " (mosaic_attenuation_pattern; logit)",
                                           "dens": CF + " (emphysema_5mm B_quant eq5_extract, 5 mm)",
                                           "het": W + "/feat_full_*.jsonl (mh5_extract.py G2+G4, 5 mm)",
                                           "age/sex": SH + "/lung5mm_table.csv (age, male, sex_missing; age NaN -> train median)"},
           "first_level": "HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, "
                          "l2_regularization=1.0, early_stopping=False, random_state=0); decision_function",
           "stacker": "StandardScaler -> LogisticRegression(C=1.0); inputs [logit s5, f_*, (age, male, sex_missing)]; fitted on "
                      "full-train OOF f (5 folds = split.csv fold)",
           "refit": "first level fitted on all 21,432 labelled train rows; stacker fitted on their OOF f", "n_het": len(hcols),
           "n_dens": Xd.shape[1], "sklearn": sklearn.__version__, "lineage": chk,
           "usage": "b=joblib.load(...); f_c=b['first_level'][c].decision_function(X_c[cols]); "
                    "sc,st,comps,a_med=b['stacker']; p=st.predict_proba(sc.transform(np.c_[logit(s5), f_..., (age,male,sexna)]))[:,1]"}
    json.dump(cfg, open(MD + "/D_best_config.json", "w"), indent=1, ensure_ascii=False)
    json.dump({"best": best, "sec": time.time() - t00, "n_rows": N, "het_missing_rows": len(miss)}, open(T + "/run_meta.json", "w"),
              ensure_ascii=False, indent=1)
    log("done")


if __name__ == "__main__":
    main()
