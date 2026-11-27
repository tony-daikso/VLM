#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm redo, agent B: evaluate 5 mm quantitative features.
train 5-fold OOF (split_traindev fold column, patient-grouped) = main evidence; dev only for direction.
test_locked / official valid never opened (only all5mm split_traindev ids exist here).
usage: python hh5_eval.py merge|single|model|fuse"""
import os, sys, json, pickle
import numpy as np, pandas as pd

B = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/B_quant"
O = "/media/daikso/Tony/CT-rate/owl18"
BASE = O + "/hiatal_hernia_5mm/A_baseline/baseline_scores.csv"
AGE_TOL = 2.0
NB = 1000


def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s); y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else np.asarray(w, float)[ok]
    if y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


def matched_auc(y, p, age, tol=AGE_TOL):
    """each positive vs negatives within ±tol years (radar_probe.matched_auc)."""
    y = np.asarray(y, float); p = np.asarray(p, float); age = np.asarray(age, float)
    ok = ~np.isnan(y) & ~np.isnan(age) & ~np.isnan(p); y, p, age = y[ok], p[ok], age[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.0
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]
        near = np.abs(age[c][:, None] - age[neg][None]) <= tol
        d = p[c][:, None] - p[neg][None]
        num += ((d > 0) & near).sum() + 0.5 * ((d == 0) & near).sum(); den += near.sum()
    return num / den if den else np.nan


def boot_w(pid, n=NB, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True); ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n)]).astype(np.float32)


def matched_auc_w(y, p, age, w, tol=AGE_TOL):
    """weighted (bootstrap) matched AUROC."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.0
    for i in range(0, len(pos), 512):
        c = pos[i:i + 512]
        near = (np.abs(age[c][:, None] - age[neg][None]) <= tol) * (w[c][:, None] * w[neg][None])
        d = p[c][:, None] - p[neg][None]
        num += (near * ((d > 0) + 0.5 * (d == 0))).sum(); den += near.sum()
    return num / den if den else np.nan


def meta():
    S = pd.read_csv(O + "/all5mm/lists/split_traindev.csv").set_index("volume")
    L = pd.read_csv(O + "/labels_disease18.csv", usecols=["volume", "hiatal_hernia", "official_split"]).set_index("volume")
    S["y"] = L.loc[S.index, "hiatal_hernia"]
    assert (L.loc[S.index, "official_split"] == "train").all(), "non-train official split in train/dev list"
    assert set(S.split.unique()) <= {"train", "dev"}
    locked = set(open(O + "/ids_test_locked.txt").read().split())
    assert not (set(S.index) & locked), "test_locked id present"
    return S


def lineage_ok(Q):
    c = (Q.chk_img_dz.sub(5).abs() < 1e-3) & (Q.chk_mask_dz.sub(5).abs() < 1e-3) & Q.chk_shape_eq.astype(bool) & \
        Q.chk_aff_eq.astype(bool) & Q.chk_md5_ok.astype(bool) & (Q.chk_sim_T_mm.isna() | (Q.chk_sim_T_mm.sub(5).abs() < 1e-6))
    return c


def feat_cols(Q):
    skip = {"err", "img_src", "mask_md5", "t_s", "nz", "px_mm", "eso_axis_x_mm", "eso_axis_y_mm",
            "split", "fold", "patient_id", "age", "y", "sex"}   # meta / acquisition columns are not features
    return [c for c in Q.columns if not c.startswith("chk_") and c not in skip]


def cmd_merge():
    parts = [pd.read_pickle(B + "/work/quant_ctr.pkl"), pd.read_pickle(B + "/work/quant_spark.pkl")]
    Q = pd.concat(parts)
    assert not Q.index.duplicated().any()
    S = meta()
    assert set(Q.index) == set(S.index), (len(set(S.index) - set(Q.index)), len(set(Q.index) - set(S.index)))
    ok = lineage_ok(Q)
    rep = {"n": len(Q), "lineage_ok": int(ok.sum()), "err_counts": Q["err"].value_counts().to_dict() if "err" in Q else {},
           "img_src": Q.img_src.value_counts().to_dict(), "sim_T_npz": int(Q.chk_sim_T_mm.notna().sum()),
           "md5_ok": int(Q.chk_md5_ok.fillna(False).astype(bool).sum()), "shape_eq": int(Q.chk_shape_eq.fillna(False).astype(bool).sum()),
           "aff_eq": int(Q.chk_aff_eq.fillna(False).astype(bool).sum()),
           "img_dz_5": int((Q.chk_img_dz.sub(5).abs() < 1e-3).sum()), "mask_dz_5": int((Q.chk_mask_dz.sub(5).abs() < 1e-3).sum())}
    json.dump(rep, open(B + "/tables/lineage.json", "w"), indent=1, default=str)
    print(rep)
    Q = Q.join(S[["split", "fold", "patient_id", "age", "y"]])
    Q.index.name = "volume"
    Q.to_parquet(B + "/quant_5mm.parquet"); Q.to_csv(B + "/quant_5mm.csv")
    E = pd.DataFrame({"case_id": Q.index, "eso_distal_max_mm2": Q.eso_distal_max_mm2.values,
                      "eso_distal_maxdiam_mm": Q.eso_distal_maxdiam_mm.values, "lineage_ok": ok.values})
    E.to_csv(B + "/eso_csa_5mm.csv", index=False)


def load():
    Q = pd.read_parquet(B + "/quant_5mm.parquet")
    Q = Q[Q.y.notna()].copy()
    Q.loc[~lineage_ok(Q), feat_cols(Q)] = np.nan     # a case failing a lineage check contributes no features
    return Q


def cmd_single():
    Q = load(); fc = feat_cols(Q)
    tr, dv = Q[Q.split == "train"], Q[Q.split == "dev"]
    rows = []
    for c in fc:
        v = tr[c].astype(float).values; a = auroc(tr.y, v); sg = 1 if a >= .5 else -1
        rows.append(dict(feature=c, sign="+" if sg > 0 else "-", train_auc=max(a, 1 - a),
                         train_matched=matched_auc(tr.y.values, sg * np.nan_to_num(v, nan=np.nanmedian(v)), tr.age.values),
                         dev_auc=auroc(dv.y, sg * dv[c].astype(float).values),
                         dev_matched=matched_auc(dv.y.values, sg * np.nan_to_num(dv[c].astype(float).values, nan=np.nanmedian(v)), dv.age.values),
                         nan_frac=float(np.isnan(v).mean()),
                         med_pos=float(np.nanmedian(tr.loc[tr.y == 1, c])), med_neg=float(np.nanmedian(tr.loc[tr.y == 0, c]))))
    R = pd.DataFrame(rows).sort_values("train_auc", ascending=False)
    R.to_csv(B + "/tables/single_feature_auc.csv", index=False)
    print(R.round(3).to_string(index=False))


def models():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, QuantileTransformer
    from sklearn.impute import SimpleImputer
    return {
        "lr": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                    QuantileTransformer(n_quantiles=200, output_distribution="normal"),
                                    StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
        "gbm": lambda: HistGradientBoostingClassifier(learning_rate=0.03, max_iter=600, max_leaf_nodes=15, min_samples_leaf=40,
                                                      l2_regularization=1.0, early_stopping=False, random_state=0),
    }


def cmd_model():
    import joblib
    Q = load(); fc = feat_cols(Q)
    tr, dv = Q[Q.split == "train"], Q[Q.split == "dev"]
    X, y = tr[fc].astype(float).values, tr.y.values.astype(int)
    out = pd.DataFrame(index=Q.index); out["split"] = Q.split; out["fold"] = Q.fold; out["y"] = Q.y; out["age"] = Q.age
    out["patient_id"] = Q.patient_id
    os.makedirs(B + "/models", exist_ok=True)
    res = {}
    for name, mk in models().items():
        oof = np.full(len(tr), np.nan)
        for f in sorted(tr.fold.unique()):
            te = (tr.fold == f).values
            m = mk().fit(X[~te], y[~te]); oof[te] = m.predict_proba(X[te])[:, 1]
            joblib.dump(m, B + f"/models/quant_{name}_fold{f}.joblib")
        mf = mk().fit(X, y); joblib.dump(mf, B + f"/models/quant_{name}_fulltrain.joblib")
        pdv = mf.predict_proba(dv[fc].astype(float).values)[:, 1]
        out[f"s_{name}"] = np.nan
        out.loc[tr.index, f"s_{name}"] = oof; out.loc[dv.index, f"s_{name}"] = pdv
        W = boot_w(tr.patient_id.values)
        ci = np.nanpercentile([auroc(y, oof, w) for w in W], [2.5, 97.5])
        res[name] = dict(oof=auroc(y, oof), oof_ci=list(ci), oof_matched=matched_auc(y, oof, tr.age.values),
                         dev=auroc(dv.y, pdv), dev_matched=matched_auc(dv.y.values, pdv, dv.age.values))
        print(name, res[name], flush=True)
    json.dump({"features": fc, "results": res}, open(B + "/tables/model_auc.json", "w"), indent=1)
    out.to_csv(B + "/quant_oof.csv")


def cmd_fuse():
    """fusion with A's 5 mm baseline: (1) logit stacking LR with 5-fold CV on train OOF scores, (2) rank average.
    ΔAUROC vs baseline alone, paired patient bootstrap CI, age-matched Δ."""
    from sklearn.linear_model import LogisticRegression
    P = pd.read_csv(B + "/quant_oof.csv").set_index("volume")
    Bs = pd.read_csv(BASE)
    idc = [c for c in Bs.columns if c in ("volume", "case_id", "id")][0]
    Bs = Bs.set_index(idc)
    sc = os.environ.get("BASE_COL") or [c for c in Bs.columns if c not in ("split", "fold", "y", "age", "patient_id", "label")][0]
    print("baseline column:", sc, "n", len(Bs))
    P = P.join(Bs[[sc]].rename(columns={sc: "base"}), how="inner")
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    isprob = P.base.between(0, 1).all()
    P["zb"] = lg(P.base) if isprob else P.base
    rows = []
    for qn in ("lr", "gbm"):
        P["zq"] = lg(P[f"s_{qn}"])
        tr = P[P.split == "train"].copy(); dv = P[P.split == "dev"].copy()
        Xtr = tr[["zb", "zq"]].values; ytr = tr.y.values.astype(int)
        st = np.full(len(tr), np.nan)
        for f in sorted(tr.fold.unique()):
            te = (tr.fold == f).values
            st[te] = LogisticRegression(C=1.0).fit(Xtr[~te], ytr[~te]).decision_function(Xtr[te])
        mfull = LogisticRegression(C=1.0).fit(Xtr, ytr)
        sdv = mfull.decision_function(dv[["zb", "zq"]].values)
        r = lambda s: pd.Series(s).rank(pct=True).values
        fus = {"stackLR": (st, sdv), "rankavg": (r(tr.zb.values) + r(tr.zq.values), r(dv.zb.values) + r(dv.zq.values))}
        W = boot_w(tr.patient_id.values); Wd = boot_w(dv.patient_id.values, seed=1)
        a_tr, a_dv = tr.age.values.astype(float), dv.age.values.astype(float)
        for fn, (s_tr, s_dv) in fus.items():
            P.loc[tr.index, f"f_{qn}_{fn}"] = s_tr; P.loc[dv.index, f"f_{qn}_{fn}"] = s_dv
            for part, yy, sb, sf, WW, ag in (("train_oof", ytr, tr.zb.values, s_tr, W, a_tr),
                                             ("dev", dv.y.values.astype(int), dv.zb.values, s_dv, Wd, a_dv)):
                d = np.array([auroc(yy, sf, w) - auroc(yy, sb, w) for w in WW])
                dm = np.array([matched_auc_w(yy, sf, ag, w) - matched_auc_w(yy, sb, ag, w) for w in WW[:200]])
                rows.append(dict(quant=qn, fusion=fn, part=part, base_auc=auroc(yy, sb), fused_auc=auroc(yy, sf),
                                 delta=auroc(yy, sf) - auroc(yy, sb), delta_ci_lo=np.percentile(d, 2.5), delta_ci_hi=np.percentile(d, 97.5),
                                 base_matched=matched_auc(yy, sb, ag), fused_matched=matched_auc(yy, sf, ag),
                                 delta_matched=matched_auc(yy, sf, ag) - matched_auc(yy, sb, ag),
                                 dm_ci_lo=np.percentile(dm, 2.5), dm_ci_hi=np.percentile(dm, 97.5),
                                 coef=json.dumps(np.round(mfull.coef_[0], 3).tolist()) if fn == "stackLR" else ""))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(B + "/tables/fusion_delta.csv", index=False)
    P.to_csv(B + "/tables/fusion_scores.csv")


if __name__ == "__main__":
    os.makedirs(B + "/tables", exist_ok=True)
    {"merge": cmd_merge, "single": cmd_single, "model": cmd_model, "fuse": cmd_fuse}[sys.argv[1]]()
