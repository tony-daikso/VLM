#!/usr/bin/env python3
"""G 組 評估：偵測頭特徵 → 特徵單獨分數 f（HGB，C 組凍結設定）→ 融合（cross-fit LR stack）→ AUROC／配對 AUROC／病人層級 bootstrap。

列：--rows subset（shared/subset_cases.csv 3,636）或 full（train＋dev 23,868；lung5mm_table）。標籤 NaN（v6 uncertain）不評估。
fold：split.csv fold（train 5-fold OOF）；dev＝全部 train 重訓（只看方向）。test_locked／官方 valid 不讀。
基準：subset → [logit s5, age, sex]（子集只依年齡、性別配對）；full → [logit s5]。
另報：＋C 組肺密度定量 f_dens（C_existing_feats/work/pred_dens.pkl 的 f，OOF）；subset 另報＋B 組小葉殘差 f_B（B 特徵用同一 HGB 重算）。
配對 AUROC（ma5_common.MatchedAUC）：年齡 ±2；肺容積 ±150 mL；年齡＋肺容積；年齡＋性別＋肺容積（strata＝性別）；
另外 A 組 1:1 年齡＋性別＋肺容積配對子集（lungvol_age_sex_matched_pairs.csv；兩人都在評估列才算）的一般 AUROC。
usage: python g_eval.py --rows subset --feat work/feat_d117_subset.jsonl[,work/feat_ts_subset.jsonl] --tag pilot"""
import argparse, json, os, sys, time, pickle
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g_common as GC  # noqa: E402
sys.path.insert(0, GC.O + "/mosaic_5mm/shared")
import ma5_common as MC  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

SH = GC.O + "/mosaic_5mm/shared"
META = {"volume", "lineage", "host", "sec", "t_load", "t_seg", "sx", "sz", "nz", "n_blocks", "error", "tb", "lung_ml", "lung_p50",
        "par_frac2"}
for t in ("pleural_pericard_effusion", "lung_nodules", "lung_vessels"):
    META.add("t_" + t)


def groups(cols):
    g = {
        "G_ves": [c for c in cols if c.startswith(("vf_ves", "vf_art", "vf_vein", "pc_", "av_ratio", "lobe_vf", "zone_vf", "lr_logratio", "cl_"))],
        "G_aw": [c for c in cols if c.startswith(("wl_ratio", "wa_pct", "vf_lum", "vf_wall"))],
        "G_cpl": [c for c in cols if c.startswith(("c_", "mpi_", "R_on_vz", "R_adj", "zone_s8", "lobe_s8", "R_near", "R_far"))],
        "G_R2": [c for c in cols if c.startswith("R2_")],
        "G_ts": [c for c in cols if c.startswith("ts_")],
    }
    g = {k: v for k, v in g.items() if v}
    g["G_all"] = sorted(set(sum(g.values(), [])))
    g["G_det"] = sorted(set(g["G_all"]) - set(g.get("G_R2", [])))   # detection-head-derived only (no pure-HU residual stats)
    return g


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def load_feats(paths):
    """row-union of all files (CT-rate／Spark halves) and column-union (d117／TS); per volume first non-null value."""
    dfs = []
    for p in paths:
        rows = [json.loads(l) for l in open(p)]
        rows = [r for r in rows if "error" not in r]
        dfs.append(pd.DataFrame(rows).drop_duplicates("volume", keep="last").set_index("volume"))
    return pd.concat(dfs, axis=0, sort=False).groupby(level=0).first()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="subset"); ap.add_argument("--feat", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--bfeat", default=""); ap.add_argument("--bscore", default=""); ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--write-scores", type=int, default=0); ap.add_argument("--groups", default="")
    a = ap.parse_args()
    GC.install_guard()
    t00 = time.time()
    T = pd.read_csv(SH + "/lung5mm_table.csv", index_col="volume_name")
    if a.rows == "subset":
        sub = pd.read_csv(SH + "/subset_cases.csv", index_col="volume_name")
        T = T.loc[sub.index]
    T = T[T.split.isin(["train", "dev"])]
    F = load_feats([GC.G + "/" + p if not p.startswith("/") else p for p in a.feat.split(",")])
    miss = T.index.difference(F.index)
    print("rows", len(T), "features", F.shape, "missing", len(miss), flush=True)
    feat_cols = [c for c in F.columns if c not in META and pd.api.types.is_numeric_dtype(F[c])]
    F = F.reindex(T.index)[feat_cols].astype(np.float64)
    GR = groups(feat_cols)
    if a.groups:
        GR = {k: v for k, v in GR.items() if k in a.groups.split(",")}
    y = T.label.values.astype(float); fold = T.fold.values.astype(float); split = T.split.values
    tr = split == "train"; dv = split == "dev"; lab = ~np.isnan(y)
    ls5 = MC.logit(T.s5.values)
    age = T.age.values.astype(float); sexn = (T.sex.values == "M").astype(float); sexn[pd.isna(T.sex.values)] = np.nan
    lvol = T.lung_ml_5mm.values.astype(float)
    pid = T.patient_id.values
    dens = pd.read_pickle(GC.O + "/mosaic_5mm/C_existing_feats/work/pred_dens.pkl")["f"].reindex(T.index).values
    N = len(T)
    splits = [(tr & lab & (fold != k), tr & (fold == k)) for k in range(5)] + [(tr & lab, dv)]

    def fit_f(X):
        f = np.full(N, np.nan); mdl = None
        for si, (aa, bb) in enumerate(splits):
            m = hgb().fit(X[aa], y[aa]); f[bb] = m.decision_function(X[bb])
            if si == 5:
                mdl = m
        return f, mdl

    def stack(cols):
        Xs = np.column_stack(cols)
        mu = np.nanmean(Xs[tr], 0); sd = np.nanstd(Xs[tr], 0) + 1e-9
        Z = np.where(np.isnan((Xs - mu) / sd), 0.0, (Xs - mu) / sd)
        out = np.full(N, np.nan); mdl = None
        for k in list(range(5)) + [-1]:
            aa = tr & lab & ((fold != k) if k >= 0 else True)
            bb = (tr & (fold == k)) if k >= 0 else dv
            m = LogisticRegression(C=1.0, max_iter=2000).fit(Z[aa], y[aa]); out[bb] = m.decision_function(Z[bb])
            if k == -1:
                mdl = dict(lr=m, mu=mu, sd=sd)
        return out, mdl

    base_cols = [ls5, age, np.nan_to_num(sexn, nan=0.5)] if a.rows == "subset" else [ls5]
    base_name = "s5＋年齡＋性別" if a.rows == "subset" else "s5"
    scores = {}; models = {}
    scores["base"], models["base"] = stack(base_cols)
    scores["base+dens"], models["base+dens"] = stack(base_cols + [dens])
    fB = None
    if a.bscore:   # D 組全量小葉殘差異質性分數（OOF／dev，D_full_stack/work/scores_all_specs.csv.gz:f_het）
        pth, col = a.bscore.rsplit(":", 1)
        fB = pd.read_csv(pth, index_col="volume_name")[col].reindex(T.index).values.astype(float)
        print("B score", col, "missing", int(np.isnan(fB).sum()), flush=True)
        scores["f_B"] = fB
        scores["base+B"], _ = stack(base_cols + [fB])
        scores["base+dens+B"], models["base+dens+B"] = stack(base_cols + [dens, fB])
    elif a.bfeat:
        B = load_feats(a.bfeat.split(","))
        bcols = [c for c in B.columns if c not in ("lineage", "host", "sec", "error") and pd.api.types.is_numeric_dtype(B[c])]
        XB = B.reindex(T.index)[bcols].values.astype(np.float64)
        print("B feats", XB.shape, "missing rows", int(np.isnan(XB).all(1).sum()), flush=True)
        fB, _ = fit_f(XB)
        scores["f_B"] = fB
        scores["base+B"], _ = stack(base_cols + [fB])
    fG = {}
    for g, cols in GR.items():
        X = F[cols].values
        f, m = fit_f(X); fG[g] = f; models["hgb_" + g] = dict(model=m, cols=cols)
        scores["f_" + g] = f
        scores[f"base+{g}"], models[f"base+{g}"] = stack(base_cols + [f])
        scores[f"base+dens+{g}"], models[f"base+dens+{g}"] = stack(base_cols + [dens, f])
        if fB is not None:
            scores[f"base+B+{g}"], _ = stack(base_cols + [fB, f])
            scores[f"base+dens+B+{g}"], models[f"base+dens+B+{g}"] = stack(base_cols + [dens, fB, f])
        print(g, len(cols), "done", round(time.time() - t00), flush=True)

    # ---------------- metrics
    W = MC.boot_counts(pid, a.nboot, seed=0)
    pairs = pd.read_csv(SH + "/lungvol_age_sex_matched_pairs.csv")
    pidx = pd.Series(np.arange(N), index=T.index)
    pp = pairs[pairs.volume_name.isin(T.index)]
    okp = pp.groupby("pair_id").volume_name.transform("count") == 2
    pair_rows = np.zeros(N, bool); pair_rows[pidx[pp.volume_name[okp]].values] = True
    print("1:1 pair rows in eval set:", int(pair_rows.sum()), flush=True)

    def metric_fns(s, part):
        m = part & lab
        yy = np.where(m, y, np.nan)
        fns = {"AUROC": lambda w: MC.auroc(yy, s, w)}
        mA = MC.MatchedAUC(yy, s, [age], [2]); mL = MC.MatchedAUC(yy, s, [lvol], [150]); mAL = MC.MatchedAUC(yy, s, [age, lvol], [2, 150])
        mASL = MC.MatchedAUC(yy, s, [age, lvol], [2, 150], strata=sexn)
        fns.update({"年齡配對": mA, "肺容積配對": mL, "年齡＋肺容積": mAL, "年齡＋性別＋肺容積": mASL})
        yp = np.where(m & pair_rows, y, np.nan)
        fns["1:1配對子集"] = lambda w: MC.auroc(yp, s, w)
        return fns

    rows = []
    base_keys = {}
    for k in scores:
        if k == "base+dens":
            base_keys[k] = "base"
        elif k == "base+dens+B":
            base_keys[k] = "base"
        elif k.startswith("base+dens+B+"):
            base_keys[k] = "base+dens+B"
        elif k.startswith("base+dens+"):
            base_keys[k] = "base+dens"
        elif k.startswith("base+B+"):
            base_keys[k] = "base+B"
        elif k.startswith("base+") and k != "base":
            base_keys[k] = "base"
        else:
            base_keys[k] = None
    val, boot, npm = {}, {}, {}
    for part_name, part in (("OOF", tr), ("dev", dv)):
        for k, s in scores.items():
            for mname, fn in metric_fns(s, part).items():
                val[(part_name, k, mname)] = fn(None)
                boot[(part_name, k, mname)] = np.array([fn(w) for w in W])
                npm[(part_name, k, mname)] = getattr(fn, "npos_matched", None)
        print(part_name, "metrics done", round(time.time() - t00), flush=True)
    for (part_name, k, mname), v in val.items():
        b = boot[(part_name, k, mname)]
        r = {"part": part_name, "score": k, "metric": mname, "value": v, "npos_matched": npm[(part_name, k, mname)]}
        r["lo"], r["hi"] = MC.ci(b)
        bk = base_keys.get(k)
        if bk is not None:
            r["vs"] = bk; r["delta"] = v - val[(part_name, bk, mname)]
            r["d_lo"], r["d_hi"] = MC.ci(b - boot[(part_name, bk, mname)])
            r["p_le0"] = float(np.mean((b - boot[(part_name, bk, mname)]) <= 0))
        rows.append(r)
    R = pd.DataFrame(rows)
    os.makedirs(GC.G + "/tables", exist_ok=True)
    R.to_csv(f"{GC.G}/tables/eval_{a.tag}.csv", index=False)
    # univariate (train only): AUROC and age+lung-volume matched AUROC
    uv = []
    ytr = np.where(tr & lab, y, np.nan)
    for c in feat_cols:
        x = F[c].values
        if np.isfinite(x).sum() < 100:
            continue
        au = MC.auroc(ytr, x)
        mal = MC.MatchedAUC(ytr, x, [age, lvol], [2, 150])()
        uv.append({"feature": c, "n": int(np.isfinite(x[tr]).sum()), "AUROC": au, "年齡＋肺容積配對": mal,
                   "r_lungvol": float(pd.Series(x[tr]).corr(pd.Series(lvol[tr]), method="spearman"))})
    pd.DataFrame(uv).sort_values("年齡＋肺容積配對", key=lambda s: -abs(s - .5)).to_csv(f"{GC.G}/tables/univar_{a.tag}.csv", index=False)
    S = pd.DataFrame(scores, index=T.index); S["split"] = split; S["fold"] = fold; S["label"] = y
    S.to_csv(f"{GC.G}/work/scores_{a.tag}.csv.gz")
    os.makedirs(GC.G + "/models", exist_ok=True)
    with open(f"{GC.G}/models/models_{a.tag}.pkl", "wb") as fh:
        pickle.dump(dict(models=models, groups=GR, base_cols=("logit s5, age, sex(M=1)" if a.rows == "subset" else "logit s5"),
                         hgb_params=hgb().get_params(), stack="StandardScaler(train mean/sd)+LR C=1, nan->0", rows=a.rows), fh)
    json.dump(dict(tag=a.tag, rows=a.rows, n=N, n_train_lab=int((tr & lab).sum()), n_dev_lab=int((dv & lab).sum()),
                   groups={k: len(v) for k, v in GR.items()}, base=base_name, nboot=a.nboot, feat=a.feat, bfeat=a.bfeat,
                   missing_feat_rows=int(len(miss)), sec=round(time.time() - t00)), open(f"{GC.G}/tables/eval_{a.tag}_meta.json", "w"),
              ensure_ascii=False, indent=1)
    if a.write_scores:
        os.makedirs(SH + "/scores", exist_ok=True)
        for part_name, part, fn in (("OOF", tr, "oof"), ("dev", dv, "dev")):
            o = pd.DataFrame({"volume_name": T.index[part], "split": split[part], "fold": fold[part].astype(int), "score": fG["G_det"][part]})
            o.to_csv(f"{SH}/scores/G_dethead_{fn}.csv", index=False)
    print("done", round(time.time() - t00), flush=True)


if __name__ == "__main__":
    main()
