"""d117_5mm_ft/diag_pbt (CT-rate CPU): why does 5 mm fine-tuned Dataset117 (wall Dice .465->.743) NOT help
peribronchial thickening (支氣管周圍增厚)?  DIAGNOSIS ONLY, pilot TRAIN 2,699 OOF with the original master.pkl folds.

HARD RULES enforced in code:
  * only 5 mm lineage files: d117_5mm_ft/work/{quant5,emb5}_{orig,ft}_*.pkl (built from quant5_*/ and emb5_*/), spot-checked
    against quant5_*/<id>.json and emb5_*/<id>.npz (input_mode == '5mm' asserted for every train id), baseline
    airway_5mm_restack/s0_5mm/oof_scores.csv.  Label tables (master.pkl: y_/fold/age/patient_id only, s_* columns dropped at
    load; pilot_meta.csv: ids/split) are report-text / metadata, not image derived.
  * dev rows are never used: every matrix is subset to split == 'train' ids immediately; assert no dev id is touched.
    test_locked never read.  IPW others weight taken from results/results_oof.md (3.536), not recomputed (avoids reading the
    thin-slice-era quant_raw.pkl).
usage: OMP_NUM_THREADS=4 nice -n 10 python -B pbt_diag.py [--nboot 500]"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
D = O + "/d117_5mm_ft"
RR = O + "/airway_5mm_restack"
DG = D + "/diag_pbt"
RES = DG + "/results/"
sys.path.insert(0, O + "/bronchiectasis_analysis/src")
sys.path.insert(0, O + "/airway_emb_pilot/src")
sys.path.insert(0, O + "/airway_emb_5mm/src")
from ba_common import auroc, matched_auc, boot_counts  # noqa: E402
import ae_eval as AE  # noqa: E402
from ae5_eval import derive  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402

ALLOWED_IMG = (D + "/work/quant5_orig_raw.pkl", D + "/work/quant5_ft_raw.pkl", D + "/work/emb5_orig_matrix.pkl",
               D + "/work/emb5_ft_matrix.pkl", D + "/quant5_orig/", D + "/quant5_ft/", D + "/emb5_orig/", D + "/emb5_ft/",
               RR + "/s0_5mm/oof_scores.csv")
OPENED = []


def guard(p):
    rp = os.path.realpath(p)
    assert any(rp == a or (a.endswith("/") and rp.startswith(a)) for a in ALLOWED_IMG), f"NON-5mm path {rp}"
    OPENED.append(rp)
    return rp


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nboot", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    out = {}
    # ------------------------------------------------------------ labels (train only)
    M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
    M = M[[c for c in M.columns if not c.startswith("s_")]]
    P = pd.read_csv(O + "/airway_emb_5mm/lists/pilot_meta.csv", index_col=0)
    ptr = list(P[P.split == "train"].index)
    dev_ids = set(P[P.split == "dev"].index)
    assert len(ptr) == 2699 and not (set(ptr) & dev_ids)
    T = M.loc[ptr]
    assert (T.split == "train").all()
    w_other = float(re.search(r"IPW others weight ([0-9.]+)", open(D + "/results/results_oof.md").read()).group(1))
    # ------------------------------------------------------------ 5 mm features, train rows only, lineage spot checks
    rng = np.random.default_rng(0)
    X, E = {}, {}
    feats = json.load(open(D + "/results/frozen_config.json"))["feats"]
    for m in ("orig", "ft"):
        Q = pd.read_pickle(guard(D + f"/work/quant5_{m}_raw.pkl")).loc[ptr]
        for i in rng.choice(ptr, 40, replace=False):
            q = json.load(open(guard(D + f"/quant5_{m}/{i}.json")))
            for k, v in q["a"].items():
                pv = Q.loc[i, "a_" + k]
                assert (np.isnan(pv) and v is None) or np.isclose(pv, v, equal_nan=True), (m, i, k, pv, v)
        Xk, _ = derive(Q[[c for c in Q.columns if not c.startswith("g_")]])
        X[m] = Xk
        Em = pd.read_pickle(guard(D + f"/work/emb5_{m}_matrix.pkl")).loc[ptr]
        nbad = 0
        for i in ptr:   # every train npz must be a 5 mm-input embedding
            with np.load(guard(D + f"/emb5_{m}/{i}.npz")) as z:
                nbad += str(z["input_mode"]) != "5mm"
        assert nbad == 0
        for i in rng.choice(ptr, 10, replace=False):
            with np.load(D + f"/emb5_{m}/{i}.npz") as z:
                k0 = sorted(f for f in z.files if f.startswith("g_"))[0]
                assert np.allclose(z[k0].astype(np.float32), Em.loc[i, [f"{k0}_{j}" for j in range(z[k0].size)]].values, equal_nan=True)
        E[m] = Em
        say(f"{m}: quant {Xk.shape}, emb {Em.shape}; 40 json + 10 npz spot checks OK, input_mode 5mm for all {len(ptr)}")
    s0 = pd.read_csv(guard(RR + "/s0_5mm/oof_scores.csv")).set_index("volume")
    assert set(ptr) <= set(s0.index)

    # ------------------------------------------------------------ helpers
    def ecols(cols, pred):
        return [c for c in cols if pred(c)]

    def emb_cv(Em, cols, y, fo, n_pc=64, C=0.1):
        k = min(n_pc, len(cols) - 1)
        return AE.cv(lambda: AE.emb_model(k, C), Em[cols].values, y, fo)[0]

    def lin_cv(Xm, y, fo, C=1.0):
        mk = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        return AE.cv(mk, Xm, y, fo)[0]

    def fuse(cols_logits, y, fo):
        Z = np.c_[tuple(cols_logits)]
        return Z[:, 0] if Z.shape[1] == 1 else AE.cv(AE.lrf, Z, y, fo)[0]

    rows_h1, rows_d, rows_blk, rows_h6, rows_h4 = [], [], [], [], []
    TG = {"peribronchial_thickening": "支氣管周圍增厚", "bronchiectasis": "支氣管擴張"}
    heads = {}
    allc = list(E["ft"].columns)
    ncols = ecols(allc, lambda c: c.startswith("n_"))
    for f, zh in TG.items():
        tp = T[T["y_" + f].notna()]
        ids = list(tp.index)
        y = tp["y_" + f].values.astype(int); fo = tp.fold.values; age = tp.age.values
        either = ((tp.y_bronchiectasis == 1) | (tp.y_peribronchial_thickening == 1)).values
        wi = np.where(either, 1.0, w_other)
        Bw = boot_counts(tp.patient_id.values, a.nboot, seed=1)
        B = AE.L(s0.loc[ids, f].values)
        S = {"B": B}
        for m in ("orig", "ft"):
            S["q" + m] = AE.L(AE.cv(AE.gbm, X[m].loc[ids, feats].values, y, fo)[0])
            S["e" + m] = AE.L(emb_cv(E[m].loc[ids], allc, y, fo))
            S["enoN" + m] = AE.L(emb_cv(E[m].loc[ids], [c for c in allc if c not in ncols], y, fo))
            S["nonly" + m] = AE.L(lin_cv(E[m].loc[ids, ncols].values, y, fo))
        heads[f] = S
        combos = {"q": ["q"], "e": ["e"], "e 去 n_計數（純 encoder）": ["enoN"], "n_計數（遮罩體素數）": ["nonly"], "q+e": ["q", "e"],
                  "B+q": ["B", "q"], "B+e": ["B", "e"], "B+q+e": ["B", "q", "e"]}
        R = {}
        for nm, cs in combos.items():
            for m in ("orig", "ft"):
                R[(nm, m)] = fuse([S["B"] if c == "B" else S[c + m] for c in cs], y, fo)
        for nm in combos:
            so, sf = R[(nm, "orig")], R[(nm, "ft")]
            dl = np.array([auroc(y, sf, w) - auroc(y, so, w) for w in Bw])
            rows_h1.append({"疾病": zh, "組合": nm, "原版 OOF": auroc(y, so), "微調 OOF": auroc(y, sf), "Δ": auroc(y, sf) - auroc(y, so),
                            "CI 下": np.percentile(dl, 2.5), "CI 上": np.percentile(dl, 97.5),
                            "原版 年齡配對": matched_auc(y, so, age), "微調 年齡配對": matched_auc(y, sf, age),
                            "Δ IPW": auroc(y, sf, wi) - auroc(y, so, wi)})
        say(f"H1 {zh} done: " + "; ".join(f"{r['組合']} {r['原版 OOF']:.3f}->{r['微調 OOF']:.3f}" for r in rows_h1 if r["疾病"] == zh))
        # ---- H3 block-wise embedding heads (level x region), ft vs orig
        lv = ["d1", "d2", "e4", "e8", "e16"]
        rg = ["lung", "lum", "wall", "skel", "ring", "per", "art"]
        blocks = {f"level {l}": (lambda c, l=l: c.split("_")[1] == l) for l in lv}
        blocks.update({f"region {r}": (lambda c, r=r: (c.startswith("g_") and c.split("_")[2] == r) or
                                       (c.startswith("l_") and c.split("_")[2] == r)) for r in rg})
        for bn, pr in blocks.items():
            cols = ecols(allc, pr)
            v = {m: emb_cv(E[m].loc[ids], cols, y, fo) for m in ("orig", "ft")}
            rows_blk.append({"疾病": zh, "區塊": bn, "n_col": len(cols), "原版": auroc(y, v["orig"]), "微調": auroc(y, v["ft"]),
                             "Δ": auroc(y, v["ft"]) - auroc(y, v["orig"])})
        say(f"H3 blocks {zh} done")
        # ---- H6 C sensitivity + nested CV (emb head), GBM regularisation variant
        for m in ("orig", "ft"):
            Xe = E[m].loc[ids, allc].values
            for C in (0.01, 0.1, 1.0):
                o = AE.cv(lambda: AE.emb_model(64, C), Xe, y, fo)[0]
                rows_h6.append({"疾病": zh, "模型": m, "設定": f"emb PCA64 C={C}", "OOF": auroc(y, o),
                                "B+此 emb": auroc(y, fuse([B, AE.L(o)], y, fo))})
            for npc in (16, 128):
                o = AE.cv(lambda: AE.emb_model(npc, 0.1), Xe, y, fo)[0]
                rows_h6.append({"疾病": zh, "模型": m, "設定": f"emb PCA{npc} C=0.1", "OOF": auroc(y, o),
                                "B+此 emb": auroc(y, fuse([B, AE.L(o)], y, fo))})
            # nested: inner 4-fold (outer-train folds) picks C in {.01,.1,1}
            oo, pick = np.full(len(y), np.nan), []
            for k in sorted(np.unique(fo)):
                tr = fo != k
                inner = fo[tr]
                best, bc = -1, None
                for C in (0.01, 0.1, 1.0):
                    oi = AE.cv(lambda: AE.emb_model(64, C), Xe[tr], y[tr], inner)[0]
                    sc = auroc(y[tr], oi)
                    if sc > best:
                        best, bc = sc, C
                pick.append(bc)
                oo[~tr] = AE.emb_model(64, bc).fit(Xe[tr], y[tr]).predict_proba(Xe[~tr])[:, 1]
            rows_h6.append({"疾病": zh, "模型": m, "設定": f"emb nested C (picked {pick})", "OOF": auroc(y, oo),
                            "B+此 emb": auroc(y, fuse([B, AE.L(oo)], y, fo))})
            from sklearn.ensemble import HistGradientBoostingClassifier
            g2 = lambda: HistGradientBoostingClassifier(max_iter=150, max_depth=2, learning_rate=.05, min_samples_leaf=80,
                                                        l2_regularization=5.0, random_state=0)
            o = AE.cv(g2, X[m].loc[ids, feats].values, y, fo)[0]
            rows_h6.append({"疾病": zh, "模型": m, "設定": "quant GBM 強正則 (depth2,leaf80,150it)", "OOF": auroc(y, o),
                            "B+此 emb": np.nan})
            wallf = [c for c in feats if ("wall" in c or "_wt" in c or "ring" in c or "ba_out" in c)]
            o = AE.cv(AE.gbm, X[m].loc[ids, wallf].values, y, fo)[0]
            rows_h6.append({"疾病": zh, "模型": m, "設定": f"quant GBM 只用管壁類 {len(wallf)} 特徵", "OOF": auroc(y, o),
                            "B+此 emb": auroc(y, fuse([B, AE.L(o)], y, fo))})
        say(f"H6 {zh} done")
    # ------------------------------------------------------------ H2 univariate wall features (PBT; BE for contrast)
    wall_feats = [c for c in X["ft"].columns if c.startswith(("a_", "r_")) and any(s in c for s in
                  ("awwall", "_wt", "ring", "wall_hu", "ba_out", "dlum", "a_aw_ml", "a_aw_inlung_ml", "skel_n", "ba_in_med_all"))]
    rows_h2 = []
    for f, zh in TG.items():
        tp = T[T["y_" + f].notna()]
        ids = list(tp.index); y = tp["y_" + f].values.astype(int)
        Bw = boot_counts(tp.patient_id.values, 200, seed=3)
        Bs = heads[f]["B"]
        for c in wall_feats:
            vo, vf = X["orig"].loc[ids, c].values.astype(float), X["ft"].loc[ids, c].values.astype(float)
            r = {"疾病": zh, "特徵": c, "AUROC 原版": auroc(y, vo), "AUROC 微調": auroc(y, vf)}
            if f == "peribronchial_thickening":
                dl = np.array([abs(auroc(y, vf, w) - .5) - abs(auroc(y, vo, w) - .5) for w in Bw])
                r.update({"Δ|AUC-.5| CI 下": np.nanpercentile(dl, 2.5), "Δ|AUC-.5| CI 上": np.nanpercentile(dl, 97.5)})
                ok = ~np.isnan(vo) & ~np.isnan(vf)
                r.update({"中位數 原版": np.nanmedian(vo), "中位數 微調": np.nanmedian(vf),
                          "Spearman 原版vs微調": pd.Series(vo[ok]).corr(pd.Series(vf[ok]), method="spearman"),
                          "相異值數 原版": int(pd.Series(vo).nunique()), "相異值數 微調": int(pd.Series(vf).nunique()),
                          "缺值 原版": int(np.isnan(vo).sum()), "缺值 微調": int(np.isnan(vf).sum())})
                # partial: rank-residual of feature on baseline logit, AUROC of the residual
                for m, v in (("原版", vo), ("微調", vf)):
                    okm = ~np.isnan(v)
                    rv = pd.Series(v[okm]).rank().values; rb = pd.Series(Bs[okm]).rank().values
                    beta = np.polyfit(rb, rv, 1)
                    r[f"控制基線後殘差 AUROC {m}"] = auroc(y[okm], rv - np.polyval(beta, rb))
            rows_h2.append(r)
    # wall thickness controlling lumen size (PBT)
    tp = T[T.y_peribronchial_thickening.notna()]; ids = list(tp.index); y = tp.y_peribronchial_thickening.values.astype(int)
    for m in ("orig", "ft"):
        for sfx in ("all", "p30", "p20"):
            wt, dl_ = X[m].loc[ids, f"a_aw_wt_med_{sfx}"].values, X[m].loc[ids, f"a_aw_dlum_med_{sfx}"].values
            ok = ~np.isnan(wt) & ~np.isnan(dl_)
            b = np.polyfit(dl_[ok], wt[ok], 1)
            out[f"H2 wt_med_{sfx} {m}: corr(wt,dlum)"] = float(np.corrcoef(wt[ok], dl_[ok])[0, 1])
            out[f"H2 wt_med_{sfx} {m}: AUROC wt resid on dlum"] = auroc(y[ok], wt[ok] - np.polyval(b, dl_[ok]))
    # ------------------------------------------------------------ H3 embedding distribution / effective rank
    rows_h3 = []
    for l in ["d1", "d2", "e4", "e8", "e16"]:
        for r_ in ["wall", "ring", "lum", "lung"]:
            cols = [c for c in allc if c.startswith(f"g_{l}_{r_}_mean_")]
            rr = {"層": l, "區域": r_, "n_ch": len(cols)}
            for m in ("orig", "ft"):
                Z = E[m].loc[ptr, cols].values.astype(np.float64)
                Z = Z[~np.isnan(Z).any(1)]
                sd = Z.std(0)
                Zc = Z - Z.mean(0)
                ev = np.linalg.svd(Zc, compute_uv=False) ** 2
                p = ev / ev.sum()
                rr[f"跨例 SD 中位數 {m}"] = float(np.median(sd))
                rr[f"有效秩(熵) {m}"] = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
                rr[f"PR {m}"] = float(ev.sum() ** 2 / (ev ** 2).sum())
                rr[f"第一主成分佔比 {m}"] = float(p[0])
            rows_h3.append(rr)
    nc = {}
    for m in ("orig", "ft"):
        for c in ["n_lum_0", "n_wall_0", "n_ring_0", "n_skel_0", "n_per_0"]:
            if c in E[m].columns:
                nc[f"{c} {m} 中位數(log1p 反轉)"] = float(np.expm1(np.nanmedian(E[m].loc[ptr, c].values)))
    out["H3 pooling region voxel counts"] = nc
    # ------------------------------------------------------------ H4 collinearity with baseline / BE
    tpj = T[T.y_peribronchial_thickening.notna() & T.y_bronchiectasis.notna()]
    jid = list(tpj.index)
    for f in TG:
        tp = T[T["y_" + f].notna()]
        heads[f] = {k: pd.Series(v, index=tp.index) for k, v in heads[f].items()}
    yP, yB = tpj.y_peribronchial_thickening.values.astype(int), tpj.y_bronchiectasis.values.astype(int)
    for m in ("orig", "ft"):
        for k in ("q", "e"):
            hp, hb, bP = heads["peribronchial_thickening"][k + m].loc[jid], heads["bronchiectasis"][k + m].loc[jid], heads["peribronchial_thickening"]["B"].loc[jid]
            rp = hp.values - np.polyval(np.polyfit(bP.values, hp.values, 1), bP.values)
            rows_h4.append({"模型": m, "頭": k, "corr(PBT頭, 基線PBT)": np.corrcoef(hp, bP)[0, 1],
                            "corr(PBT頭, BE頭)": np.corrcoef(hp, hb)[0, 1],
                            "PBT頭 對 PBT AUROC": auroc(yP, hp.values), "PBT頭 對 BE AUROC": auroc(yB, hp.values),
                            "BE頭 對 PBT AUROC": auroc(yP, hb.values),
                            "PBT頭 殘差(去基線) 對 PBT AUROC": auroc(yP, rp)})
    # ------------------------------------------------------------ H5 pilot composition + subset AUROCs
    tp = tpj
    comp = {"pilot train": len(T), "PBT+": int(yP.sum()), "BE+": int(yB.sum()), "both": int((yP & yB).sum()),
            "PBT+ only": int((yP & (1 - yB)).sum()), "BE+ only": int(((1 - yP) & yB).sum()), "neither": int(((1 - yP) & (1 - yB)).sum()),
            "IPW others weight": w_other}
    out["H5 composition"] = comp
    rows_h5 = []
    for nm, sel in {"PBT+ vs 全部陰性": np.ones(len(yP), bool), "PBT+ vs 乾淨陰性(BE−)": (yP == 1) | (yB == 0),
                    "PBT+ vs BE-only 陰性": (yP == 1) | (yB == 1), "PBT+BE− vs 乾淨陰性": ((yP == 1) & (yB == 0)) | ((yP == 0) & (yB == 0)),
                    "PBT+BE+ vs 乾淨陰性": ((yP == 1) & (yB == 1)) | ((yP == 0) & (yB == 0))}.items():
        r = {"子集": nm, "n": int(sel.sum()), "陽性": int(yP[sel].sum())}
        for k in ("q", "e", "B+q+e"):
            for m in ("orig", "ft"):
                if k == "B+q+e":
                    S = heads["peribronchial_thickening"]
                    s = pd.Series(fuse([S["B"].loc[jid].values, S["q" + m].loc[jid].values, S["e" + m].loc[jid].values], yP, tpj.fold.values), index=jid)
                else:
                    s = heads["peribronchial_thickening"][k + m].loc[jid]
                r[f"{k} {m}"] = auroc(yP[sel], s.values[sel])
            r[f"{k} Δ"] = r[f"{k} ft"] - r[f"{k} orig"]
        rows_h5.append(r)
    # ------------------------------------------------------------ write
    for nm, rows in (("h1_split", rows_h1), ("h2_univariate", rows_h2), ("h3_blocks", rows_blk), ("h3_emb_stats", rows_h3),
                     ("h4_collinearity", rows_h4), ("h5_subsets", rows_h5), ("h6_sensitivity", rows_h6)):
        pd.DataFrame(rows).to_csv(RES + f"{nm}.csv", index=False)
    out["opened_image_derived_files_unique_prefixes"] = sorted({os.path.dirname(p) for p in OPENED})
    out["n_opened_image_files"] = len(OPENED)
    out["dev_ids_touched"] = 0
    json.dump(out, open(RES + "summary.json", "w"), ensure_ascii=False, indent=1, default=float)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
    for nm in ("h1_split", "h3_blocks", "h3_emb_stats", "h4_collinearity", "h5_subsets", "h6_sensitivity", "h2_univariate"):
        print(f"\n== {nm}"); print(pd.read_csv(RES + f"{nm}.csv").round(3).to_string())
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    say("DONE")


if __name__ == "__main__":
    main()
