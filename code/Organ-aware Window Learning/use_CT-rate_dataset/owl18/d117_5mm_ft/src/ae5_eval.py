"""airway_emb_5mm step 3 (CT-rate CPU): Dataset117 airway quant + embeddings on SIMULATED 5 mm input, ae_eval.py protocol.

Same rows / folds / heads as airway_emb_pilot/src/ae_eval.py (pilot train 2,698-2,699 5-fold OOF with master.pkl folds; dev 868 one
shot with the config frozen in results/frozen_config.json BEFORE --dev; test_locked never read):
  emb head  median-impute -> standardise -> PCA 64 whitened (training folds only) -> L2 logistic C=.1 (ae_eval PRIMARY, unchanged)
  quant GBM ae_eval/ba_quant HistGradientBoosting settings and derived-ratio feature set (a_*, r_*, d_lung_/d_lower_/d_upper_*)
  fusion    cross-fitted logistic on logits of the base scores
Differences forced by 5 mm (both made identically for the thin reference so that 5 mm vs thin is like-for-like):
  * 5 mm quant exists only for the 3,567 pilot ids -> the quant GBM is trained with 5-fold CV on the pilot train only (2.7k)
    (ae_eval used the 6.5k thin quant subset). Thin reference rows "thin・pilot-only" are retrained the same way.
  * s0 = current best (opt6 final v6, master.pkl s_<f>) is built from THIN-slice OWL/RADAR features: every row that contains s0 is
    a hybrid (thin baseline + 5 mm airway) and is flagged; the pure 5 mm result is 定量5mm＋嵌入5mm (no s0).
Rows per disease (main: 支氣管擴張, 支氣管周圍增厚):
  5mm: q5 / e5 / q5+e5 (pure 5 mm) / s0+q5 / s0+e5 / s0+q5+e5
  thin (pilot-only protocol, same code): qT / eT / qT+eT / s0+qT / s0+eT / s0+qT+eT ;  s0 alone
Patient-bootstrap (500) CIs of the deltas 5mm - thin and +emb gains. usage: python ae5_eval.py [--dev]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_analysis/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/airway_emb_pilot/src")
from ba_common import O, auroc, matched_auc, logit, md_table, boot_counts  # noqa: E402
import ae_eval as AE  # noqa: E402  (gbm, lrf, emb_model, cv, L, PRIMARY: identical heads)

A5 = O + "/airway_emb_5mm"
PIL = O + "/airway_emb_pilot"
R = A5 + "/results/"
W = A5 + "/work/"
TARGETS = {"bronchiectasis": "支氣管擴張", "peribronchial_thickening": "支氣管周圍增厚"}
os.makedirs(R + "models", exist_ok=True)
os.makedirs(W, exist_ok=True)


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_emb(ids, d, cache):
    """= ae_eval.load_emb with the directory / cache as parameters."""
    if os.path.exists(cache):
        E = pd.read_pickle(cache)
        if set(ids) <= set(E.index):
            return E.loc[ids]
    rows, names = [], None
    for i in ids:
        z = np.load(f"{d}/{i}.npz")
        if "input_mode" in z.files:
            assert str(z["input_mode"]) == ("5mm" if "emb5" in d else "thin"), (i, str(z["input_mode"]), d)
        v, nm = [], []
        for k in sorted(f for f in z.files if f.startswith("g_")):
            a = z[k].astype(np.float32); v.append(a); nm += [f"{k}_{j}" for j in range(a.size)]
        for k in sorted(f for f in z.files if f.startswith("l_")):
            a = z[k].astype(np.float32)
            with np.errstate(all="ignore"):
                mx, sd = np.nanmax(a, 0), np.nanstd(a, 0)
            v += [mx, sd]; nm += [f"{k}_lmax_{j}" for j in range(a.shape[1])] + [f"{k}_lstd_{j}" for j in range(a.shape[1])]
        for k in sorted(f for f in z.files if f.startswith("n_")):
            a = np.atleast_1d(z[k]).astype(np.float32); v.append(np.log1p(a)); nm += [f"{k}_{j}" for j in range(a.size)]
        rows.append(np.concatenate(v))
        if names is None:
            names = nm
        else:
            assert nm == names
    E = pd.DataFrame(np.stack(rows), index=ids, columns=names)
    E.to_pickle(cache)
    return E


def derive(Q):
    """= ae_eval.quant_matrix derived features, applied to a given raw quant table."""
    X = Q.copy(); eps = 1e-6
    X["r_aw_art_inlung"] = Q.a_aw_inlung_ml / (Q.a_art_inlung_ml + eps)
    X["r_aw_lung"] = Q.a_aw_inlung_ml / (Q.d_lung_vol_ml + eps)
    X["r_awwall_aw_inlung"] = Q.a_awwall_inlung_ml / (Q.a_aw_inlung_ml + eps)
    X["r_awwall_lung"] = Q.a_awwall_inlung_ml / (Q.d_lung_vol_ml + eps)
    for s in ("10", "20", "30"):
        X[f"r_aw_art_shell{s}"] = Q[f"a_aw_shell{s}_ml"] / (Q[f"a_art_shell{s}_ml"] + eps)
        X[f"r_aw_shell{s}_frac"] = Q[f"a_aw_shell{s}_ml"] / (Q[f"a_shell{s}_ml"] + eps)
        X[f"r_awwall_shell{s}_frac"] = Q[f"a_awwall_shell{s}_ml"] / (Q[f"a_shell{s}_ml"] + eps)
        X[f"r_end_shell{s}_per_L"] = Q[f"a_aw_end_shell{s}_n"] / (Q[f"a_shell{s}_ml"] / 1000 + eps)
    X["r_end_per_L"] = Q.a_aw_end_n / (Q.d_lung_vol_ml / 1000 + eps)
    X["r_skel_per_L"] = Q.a_aw_skel_n / (Q.d_lung_vol_ml / 1000 + eps)
    X["r_aw_art_skel"] = Q.a_aw_skel_n / (Q.a_art_skel_n + eps)
    for l in ["LUL", "LLL", "RUL", "RML", "RLL"]:
        X[f"r_aw_art_{l}"] = Q[f"a_aw_{l}_ml"] / (Q[f"a_art_{l}_ml"] + eps)
    X["r_aw_art_lobe_max"] = X[[f"r_aw_art_{l}" for l in ["LUL", "LLL", "RUL", "RML", "RLL"]]].max(1)
    X["r_aw_art_lower"] = (Q.a_aw_LLL_ml + Q.a_aw_RLL_ml) / (Q.a_art_LLL_ml + Q.a_art_RLL_ml + eps)
    X = X.replace([np.inf, -np.inf], np.nan)
    feats = [c for c in X.columns if c.startswith(("a_", "r_", "d_lung_", "d_lower_", "d_upper_"))]
    return X, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
    P = pd.read_csv(A5 + "/lists/pilot_meta.csv", index_col=0)
    assert set(P.split) <= {"train", "dev"}
    ids = list(P.index)
    E5 = load_emb(ids, A5 + "/emb5", W + "emb5_matrix.pkl")
    ET = pd.read_pickle(PIL + "/work/emb_matrix.pkl").loc[ids]
    assert list(E5.columns) == list(ET.columns)
    Q5raw = pd.read_pickle(A5 + "/quant5mm_raw.pkl").loc[ids]
    QTraw = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl").loc[ids]
    X5, f5 = derive(Q5raw)
    XT, fT = derive(QTraw[[c for c in QTraw.columns if c in Q5raw.columns]])
    feats = [c for c in f5 if c in fT]
    say(f"emb5 {E5.shape}, embThin {ET.shape}; quant feats 5mm {len(f5)} thin {len(fT)} common {len(feats)}; "
        f"5mm-missing a_ cols {sorted(set(fT) - set(f5))[:5]}")
    ptr = P[P.split == "train"].index
    pdv = P[P.split == "dev"].index
    PR = AE.PRIMARY
    if a.dev:
        frozen = json.load(open(R + "frozen_config.json"))
        assert frozen["emb"] == PR and frozen["feats"] == feats
        say(f"DEV one-shot, frozen {frozen['emb']}")
    rows, boot_rows = [], []
    for f, zh in TARGETS.items():
        tp = M.loc[ptr]; tp = tp[tp["y_" + f].notna()]
        y = tp["y_" + f].values.astype(int); fo = tp.fold.values; age = tp.age.values
        s0 = AE.L(tp["s_" + f].values)
        base, base_dev = {}, {}
        if a.dev:
            d = M.loc[pdv]; d = d[d["y_" + f].notna()]
            yd = d["y_" + f].values.astype(int); s0d = AE.L(d["s_" + f].values)
        for tag, X, E in (("5mm", X5, E5), ("thin", XT, ET)):
            oq, _ = AE.cv(AE.gbm, X.loc[tp.index, feats].values, y, fo)
            oe, _ = AE.cv(lambda: AE.emb_model(PR["n_pc"], PR["C"]), E.loc[tp.index].values, y, fo)
            base[tag] = (AE.L(oq), AE.L(oe))
            if a.dev:
                gq = AE.gbm().fit(X.loc[tp.index, feats].values, y)
                ge = AE.emb_model(PR["n_pc"], PR["C"]).fit(E.loc[tp.index].values, y)
                base_dev[tag] = (AE.L(gq.predict_proba(X.loc[d.index, feats].values)[:, 1]),
                                 AE.L(ge.predict_proba(E.loc[d.index].values)[:, 1]), gq, ge)
        res, dres, models = {"現行最佳（薄切 OWL/RADAR，非 5 mm）": s0}, {}, {}
        if a.dev:
            dres["現行最佳（薄切 OWL/RADAR，非 5 mm）"] = s0d
        for tag in ("5mm", "thin"):
            q, e = base[tag]
            lab = "5 mm" if tag == "5mm" else "薄切參考・pilot-only"
            combos = {f"[{lab}] 定量 GBM 單獨": [q], f"[{lab}] 嵌入單獨": [e], f"[{lab}] 定量＋嵌入（不含現行）": [q, e],
                      f"[{lab}] 現行＋定量 ⚑": [s0, q], f"[{lab}] 現行＋嵌入 ⚑": [s0, e], f"[{lab}] 現行＋定量＋嵌入 ⚑": [s0, q, e]}
            for nm, cols in combos.items():
                Z = np.c_[tuple(cols)]
                res[nm] = Z[:, 0] if len(cols) == 1 else AE.cv(AE.lrf, Z, y, fo)[0]
                if a.dev:
                    qd, ed, gq, ge = base_dev[tag]
                    mp = {id(q): qd, id(e): ed, id(s0): s0d}
                    Zd = np.c_[tuple(mp[id(c)] for c in cols)]
                    if len(cols) == 1:
                        dres[nm] = Zd[:, 0]
                    else:
                        fu = AE.lrf().fit(Z, y)
                        dres[nm] = fu.predict_proba(Zd)[:, 1]
                        models[nm] = fu
            if a.dev:
                models[f"{tag}_quant_gbm"], models[f"{tag}_emb_head"] = base_dev[tag][2], base_dev[tag][3]
        for nm, s in res.items():
            r = {"疾病": zh, "模型": nm, "OOF": auroc(y, s), "OOF年齡配對": matched_auc(y, s, age), "n_train": len(y), "npos_train": int(y.sum())}
            if a.dev:
                r.update({"dev": auroc(yd, dres[nm]), "dev年齡配對": matched_auc(yd, dres[nm], d.age.values), "n_dev": len(yd),
                          "npos_dev": int(yd.sum())})
            rows.append(r)
        pd.DataFrame({"y": y, "fold": fo, **res}, index=tp.index).to_csv(R + f"oof_pred_{f}.csv")
        if a.dev:
            pd.DataFrame({"y": yd, **dres}, index=d.index).to_csv(R + f"dev_pred_{f}.csv")
            import joblib
            joblib.dump(dict(models=models, feats=feats, emb_cols=list(E5.columns), config=PR, target=f,
                             note="fit on pilot train (2.7k); inputs: logit s0 (thin current best), logit q (quant GBM), logit e (emb head); "
                                  "5mm_* = trained on 5 mm-sim features"), R + f"models/{f}.joblib")
        # bootstrap deltas (OOF)
        Bw = boot_counts(tp.patient_id.values, 500, seed=1)
        pairs = [("5 mm 定量＋嵌入 − 薄切 定量＋嵌入", "[5 mm] 定量＋嵌入（不含現行）", "[薄切參考・pilot-only] 定量＋嵌入（不含現行）"),
                 ("5 mm 現行＋定量＋嵌入 − 薄切 同款", "[5 mm] 現行＋定量＋嵌入 ⚑", "[薄切參考・pilot-only] 現行＋定量＋嵌入 ⚑"),
                 ("5 mm 嵌入 − 薄切 嵌入", "[5 mm] 嵌入單獨", "[薄切參考・pilot-only] 嵌入單獨"),
                 ("5 mm 定量 − 薄切 定量", "[5 mm] 定量 GBM 單獨", "[薄切參考・pilot-only] 定量 GBM 單獨"),
                 ("5 mm：+嵌入增益（現行＋定量＋嵌入 − 現行＋定量）", "[5 mm] 現行＋定量＋嵌入 ⚑", "[5 mm] 現行＋定量 ⚑"),
                 ("5 mm：定量＋嵌入 − 現行（薄切）", "[5 mm] 定量＋嵌入（不含現行）", "現行最佳（薄切 OWL/RADAR，非 5 mm）"),
                 ("5 mm：現行＋定量＋嵌入 − 現行", "[5 mm] 現行＋定量＋嵌入 ⚑", "現行最佳（薄切 OWL/RADAR，非 5 mm）")]
        for nm, a1, a2 in pairs:
            dl = np.array([auroc(y, res[a1], w) - auroc(y, res[a2], w) for w in Bw])
            br = {"疾病": zh, "比較": nm, "Δ OOF": auroc(y, res[a1]) - auroc(y, res[a2]), "95% CI 下": np.percentile(dl, 2.5),
                  "95% CI 上": np.percentile(dl, 97.5), "P(Δ>0)": (dl > 0).mean(),
                  "Δ 年齡配對": matched_auc(y, res[a1], age) - matched_auc(y, res[a2], age)}
            if a.dev:
                Bd = boot_counts(d.patient_id.values, 500, seed=2)
                dd = np.array([auroc(yd, dres[a1], w) - auroc(yd, dres[a2], w) for w in Bd])
                br.update({"Δ dev": auroc(yd, dres[a1]) - auroc(yd, dres[a2]), "dev CI 下": np.percentile(dd, 2.5),
                           "dev CI 上": np.percentile(dd, 97.5)})
            boot_rows.append(br)
        say(f"{zh}: " + " | ".join(f"{k} {auroc(y, v):.3f}" for k, v in res.items()))
    T, B = pd.DataFrame(rows), pd.DataFrame(boot_rows)
    suf = "_dev" if a.dev else ""
    T.to_csv(R + f"main_table{suf}.csv", index=False)
    B.to_csv(R + f"delta_boot{suf}.csv", index=False)
    print(T.to_string()); print(B.to_string())
    with open(R + f"results{suf}.md", "w") as fh:
        fh.write(f"# airway_emb_5mm results{' (dev one-shot)' if a.dev else ' (OOF only)'}\n\n⚑ = contains s0 (current best built on THIN-slice "
                 f"OWL/RADAR features; not a 5 mm baseline). emb config {PR}; pilot train n={len(ptr)}, dev n={len(pdv)}\n\n")
        fh.write(md_table(T) + "\n\n" + md_table(B) + "\n")
    if not a.dev:
        json.dump({"emb": PR, "feats": feats, "gbm": "ae_eval.gbm", "fusion": "ae_eval.lrf"}, open(R + "frozen_config.json", "w"))


if __name__ == "__main__":
    main()
