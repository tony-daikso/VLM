"""d117_5mm_ft step 8 (CT-rate CPU): AUROC of the 5 mm Dataset117 airway features, BEFORE (Dataset117 as released) vs AFTER
(5 mm fine-tuned), both on the same pure-5 mm input/masks (stage_c), alone and stacked on the 5 mm baseline s0-5mm
(airway_5mm_restack/s0_5mm: every base/head/stacker trained on 5 mm-sim features).  No thin-slice row is reported.

Protocol = airway_emb_5mm ae5_eval / airway_5mm_restack ae5r_eval (same heads, imported): pilot train 2,699 5-fold OOF with
master.pkl folds; quant GBM (ae_eval.gbm, feature list = airway_emb_5mm frozen_config feats, derive()), emb head (PCA64 C=.1),
fusion = cross-fitted logistic on logits (ae_eval.lrf); age-matched AUROC; IPW (restack definition) ; patient bootstrap;
dev 868 one shot (--dev) with results/frozen_config.json written by the OOF run; test_locked never read.
inputs: work/quant5_{orig,ft}_raw.pkl (ae5_quant on seg5_{orig,ft}), work/emb5_{orig,ft}_matrix.pkl (ae5_eval.load_emb)
usage: python -B d117_eval.py [--dev] [--nboot 1000]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
D = O + "/d117_5mm_ft"
RR = O + "/airway_5mm_restack"
sys.path.insert(0, O + "/bronchiectasis_analysis/src")
sys.path.insert(0, O + "/airway_emb_pilot/src")
sys.path.insert(0, O + "/airway_emb_5mm/src")
from ba_common import auroc, matched_auc, md_table, boot_counts  # noqa: E402
import ae_eval as AE  # noqa: E402
from ae5_eval import derive  # noqa: E402

RES = D + "/results/"
W = D + "/work/"
TARGETS = {"bronchiectasis": "支氣管擴張", "peribronchial_thickening": "支氣管周圍增厚"}


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_emb(ids, d):
    rows, names = [], None
    for i in ids:
        z = np.load(f"{d}/{i}.npz")
        assert str(z["input_mode"]) == "5mm", (i, d)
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
    return pd.DataFrame(np.stack(rows), index=ids, columns=names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
    P = pd.read_csv(O + "/airway_emb_5mm/lists/pilot_meta.csv", index_col=0)
    assert set(P.split) <= {"train", "dev"}
    ids = list(P.index)
    feats = json.load(open(O + "/airway_emb_5mm/results/frozen_config.json"))["feats"]
    X, E = {}, {}
    for m in ("orig", "ft"):
        Q = pd.read_pickle(W + f"quant5_{m}_raw.pkl").loc[ids]
        Xk, _ = derive(Q[[c for c in Q.columns if not c.startswith("g_")]])
        miss = [c for c in feats if c not in Xk.columns]
        for c in miss:
            Xk[c] = np.nan
        X[m] = Xk[feats]
        cache = W + f"emb5_{m}_matrix.pkl"
        if not os.path.exists(cache):
            load_emb(ids, D + f"/emb5_{m}").to_pickle(cache)
        E[m] = pd.read_pickle(cache).loc[ids]
        say(f"{m}: quant {X[m].shape} ({len(miss)} absent), emb {E[m].shape}")
    s0o = pd.read_csv(RR + "/s0_5mm/oof_scores.csv").set_index("volume")
    s0d = pd.read_csv(RR + "/s0_5mm/dev_scores.csv").set_index("volume")
    ptr, pdv = P[P.split == "train"].index, P[P.split == "dev"].index
    tru = M[(M.split == "train") & M.index.isin(pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl").index)]
    npos_u = int(((tru.y_bronchiectasis == 1) | (tru.y_peribronchial_thickening == 1)).sum())
    w_other = (len(tru) - npos_u) / (len(ptr) - npos_u)
    PR = AE.PRIMARY
    if a.dev:
        frozen = json.load(open(RES + "frozen_config.json"))
        assert frozen["emb"] == PR and frozen["feats"] == feats
        say("DEV one-shot with frozen config")
    rows, brows = [], []
    for f, zh in TARGETS.items():
        tp = M.loc[ptr]; tp = tp[tp["y_" + f].notna()]
        y = tp["y_" + f].values.astype(int); fo = tp.fold.values; age = tp.age.values
        either = ((tp.y_bronchiectasis == 1) | (tp.y_peribronchial_thickening == 1)).values
        wi = np.where(either, 1.0, w_other)
        base, based = {"B": AE.L(s0o.loc[tp.index, f].values)}, {}
        if a.dev:
            d = M.loc[pdv]; d = d[d["y_" + f].notna()]
            yd = d["y_" + f].values.astype(int)
            based["B"] = AE.L(s0d.loc[d.index, f].values)
        for m in ("orig", "ft"):
            o, _ = AE.cv(AE.gbm, X[m].loc[tp.index].values, y, fo)
            base["q" + m] = AE.L(o)
            o, _ = AE.cv(lambda: AE.emb_model(PR["n_pc"], PR["C"]), E[m].loc[tp.index].values, y, fo)
            base["e" + m] = AE.L(o)
            if a.dev:
                based["q" + m] = AE.L(AE.gbm().fit(X[m].loc[tp.index].values, y).predict_proba(X[m].loc[d.index].values)[:, 1])
                based["e" + m] = AE.L(AE.emb_model(PR["n_pc"], PR["C"]).fit(E[m].loc[tp.index].values, y)
                                      .predict_proba(E[m].loc[d.index].values)[:, 1])
        combos = {
            "A 5 mm 基線（s0-5mm）單獨": ["B"],
            "B0 未訓練 D117：定量": ["qorig"], "B1 未訓練 D117：嵌入": ["eorig"], "B2 未訓練 D117：定量＋嵌入": ["qorig", "eorig"],
            "B3 基線＋未訓練 D117 定量＋嵌入": ["B", "qorig", "eorig"],
            "F0 5 mm 微調 D117：定量": ["qft"], "F1 5 mm 微調 D117：嵌入": ["eft"], "F2 5 mm 微調 D117：定量＋嵌入": ["qft", "eft"],
            "F3 基線＋5 mm 微調 D117 定量＋嵌入（主要）": ["B", "qft", "eft"],
            "F4 基線＋5 mm 微調 D117 定量": ["B", "qft"], "F5 基線＋5 mm 微調 D117 嵌入": ["B", "eft"],
        }
        res, dres = {}, {}
        for nm, cols in combos.items():
            Z = np.c_[tuple(base[c] for c in cols)]
            res[nm] = Z[:, 0] if len(cols) == 1 else AE.cv(AE.lrf, Z, y, fo)[0]
            if a.dev:
                Zd = np.c_[tuple(based[c] for c in cols)]
                dres[nm] = Zd[:, 0] if len(cols) == 1 else AE.lrf().fit(Z, y).predict_proba(Zd)[:, 1]
        for nm, s in res.items():
            r = {"疾病": zh, "模型": nm, "OOF": auroc(y, s), "OOF年齡配對": matched_auc(y, s, age), "OOF_IPW": auroc(y, s, wi),
                 "n_train": len(y), "npos_train": int(y.sum())}
            if a.dev:
                r.update({"dev": auroc(yd, dres[nm]), "dev年齡配對": matched_auc(yd, dres[nm], d.age.values), "n_dev": len(yd),
                          "npos_dev": int(yd.sum())})
            rows.append(r)
        pd.DataFrame({"y": y, "fold": fo, "ipw": wi, **res}, index=tp.index).to_csv(RES + f"oof_pred_{f}.csv")
        if a.dev:
            pd.DataFrame({"y": yd, **dres}, index=d.index).to_csv(RES + f"dev_pred_{f}.csv")
        K = {k.split(" ")[0]: k for k in combos}
        pairs = [("微調 − 未訓練：定量＋嵌入（不含基線）", "F2", "B2"), ("微調 − 未訓練：疊在基線上", "F3", "B3"),
                 ("微調 − 未訓練：定量單獨", "F0", "B0"), ("微調 − 未訓練：嵌入單獨", "F1", "B1"),
                 ("基線＋微調特徵 − 基線", "F3", "A"), ("基線＋未訓練特徵 − 基線", "B3", "A"),
                 ("微調：嵌入增益（F3 − F4）", "F3", "F4"), ("微調特徵（不含基線）− 基線", "F2", "A")]
        Bw = boot_counts(tp.patient_id.values, a.nboot, seed=1)
        if a.dev:
            Bdw = boot_counts(d.patient_id.values, a.nboot, seed=2)
        for nm, k1, k2 in pairs:
            a1, a2 = K[k1], K[k2]
            dl = np.array([auroc(y, res[a1], w) - auroc(y, res[a2], w) for w in Bw])
            dli = np.array([auroc(y, res[a1], w * wi) - auroc(y, res[a2], w * wi) for w in Bw])
            br = {"疾病": zh, "比較": nm, "Δ OOF": auroc(y, res[a1]) - auroc(y, res[a2]), "CI 下": np.percentile(dl, 2.5),
                  "CI 上": np.percentile(dl, 97.5), "P(Δ>0)": (dl > 0).mean(),
                  "Δ 年齡配對": matched_auc(y, res[a1], age) - matched_auc(y, res[a2], age),
                  "Δ IPW": auroc(y, res[a1], wi) - auroc(y, res[a2], wi), "IPW CI 下": np.percentile(dli, 2.5),
                  "IPW CI 上": np.percentile(dli, 97.5)}
            if a.dev:
                dd = np.array([auroc(yd, dres[a1], w) - auroc(yd, dres[a2], w) for w in Bdw])
                br.update({"Δ dev": auroc(yd, dres[a1]) - auroc(yd, dres[a2]), "dev CI 下": np.percentile(dd, 2.5),
                           "dev CI 上": np.percentile(dd, 97.5),
                           "Δ dev 年齡配對": matched_auc(yd, dres[a1], d.age.values) - matched_auc(yd, dres[a2], d.age.values)})
            brows.append(br)
        say(f"{zh}: " + " | ".join(f"{k.split(' ')[0]} {auroc(y, v):.3f}" for k, v in res.items()))
    T, Bt = pd.DataFrame(rows), pd.DataFrame(brows)
    suf = "_dev" if a.dev else "_oof"
    T.to_csv(RES + f"main_table{suf}.csv", index=False)
    Bt.to_csv(RES + f"delta_boot{suf}.csv", index=False)
    with open(RES + f"results{suf}.md", "w") as fh:
        fh.write(f"# d117_5mm_ft {'dev one-shot' if a.dev else 'train OOF'}\n\n全部 5 mm：輸入 5.0 mm slab、5 mm TS 遮罩；基線 = s0-5mm。"
                 f"pilot train {len(ptr)}／dev {len(pdv)}；IPW others weight {w_other:.3f}\n\n")
        fh.write(md_table(T) + "\n\n" + md_table(Bt) + "\n")
    print(T.to_string()); print(Bt.to_string())
    if not a.dev:
        json.dump({"emb": PR, "feats": feats, "gbm": "ae_eval.gbm", "fusion": "ae_eval.lrf", "baseline": RR + "/s0_5mm",
                   "primary": "F3 = s0-5mm + 5 mm fine-tuned Dataset117 quant + emb; key contrast F3 - B3 (fine-tuned vs untrained)",
                   "time": time.strftime("%F %T")}, open(RES + "frozen_config.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
