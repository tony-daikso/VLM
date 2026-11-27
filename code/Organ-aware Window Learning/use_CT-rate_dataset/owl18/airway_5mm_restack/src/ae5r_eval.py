# NOTE 2026-11-23: NOT RUN.  Under the strict "no thin data" rule the airway inputs it was written for (airway_emb_5mm
# seg5/emb5/quant5mm and quant5p) are VOID (Dataset117 crop box from thin TS lung masks).  Thin / mixed reference rows and the
# pbt_wall5 d5enc rows were removed.  Before use: point E5 / Q5raw / Qpraw to a compliant 5 mm extraction (5 mm crop box,
# 5 mm TS masks) and drop the qT / eT / BT inputs below.
"""airway_5mm_restack step 3 (CT-rate CPU): airway quant / Dataset117 embeddings ON TOP OF THE 5 mm BASELINE.

Baseline s0-5mm = s0_build.py --variant 5mm (thin v6 recipe, every base / head / stacker trained on 5 mm-sim features;
OOF on train = 5-fold nested OOF over the full 21,484 train, dev = full-train refit).
Airway features: Dataset117 5 mm segmentation / embeddings of airway_emb_5mm (Dataset117 itself NOT retrained = 暫時).
  q5  = airway_emb_5mm quant5mm_raw (lobes / lung mask / densitometry region from the THIN TS total mask)
  q5p = this folder's quant5p_raw (pure 5 mm: 5 mm TS lobes, 5 mm slab HU for densitometry and ring / wall HU)
  q5m = q5p geometry features with q5's HU features (ring/wall HU, d_*) -> isolates the lobe-mask swap (sensitivity)
  e5  = airway_emb_5mm emb5 matrix
Heads identical to airway_emb_pilot ae_eval / airway_emb_5mm ae5_eval (gbm, emb head PCA64 C=.1, lrf fusion), pilot train
2,699 5-fold OOF (master.pkl folds = split folds), dev 868 one shot (--dev) with results/frozen_config.json written by the OOF run.
IPW: pilot train = all 支擴/周圍增厚 positives of the 6,534 quant-subset train cases + 1,512 of the 5,347 others ->
     weight 1 (positives) / 5347/1512 (others); IPW AUROC and IPW deltas restore the un-enriched 6.5k mix.
Patient bootstrap 1000.  test_locked never read.  usage: python -B ae5r_eval.py [--dev]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
R = O + "/airway_5mm_restack"
os.environ["AE_RES"] = R + "/results/"
sys.path.insert(0, O + "/bronchiectasis_analysis/src")
sys.path.insert(0, O + "/airway_emb_pilot/src")
sys.path.insert(0, O + "/airway_emb_5mm/src")
from ba_common import auroc, matched_auc, md_table, boot_counts  # noqa: E402
import ae_eval as AE  # noqa: E402
from ae5_eval import derive  # noqa: E402

RES = R + "/results/"
TARGETS = {"bronchiectasis": "支氣管擴張", "peribronchial_thickening": "支氣管周圍增厚"}
HU_A = ["a_ring1_hu", "a_ring2_hu", "a_ring1_p75", "a_wall_hu"]
TAG = "（Dataset117 未重訓・暫時）"


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def s0_5mm(f):
    o = pd.read_csv(R + "/s0_5mm/oof_scores.csv").set_index("volume")[f]
    d = pd.read_csv(R + "/s0_5mm/dev_scores.csv").set_index("volume")[f]
    return pd.concat([o, d])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
    P = pd.read_csv(O + "/airway_emb_5mm/lists/pilot_meta.csv", index_col=0)
    assert set(P.split) <= {"train", "dev"}
    ids = list(P.index)
    E5 = pd.read_pickle(O + "/airway_emb_5mm/work/emb5_matrix.pkl").loc[ids]
    ET = pd.read_pickle(O + "/airway_emb_pilot/work/emb_matrix.pkl").loc[ids]
    Q5raw = pd.read_pickle(O + "/airway_emb_5mm/quant5mm_raw.pkl").loc[ids]
    Qpraw = pd.read_pickle(R + "/work/quant5p_raw.pkl")
    assert set(ids) <= set(Qpraw.index), f"quant5p missing {len(set(ids) - set(Qpraw.index))}"
    Qpraw = Qpraw.loc[ids]
    Qmraw = Qpraw.copy()
    hu_cols = [c for c in Q5raw.columns if c.startswith("d_")] + HU_A
    for c in hu_cols:
        Qmraw[c] = Q5raw[c] if c in Q5raw else np.nan
    QTraw = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl").loc[ids]
    feats = json.load(open(O + "/airway_emb_5mm/results/frozen_config.json"))["feats"]
    X = {}
    for k, Q in (("q5", Q5raw), ("q5p", Qpraw), ("q5m", Qmraw), ("qT", QTraw[[c for c in QTraw.columns if c in Q5raw.columns]])):
        Xk, fk = derive(Q[[c for c in Q.columns if not c.startswith("g_")]])
        miss = [c for c in feats if c not in Xk.columns]
        for c in miss:
            Xk[c] = np.nan
        X[k] = Xk[feats]
        say(f"{k}: {len(feats)} feats, {len(miss)} absent -> NaN {miss[:5]}")
    D5 = pd.read_csv(O + "/pbt_wall5/baseline/scores_train_oof_and_dev.csv").set_index("volume")
    D5 = D5.rename(columns={"score_pbt": "peribronchial_thickening", "score_bronchiectasis": "bronchiectasis"})
    ptr, pdv = P[P.split == "train"].index, P[P.split == "dev"].index
    tru = M[(M.split == "train") & M.index.isin(pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl").index)]
    npos_u = int(((tru.y_bronchiectasis == 1) | (tru.y_peribronchial_thickening == 1)).sum())
    w_other = (len(tru) - npos_u) / (len(ptr) - npos_u)
    say(f"IPW universe train {len(tru)} (pos-either {npos_u}); weight others {w_other:.4f}")
    PR = AE.PRIMARY
    if a.dev:
        frozen = json.load(open(RES + "frozen_config.json"))
        assert frozen["emb"] == PR and frozen["feats"] == feats
        say(f"DEV one-shot; frozen {frozen['primary']}")
    rows, brows = [], []
    for f, zh in TARGETS.items():
        tp = M.loc[ptr]; tp = tp[tp["y_" + f].notna()]
        y = tp["y_" + f].values.astype(int); fo = tp.fold.values; age = tp.age.values
        either = ((tp.y_bronchiectasis == 1) | (tp.y_peribronchial_thickening == 1)).values
        wi = np.where(either, 1.0, w_other)
        S5 = s0_5mm(f)
        B = AE.L(S5.loc[tp.index].values); BT = AE.L(tp["s_" + f].values); DX = AE.L(D5.loc[tp.index, f].values)
        if a.dev:
            d = M.loc[pdv]; d = d[d["y_" + f].notna()]
            yd = d["y_" + f].values.astype(int)
            Bd = AE.L(S5.loc[d.index].values); BTd = AE.L(d["s_" + f].values); DXd = AE.L(D5.loc[d.index, f].values)
        base, based = {}, {}
        for k in ("q5", "q5p", "q5m", "qT"):
            o, _ = AE.cv(AE.gbm, X[k].loc[tp.index].values, y, fo)
            base[k] = AE.L(o)
            if a.dev:
                based[k] = AE.L(AE.gbm().fit(X[k].loc[tp.index].values, y).predict_proba(X[k].loc[d.index].values)[:, 1])
        for k, E in (("e5", E5), ("eT", ET)):
            o, _ = AE.cv(lambda: AE.emb_model(PR["n_pc"], PR["C"]), E.loc[tp.index].values, y, fo)
            base[k] = AE.L(o)
            if a.dev:
                based[k] = AE.L(AE.emb_model(PR["n_pc"], PR["C"]).fit(E.loc[tp.index].values, y).predict_proba(E.loc[d.index].values)[:, 1])
        base.update(B=B, BT=BT, DX=DX)
        if a.dev:
            based.update(B=Bd, BT=BTd, DX=DXd)
        combos = {
            "A 5 mm 基線（s0-5mm）單獨": ["B"],
            f"B 5 mm 基線＋5 mm 定量{TAG}": ["B", "q5"],
            f"C 5 mm 基線＋5 mm 定量＋嵌入{TAG}": ["B", "q5", "e5"],
            f"D 5 mm 基線＋5 mm 嵌入{TAG}": ["B", "e5"],
            f"E 5 mm 嵌入單獨{TAG}": ["e5"],
            f"F 5 mm 定量單獨{TAG}": ["q5"],
            f"G 5 mm 定量＋嵌入（不含基線）{TAG}": ["q5", "e5"],
            f"B' 5 mm 基線＋純 5 mm 定量（5 mm TS 遮罩）{TAG}": ["B", "q5p"],
            f"C' 5 mm 基線＋純 5 mm 定量＋嵌入{TAG}": ["B", "q5p", "e5"],
            f"F' 純 5 mm 定量單獨{TAG}": ["q5p"],
            f"C'' 5 mm 基線＋定量（只換肺葉遮罩，HU 特徵沿用）＋嵌入{TAG}": ["B", "q5m", "e5"],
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
                r.update({"dev": auroc(yd, dres[nm]), "dev年齡配對": matched_auc(yd, dres[nm], d.age.values), "n_dev": len(yd), "npos_dev": int(yd.sum())})
            rows.append(r)
        pd.DataFrame({"y": y, "fold": fo, "ipw": wi, **res}, index=tp.index).to_csv(RES + f"oof_pred_{f}.csv")
        if a.dev:
            pd.DataFrame({"y": yd, **dres}, index=d.index).to_csv(RES + f"dev_pred_{f}.csv")
        K = list(combos)
        pairs = [("＋5 mm 定量 − 基線", K[1], K[0]), ("＋5 mm 定量＋嵌入 − 基線", K[2], K[0]), ("＋5 mm 嵌入 − 基線", K[3], K[0]),
                 ("嵌入增益（C − B）", K[2], K[1]), ("嵌入單獨 − 基線", K[4], K[0]), ("定量＋嵌入（不含基線）− 基線", K[6], K[0]),
                 ("＋純 5 mm 定量 − 基線", K[7], K[0]), ("＋純 5 mm 定量＋嵌入 − 基線", K[8], K[0]),
                 ("純 5 mm 定量 − 原 5 mm 定量（單獨）", K[9], K[5]), ("C' − C（遮罩＋HU 全換 5 mm）", K[8], K[2]),
                 ("C'' − C（只換肺葉遮罩）", K[10], K[2])]
        Bw = boot_counts(tp.patient_id.values, a.nboot, seed=1)
        if a.dev:
            Bdw = boot_counts(d.patient_id.values, a.nboot, seed=2)
        for nm, a1, a2 in pairs:
            dl = np.array([auroc(y, res[a1], w) - auroc(y, res[a2], w) for w in Bw])
            dli = np.array([auroc(y, res[a1], w * wi) - auroc(y, res[a2], w * wi) for w in Bw])
            br = {"疾病": zh, "比較": nm, "Δ OOF": auroc(y, res[a1]) - auroc(y, res[a2]), "CI 下": np.percentile(dl, 2.5),
                  "CI 上": np.percentile(dl, 97.5), "P(Δ>0)": (dl > 0).mean(),
                  "Δ 年齡配對": matched_auc(y, res[a1], age) - matched_auc(y, res[a2], age),
                  "Δ IPW": auroc(y, res[a1], wi) - auroc(y, res[a2], wi), "IPW CI 下": np.percentile(dli, 2.5), "IPW CI 上": np.percentile(dli, 97.5)}
            if a.dev:
                dd = np.array([auroc(yd, dres[a1], w) - auroc(yd, dres[a2], w) for w in Bdw])
                br.update({"Δ dev": auroc(yd, dres[a1]) - auroc(yd, dres[a2]), "dev CI 下": np.percentile(dd, 2.5), "dev CI 上": np.percentile(dd, 97.5),
                           "Δ dev 年齡配對": matched_auc(yd, dres[a1], d.age.values) - matched_auc(yd, dres[a2], d.age.values)})
            brows.append(br)
        say(f"{zh}: " + " | ".join(f"{k.split(' ')[0]} {auroc(y, v):.3f}" for k, v in res.items()))
    T, Bt = pd.DataFrame(rows), pd.DataFrame(brows)
    suf = "_dev" if a.dev else "_oof"
    T.to_csv(RES + f"main_table{suf}.csv", index=False)
    Bt.to_csv(RES + f"delta_boot{suf}.csv", index=False)
    with open(RES + f"results{suf}.md", "w") as fh:
        fh.write(f"# airway_5mm_restack {'dev one-shot' if a.dev else 'train OOF'}\n\n基線 = s0-5mm（5 mm 重訓的 18 類堆疊）；{TAG} = Dataset117 分割器仍是薄切訓練。"
                 f"pilot train {len(ptr)}／dev {len(pdv)}；IPW others weight {w_other:.3f}\n\n")
        fh.write(md_table(T) + "\n\n" + md_table(Bt) + "\n")
    print(T.to_string()); print(Bt.to_string())
    if not a.dev:
        json.dump({"emb": PR, "feats": feats, "gbm": "ae_eval.gbm", "fusion": "ae_eval.lrf", "baseline": R + "/s0_5mm",
                   "primary": "C' = 5 mm baseline + pure-5 mm quant (5 mm TS masks) + 5 mm emb (pre-specified: pure 5 mm pipeline per policy); C, B', B, D as secondary", "time": time.strftime("%F %T")}, open(RES + "frozen_config.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
