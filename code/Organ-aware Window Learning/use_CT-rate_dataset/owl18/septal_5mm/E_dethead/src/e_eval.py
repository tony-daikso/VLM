#!/usr/bin/env python3
"""E_dethead 步驟 3（CPU）：專屬偵測頭的評估（train OOF；只在 held-out 的例子上）。
比較對象（只讀分數，純 5 mm）：D3_main arm C（scores/oof_scores.csv C_p_*）、D3_fusion e1_int_a_ALL（work/pred_stack.pkl）。
  head 單獨：累積二元 → P(陰)=1-σ(c1)、P(灰)=σ(c1)-σ(c2)、P(陽)=σ(c2)（c2>c1 時夾住）
  堆疊：multinomial LR［log(P灰/P陰), log(P陽/P陰)｜參考］＋［c1, c2, op］；在評估例子內 patient-grouped 5 折 cross-fit；
        同樣 cross-fit 只用參考兩欄當「參考重擬合」對照（同資料、同程序），Δ 以此為主，也列 vs 原始參考。
指標：pn 陽 vs 陰（灰排除）、pn_op（肺浸潤標籤陽性層）、pn_nonop、pn_agem（年齡 ±2 配對）、pg 陽 vs 灰、gn 灰 vs 陰。
Δ：patient bootstrap 1000 次。標籤：G_full（D3_main 標準）、G_noCOVID（D3_greyvariants 定義；只重新標，不重訓）。
usage: python e_eval.py --tag pilot [--tag2 ...] --out tables/pilot_eval.csv"""
import os, sys, json, argparse, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e_common import *  # noqa
install_guard()
sys.path.insert(0, SEP + "/C_features/src")
from sc_common import wauc, matched_wauc, boot_weights  # noqa
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--nboot", type=int, default=1000)
ap.add_argument("--cv", default="inner", choices=["inner", "fold"], help="堆疊 cross-fit：inner＝評估例子內 GroupKFold；fold＝split.csv 的 fold（完整 5 折 OOF）")
ap.add_argument("--dev", action="store_true", help="最後一次：堆疊器在全部 train OOF 上擬合，套到 dev（head dev 分數來自全 train refit）")
ap.add_argument("--dev-tag", default="", help="refit 模型 tag（dev.csv）")
a = ap.parse_args()

H = pd.concat([pd.read_csv(f, index_col="volume") for f in sorted(glob.glob(f"{E}/models/{a.tag}/heldout_fold*.csv"))])
NTR = len(H)
if a.dev:
    HD = pd.read_csv(f"{E}/models/{a.dev_tag}/dev.csv", index_col="volume")
    H = pd.concat([H, HD])
isdev = np.arange(len(H)) >= NTR
L = pd.read_csv(LABELS, index_col="volume").reindex(H.index)
y3 = L.y3.map(Y3MAP).astype(float).values
op = L.lung_opacity_v6.values; age = L.age.values; pat = L.patient_id.values

# G_noCOVID
sys.path.insert(0, SEP + "/D3_greyvariants/src")
import gv_common as GV  # noqa
Mg, Rg, _ = GV.load_frame()
ync = pd.Series(GV.variant_labels(Mg, Rg, "G_noCOVID"), index=Mg.index).reindex(H.index).values
yfull_chk = pd.Series(GV.variant_labels(Mg, Rg, "G_full"), index=Mg.index).reindex(H.index).values
agree = np.nanmean(yfull_chk[~np.isnan(y3)] == y3[~np.isnan(y3)])

C = pd.concat([pd.read_csv(SEP + "/D3_main/scores/oof_scores.csv", index_col="volume"),
               pd.read_csv(SEP + "/D3_main/scores/dev_scores.csv", index_col="volume")]).reindex(H.index)
PC = C[["C_p_neg", "C_p_grey", "C_p_pos"]].values
PS = pd.read_pickle(SEP + "/D3_fusion/work/pred_stack.pkl")
PE = pd.DataFrame(PS["P"]["e1_int_a_ALL"], index=PS["vols"]).reindex(H.index).values
assert not np.isnan(PC).any() and not np.isnan(PE).any()


def sig(x):
    return 1 / (1 + np.exp(-x))


p1, p2 = sig(H.c1.values), sig(H.c2.values)
p2 = np.minimum(p2, p1)
PH = np.column_stack([1 - p1, p1 - p2, p2]) + 1e-6
PH /= PH.sum(1, keepdims=True)


def Z(P):
    return np.column_stack([lr(P, GREY, NEG), lr(P, POS, NEG)])


lab = ~np.isnan(y3)


fold = L.fold.values


def crossfit(X):
    P = np.full((len(X), 3), np.nan)
    fac = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    if a.dev:                      # 全部 train OOF 擬合 → dev
        trn = np.where(~isdev & lab)[0]
        P[isdev] = fac().fit(X[trn], y3[trn].astype(int)).predict_proba(X[isdev])
        return P
    splits = GroupKFold(5).split(X, groups=pat) if a.cv == "inner" else [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
    for trn, tst in splits:
        trn = trn[lab[trn]]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[trn], y3[trn].astype(int))
        P[tst] = m.predict_proba(X[tst])
    return P


HX = H[["c1", "c2", "op"]].values
MODELS = {"C（D3_main arm C，原始）": PC, "e1_int_a_ALL（D3_fusion，原始）": PE, "head 單獨": PH,
          "C 重擬合（同程序對照）": crossfit(Z(PC)), "C＋head 堆疊": crossfit(np.column_stack([Z(PC), HX])),
          "e1 重擬合（同程序對照）": crossfit(Z(PE)), "e1＋head 堆疊": crossfit(np.column_stack([Z(PE), HX]))}
REFS = {"C＋head 堆疊": ["C 重擬合（同程序對照）", "C（D3_main arm C，原始）"], "e1＋head 堆疊": ["e1 重擬合（同程序對照）", "e1_int_a_ALL（D3_fusion，原始）"],
        "head 單獨": ["C（D3_main arm C，原始）"]}
ROWS = isdev if a.dev else ~isdev
BW = boot_weights(pat, a.nboot, seed=1 if a.dev else 0)


def metric_defs(y):
    opm = op == 1
    return {k: (v[0] & ROWS,) + v[1:] for k, v in _md(y, opm).items()}


def _md(y, opm):
    return {"pn": (np.isin(y, [NEG, POS]), POS, NEG, POS, NEG), "pn_op": (np.isin(y, [NEG, POS]) & opm, POS, NEG, POS, NEG),
            "pn_nonop": (np.isin(y, [NEG, POS]) & (op == 0), POS, NEG, POS, NEG),
            "pg": (np.isin(y, [GREY, POS]), POS, GREY, POS, GREY), "gn": (np.isin(y, [NEG, GREY]), GREY, NEG, GREY, NEG)}


rows = []
for lname, y in (("G_full", y3), ("G_noCOVID", ync)):
    for mname, P in MODELS.items():
        for key, (msk, pc, nc, a_, b_) in metric_defs(y).items():
            s = lr(P, a_, b_)
            yy = (y[msk] == pc).astype(float)
            r = {"labels": lname, "model": mname, "metric": key, "auc": wauc(yy, s[msk]), "n_pos": int(yy.sum()), "n_neg": int((1 - yy).sum())}
            bs = np.array([wauc(yy, s[msk], w[msk]) for w in BW])
            r["lo"], r["hi"] = np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
            for i, ref in enumerate(REFS.get(mname, [])):
                sr = lr(MODELS[ref], a_, b_)
                d0 = r["auc"] - wauc(yy, sr[msk])
                ds = bs - np.array([wauc(yy, sr[msk], w[msk]) for w in BW])
                r[f"ref{i}"] = ref; r[f"d{i}"] = d0; r[f"d{i}_lo"] = np.nanpercentile(ds, 2.5); r[f"d{i}_hi"] = np.nanpercentile(ds, 97.5)
            rows.append(r)
        m_pn = np.isin(y, [NEG, POS]) & ROWS
        s = lr(P, POS, NEG)
        r = {"labels": lname, "model": mname, "metric": "pn_agem", "auc": matched_wauc((y[m_pn] == POS).astype(float), s[m_pn], age[m_pn])}
        for i, ref in enumerate(REFS.get(mname, [])):
            sr = lr(MODELS[ref], POS, NEG)
            r[f"ref{i}"] = ref; r[f"d{i}"] = r["auc"] - matched_wauc((y[m_pn] == POS).astype(float), sr[m_pn], age[m_pn])
        rows.append(r)
R = pd.DataFrame(rows)
R.round(4).to_csv(a.out, index=False)
pd.DataFrame({"volume": H.index, **{k: lr(v, POS, NEG) for k, v in MODELS.items()}}).to_csv(a.out.replace(".csv", "_scores.csv"), index=False)
meta = {"n_cases": int(len(H)), "n_lab": int(lab.sum()), "G_full_agree_with_gv": float(agree), "counts": pd.Series(y3).value_counts().to_dict()}
json.dump(meta, open(a.out.replace(".csv", "_meta.json"), "w"), indent=1, default=str)
pd.set_option("display.width", 250)
print(meta)
print(R[R.metric.isin(["pn", "pn_op", "pg", "pn_agem"])][["labels", "model", "metric", "auc", "lo", "hi", "d0", "d0_lo", "d0_hi", "d1"]].round(4).to_string())
