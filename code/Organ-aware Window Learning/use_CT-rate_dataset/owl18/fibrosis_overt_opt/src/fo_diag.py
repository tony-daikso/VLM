#!/usr/bin/env python3
"""fibrosis_overt_opt — step 2c diagnostics (train OOF only): where is the 5 mm quant signal, and why do basal densities point
the 'wrong' way within age?
  (1) key ILD features, raw / age-matched (signed: >.5 = higher in 明顯) per positive subgroup vs 陰性, and vs 'absent' clean negatives
  (2) lower-band vs upper-band region GBM (OOF) per subgroup -> is the signal basal?
  (3) within 陰性: Spearman of basal densities with comorbidity OOF probabilities (atelectasis, opacity, effusion, consolidation...)
-> tables/diag_features_by_subgroup_<tag>.csv, diag_region_by_subgroup_<tag>.csv, diag_neg_comorbidity_<tag>.csv"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fo_common import TB, WK, auroc, bin_auc, frame  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "full"
C, F = frame("train")
y = C.y.values; age = C.age.values.astype(float)
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/work/master.pkl").reindex(C.index)
sc = pd.read_csv(f"{WK}/oof_scores_{tag}.csv", index_col=0).loc[C.index]
neg = y == 0
clean = neg & C.neg_type.fillna("").str.startswith("absent").values
ild = (C.overt_ild | C.overt_distort).values.astype(bool) & (y == 1)
sev = C.overt_severe_word.values.astype(bool) & (y == 1) & ~ild
l3 = C.overt_ge3lobes.values.astype(bool) & (y == 1) & ~ild & ~sev
POS = [("全部明顯", y == 1), ("ILD／扭曲", ild), ("重度字眼", sev), ("只有 ≥3 葉", l3)]
NEG = [("全部陰性", neg), ("absent 正常句陰性", clean)]
KEY = {"d_basband_haa": "基底帶 HAA%", "d_LLband_p90": "下葉帶 p90", "d_LLband_nd_haa": "下葉帶非重力側 HAA%",
       "x_bas_api_haa_ratio": "基底／肺尖帶 HAA 比", "x_lowband_haa_LRmin": "雙下葉帶 HAA 較小者（雙側性）",
       "t_LLband_retic": "下葉帶網狀比例", "t_LLband_glcm1_contrast": "下葉帶 GLCM 對比", "t_ULband_glcm1_contrast": "上葉帶 GLCM 對比",
       "c_hc600_LL_per100ml": "下葉蜂巢代理（每 100 mL）", "c_aw700_LL_per100ml": "下葉周邊氣道代理", "d_lung_laa950": "全肺 LAA-950%",
       "vol_lung": "肺容積", "vol_lower_upper_ratio": "下／上葉容積比"}
rows = []
for pn, p in POS:
    for nn, n in NEG:
        m = p | n; yy = p[m].astype(int)
        for f, zh in KEY.items():
            v = F[f].values[m]
            rows.append({"陽性": pn, "陰性": nn, "n 陽／陰": f"{yy.sum()}／{(1 - yy).sum()}", "特徵": zh, "欄位": f,
                         "AUROC（>.5＝明顯較高）": auroc(yy, v), "年齡配對（>.5＝同齡明顯較高）": bin_auc(yy, v, age[m])})
D1 = pd.DataFrame(rows); D1.to_csv(f"{TB}/diag_features_by_subgroup_{tag}.csv", index=False)
rows = []
for pn, p in POS:
    for nn, n in NEG:
        m = p | n; yy = p[m].astype(int)
        r = {"陽性": pn, "陰性": nn, "n 陽／陰": f"{yy.sum()}／{(1 - yy).sum()}"}
        for k, zh in [("區域 GBM：下葉／基底帶（密度＋紋理＋囊）", "下葉／基底帶 GBM"), ("區域 GBM：上葉／肺尖帶（密度＋紋理＋囊）", "上葉／肺尖帶 GBM"),
                      ("Q GBM（無年齡）", "全部定量 GBM"), ("現行堆疊（MIL＋R3）", "現行堆疊")]:
            r[f"{zh} AUROC"] = auroc(yy, sc[k].values[m]); r[f"{zh} 年齡配對"] = bin_auc(yy, sc[k].values[m], age[m])
        rows.append(r)
D2 = pd.DataFrame(rows); D2.to_csv(f"{TB}/diag_region_by_subgroup_{tag}.csv", index=False)
rows = []
for c, zh in [("s_atelectasis", "肺塌陷"), ("s_lung_opacity", "肺浸潤"), ("s_pleural_effusion", "肋膜積液"), ("s_consolidation", "實質化"),
              ("s_emphysema", "肺氣腫"), ("s_interlobular_septal_thickening", "小葉間隔增厚"), ("s_bronchiectasis", "支氣管擴張")]:
    r = {"其他類別 OOF 機率": zh}
    for f in ("d_basband_haa", "d_LLband_p90", "d_LLband_nd_haa", "t_LLband_retic", "d_lung_laa950"):
        r[KEY[f]] = pd.Series(F[f].values[neg]).corr(pd.Series(M[c].values[neg]), method="spearman")
    r["陰性 n"] = int(neg.sum()); rows.append(r)
D3 = pd.DataFrame(rows); D3.to_csv(f"{TB}/diag_neg_comorbidity_{tag}.csv", index=False)
pd.set_option("display.width", 250)
print(D1.pivot_table(index=["特徵"], columns=["陽性", "陰性"], values="年齡配對（>.5＝同齡明顯較高）").round(3).to_string())
print(D2.round(3).to_string()); print(D3.round(3).to_string())
