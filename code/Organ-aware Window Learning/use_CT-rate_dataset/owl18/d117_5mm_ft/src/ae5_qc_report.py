"""airway_emb_5mm step 1 report (CT-rate): segmentation degradation 5 mm-sim vs thin, 50 QC cases (25 支擴陽性 + 25 others).
Inputs: results/qc_seg_voxel.csv (ae5_qc_seg.py), work/qc_quant{5mm,thin}_raw.pkl (ae5_quant.py), emb_thin vol_ml vs pilot emb
(reproduction), fibrosis_analysis quant_raw (thin quant reproduction).  Output results/qc_seg_summary.csv / qc_quant_compare.csv / qc.md"""
import json
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_analysis/src")
from ba_common import md_table
from scipy.stats import spearmanr
O = "/media/daikso/Tony/CT-rate/owl18"; A5 = O + "/airway_emb_5mm"
V = pd.read_csv(A5 + "/results/qc_seg_voxel.csv").set_index("id")
Q5 = pd.read_pickle(A5 + "/work/qc_quant5mm_raw.pkl"); QT = pd.read_pickle(A5 + "/work/qc_quantthin_raw.pkl")
QR = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
P = pd.read_csv(A5 + "/lists/pilot_meta.csv", index_col=0)
ids = list(V.index); be = P.loc[ids, "y_bronchiectasis"].values == 1
out = []
def q(x): return f"{np.nanmedian(x):.3f} [{np.nanpercentile(x, 25):.3f}, {np.nanpercentile(x, 75):.3f}]"
L = ["# 步驟 1：Dataset117 在 5 mm 模擬輸入的分割退化（50 例 QC：25 支擴陽性＋25 其他）\n"]
# reproduction: thin pipeline vs pilot
rep = []
for i in ids:
    a = json.loads(str(np.load(f"{A5}/emb_thin/{i}.npz")["vol_ml"])); b = json.loads(str(np.load(f"{O}/airway_emb_pilot/emb/{i}.npz")["vol_ml"]))
    rep.append(max(abs(a[k] - b[k]) for k in b))
cols = [c for c in QT.columns if c.startswith("a_") and c in QR.columns]
d = (QT.loc[ids, cols] - QR.loc[ids, cols]).abs()
L.append(f"- 重現性：本次薄切路徑的體積與 pilot 嵌入的 vol_ml 最大差 {max(rep):.4f} ml；薄切 airway_stats 與既有 quant_raw 的 {len(cols)} 個 a_ 欄位，"
         f"最大絕對差 {np.nanmax(d.values):.4g}（中位數 {np.nanmedian(d.values):.2g}）。\n")
# voxel table
rows = []
for nm, zh in [("lum", "氣道管腔（肺內）"), ("wall", "氣道管壁"), ("art", "肺動脈"), ("vein", "肺靜脈")]:
    r = V[f"{nm}_5mm_ml"] / V[f"{nm}_thin_ml"]
    rows.append({"結構": zh, "薄切 ml 中位數": V[f"{nm}_thin_ml"].median(), "5 mm ml 中位數": V[f"{nm}_5mm_ml"].median(),
                 "5mm/薄切 體積比 中位數 [IQR]": q(r), "Dice 中位數 [IQR]": q(V[f"dice_{nm}"]),
                 "體積 Spearman": spearmanr(V[f"{nm}_thin_ml"], V[f"{nm}_5mm_ml"])[0]})
for zn, zh in [("cen", "中央（距肺表面 >20 mm）"), ("per", "周邊（≤20 mm）")]:
    r = V[f"lum_5mm_ml_{zn}"] / V[f"lum_thin_ml_{zn}"].replace(0, np.nan)
    rows.append({"結構": f"管腔・{zh}", "薄切 ml 中位數": V[f"lum_thin_ml_{zn}"].median(), "5 mm ml 中位數": V[f"lum_5mm_ml_{zn}"].median(),
                 "5mm/薄切 體積比 中位數 [IQR]": q(r), "Dice 中位數 [IQR]": q(V[f"dice_lum_{zn}"]),
                 "體積 Spearman": spearmanr(V[f"lum_thin_ml_{zn}"], V[f"lum_5mm_ml_{zn}"])[0],
                 "薄切管腔保留率（recall）": q(V[f"recall_lum_{zn}"]), "管腔＋管壁 Dice": q(V[f"dice_aw_{zn}"])})
T1 = pd.DataFrame(rows)
T1.to_csv(A5 + "/results/qc_seg_summary.csv", index=False)
# quant feature comparison
feat = [("a_aw_inlung_ml", "肺內管腔體積 ml"), ("a_aw_skel_n", "骨架點數（總）"), ("a_aw_skel_shell20_n", "骨架點數・周邊 ≤20 mm"),
        ("a_aw_branch_n", "分岔點（總）"), ("a_aw_branch_shell20_n", "分岔點・周邊"), ("a_aw_end_n", "末端點（總）"),
        ("a_aw_end_shell20_n", "末端點・周邊"), ("a_aw_dlum_med_all", "管腔內徑中位數 mm"), ("a_aw_wt_med_all", "壁厚中位數 mm"),
        ("a_aw_wtr_med_all", "壁厚/外徑 中位數"),
        ("a_ba_n", "BA 配對數"), ("a_ba_in_med_all", "BA 比（內徑/動脈）中位數"), ("a_ba_in_p90_all", "BA 比 p90"),
        ("a_ba_in_gt1_all", "BA 比 >1 比例"), ("a_ba_out_med_all", "BA 比（外徑/動脈）中位數"), ("a_ring1_hu", "支氣管周圍環 1 HU"),
        ("a_wall_hu", "管壁 HU"), ("d_lung_laa950", "肺 LAA-950"), ("d_lung_p15", "肺 Perc15 HU")]
rows = []
for c, zh in feat:
    t, f = QT.loc[ids, c].astype(float) if c in QT else np.nan, Q5.loc[ids, c].astype(float) if c in Q5 else pd.Series(np.nan, ids)
    for c2 in ("central",):
        pass
    r = {"特徵": zh, "欄位": c, "薄切 中位數": np.nanmedian(t), "5 mm 中位數": np.nanmedian(f),
         "5mm/薄切 比 中位數 [IQR]": q((f / t.replace(0, np.nan)).values), "Spearman ρ": spearmanr(t, f, nan_policy="omit")[0],
         "5 mm 缺值數": int(f.isna().sum())}
    # direction / effect in BE+ vs others (descriptive, n=25/25)
    from sklearn.metrics import roc_auc_score
    for tag, s in (("薄切", t), ("5 mm", f)):
        ok = s.notna().values
        r[f"{tag} 支擴 AUROC(描述)"] = roc_auc_score(be[ok], s.values[ok]) if ok.sum() > 10 else np.nan
    rows.append(r)
# central = total - shell20
for nm, zh in [("skel", "骨架點數・中央 >20 mm"), ("end", "末端點・中央")]:  # branch_shell20_n counts voxels, branch_n clusters -> no central branch count
    t = QT.loc[ids, f"a_aw_{nm}_n"] - QT.loc[ids, f"a_aw_{nm}_shell20_n"]; f = Q5.loc[ids, f"a_aw_{nm}_n"] - Q5.loc[ids, f"a_aw_{nm}_shell20_n"]
    rows.append({"特徵": zh, "欄位": f"a_aw_{nm}_n − shell20", "薄切 中位數": t.median(), "5 mm 中位數": f.median(),
                 "5mm/薄切 比 中位數 [IQR]": q((f / t.replace(0, np.nan)).values), "Spearman ρ": spearmanr(t, f)[0], "5 mm 缺值數": 0})
T2 = pd.DataFrame(rows)
T2.to_csv(A5 + "/results/qc_quant_compare.csv", index=False)
# BA ratio distribution pooled per-case medians
L.append("## 體素層級（同一 VS 格點，只差 z 方向 5 mm slab）\n\n" + md_table(T1) + "\n")
L.append("\n連通元件：肺內管腔元件數 中位數 薄切 %d → 5 mm %d；最大元件佔比 %.2f → %.2f\n" % (
    V.lum_ncomp_thin.median(), V.lum_ncomp_5mm.median(), V.lum_largest_frac_thin.median(), V.lum_largest_frac_5mm.median()))
L.append("\n## 定量特徵（airway_stats，同一程式）\n\n" + md_table(T2) + "\n")
open(A5 + "/results/qc.md", "w").write("\n".join(L))
print("\n".join(L))
