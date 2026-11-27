"""D3 三分類標籤（小葉間隔增厚 interlobular_septal_thickening）— canonical file.
來源：septal_5mm/B_labels/work/master_annot.pkl（sb_build.py + sb_analyze.py 產生；只含報告文字衍生標籤，無任何模型分數）。
定義（完全照 sb_analyze.py 的 DEF["D3 ..."]）：
  pos   = v6 present（y==1；crazy paving 仍為陽性）
  grey  = v6 陰性（y==0）且 (gz_any 6 類灰區情境 | missed_kw Q3 漏標候選)
  neg   = v6 陰性且非灰區
  masked= v6 uncertain（y NaN）— 使用者 11-26：uncertain 維持遮罩（q6 表的 D3 欄把 uncertain 算進「遮罩或灰區」欄，故該欄 = grey+uncertain）
test_locked／官方 valid 不開；不讀任何影像或特徵。"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d3_common import install_guard, O, D
install_guard()

B = O + "/septal_5mm/B_labels"
M = pd.read_pickle(B + "/work/master_annot.pkl")
sp = pd.read_csv(O + "/split.csv", index_col="volume")
sp = sp[sp.split.isin(["train", "dev"])]
assert set(M.index) == set(sp.index)
M = M.reindex(sp.index)
assert (M.split.values == sp.split.values).all()
GZ = {"gz_瀰漫／融合／廣泛 GGO 或不透明": "gr_diffuse_opacity", "gz_肺水腫／鬱血／心衰竭": "gr_edema_hf",
      "gz_COVID／病毒性／非典型肺炎": "gr_covid_viral", "gz_間質／網狀（未提間隔）": "gr_interstitial_reticular",
      "gz_蜂巢／ILD／纖維化（非後遺症條索）": "gr_ild_honeycomb", "gz_淋巴管癌轉移": "gr_lymphangitic"}
L = pd.DataFrame(index=M.index)
L.index.name = "volume"
L["split"] = M.split
L["fold"] = sp.fold.where(sp.split == "train", -1).astype(int)
L["patient_id"] = sp.patient_id
L["age"] = sp.age
P = M.y == 1; N = M.y == 0; U = M.y.isna()
assert ((M.status == "uncertain") == U).all()
for k, v in GZ.items():
    L[v] = (M[k] != "").astype(int)
L["gr_missed_kw"] = M.missed_kw.astype(int)
gz_any = (M[list(GZ)] != "").any(axis=1)
assert (gz_any == M.gz_any).all()
grey = N & (M.gz_any | M.missed_kw)
L["y3"] = np.select([P, grey, N & ~grey, U], ["pos", "grey", "neg", "masked"], "?")
assert (L.y3 != "?").all()
L["y3_int"] = L.y3.map({"neg": 0, "grey": 1, "pos": 2, "masked": -1})
# flags only meaningful for grey rows; keep them for all rows (for positives = context), plus a summary string
fl = ["gr_diffuse_opacity", "gr_edema_hf", "gr_covid_viral", "gr_interstitial_reticular", "gr_ild_honeycomb", "gr_lymphangitic", "gr_missed_kw"]
L["grey_reason"] = L[fl].apply(lambda r: "|".join(c[3:] for c in fl if r[c]), axis=1).where(L.y3 == "grey", "")
L["v6_status"] = M.status
L["y_v6_binary"] = M.y
L["lung_opacity_v6"] = M.y_lung_opacity
L.to_csv(D + "/labels_septal_3class.csv")
ct = pd.crosstab(L.y3, L.split)
print(ct)
# reproduce q6 D3 row: 遮罩或灰區 = grey + masked
q6 = pd.read_csv(B + "/tables/q6_candidate_definitions.csv")
r = q6[q6["定義"].str.startswith("D3")].iloc[0]
for s in ["train", "dev"]:
    assert ct.loc["pos", s] == r[s + "_陽性"] and ct.loc["neg", s] == r[s + "_陰性"], s
    assert ct.loc["grey", s] + ct.loc["masked", s] == r[s + "_遮罩或灰區"], s
print("q6 D3 reproduced: pos/neg exact; grey+masked == q6 遮罩或灰區")
rows = []
for s in ["train", "dev"]:
    g = L[(L.split == s) & (L.y3 == "grey")]
    rows.append({"split": s, **{c: int(g[c].sum()) for c in fl}, "grey_n": len(g),
                 "only_missed_kw": int(((g.gr_missed_kw == 1) & (g[fl[:-1]].sum(1) == 0)).sum())})
pd.DataFrame(rows).to_csv(D + "/tables/t0_grey_reason_counts.csv", index=False)
ct.to_csv(D + "/tables/t0_label_counts.csv")
print(pd.DataFrame(rows).to_string())
open(D + "/LABELS_READY", "w").write("labels_septal_3class.csv written\n")
