"""Assemble a_examples.txt from work/a_examples_en.csv + work/a_zh.tsv (Chinese translation + reviewer note, written by hand)."""
import pandas as pd
OUT = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/J_text"
E = pd.read_csv(OUT + "/work/a_examples_en.csv")
Z = pd.read_csv(OUT + "/work/a_zh.tsv", sep="\t", header=None, names=["i", "zh", "note"]).set_index("i")
assert len(Z) == len(E)
NAMES = {
 "1a_stomach_intrathoracic": "第 1a 類：胃／胃食道交界在胸腔（裂孔疝氣線索）",
 "1b_bochdalek": "第 1b 類：Bochdalek 疝氣（其他橫膈疝氣，獨立計數）",
 "1c_morgagni": "第 1c 類：Morgagni 疝氣（其他橫膈疝氣，獨立計數）",
 "1d_other_diaphragm_hernia_defect": "第 1d 類：其他橫膈疝氣／缺損（未指名，獨立計數）",
 "2_hiatus_wide": "第 2 類：食道裂孔寬",
 "3a_esoph_dilat_fluid": "第 3a 類：食道擴張／液面／滯留",
 "3b_distal_esoph_wall_thick": "第 3b 類：遠端食道／賁門管壁增厚",
 "3c_achalasia": "第 3c 類：弛緩不能（achalasia）",
 "4a_antireflux_hiatal_surgery": "第 4a 類：抗逆流／裂孔修補手術",
 "4b_esophagectomy_pullup_conduit": "第 4b 類：食道切除／胃上拉／胃管重建（胃在胸腔但非疝氣）",
 "4c_gastrectomy": "第 4c 類（加列）：胃切除（袖狀／次全／全）",
 "5a_hernia_wording_hiatal_site": "第 5a 類：疝氣字樣＋裂孔／食道／胃部位或拼字變異（可能 LLM 漏抓）— 全部列出",
 "5b_hernia_unspecified_site": "第 5b 類：疝氣字樣但部位未指明（非明確他處）— 全部列出",
 "5c_hiatus_mention_no_hernia": "第 5c 類：提到裂孔但沒有疝氣字樣 — 全部列出",
 "6_esoph_normal": "第 6 類：提到食道且說正常（對照）",
 "6b_lower_esoph_egj_normal": "第 6b 類：明確說胃食道交界／遠端食道正常（較可信的陰性）",
}
L = ["J_text 第 A 部分：報告原文規則搜尋 — 例句",
     "範圍：v6 st_hiatal_hernia 為 unmentioned／absent 的陰性（train＋dev，dev 由 train 切出）。官方 validation 報告未讀。",
     "每類（第 5 類除外）從未被否定的命中病例中以 seed 0 隨機抽 5 例；第 5 類全部列出（含否定句，標 [否定]）。",
     "格式：病例｜split｜v6 狀態｜英文原句｜中文翻譯｜判讀註記", ""]
for k, g in E.groupby("category", sort=False):
    L.append("=" * 100); L.append(NAMES.get(k, k) + f"（列出 {len(g)} 句）"); L.append("=" * 100)
    for i, r in g.iterrows():
        tag = (" [否定]" if r.negated else "") + (" [不確定語氣]" if r.uncertain else "")
        L.append(f"- {r.case_id}｜{r.split}｜{r.status}{tag}")
        L.append(f"  EN：{r.sentence}")
        L.append(f"  中：{Z.loc[i,'zh']}")
        L.append(f"  註：{Z.loc[i,'note']}")
    L.append("")
for k in ["2_hiatus_wide", "3c_achalasia", "4a_antireflux_hiatal_surgery"]:
    if k not in set(E.category):
        L.append(NAMES[k] + "：陰性中 0 例，無例句。")
open(OUT + "/a_examples.txt", "w").write("\n".join(L) + "\n")
print("wrote", len(L), "lines")
