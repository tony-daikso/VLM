"""J_text part C (1/2): v6 structured fields + report-writing features for 食道裂孔疝氣 (statistics only).
No label is changed, no new label file is written, no model score is used to define any group.
Scope: split.csv train + dev (all from the official TRAIN set). test_locked / official valid never read.
Writes J_text/c_fields.txt and J_text/work_c/master_c.pkl"""
import json, re, os, sys
from collections import Counter, defaultdict
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
J = O + "/hiatal_hernia_5mm/J_text"
os.makedirs(J + "/work_c", exist_ok=True)
F = "hiatal_hernia"
FIND = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
        "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
        "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
        "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]

sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"}
ids = sp.index
M = sp[["scan_id", "patient_id", "text_id", "split", "fold", "age", "sex"]].copy()
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
M["y"] = lab[F]
for f in FIND:
    M["st_" + f] = st[f]
    M["lab_" + f] = lab[f]

# ---- v6 raw JSON (train/dev text ids only)
need = set(M.text_id)
pat = re.compile(r'"text_id": "([0-9a-f]+)"')
v6 = {}
dcount = defaultdict(Counter)          # (finding, key, status_group) -> value counts
top_keys = Counter()
with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
    for line in fh:
        m = pat.search(line[:80])
        if not m or m.group(1) not in need:
            continue
        r = json.loads(line)
        top_keys.update(r.keys())
        A = r["answer"]
        rec = {"flags": r.get("review_flags")}
        for f in FIND:
            a = A[f]
            sg = "pos" if a["status"] in ("present", "probable") else a["status"]
            for k, v in (a.get("detail") or {}).items():
                vals = v if isinstance(v, list) else [v]
                if not vals:
                    vals = ["[]"]
                for x in vals:
                    dcount[(f, k, sg)][str(x) if not isinstance(x, (int, float)) or x is None else "<number>"] += 1
        hh = A[F]
        rec.update(hh_st=hh["status"], hh_q=" || ".join(hh["quotes"]), hh_why=hh.get("why", ""),
                   hh_size=(hh["detail"] or {}).get("size"), hh_type=(hh["detail"] or {}).get("type"),
                   mm_types="|".join((A["medical_material"]["detail"] or {}).get("types", [])),
                   mm_q=" || ".join(A["medical_material"]["quotes"]), mm_st=A["medical_material"]["status"])
        v6[r["text_id"]] = rec
print("v6 found", len(v6), "of", len(need), flush=True)
V = pd.DataFrame.from_dict(v6, orient="index")
M = M.join(V, on="text_id")
print("v6 json status != labels_disease18_status (volumes):", int((M.hh_st != M.st_hiatal_hernia).sum()), flush=True)

# ---- report text (official TRAIN reports only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
full = (M.findings + " " + M.impression).str.lower()
# drop every sentence that names the hernia itself, so that writing features are not created by the positive sentence
HS = re.compile(r"[^.]*(hiat|hernia)[^.]*\.?")
clean = full.map(lambda t: HS.sub(" ", t))
M["n_words"] = full.str.split().str.len()
M["n_words_clean"] = clean.str.split().str.len()
M["n_words_find"] = M.findings.str.split().str.len()
ORG = {"eso": r"esophag|oesophag",
       "liver": r"\bliver|hepat",
       "gb": r"gall ?bladder|cholecyst|cholelith|biliary",
       "spleen": r"spleen|splen",
       "adrenal": r"adrenal|surrenal",
       "kidney": r"kidney|(?<!ad)renal\b|nephr",
       "pancreas": r"pancrea",
       "stomach": r"stomach|gastric|fundus|gastro",
       "upper_abd": r"upper abdom|abdominal organ|abdominal section|upper abd|sub ?diaphragm|abdomen",
       "diaphragm": r"diaphragm"}
for k, rx in ORG.items():
    M["m_" + k] = clean.str.contains(rx, regex=True)
M["abd_any"] = M[["m_liver", "m_gb", "m_spleen", "m_adrenal", "m_kidney", "m_pancreas", "m_stomach", "m_upper_abd"]].any(axis=1)
M["abd_n_org"] = M[["m_liver", "m_gb", "m_spleen", "m_adrenal", "m_kidney", "m_pancreas", "m_stomach"]].sum(axis=1)
# esophagus wording type (non-hernia sentences)
M["eso_normal_tpl"] = clean.str.contains(r"esophag[a-z]* (calibration|calibre|caliber|was normal|is normal|normal)|(oe|e)sophag[^.]*(no (significant )?(tumou?ral )?wall thickening)", regex=True)
M["eso_abn"] = clean.str.contains(r"esophag[^.]*(dilat|thicken|diverticul|fluid|air[- ]fluid|patulous|achalas)", regex=True) & ~clean.str.contains(r"esophag[^.]*no (significant )?(tumou?ral )?wall thickening", regex=True)
# v6 thoroughness: explicit denials / any statement over the other 17 findings
oth = [f for f in FIND if f != F]
S = M[["st_" + f for f in oth]]
M["n_absent17"] = (S == "absent").sum(axis=1)
M["n_unment17"] = (S == "unmentioned").sum(axis=1)
M["n_pos17"] = S.isin(["present", "probable"]).sum(axis=1)

# ---- medical material / post-op / upper-abdominal clues from v6 medical_material quotes and non-hernia text
mmq = M.mm_q.fillna("").str.lower()
CL = {"ng_tube": r"nasogastric|naso-gastric|\bng tube|feeding tube",
      "eso_stent": r"(oe|e)sophag[a-z]* stent|stent[^.]*(oe|e)sophag",
      "gastrostomy": r"gastrostomy|\bpeg\b",
      "chole_clip": r"cholecystectom|clips? [^.]*gall|gallbladder[^.]*clip",
      "gastric_surg": r"gastrectom|fundoplication|nissen|bariatric|sleeve|gastric (band|bypass)|esophagectom|oesophagectom|gastric pull",
      "sternotomy": r"sternotomy|sternal wire|cabg|bypass graft",
      "postop_any": r"operat|postop|post-op|surgery|surgical|resect|ectomy"}
for k, rx in CL.items():
    M["q_" + k] = mmq.str.contains(rx, regex=True)        # v6 medical_material quotes
    M["t_" + k] = clean.str.contains(rx, regex=True)      # whole report minus hernia sentences
M["t_gallstone"] = clean.str.contains(r"cholelith|gall ?stone|calculus[^.]*gall|gallbladder[^.]*(stone|calcul)", regex=True)
M["t_cholecystectomy"] = clean.str.contains(r"cholecystectom|gallbladder (was not|is not|could not be) (observed|seen|visuali)|gallbladder[^.]*(operated|removed|absent)", regex=True)
M["t_hepatosteatosis"] = clean.str.contains(r"steato|fatty liver|hepatosteat|liver density[^.]*(decreas|low)", regex=True)
M["t_kyphosis"] = clean.str.contains(r"kyphos|scolio", regex=True)
M["t_osteophyte"] = clean.str.contains(r"osteophyt|spondylo|degenerat", regex=True)
M["t_vert_fx"] = clean.str.contains(r"(compression|wedge)[^.]*(fracture|deform)|vertebra[^.]*(fracture|collapse|height loss)", regex=True)
M["t_obes"] = clean.str.contains(r"obes", regex=True)
for t in ["stent_or_stent_graft", "tube_or_drain", "clip_suture_staple_mesh", "other", "cardiac_device", "sternal_wire",
          "vascular_catheter_port", "orthopedic_hardware_cement", "valve_prosthesis", "breast_implant", "embolisation_coil"]:
    M["mm_" + t] = M.mm_types.fillna("").str.split("|").map(lambda L: t in L)

# pre-existing A_baseline style cluster (not recomputed; joined only for cross-tab)
sc = pd.read_csv(O + "/hiatal_hernia_5mm/A_baseline/work/strata_cols.csv", index_col="volume").reindex(ids)
M["rstyle"] = sc.rstyle
M.drop(columns=["findings", "impression"]).to_pickle(J + "/work_c/master_c.pkl")

# ---------------- c_fields.txt
L = []
L.append("J_text C：v6 LLM 標籤可用欄位盤點（食道裂孔疝氣）")
L.append("來源：/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl（只讀 split.csv 的 train＋dev text_id；test_locked 不讀）")
L.append(f"讀到 {len(v6)} 份報告（text_id）／{len(M)} 個 volume（同一報告可對多個重建）。")
L.append("")
L.append("一、每份報告的頂層欄位：" + ", ".join(sorted(top_keys)))
L.append("  answer 底下 18 類，每類固定 4 個欄位：status、quotes（0–2 句原文）、why（LLM 一句理由）、detail（各病固定的結構化欄位）。")
L.append("  v6 沒有『mentioned』旗標，也沒有機率 p（disease18/prompt.md 裡的 p／mentioned 是後來的草稿格式，v6 輸出沒有）。")
L.append("  review_flags／quotes_bad／rule_bad 是品質旗標；本病 quotes_bad 1 格、其餘 0。")
L.append("")
L.append("二、食道裂孔疝氣本身")
hc = M.drop_duplicates("text_id").hh_st.value_counts()
L.append("  status（train＋dev 不重複報告）：" + ", ".join(f"{k} {v}" for k, v in hc.items()))
L.append("  detail：size（small／moderate／large／not_stated）、type（sliding／paraesophageal／not_stated）。")
for k in ["size", "type"]:
    for sg in ["pos", "absent", "unmentioned"]:
        c = dcount[(F, k, sg)]
        if c:
            L.append(f"    {k} | {sg}: " + ", ".join(f"{a} {b}" for a, b in c.most_common()))
L.append("  → 陰性（absent／unmentioned）的 detail 全部是 not_stated：本病的 detail 對陰性沒有任何資訊，不能當線索。")
L.append("  → why 欄：陰性的 why 幾乎都是『No mention of hiatal hernia』之類，下面列出不是這種寫法的筆數。")
neg = M[M.y == 0].drop_duplicates("text_id")
odd = neg[~neg.hh_why.fillna("").str.lower().str.contains(r"no statement|nothing in the report|no mention|not mention|no hiatal|not described|no reference|not reported|absent|denied|no hernia|not stated")]
L.append(f"    陰性 why 不是『沒提』寫法的報告數：{len(odd)}；例：" + " ｜ ".join(odd.hh_why.head(8).tolist()))
L.append("")
L.append("三、其他 17 類的 detail 欄位（陽性＝present／probable 時才有值）")
for f in oth:
    keys = sorted({k for (ff, k, sg) in dcount if ff == f})
    L.append(f"  {f}: " + ", ".join(keys))
L.append("  其中和本病可能有關的只有 medical_material.types（11 類）與其 quotes：")
for sg in ["pos", "absent", "unmentioned"]:
    c = dcount[("medical_material", "types", sg)]
    L.append(f"    medical_material.types | {sg}: " + ", ".join(f"{a} {b}" for a, b in c.most_common()))
L.append("  medical_material.types 沒有『鼻胃管』『食道支架』『胃造口』專屬類別；鼻胃管歸 tube_or_drain、食道支架歸 stent_or_stent_graft 或 other，")
L.append("  所以要分辨只能再用 medical_material.quotes 原文做關鍵字（本檔 q_* 欄）。")
L.append("  v6 定義明寫『橫膈以下（肝、膽、腎上腺、腎）只在 hiatal_hernia 與 medical_material 定義內才算』，")
L.append("  所以膽囊、肝、上腹部描述在 v6 沒有任何欄位；這些只能從報告原文抓（本檔 m_*／t_* 欄，見 c_report.txt）。")
L.append("")
L.append("四、能用來當『這個陰性可不可信』的 v6 衍生量")
L.append("  n_absent17：其他 17 類中『明確否認（absent）』的數目＝醫師把多少項目逐一寫正常（報告完整度）。")
L.append("  n_unment17：其他 17 類『沒提』的數目；n_pos17：其他 17 類陽性數（疾病負擔，和年齡、報告長度都相關）。")
L.append("  v6 的 prompt 明寫『Thoracic oesophagus calibre is normal』不算 hiatal_hernia 的否認，所以『提了食道卻沒寫疝氣』仍是 unmentioned，")
L.append("  要分開只能看原文（eso_normal_tpl）。")
L.append("")
L.append("五、本檔新增的欄位（只存在 work_c/master_c.pkl，不是標籤檔）")
L.append("  n_words／n_words_clean（去掉含 hiat／hernia 的句子後的字數）、m_eso m_liver m_gb m_spleen m_adrenal m_kidney m_pancreas m_stomach")
L.append("  m_upper_abd m_diaphragm（去掉疝氣句後是否提到）、abd_any、abd_n_org、eso_normal_tpl、eso_abn、q_*（v6 器材引句關鍵字）、")
L.append("  t_*（去掉疝氣句後全文關鍵字）、mm_*（v6 器材 types）、rstyle（沿用 A_baseline 的 12 個寫法群）。")
open(J + "/c_fields.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
print("DONE build")
