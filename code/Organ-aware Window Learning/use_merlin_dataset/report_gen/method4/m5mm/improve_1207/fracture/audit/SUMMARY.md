# cs_fracture 標籤與亞型稽核（唯讀；train/val only；無原文）
檔案：audit_subtype.py/.out、extra.py、subtype_auroc.csv、extra_auroc.csv、audit_rows.csv（無文字）、sample_ids.csv（抽樣 id，無文字）。
亞型陽性(train/val)：vert 307/87、rib 107/36、pelvis_hip 78/31、limb_other 18/3（亞型優先序 vert>rib>pelvis_hip>other）。
OOF AUROC(train/val vs 全 cs 陰性)：vert .872/.846、rib .805/.667、pelvis_hip .760/.766、other .843/-；ALL .839/.782。
acute_clean(無陳舊關鍵字) .803/.757；mild/nondisplaced 關鍵字 .789/.716（n=185/57）；not_mild .868/.820。
