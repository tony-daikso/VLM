# y_cs_strict (次要標籤，未鎖定，不取代主指標 cs_fracture)
來源邏輯：oof5_split/code/cs_fracture_labels.py（未改動），僅 train/val，不碰 test。
- 陽性 = r_acute OR r_comp_strict OR r_hip_strict；陰性 = 原始陰性；原始陽性但非 cs = NaN（同主規則）。
- r_comp_strict = 主 r_comp 且 grp != old 且 quotes 不含 stable/unchanged/chronic/old/healed/remote/longstanding/no change/prior/previous。
- r_hip_strict = hip_femur 且 quotes 不含擴充 hardware 詞（原詞 + repair、s/p、postop、cement、vertebroplasty）。
- r_acute 不變。
- 亞型欄位 sub_strict：vert > rib > pelvis_hip > other；other 再於 sub_residual 拆 transverse_process / sacrum / true_limb / unspecified（以 quotes 與 sites 關鍵字）。
重現：python cs_fracture_strict_labels.py --labels token_route/data_Z/labels_d14_trval.jsonl --out labels_cs_strict_trval.csv ；評估 ev.py（改寫 s5b_cs.py 的標籤檔，S5 頭 C=0.01 balanced，folds oof5/folds.csv）。
