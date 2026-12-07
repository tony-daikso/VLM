# 影像骨質疏鬆（HU 定義）5 mm 版標籤規則

舊版（1.5 mm 薄切）標籤與數字作廢，不比較、不引用。規格同使用者 2026-11-06 的第 6 項（L1 骨小樑 ROI HU 連續值；≤110 主要、≤160 篩檢，含等號；L1 骨折或硬化改用 L2；骨水泥整例排除；ROI 只含骨小樑；相位只分析不改門檻）。
資料與輸出：taipei1 `$M5/osteoporosis_5mm/`（labels_5mm_trval.csv、roi_levels.csv、eval/）。只含 train/val。

## 5 mm 下的 ROI（oh5_roi.py）
輸入：ts5/prep（5 mm 模擬 -> 3 mm 重取樣的 HU）與 ts5/masks（TotalSegmentator total --fast，vertebrae_T12/L1/L2/L3 = 32/31/30/29）。
- mask < 100 voxel（2.7 mL，等於舊 800 voxel@1.5 mm 的體積）-> no_mask。
- 矢狀欄 xc±2（±6 mm；3 mm 網格上 ±1 欄僅 9 mm 太窄且噪音大）；椎體本體 footprint 用 xc±1 欄占有率，取最前方連通區並填洞（排除後方附件）。
- 侵蝕（在矢狀面 y,z）：main z ±2 px = ±6 mm（同舊 6 mm，且不小於一個 5 mm slab 厚度，避開終板與部分容積）、y ±1 px = ±3 mm（3 mm 網格的最小單位，舊為 4.5 mm）。椎體高度約 9 px，z 侵蝕後約剩 5 px，沒有被吃光。
- ROI 下限：main >= 40 voxel（1.1 mL）；不足改 small（z ±1、y ±1）>= 20 voxel；仍不足 -> small_roi（量測無效）。
- 量測值 = ROI 的 HU 中位數；不在 [-300, 1200] -> implausible。
- 另存 med_alt（z ±1、y ±1 侵蝕）供敏感度分析。

## 規則（常數在 oh5_labels.py 開頭）
- 骨折：只用報告文字旗標（oh5_report_flags.py，邏輯與舊 oh_report_flags.py 完全相同，旗標計數與舊版逐項一致）。舊版另有 1.5 mm 幾何中段高度，5 mm 無此量測，不使用。
- 硬化：只用 HU 規則，沿用舊門檻：ROI >600 HU 比例 >= 5%、ROI 中位數 > 400、較鄰節（L1：T12、L2；L2：L1、L3）有效中位數均值高 >= 100 HU。報告硬化字樣只記錄（`L?_scl_rep_info`），不進規則。5 mm train 分布（label-free）：L1 f600>=5% 1.2%（舊 0.84%）、abs>400 0.6%、rel>=100 0.75%，量級相近，所以沒有調門檻。
- 骨水泥（整例排除）：報告旗標（同舊）或 L1/L2 本體（含皮質，xc±2 欄）HU > 1500 voxel >= 3（舊 >=20@1.5 mm，約 0.07 mL，換算 3 mm voxel 約 3 個）。train L1/L2 本體 >1500 voxel 數 p99 = 0，與舊版相同。
- 選椎體：L1 有效、無骨折、無硬化 -> L1；否則 L2 同條件 -> L2；否則無可用椎體。
- 標籤：hu（連續）、y110 = hu <= 110、y160 = hu <= 160、cat3。
