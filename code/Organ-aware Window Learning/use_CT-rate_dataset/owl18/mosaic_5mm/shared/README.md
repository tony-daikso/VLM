# mosaic_5mm/shared（A 組維護，B、C 組共用）

全部只來自報告文字、中繼資料和純 5 mm 產物。test_locked 與官方 valid 都沒有讀。

## subset_cases.csv（A 組 src/ma_subset.py）
- 陽性：train＋dev 全部 v6 馬賽克衰減＝1（present／probable）。train 1,647 例、dev 171 例，共 1,818 例。
- 陰性：v6＝0（absent＋unmentioned）。uncertain（只寫 air trapping，v6＝空值）排除。
- 配對方式：每個陽性 1:1 配一個陰性，同 split（train 同 fold）、同性別、年齡最近，不放回。平均年齡差 0.02 歲，差 >2 歲的只有 2 對。
- 共 3,636 例。欄位：volume_name, patient_id, split, fold（dev＝-1）, label, status（v6 原文）, role（case／control）, pair_id, age, sex, pair_age_diff, tier。
- tier：
  - core：dev 全部 171 對，加上 train 依 fold 等比抽的 629 對，共 **1,600 例**（800 陽、800 陰）。只跑約 1,600 例時用這組。
  - ext：其餘 1,018 對 train。
- **注意**：這份只依年齡、性別配對，沒有依肺容積配對。陽性的肺容積中位 2.94 L，陰性 4.26 L（見 A 組報告）。所以在這份子集上，任何和吸氣程度有關的影像特徵都會「看起來有效」。評估新特徵時，請一併報告下面的肺容積配對 AUROC。

## lung5mm_table.csv（A 組 src/ma5_shared.py）
- 範圍：train＋dev 全部 23,868 例，每例一列，以 volume_name 為索引。
- 欄位：
  - `lung_ml_5mm`：all5mm 5 mm TotalSegmentator mask 的肺葉 10–14 體素總體積。
  - `lung_ml_5mm_eroded`：平面內侵蝕 1 px 後的體積。
  - `whole_mean／p15／p50／laa950`：vol5（5 mm boxcar）在侵蝕後肺 mask 內的 HU 統計。
  - `mask_qc_bad`：全肺中位 HU > −500，或肺容積 < 1 L 或 > 9.5 L，共 337 例。
  - `s5`：opt6 final 5 mm 的馬賽克衰減校準分數，train 為 OOF。
  - 其他：label、status、neg_type、age、sex、fold，以及報告字眼旗標（template、sev、loc_both、n_lung_other、rep_kw_any、rep_kw_strong）。
- 來源：肺容積和密度取自 emphysema_5mm/B_quant/work/feat_*.jsonl，A 組在 ma5_build.py 逐列驗證血統（影像 z＝5.0、mask z＝5.0、路徑根目錄是 all5mm vol5 和 5 mm mask 或其 md5 相同的副本）。另外隨機抽 300 例，直接重數 all5mm/features/masks 的體素數，最大差 0.0004 mL。

## lungvol_age_sex_matched_pairs.csv
- 配對方式：每個陽性 1:1 配一個陰性，同 split／fold、同性別、年齡差 ≤2 歲、肺容積差 ≤150 mL，取最近者，不放回。
- 配到 1,728 對（train 1,572 對、dev 156 對），90 個陽性找不到符合條件的陰性。
- 現行 s5 在這組配對上的 AUROC：train .693、dev .704。這是**最嚴格的混雜控制基準**。

## baseline_s5_matched_auc.csv
- 內容：s5（train OOF）在各種配對條件下的 AUROC。配對時，每個陽性與所有落在容許範圍內的陰性比較（加權 matched AUROC）。
- 數值：不配對 .866；年齡 ±2 歲 .825；肺容積 ±150 mL .813；年齡＋肺容積 .778；年齡＋性別＋肺容積 .764。
- 新特徵請在同樣條件下比較。

## ma5_common.py
- 提供 `MatchedAUC(y, s, [age, lung_ml], [2, 150])`：任意多個共變數容許範圍的配對 AUROC，可傳入 bootstrap 列權重。也提供 `auroc`、`boot_counts`。
