# shared/errors（H1 組產出；H2 讀報告文字、H3 看影像時共用）

只用 5 mm 產物和文字／中繼資料。test_locked 與官方 valid 都沒有讀。

## 檔案
- `errors_D_best_oof.csv`：train 全部 21,484 例（5-fold OOF，主證據）。
- `errors_D_best_dev.csv`：dev 2,384 例（只看方向；門檻沿用 train OOF 的門檻，不在 dev 上重新決定）。
- `thresholds.json`：各模型的門檻、敏感度、特異度、四類個數。

## 門檻（都在 train OOF 上決定，label 非空的 21,432 例）
| 模型 | AUROC | Youden 門檻 | 敏感度／特異度 | 敏感度 80% 門檻 | 敏感度／特異度 |
|---|---|---|---|---|---|
| D_best | 0.880 | 0.089472 | 0.801／0.800 | 0.089713 | 0.800／0.801 |
| s5 | 0.866 | 0.080068 | 0.794／0.786 | 0.076994 | 0.800／0.778 |
| MIL（full） | 0.870 | -0.44531 | 0.829／0.766 | -0.32812 | 0.800／0.785 |

- 判定規則：分數 ≥ 門檻判陽性。TP／FN／FP／TN 依 v6 標籤（label＝1：present／probable；0：absent／unmentioned）。
- label 空值（uncertain，只寫 air trapping）類別為 `excluded`。
- D_best 四類個數：Youden {'TP': 1319, 'FN': 328, 'FP': 3949, 'TN': 15842}；敏感度 80% {'TP': 1318, 'FN': 329, 'FP': 3938, 'TN': 15853}。

## 欄位
- `volume_name, split, fold, patient_id`：fold 依 split.csv，dev＝-1。
- `label, status, neg_type`：v6 標籤、v6 原文狀態（present／probable／absent／unmentioned／uncertain）、A 組陰性類型（整體正常句／未提及／明確否認）。
- `score_D_best`：D_best 校準分數（s5＋肺密度＋異質性＋年齡性別，stacker 機率）。`score_s5`：opt6 final 5 mm 校準分數（對照）。`score_MIL`：F_MIL 的 logit。
  - MIL 來源見 thresholds.json 的 `MIL.source`：`full`＝shared/scores/F_MIL_oof.csv（全 train 5-fold OOF）；dev 欄在 F_MIL_dev.csv 出現前為空值。
- `rank_*`：在 train OOF（label 非空）中的名次，1＝最高分。dev 列是放進 train OOF 分布中的名次。`pct_*`：分位（0–1，越大越像陽性）。
- `cat_{模型}_{youden|sens80}`：TP／FN／FP／TN／excluded。
- 協變項：`age, sex, lung_ml_5mm`（5 mm TS mask 肺葉 10–14 體積，mL）、`whole_p50_hu`（全肺 HU 中位數）、`laa950`、`R_sd`（D 組 mh5 殘差離散度）、`res_mad`、`manufacturer, kernel`（CTDATA train_metadata 文字欄）。
- 報告旗標：`template`（陽性制式句）、`sev`（陽性程度字眼）、`rep_kw_strong`（陰性報告有 mosaic／air trapping 字眼）、`rep_covid`（報告有 COVID／病毒性肺炎字眼）。
- 伴隨 v6 標籤：`y_lung_opacity`（肺浸潤）、`y_emphysema`（肺氣腫）、`y_interlobular_septal_thickening`（小葉間隔增厚）、`y_peribronchial_thickening`（支氣管周圍增厚）、`y_consolidation`（實質化）；`n_lung_other`：其他肺部 v6 陽性數。

## 建議用法
- 「硬 FP」：`cat_D_best_sens80=='FP'` 且 `rank_D_best` 小（高分陰性）。「硬 FN」：`cat_D_best_youden=='FN'` 且 `rank_D_best` 大。
- 比較 D_best 與 s5：兩者同為 FP／FN 的是穩定錯誤；只有 s5 錯、D_best 對的，是密度／異質性／年齡性別修正掉的部分。
