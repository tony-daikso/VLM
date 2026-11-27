# bx_pbt_final：支氣管擴張／支氣管周圍增厚 正式最終模型（2026-11-26）

使用者已核准：這兩個疾病的正式最終模型改成分級標籤版本，**取代 `d117_5mm_full` 的最終**（`A＋MIL＋D117（主要）`，v6 二元標籤訓練）。

| 疾病 | 正式最終 | 訓練標籤 | 單一分數 |
|---|---|---|---|
| 支氣管擴張（bronchiectasis） | **bx_pbt_grade (b)** 三類 multinomial | v2 分級：陰性／可能／確定（不確定遮罩） | P(確定) + 0.5·P(可能) |
| 支氣管周圍增厚（peribronchial_thickening） | **bx_pbt_grade (c)** 二元、可能權重 0.5 | v2 分級：確定＋可能為陽性，可能樣本權重 0.5 | P(陽性) |

架構與 d117_5mm_full 相同（5 mm 基準 s0 logit ＋ MIL full_c2 logit ＋ Dataset117 定量 GBM 頭 ＋ 嵌入頭 PCA64/LR，logistic 融合器），只有 q 頭、e 頭與融合器用分級標籤重訓。全部 5 mm 血統輸入；未讀 master.pkl、薄切資料或 test_locked。

## 選擇依據

- 選擇在 `bx_pbt_grade/results/frozen_grade.json` 已凍結：只看 train OOF 的 M1（確定 vs 全部陰性）Δ AUROC 下界 > 0，且 M3 不劣（預先登錄 `bx_pbt_grade/prereg.md`）。
- dev 只跑過一次（`bx_pbt_grade/results/dev_done.flag`），沒有用來選任何東西。本資料夾的數字都是**報告用**，不是選擇。

## 檔案

| 路徑 | 內容 |
|---|---|
| `final_oof_scores.csv` | train OOF 分數（volume, disease, score），兩病各 21,481 列 |
| `final_dev_scores.csv` | dev 分數（volume, disease, score），兩病各 2,384 列 |
| `final_config.json` | 正式設定、模型／標籤／分數檔 md5、被取代的舊最終 md5 |
| `models/<disease>_full_train.pkl` | → `bx_pbt_grade/results/models/`（symlink；全部 train 重擬合；pkl 內含 ap/b/c 三種，正式只用 BX 的 `b`、PBT 的 `c`） |
| `source/` | → bx_pbt_grade 的 `frozen_grade.json`、`grade_{oof,dev}_scores_*.csv.gz`、`grade_labels.csv`（symlink） |
| `results/ladder_row_new_final.csv` | 階梯表「最終」列：新最終與舊最終，v6 二元標籤、同一套 bootstrap／年齡配對 |
| `results/ladder_delta_new_vs_old.csv` | 新 − 舊 配對 Δ（95% CI、P(Δ>0)） |
| `results/repro_check_old_final.csv` | 舊最終重算 vs `notion_bx_pbt/results/ladder_metrics.csv` |
| `results/m1_summary.csv` | M1（確定 vs 全部陰性）摘要，直接複製自 bx_pbt_grade 結果（未重算） |
| `results/filled_uncertain_rows.csv` | 「不確定」列的補分清單（見下） |
| `results/scores_checks.json`, `results/ladder_checks.json` | 驗證數字 |
| `src/final_build.py` | 本資料夾所有產出的程式（stage: scores / ladder / pack） |

## 「不確定」列怎麼處理

bx_pbt_grade 把 v2「不確定」在訓練與評估都遮罩，所以它的分數檔沒有這些列（支擴 OOF 48 列、dev 6 列；增厚 OOF 4 列、dev 1 列）。正式模型對每個影像都要能給分，階梯表也要用和其他列相同的資料列，所以這裡補分：

- **OOF**：用與 gs_run 完全相同的已分級列、fold、種子重擬合 fold 模型，把第 k fold 的不確定列交給第 k fold 模型打分（這些列從未進入任何訓練集）。重擬合在已分級列上與 bx_pbt_grade 原分數**非逐位一致**（多執行緒浮點差異；最大 |差| 支擴 5.6e-4、增厚 2.3e-6，Spearman ≥ 0.99999998，見 `scores_checks.json`），所以最終檔中已分級列**直接取 bx_pbt_grade 原檔數值**，只有不確定列用重擬合模型的分數。
- **dev**：用凍結的 full-train 模型打分；已分級列與原 dev 分數差 < 1e-7；最終檔中已分級列同樣取原檔數值。沒有重跑 `gs_run.py dev`。

階梯表另附「僅分級列（不含不確定）」的敏感度分析，用同一組 bootstrap 抽樣。

## 評估定義（同 notion_bx_pbt/src/ladder_eval.py）

- 標籤：all5mm U5_opt6 v6 二元 `labels_traindev.csv`；資料列＝d117_5mm_full 評估列（OOF 支擴 21,481／增厚 21,478；dev 2,384）；年齡缺值列不進指標。
- AUROC；±2 歲配對 AUROC；5 歲層配對 AUROC（floor(年齡/5)，各層以 min(n陽, n陰) 加權）。
- 病人層級 bootstrap 1,000 次（OOF seed 1、dev seed 2），新舊模型用同一組抽樣 → 配對 Δ。

## 主要數字（v6 二元標籤、ladder 全列、病人 bootstrap 95% CI）

| 疾病 | 資料 | 舊最終 AUROC | 新最終 AUROC [CI] | Δ AUROC [CI] | 新 5歲層配對 | Δ 5歲層 [CI] | 新 ±2歲配對 | Δ ±2歲 [CI] |
|---|---|---|---|---|---|---|---|---|
| 支氣管擴張 | OOF | .811 | .811 [.801, .821] | +.0003 [−.0012, +.0021] | .799 | +.0005 [−.0011, +.0024] | .801 | +.0013 [−.0005, +.0034] |
| 支氣管擴張 | dev | .800 | .802 [.770, .830] | +.0018 [−.0032, +.0074] | .772 | −.0018 [−.0082, +.0051] | .768 | −.0016 [−.0078, +.0041] |
| 支氣管周圍增厚 | OOF | .801 | .801 [.793, .811] | +.0008 [−.0002, +.0018] | .755 | +.0020 [+.0006, +.0035] | .769 | +.0011 [−.0002, +.0024] |
| 支氣管周圍增厚 | dev | .792 | .793 [.761, .821] | +.0007 [−.0027, +.0037] | .763 | +.0006 [−.0049, +.0057] | .769 | +.0037 [−.0011, +.0082] |

在 v6 二元標籤上新舊幾乎相同（差異都在 CI 內，增厚 OOF 5 歲層除外）；分級標籤的好處主要在 M1（確定 vs 全部陰性），見 `results/m1_summary.csv`。
