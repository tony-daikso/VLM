# bx_pbt_grade 預先登錄（定稿，2026-11-25，早於任何分級標籤訓練／評估結果）

這份定稿依使用者審核後的決定寫成（經協調 agent 轉達），取代 `prereg_draft.md`。md5 記在 `prereg.md5`；`src/gs_run.py` 的 oof／dev 階段在 md5 不符時拒絕執行。之後若有變更，以附錄加註時間，不改本文。

寫入時：
- 已做過的只有 v6 二元的重現 dry run（train OOF，逐位重現 d117_5mm_full，見 `results/repro_oof.md`）；
- 以及用假標籤做的程式流程檢查（不產生任何有意義的數字）；
- 沒有用分級標籤訓練或評估過任何模型。

## 1. 資料

- **列**：與 d117_5mm_full 相同。train＝s0_5mm OOF ∩ MIL full_c2 OOF＝21,481 例；dev＝2,384 例。
- **標籤**：`labels/grade_labels.csv` v2（`labels/LABELS_V2_DONE` 出現後才讀），`bx_grade`／`pbt_grade`：
  - 確定 → 2；
  - 可能 → 1；
  - 陰性-明確否認 → 0（denied）；
  - 陰性-沒提到 → 0（unmentioned）；
  - **不確定 → 遮罩**（訓練與評估都排除）。
  - 遇到其他值，程式直接中止。
- **評估列**：有分級（非不確定）且有 (a) 分數的列。(a) 是 v6 訓練的，v6 標籤缺值的少數列沒有 (a) 分數，這些列在評估中排除並報告數量。年齡缺值的列不進指標，與 d117_5mm_full 相同。
- **來源檔**：
  - fold／年齡／病人：`owl18/split.csv`；
  - v6：`all5mm/heads/U5_opt6/data5mm/labels_traindev.csv`；
  - **不讀 master.pkl**。
- **特徵與分數**：只用 5 mm 血統：
  - B＝s0_5mm logit；
  - M＝MIL full_c2 logit_bx；
  - q＝d117_5mm_full quant5 的 141 個凍結特徵；
  - e＝d117_5mm_full emb5 的凍結欄位。
  - B 與 M 是 v6 訓練的，不重訓。

## 2. 訓練方式（兩病分開做）

全部用同一組 fold（split.csv）、同一組特徵、同樣的頭與融合架構（d117_5mm_full f_eval）。超參數不調：
- q 頭：HistGradientBoosting；
- e 頭：PCA64 + logistic C＝.1；
- 融合器：logistic C＝1，在 OOF 上以同一組 fold 交叉擬合。

| 代號 | 訓練標籤 | 單一連續分數 |
|---|---|---|
| (a) 現狀 | v6 二元（就是 d117_5mm_full「A＋MIL＋D117（主要）」，原樣） | P(陽性) |
| (a′) | 二元，陽性＝v2 確定＋可能（分開「標籤變更」與「訓練方式」的效果；增厚 v2 與 v6 差 229 例） | P(陽性) |
| (b) | 三類 multinomial：陰性／可能／確定。q 頭用 GBM multiclass，e 頭用 multinomial LR，融合器用 multinomial LR，輸入 [B, M, log P確定/P陰性, log P可能/P陰性（q 與 e 各一組）] | **P(確定)＋0.5·P(可能)** |
| (c) | 二元，陽性＝確定＋可能，**可能的樣本權重 0.5**（頭與融合器都加權） | P(陽性) |

## 3. 指標

| 指標 | 陽性 | 陰性 | 角色 |
|---|---|---|---|
| **M1** | 確定 | 全部陰性（明確否認＋沒提到） | **主指標** |
| M3 | 確定＋可能 | 全部陰性 | 次要（也用於不劣檢查） |
| M2 | 可能 | 全部陰性 | 次要 |
| M1abs | 確定 | 陰性-明確否認 | 次要。明確否認組年齡中位數 35，**一定要看年齡配對** |

- 每個指標都報：
  - 一般 AUROC＋病人層級 bootstrap 95% CI（1,000 次；OOF seed 1，dev seed 2）；
  - 5 歲層年齡配對 AUROC（floor(年齡/5)，各層以 min(n陽, n陰) 加權，notion_bx_pbt ladder_eval 定義）；
  - ±2 歲配對 AUROC。
- 所有方法用同一組 bootstrap 抽樣，以配對 Δ 比較：a′−a、b−a、c−a、b−a′、c−a′。
- **另報（描述用，不參與選擇）**：支氣管擴張依 `bx_traction`（explicit／context／none）分組的 M1，也就是「確定且該旗標」對全部陰性。

## 4. 選擇規則（只看 train OOF，兩病各自決定）

- 候選是 (b)、(c)。採用條件要兩個都成立：
  1. **M1 一般 AUROC** 相對 (a) 的 Δ，其 95% CI 不含 0（下界 > 0）；
  2. M3 沒有明顯變差：M3 一般 AUROC Δ（相對 (a)）的 95% CI 上界 < −.01 才算變差，所以要求上界 ≥ −.01。
- 兩者都符合時，取 M1 Δ 點估計較大者。
- 都不符合時，維持 (a)。
- (a′) 只用來解讀標籤變更的效果，不是候選。
- 選擇在 OOF 跑完時由程式依上述規則自動寫入 `results/frozen_grade.json`，不依結果更改。

## 5. dev

- 選定後只評估一次（`results/dev_done.flag` 存在就拒絕再跑）。
- 只評 (a) 與選定的設定；若選定的就是 (a)，只評 (a)。
- 四個指標都報（附年齡配對），支擴另附 traction 分組。
- 選定設定在 dev 的做法：
  - 頭：用全部有分級的 train 列重擬合；
  - 融合器：用全部 OOF 融合輸入擬合；
  - 模型存在 `results/models/<疾病>_full_train.pkl`。
- (a) 在 dev 的分數取自 d117_5mm_full `results/dev_pred_<疾病>.csv`（同一模型的既有 dev 預測，原樣）。
- test_locked（CT-RATE validation）從不讀取。

## 6. 不做的事

- 不調超參數；不改 fold、特徵或列集合。
- 不讀任何薄切影像、遮罩、特徵、head。
- 不讀 airway_emb_pilot、airway_emb_5mm、bronchiectasis_analysis 的資料檔。
- 只用 CPU。
