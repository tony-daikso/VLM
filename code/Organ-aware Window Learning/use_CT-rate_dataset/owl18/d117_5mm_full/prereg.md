# d117_5mm_full 預先登錄（2026-11-24 14:38，早於任何全量結果）

寫入時：全量抽取剛開始，沒有任何全量 D117 特徵、OOF 或 dev 結果被看過。之後若有變更，會以附錄加註時間，不改本文。

## 資料

- **列**：train＝s0_5mm OOF ∩ bronchiectasis_mil5 full_c2 OOF＝21,481 例（s0 多出的 3 例沒有 MIL 分數，排除）；dev＝2,384 例。疾病標籤 y 有缺值的列在該疾病中排除。272 例排除名單照 s0_5mm 不變。
- **標籤／年齡／fold／病人**：`bronchiectasis_analysis/work/master.pkl`（y_bronchiectasis、y_peribronchial_thickening、age、fold、patient_id）。程式 assert 它的 fold 與 s0_5mm oof_scores 的 fold 相同，並 assert 陽性數與 MIL cohort 相同。
- **D117 特徵**：只用本資料夾以新管線（all5mm vol5＋5 mm TS 遮罩，5 mm 微調 Dataset117 checkpoint_final）抽出的特徵，涵蓋全部 23,868 例（含 pilot 3,567 例重抽，即選項 P）。**舊 pilot 特徵（d117_5mm_ft/emb5_ft、quant5_ft）不進全量評估。** 抽取失敗的例子特徵設 NaN（GBM 原生處理；嵌入頭中位數補值），並報告數量。
  - q：`quant5`（ae5_quant.airway_stats 加 5 mm 密度）經 `ae5_eval.derive`，使用 pilot `frozen_config.json` 的 141 個特徵。
  - e：`emb5`，使用 pilot `load_emb` 相同的欄位（g_*、l_* 的 lmax／lstd、log1p n_*）。emb5x 不進本次預先登錄的比較。
- **基線 B**：`airway_5mm_restack/s0_5mm` 的 oof_scores／dev_scores（logit）。
- **MIL M**：`bronchiectasis_mil5/runs/full_c2` 的 oof.csv／dev.csv `logit_bx`（c2 只有支擴輸出；支氣管周圍增厚也用這個分數，與 MIL README 相同）。

## 模型（凍結 = d117_5mm_ft/results/frozen_config.json，不再調參）

- q 頭：`ae_eval.gbm`（HistGradientBoosting max_iter 300、depth 3、lr .05、min_samples_leaf 40）。
- e 頭：`ae_eval.emb_model(64, 0.1)`（中位數補值 → 標準化 → PCA 64 whitened → L2 logistic C＝.1）。
- 兩個頭都在 train 上以 5-fold（master.pkl fold，＝s0_5mm 切分）產生 OOF logit。
- 融合：`ae_eval.lrf`（logistic C＝1），輸入各分數的 logit。在 OOF logit 上以同一組 fold 交叉擬合（pilot 做法）。
- 組合（兩個疾病都做）：
  - A＝[B]
  - A＋D＝[B, q, e]
  - A＋M＝[B, M]
  - **A＋M＋D＝[B, M, q, e]**
  - 參考列：D＝[q, e]、q 單獨、e 單獨、M 單獨

## 指標與推論

- AUROC；**年齡配對 AUROC**：每個陽性只和年齡相差 ±2 歲內的陰性比較（radar_probe／bx_eval 定義）。
- 病人層級 bootstrap 1,000 次（OOF seed 1、dev seed 2）。Δ 是兩個模型在同一組 bootstrap 樣本上的配對差，取 95% 百分位 CI。CI 同時算一般 AUROC 與年齡配對 AUROC，用 bx_eval.pair_eval 的矩陣法。
- **主要問題（支氣管擴張）**：Δ 年齡配對 OOF（A＋M＋D − A＋M）是否 > 0，且 95% CI 下界 > 0。兩者都成立 → 「D117 在 MIL 之上仍有增益」；否則 → 「未證實」。
- 次要（支擴）：A＋D − A，A＋M − A（應重現 MIL README 的 +.02 左右；融合器不同，數字可能略異）。
- 支氣管周圍增厚：同樣的組合與 Δ，**只作描述**，不做判定。
- **dev**：OOF 跑完、`results/frozen_full.json` 寫入後，才在 dev 上評估一次。各頭用全部 train 重擬合；融合器用全部 OOF logit 擬合；dev 只做預測。`work/dev_done.flag` 存在就拒絕再跑。
- test_locked 從不讀取。

## 不做的事

- 不依結果改特徵、超參數、fold、融合方式或列集合。
- 不報任何薄切或混合來源的數字。
