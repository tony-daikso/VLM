# 支氣管擴張 5 mm 局部 patch attention-MIL：預先登錄的評估準則

登錄時間：2026-11-23（CT-rate 檔案時間為準），寫在任何 MIL 訓練、任何 OOF 結果產生之前。之後不修改；若有偏離，在 README.md 說明。

## 硬性規則（每例在程式裡檢查）
1. **所有輸入都是模擬 5 mm**：影像取自 all5mm `vol5/`，以 `a5_prep.load_vol5` 讀入（det5mm thick_slab boxcar，切片厚度＝間距＝5.0 mm）。`bx_extract.py` 每例 assert z 間距＝5.0 mm、RAS 方向。肺葉遮罩是 TotalSegmentator 在 5 mm 影像上跑出的 `all5mm/features/masks`，與 vol5 同一網格（assert shape＋affine）。不用任何薄切遮罩，也不用氣道分割。
2. **每個可訓練模型都在 5 mm 資料上訓練**：MIL 只在上述 5 mm patch 上訓練（ImageNet ResNet18 初始化，不用任何 CT-RATE 權重、不用 913 系列 TS 權重）。比較基線 B5 是 `airway_5mm_restack/s0_5mm`（另一個 agent 依 thin s0 配方，在 all5mm U3／U4／U5 的 out5mm 與 heads5mm 上重建；meta 註明每個 base 與 head 都在 5 mm 特徵上訓練）。開始前已複製快照並記錄 md5（`baseline/md5_snapshot.txt`），之後一律讀快照。
3. test_locked 與官方 valid 不讀、不列、不預覽。cohort 只取 `split_used.csv` 的 train／dev。

## 比較對象（「現行 5 mm 基線」B5）
- `baseline/oof_scores.csv`（train 21,484，5-fold 巢狀 OOF）與 `dev_scores.csv`（dev 2,384）中的 `bronchiectasis` 欄；支氣管周圍增厚用 `peribronchial_thickening` 欄。
- 快照數字（全 train）：支擴 OOF .774／dev .760；支氣管周圍增厚 OOF .781／dev .770。

## 標籤與 cohort
- 標籤：`all5mm/heads/U5_opt6/data5mm/labels_traindev.csv`（v6 二元，NaN 遮罩），與 B5 相同。
- **先導**（`work/cohort_pilot.csv`）：train 中支擴全部陽性 2,279（p_sample＝1）＋隨機陰性 1,800（seed 20261123，p_sample＝1800／19,202）。共 4,079 例。split.csv 的 fold（病人分組）做 5-fold。
  - 對支擴而言，陰性是類內等機率抽樣，IPW 加權 AUROC 與不加權完全相同。
  - 支氣管周圍增厚的取樣和支擴相關，所以先導中支氣管周圍增厚的指標一律用 IPW 權重（w＝1／p_sample），只作參考。
- **全量**（只在先導通過時）：train 全部有標籤 21,481 例，設定不變。
- **dev**：2,384 例，只在最後評估一次。

## 模型
- 輸入：每例 192 個 instance。每個 96×96 px（0.70 mm，67 mm）× 3 通道（相鄰 3 片 5 mm slab），HU [−1024, 200]。
- 候選中心：5 mm 肺葉遮罩內、整個肺截面的 12 mm 格點。下葉（左下、右下）權重 ×1.5，其餘 ×1。
  - 理由：氣道分割在 5 mm 下很差（中央管腔 Dice .38），不能依賴。支氣管從肺門延伸到周邊，所以不只取胸膜下。感染後與牽引性支擴以下葉為主。全肺格點已經涵蓋肺門周圍，所以不再另外加權。
- encoder 用 ImageNet ResNet18，全部微調。頭用 gated attention-MIL，訓練超參數同 fibrosis_mil c1。
- 設定（只跑這兩個）：
  - **c1**：兩個 sigmoid 輸出（支擴【主】＋支氣管周圍增厚【輔】），BCE，各自 pos_weight＝訓練集陰／陽比。12 epoch，每 bag 隨機取 128／192 個 instance，lr 1e-4／頭 1e-3。
  - **c2**：同 c1，但只有支擴一個輸出。
- epoch 選擇：每個 fold 內抽 10% 病人當 inner-val，取支擴加權 BCE 最低的 epoch。最終模型用全部訓練病例，epoch＝5 個 fold 最佳 epoch 的中位數。
- **(b) 堆疊**：logistic（StandardScaler，C＝1，class_weight balanced）。
  - 支擴的輸入：MIL 支擴 logit、B5 支擴 logit；c1 另加 MIL 支氣管周圍增厚 logit。
  - 依 fold 巢狀擬合：fold k 的預測來自用其他 fold 擬合的 LR。
  - dev 用全部 OOF 擬合一次。
  - 支氣管周圍增厚（只有 c1）的輸入：MIL 兩個 logit＋B5 支氣管周圍增厚 logit。

## 指標
- **主指標**：支擴 v6 D0（全部陽性 對 全部陰性）。對每個模型報：
  - AUROC 與病人層級 bootstrap 95% CI（1,000 次）。
  - 年齡配對 AUROC（±2 歲，radar_probe.matched_auc）及其 CI。
- Δ＝新 − B5，在同一組 bootstrap 樣本上取配對差，AUROC 與年齡配對都給 CI。
- **次要**（只描述，不判定）：
  - 支氣管周圍增厚（先導用 IPW）。
  - 子群（陽性子群對全部陰性）：囊狀／牽引／泛稱／圓柱狀／ectasia 慣用句、輕度字眼、≥3 葉、黏液栓、單純支擴（無其他肺病）。
  - 陰性子群：有支氣管周圍增厚的陰性、有纖維化的陰性、無其他肺病的陰性。
  - 年齡層。
  - 注意力位置（肺葉、z、距胸膜）。

## 成功準則（只用 train OOF 判定）
- **「MIL 帶來新訊號」**：(b) 堆疊 對 B5，支擴年齡配對 AUROC 增益 ≥ +.02，且配對病人 bootstrap 95% CI 不含 0。
- **更強的結論**：(a) MIL 單獨 對 B5，同樣 ≥ +.02 且 CI 不含 0。
- 先導通過「新訊號」準則，且全量預估 ≤ 300 NT，才擴大到全量 train，設定不變。全量的判定用同一準則。
- dev 只在最後評估一次（用最後一個階段的最終模型），只確認方向，不改判定。

## 設定選擇規則
- c1 與 c2 之間，只用 train OOF 的「MIL 單獨 支擴年齡配對 AUROC」挑選。報告列出兩者。

## 補登（2026-11-23 11:12，仍在任何 MIL 訓練之前）
- **規則收緊**（使用者 11-23）：沒有薄切資料。只有「產生 5 mm 模擬影像」這一步可以碰薄切；遮罩、裁切框、patch 位置、特徵、頭、堆疊器、基線全部只能來自 5 mm 影像。薄切或混合的數字一律不報，連參考也不報。
  - 本計畫的 patch 位置本來就只用 5 mm TS 遮罩。來源已查證：`all5mm/src/a5_gpu.py` 對 `a5_prep.load_vol5(vol5)` 跑 TotalSegmentator total fast；nano5 正式執行紀錄是 `thin=False`。每例另外 assert 與 vol5 同網格。
  - 這一點和 fibrosis_mil 不同：fibrosis_mil 用的是薄切遮罩。
- **基線 B5 的版本**：10:47 取的 s0_5mm 快照，已被 restack agent 標為 superseded（`airway_5mm_restack/s0_5mm_v6choice_superseded`），正在重建。
  - B5 改為 restack agent **最終且確認 5 mm 血統**的 `s0_5mm`。
  - 確認後、在讀任何 MIL OOF 指標之前取快照並記 md5。
  - 舊快照移到 `baseline/superseded_s0_5mm_v6choice_1034/`，不用於任何判定。
- 其餘準則不變。
