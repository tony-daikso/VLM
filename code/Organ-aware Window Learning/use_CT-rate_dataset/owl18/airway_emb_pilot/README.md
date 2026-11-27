# airway_emb_pilot：Dataset117 中間層嵌入能否超越氣道定量特徵（2026-11-18）

**問題**：TotalSegmentator Dataset117（lung_airways_arteries_veins，nnUNetTrainerSkeletonRecall 3d_fullres，fold 0）的中間層特徵，能否在氣道定量特徵之外，再提升 CT-RATE 的支氣管擴張與支氣管周圍增厚？順便看肺氣腫與肺塌陷。

**做法**：沿用肺結節方法一（nodule_enc 的 hook、高斯混合、pooling），比較框架沿用 bronchiectasis_analysis/src/ba_quant.py（Q8）。

**資料規則**：只用 train 與 dev，test_locked 從未讀取。dev 只在 OOF 之後跑一次，設定事先凍結在 `results/frozen_config.json`。

## 一句話結論

- **支氣管擴張：OOF 通過門檻，dev 沒有重現。**
  - OOF：+emb 融合比 quant-only 融合 **+.017**（95% CI +.009～+.024），年齡配對 +.020。
  - 若還原成未富集的母體比例（IPW），仍有 +.013。
  - dev 一次性檢查：.815 對 .813，**−.002**（CI −.019～+.014）。年齡配對 +.009。
  - 判定為「有條件通過」：效果大概在 +.01 左右，但 dev 的 115 例陽性還不足以確認。
- **支氣管周圍增厚**：OOF +.006（年齡配對 +.008），**未達 +.01 門檻**。dev +.005。
- **肺氣腫與肺塌陷**：沒有增益（+.002／−.000）。
- **嵌入本身很強**：只用嵌入的支擴 OOF .775，高於定量 GBM 的 .751 與現行最佳的 .733。「現行＋嵌入」不加定量就有 .782，等於嵌入已大致涵蓋定量的資訊。

## 主表（pilot train 2,698 例 5-fold OOF；dev 868 例只跑一次；年齡配對 ±2 歲）

| 疾病 | 模型 | OOF | OOF 年齡配對 | dev | dev 年齡配對 |
|---|---|---|---|---|---|
| 支氣管擴張 | 現行最佳（opt6 final v6） | .733 | .726 | .773 | .751 |
| | 定量 GBM 單獨 | .751 | .744 | .791 | .777 |
| | 嵌入單獨 | .775 | .771 | .783 | .783 |
| | 融合：現行＋定量（quant-only） | .767 | .760 | **.815** | .799 |
| | 融合：現行＋嵌入 | .782 | .779 | .804 | .798 |
| | 融合：現行＋定量＋嵌入（+emb） | **.783** | **.780** | .813 | **.808** |
| 支氣管周圍增厚 | 現行最佳 | .764 | .736 | .775 | .757 |
| | 定量 GBM 單獨 | .734 | .698 | .782 | .777 |
| | 嵌入單獨 | .758 | .727 | .788 | .763 |
| | quant-only 融合 | .770 | .743 | .794 | .787 |
| | +emb 融合 | .777 | .751 | .799 | .788 |
| 肺氣腫 | quant-only 融合／+emb 融合 | .779／.780 | .755／.758 | .773／.773 | .691／.696 |
| 肺塌陷 | quant-only 融合／+emb 融合 | .761／.761 | .711／.711 | .759／.759 | .698／.700 |

- pilot train 刻意富集陽性：所有支擴或周圍增厚陽性，加上隨機抽的其他病例，所以 OOF 的絕對值比全體低。
- 陰性裡有較多難分的周圍增厚陽性，例如現行最佳在 7.4k 子集是 .757，這裡只有 .733。
- 用抽樣機率反加權（IPW）後：

  | 疾病 | 現行最佳 | 嵌入單獨 | quant-only | +emb | Δ |
  |---|---|---|---|---|---|
  | 支氣管擴張 | .758 | .783 | .785 | .797 | **+.013** |
  | 支氣管周圍增厚 | .783 | .772 | .791 | .795 | +.004 |

  見 `results/ipw_and_dev_delta.csv`。
- dev 的 quant-only .815 與 bronchiectasis_analysis 的數字一致；定量 GBM 在 6.5k 上的 OOF 為 .769，與 ba_quant 一致，可以直接比較。

## 方法

1. **`src/ae_select.py`**：從已有定量特徵的 7,402 例中選 pilot。
   - train 2,700 例（實際 2,699）：所有支擴或周圍增厚陽性 1,187 例，加上依 fold 比例隨機抽的 1,513 例。
   - dev：全部 868 例。
   - 共 3,567 例。fold 用 master.pkl 的 fold，與既有 stack 相同。
2. **`src/ae_prep.py`**：CPU 前處理。
   - 與 extract_nod.py 的血管路徑完全相同：肺遮罩加 10 mm 裁切，再轉 canonical。
   - 用 torch 三線性插值（align_corners）重取樣到 0.703×0.703×1.0（即 plan spacing），HU 取 int16，用 blosc2 存檔，約 39 MB/例。
   - CT-rate 讀 CTDATA HDD，與其他 session 共用 hdd.lock。HDD 讀取 233 MB/s 已飽和，所以很慢，約 7–10 s/例。
   - Spark 用 `AE_SRC=hf` 直接從 HuggingFace ibrahimhamamci/CT-RATE 下載，讀完立刻刪除 raw。
   - 一致性檢查（3 例）：HF 檔與 CT-rate 副本 md5 相同；兩台機器的輸出陣列 bit-identical。
   - 分工：CT-rate 做 1,263＋450 例，Spark 做 1,854 例，互不重疊，0 失敗。
3. **`src/ae_extract.py`**：在 nano5 用 1 張 GPU 跑嵌入。
   - CTNorm 後用自寫的滑動視窗，與 nnU-Net 相同：patch 96×160×160，step .5，高斯加權，不做 mirroring，開 autocast。
   - Hook 了五層：

     | 名稱 | 位置 | 通道 | stride |
     |---|---|---|---|
     | d1 | decoder.stages[-1] | 32 | 1 |
     | d2 | decoder.stages[-2] | 64 | 2 |
     | e4 | encoder.stages[2] | 128 | 4 |
     | e8 | encoder.stages[3] | 256 | 8 |
     | e16 | encoder.stages[4] | 320 | 16 |

   - 分割取 argmax。與定量萃取交叉驗證：肺內氣道、管壁、動脈體積和 quant 的差距在 0.01 ml 以內。
   - 七個區域：

     | 區域 | 定義 |
     |---|---|
     | lung | 全肺 |
     | lum | 肺內氣道管腔 |
     | wall | 管壁 |
     | skel | 管腔的中軸脊線；用 chessboard 侵蝕深度的局部最大值近似，小氣道幾乎整條都算進去 |
     | ring | 管腔加管壁外 2 voxel 的支氣管周圍環，排除血管 |
     | per | 距肺表面約 20 mm 內的周邊氣道 |
     | art | 肺動脈 |

   - 每層每個區域取加權平均與最大值。skel、ring、wall 另外算逐肺葉平均，評估時再轉成跨葉 max 與 std，用來捕捉單葉病灶。
   - 原始維度 23,200（float16），整理後為 16,022 維。
4. **`src/ae_eval.py`**：評估。
   - 嵌入頭：median 補值 → 標準化 → PCA 64（whiten，只在訓練 fold 上 fit）→ L2 logistic（C=.1），設定事先固定。
   - 定量 GBM 與 ba_quant 完全相同：在 6.5k 上做 CV，dev 用 6.5k 全量重訓。
   - 融合用 cross-fitted logistic。
   - 敏感度 grid（`results/grid_oof.csv`，只看 OOF）：支擴 +emb 融合在 .768–.786 之間，PCA ≥64 時穩定在 .78 左右；只用 decoder 層 .778，只用 encoder 層 .781，只用氣道區域 .783。結論不依賴特定設定。

## 成本（nano5，見 `from_nano5/logs/cost.md`）

| job | 內容 | GPU | 時間 | GPU-h | NT | 平均使用率 |
|---|---|---|---|---|---|---|
| 478835 | benchmark，120 例 | H200 ×1 | 0:03:51 | 0.064 | 1.9 | 87%（穩態 99%） |
| 479167 | 1,910 例 | H100 ×1 | 1:03:37 | 1.060 | 26.5 | 96% |
| 479305 | 1,537 例 | H200 ×1 | 0:47:02 | 0.784 | 23.5 | 96% |
| **合計** | 3,567 例 | | | **1.908** | **51.9** | |

- 屬於 GPU 瓶頸，約 1.85 s/例，CPU 只負責解包。
- CT-rate 的 3080 只拿來做 5 例 smoke test。

## 若要做全量（需使用者核准，這次沒有執行）

**範圍**：train＋dev 共 23,868 例。

| 項目 | 已完成 | 尚缺 |
|---|---|---|
| 嵌入 | 3,567 例 | 20,301 例 |
| 定量 | 7,402 例 | 16,466 例 |

最後的 test 評估另需 test_locked 1,552 例，只萃取特徵。

**建議流程**：
1. Spark 從 HF 下載並前處理，避開 CT-rate HDD 的競爭。實測 0.53 例/s（16 條並行，約 100 MB/s），20.3k 例約 10.5 小時。可以試 32 條並行。
2. Mac 當 relay 傳到 nano5，約 39 MB/例，約 790 GB；以約 60 MB/s 計算約 3.7 小時，和下載重疊進行。
3. nano5 用 1 GPU 跑嵌入，同時輸出分割（segv uint8）。
4. 定量的 airway_stats（骨架、內徑、BA 比）與密度特徵，改在 Spark CPU 用 segv 計算。
   - 密度特徵需要原生 HU 與 lobe，要在前處理時順便算。
   - **這一段還沒有實作，也沒有驗證。**

**GPU 成本**：20,301 × 1.85 s ≈ 10.4 GPU-h，約 260 NT（H100）到 315 NT（H200）。加 test_locked 約 0.8 GPU-h，約 25 NT。合計約 **290–340 NT**，實際時間約 11–12 小時。

## 檔案

- `lists/`
  - `ids_pilot.txt`、`pilot_meta.csv`
  - `ids_part_ctrate.txt`、`ids_part_spark.txt`（剩餘病例的互斥切分）
- `src/`
  - 主程式：ae_select／ae_prep／ae_extract／ae_eval
  - `ae_job.sbatch`、`relay.sh`、`relay_spark.sh`、`hashstage.py`（一致性檢查）
- `from_nano5/emb/`：3,567 例嵌入 npz，`emb` 是指向它的 symlink。`from_nano5/logs`：GPU 使用率 csv、cost.md、萃取 log。
- `work/emb_matrix.pkl`：3,567 × 16,022 嵌入矩陣快取。
- `results/`
  - `main_table_oof.csv`、`main_table_dev.csv`、`results.md`、`results_dev.md`
  - `delta_boot_oof.csv`、`ipw_and_dev_delta.csv`、`grid_oof.csv`
  - `oof_pred_*.csv`、`dev_pred_*.csv`
  - `models/<疾病>.joblib`：嵌入頭（2.7k 訓練）、定量 GBM（6.5k）、三種融合 LR 與欄位清單
- `stage/`：CT-rate 這邊的 1,713 例前處理輸入，66 GB，可以刪除，需要時能從 HF 重建。
  - nano5 的 stage（137 GB）與 Spark 的 stage（72 GB）已刪除。
  - nano5 上保留 airway_emb_pilot 的 emb、logs、src（224 MB），以及 ts_home 裡的 Dataset117 權重（237 MB）。

## 未驗證或注意

- dev 沒有重現支擴的 OOF 增益。dev 陽性只有 115 例，CI 寬，無法區分「+.01 的真實效果」與「沒有效果」。
- 嵌入頭只用 2.7k 例訓練，定量 GBM 用 6.5k，全量時嵌入頭可能更強；但這只是推論，沒有驗證。
- skel 是中軸脊線的近似，不是真正的骨架；小氣道幾乎整條都算進去，約佔管腔的 65%。
- Spark 的逐例計時 log（logs/prep_log.csv）被我先前一個延遲執行的指令刪掉了；prep.log 的摘要還在：1,854 例全部成功，1.88 s/例。
