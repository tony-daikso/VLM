# CT-RATE 18 類：端到端微調 3D encoder 可行性評估與計畫（2026-11-15）

這份文件只做評估、規劃和小規模實測。沒有啟動正式訓練，也沒有建全量快取。CTDATA HDD 只讀了 20 例 train（已另存一份，之後的測試不必再讀 HDD）。test_locked 標籤沒有讀，也沒有 commit。

## 0. 結論摘要

- **可行**。瓶頸只在「第一次讀 HDD」，大約 13.5 小時，而且只要讀一次。之後所有訓練都從快取讀，A6000 GPU 才是限制。
- **快取**：一次讀檔，同時寫出三種格式：
  - A：全胸 3 mm，int16，每例 1.49 MB
  - C：肺部 crop 1.5 mm，int16，每例 5.83 MB
  - M3：3 mm TS 遮罩，每例 0.05 MB

  三種都用 blosc2 zstd 壓縮，全部 25,420 例合計約 **187 GB**。主檔放 CT-rate 的 Tony ext4 HDD。這顆和 CTDATA 是不同的實體硬碟，寫入不會跟讀取搶用。A6000 nvme 只剩 124 GB，放得下 A＋M3（39 GB），**放不下 C（148 GB）**，需要決定放哪裡（見 §1.5）。
- **Encoder 推薦**：
  1. **主線：TS Dataset297 encoder，用 gs15 的 tf2 配方**（stage ≥2 微調）。輸入肺部 crop 1.5 mm（176×144×208），單窗。每例訓練 0.098 s（A6000），每 epoch 約 31 分鐘，在 10 GB 內放得下。
  2. **第二線：CT-FM SegResEncoder，tf2**。輸入全胸 3 mm（128×128×160）。每例訓練 0.116 s，每 epoch 約 36 分鐘。理由是預訓練來源不同（IDC 148k CT），而且凍結特徵在肺部 6 類單獨最好。
  - 不推薦 RADAR：腹部預訓練、z 方向 5 mm、BatchNorm，凍結時肺部 6 類最弱。Pillar0 是 gated，目前拿不到。
- **時程**：T0 = 11-16 01:00（3080 結節 pilot 結束、HDD 空出來）。
  - 3k pilot 第一個可比較結果：約 **11-16 08:00**（T0＋7 小時）。
  - 全量 5-fold OOF 加上堆疊結果：約 **11-17 上午**（A6000＋3080 並行，T0＋約 30 小時）。只用 A6000 的話，約 11-17 中午到下午。
- **需要你決定的 4 件事**（§7）：
  1. C 快取放哪裡
  2. 3080 在 01:00 之後給微調用，還是給結節全量
  3. HDD 讀取的排序：快取先、結節後，或兩者共用一把鎖
  4. pilot 門檻是否同意

---

## 1. 快取設計

### 1.1 HDD 讀取：歷史實測

資料來源是 owl18 全量萃取的 `logs/full_log.csv`，23,868 例 train＋dev，不需要再讀 HDD 就能統計：

| 項目 | 平均 | p10 | p50 | p90 | 合計 |
|---|---|---|---|---|---|
| 壓縮後原檔大小（MB） | 189 | 67 | 175 | 314 | 4.31 TiB |
| HDD 讀檔（s，單一讀者、加鎖） | 1.60 | 0.42 | 1.31 | 3.18 | 10.6 小時 |
| run_full 整體牆鐘（3 個 CPU worker） | 1.91 s/例 | | | | 12.7 小時 |

- 平均讀取速度約 **118 MB/s**。所以「讀一例 2–7 秒」偏保守，大檔（1024² 矩陣、300 MB 以上）才會到 3–6 秒。
- 今天的 20 例實測：平均 2.72 s，中位數 1.96 s，最大 15.6 s。這時結節 pilot 正在用同一顆 HDD，所以偏慢，也證實兩個讀者會互相拖慢。

### 1.2 ≤20 例實測：大小與時間

- 測試設定：20 例 train，依原檔大小取 20 個分位數，涵蓋 58–333 MB、512² 到 1024² 矩陣、層厚 1.0–1.5 mm。
- 單一 process、2 個 torch thread、nice＋ionice。
- 程式：CT-rate `/media/daikso/Tony/CT-rate/owl18/finetune_plan/cache_test.py`。log 在 `logs/cache_test.{csv,log}`。

每例的 CPU 前處理時間（平均）：

| 步驟 | 時間 |
|---|---|
| gunzip＋nib parse | 1.85 s |
| 轉 RAS 再轉 (z,y,x) | 0.85 s |
| body／肺 bbox | 2.18 s（目前在原解析度上算。改到 3 mm 格點上算，可降到約 0.2 s） |
| A 重採樣 | 0.43 s |
| C 重採樣 | 0.27 s |
| M3 重採樣 | 0.31 s |
| blosc2 壓縮 | 每種 < 0.1 s |
| 合計（目前程式） | 約 6.5 s；優化後約 4.5 s |

用 4–5 個 CPU worker，每例約 1.0–1.6 s，低於 HDD 的 1.6–1.9 s。所以建置速度仍然由 HDD 決定。

每例大小（int16 HU，clip 到 [-1024, 3071]，平均值）與全量推估：

| 方案 | 說明 | 平均形狀（z×y×x） | voxel（M） | raw .npy | zlib（npz） | **blosc2 zstd5＋shuffle** | blosc2 解壓 | ×25,420 例（blosc2） |
|---|---|---|---|---|---|---|---|---|
| **A** | 全胸 body bbox，3 mm iso | 約 105×100×120 | 1.36 | 2.60 MB | 1.81 | **1.49 MB** | 3 ms | **37.7 GB** |
| B | 全胸，1.5 mm iso | 約 210×200×240 | 10.9 | 20.8 | 14.2 | 11.6 | 22 ms | 296 GB |
| **C** | 肺部 crop（TS 5 葉 bbox＋10 mm），1.5 mm iso | 約 175×150×195（最大 220×165×232） | 5.20 | 9.91 | 7.07 | **5.83** | 9 ms | **148 GB** |
| D | 全胸 1×1×3 mm（CT-FM 原生） | 約 105×300×360 | 12.3 | 23.4 | 15.7 | 12.8 | 20 ms | 326 GB |
| E | 全胸 1×1×5 mm（RADAR 原生） | 約 63×300×360 | 7.36 | 14.0 | 9.40 | 7.69 | 14 ms | 196 GB |
| A_w3 | A 轉成 3 窗 uint8 | | | 3.90 | 2.37 | 2.36 | 9 ms | 60 GB |
| C_w3 | C 轉成 3 窗 uint8 | | | 14.9 | 9.99 | 9.98 | 32 ms | 254 GB |
| **M3** | TS 117 類遮罩，3 mm（A 格點，nearest） | 同 A | | 1.30 | 0.06 | **0.05** | 2 ms | **1.4 GB** |
| C' | 肺部 crop 2.0 mm（依體積比推估，未實測） | 約 130×113×146 | 約 2.2 | | | 約 2.5 | | 約 62 GB |
| C'' | 肺部 crop 1.75 mm（推估，未實測） | 約 150×129×167 | 約 3.3 | | | 約 3.7 | | 約 93 GB |

- **int16 單通道勝過多窗 uint8**：多窗版大 1.6–1.7 倍，而且窗位寫死。窗位改在 GPU 上即時計算，幾乎沒有成本。
- **blosc2 勝過 zlib**：小 18%，壓縮快 5 倍，解壓快 5 倍。C 每例解壓只要 9 ms，DataLoader 不會成為瓶頸。
- **方向與 HU 已驗證**：在 A6000 上把 A 快取送進完整的 TS Dataset297 網路，結果和 M3 比對（`cache_sanity.py`），17 例的 Dice 如下：

  | 結構 | 平均 Dice |
  |---|---|
  | 肺 | 0.952 |
  | 心臟 | 0.923 |
  | 肝 | 0.949 |
  | 主動脈 | 0.862 |
  | 椎體 | 0.810 |

  另外 3 例是完整 decoder 在 10 GB 上限下 OOM，只用 encoder 時不受影響。結論是 (z,y,x)／RAS 的排列與 nnU-Net（NibabelIOWithReorient）一致，HU 正確。20 例的遮罩都和 CT 同一個格點，不需要重新對齊。

### 1.3 磁碟剩餘空間與傳輸速度（11-15 實測）

| 機器 | 位置 | 類型 | 剩餘 | 讀寫 | 備註 |
|---|---|---|---|---|---|
| A6000 | `/`（`~/Desktop/Tony` 已用 533 GB） | nvme ext4 | **124 GB**（已用 86%） | 讀 3.3 GB/s | RAM 53 GB，12 核 ARM（IGX Orin） |
| A6000 | `/media/advantech/Passport/Tony` | USB HDD exFAT | 4.5 TB | 循序讀 111 MB/s、寫 46 MB/s | 隨機讀小檔會更慢，要用 shard 循序讀 |
| CT-rate | `/media/daikso/Tony` | SATA HDD ext4（和 CTDATA 是不同硬碟） | **5.1 TB** | | 適合當快取主檔；寫入不和 CTDATA 讀取搶 |
| CT-rate | `/`（nvme） | nvme ext4 | 277 GB | | 沒有 Tony 資料夾；要用的話需新建 `/home/daikso/Tony/…`（要先問你） |
| Spark | `/`（nvme） | nvme | **2.0 TB** | | GB10 目前跑 vLLM（RAM 119 GB，已用 91 GB） |

- 網路是 1 GbE。A6000 和 Spark 從 CT-rate 拉資料都是約 **108 MB/s**。
- CT-rate 推到 A6000 沒有 key，所以一律由 A6000 端拉（`ssh daikso@192.168.0.189 "tar -cf - …" | tar -xf -`）。
- 傳輸時間：A＋M3（39 GB）約 6 分鐘；C（148 GB）約 23 分鐘。

### 1.4 建置方式

- 從 `cache_test.py` 改寫成 `build_cache.py`，比照 `run_full.py` 的架構：
  - N 個 CPU worker 共用**一把**磁碟鎖，鎖內循序讀完整個 .nii.gz，鎖外做 CPU 處理。
  - 可續跑；失敗的寫進 jsonl；用 STOP 檔停止。
  - 只讀 split.csv，不讀標籤。
  - test_locked 必須加 `--allow-test-locked` 才會處理，而且只產生影像快取。
- **一次讀檔，同時寫 A、C、M3**。另外記錄每例的 meta：原始 spacing、形狀、bbox（mm）、kernel 欄位如果拿得到也記。
- 想多存 B 或 D 的話，每例多 1–1.6 s CPU，仍然由 HDD 決定速度，但總大小多約 300 GB。**建議不存**，§2 說明 10 GB 上限下這兩種用不到。
- 讀取順序：
  1. 先讀 CT-FM pilot 的 3,500 例（`ctfm/pilot/ids_train.txt` 3,000 例＋`ids_dev.txt` 500 例），約 1.9 小時
  2. 其餘 train＋dev 20,368 例，約 10.8 小時
  3. test_locked 1,552 例的影像，約 0.8 小時

  **合計約 13.5 小時**。pilot 可以在第 2 小時就開始。

### 1.5 可行的放置組合

| 組合 | A＋M3 | C | 優點 | 缺點 |
|---|---|---|---|---|
| ①（建議起手） | A6000 nvme | pilot 的 3,500 例（20 GB）先放 A6000 nvme；全量時再決定 | 現在就能做 pilot | 全量 C 還要再決定 |
| ② | A6000 nvme | A6000 Passport，每 500 例打包成一個 shard，循序讀加上 shuffle buffer | 不用刪任何東西 | 每秒 10 例 × 5.8 MB ≈ 58 MB/s，接近 USB HDD 的 111 MB/s；exFAT 寫入只有 46 MB/s |
| ③ | A6000 nvme | A6000 nvme（要先清出 ≥ 80 GB） | 最快、最簡單 | 要你決定刪或搬哪些東西 |
| ④ | A6000 nvme | 改成 2.0 mm 肺部 crop（約 62 GB）放 nvme | 放得下，CT-FM 也能吃整個肺 | 小結節的解析度變差；nvme 只剩約 23 GB 餘裕 |
| ⑤ | Spark nvme | Spark nvme | 2 TB，全部都放得下 | 要先停 vLLM 才能用 GB10，而且 GB10 頻寬（273 GB/s）只有 A6000 的 1/3 左右 |

主檔一律放 CT-rate `/media/daikso/Tony/CT-rate/owl18/ft_cache/`，以上都是工作副本。

---

## 2. Encoder 候選

在 A6000 上做 synthetic train step 測速：bf16 autocast、AdamW、18 類 BCE 頭，**顯存上限用 `set_per_process_memory_fraction` 設為 10 GiB**，batch 先試 2，OOM 再改 1。程式是 `bench_gpu.py` 和 `bench_sweep.py`，log 在 `logs/bench_gpu.jsonl` 和 `logs/bench_sweep.jsonl`。

| Encoder | 參數 | 預訓練 | 原生輸入 | Norm | 與現有堆疊的關係 |
|---|---|---|---|---|---|
| TS Dataset297 | 8.5 M（5 stage，32–320 ch） | TotalSegmentator 1,559 例分割，3 mm | 3 mm，patch 112×112×128 | InstanceNorm（batch 小也沒問題） | OWL 的凍結 backbone；本專案有 gs15、spine15 微調成功的紀錄 |
| CT-FM SegResEncoder | 77.8 M（5 層，32–512 ch） | IDC 148k CT，SimCLR，沒有 CT-RATE | pilot 用 1×1×3 mm | BatchNorm（微調時要凍結統計量） | 凍結特徵在肺部 6 類單獨最好（3k：.717），但加進堆疊只有 +.001 |
| RADAR 影像分支 | 13.9 M（PlainConv 6 stage） | Merlin 腹部 CT | 1×1×5 mm，ROI 96×256×384 | BatchNorm | 堆疊裡已有 5 個頭；凍結時肺部 6 類最弱（.698） |
| Pillar0-ChestCT | – | UCSF 胸部 CT 86k | – | – | gated（HF 回 403），暫不考慮 |

A6000 實測（每例秒數；peak 是 batch 為 bs 時的顯存）：

| 設定 | 輸入（z×y×x） | voxel（M） | 窗數 | 訓練 stage | bs | **訓練 s/例** | peak GiB | 推論 s/例 |
|---|---|---|---|---|---|---|---|---|
| TS A 3 mm | 128×112×144 | 2.06 | 3 | tf0（全部） | 2 | 0.650 | 6.5 | 0.113 |
| TS A 3 mm | 128×112×144 | 2.06 | 3 | **tf2** | 2 | **0.138** | 5.0 | 0.112 |
| TS A 3 mm | 128×112×144 | 2.06 | 4 | tf0 | 2 | 0.874 | 8.1 | 0.152 |
| TS 單窗 | 112×112×128 | 1.61 | 1 | tf2 | 2 | 0.045 | 3.1 | 0.026 |
| TS 單窗 | 128×128×160 | 2.62 | 1 | tf2 | 2 | 0.058–0.066 | 5.0 | 0.040 |
| TS 單窗 | 160×144×192 | 4.42 | 1 | tf2 | 1 | 0.090–0.105 | 7.8 | 0.065 |
| **TS C 1.5 mm 肺** | **176×144×208** | **5.27** | 1 | **tf2**（ckpt） | 2 | **0.098** | 9.9 | **0.077** |
| TS C 1.5 mm 肺 | 192×160×224 | 6.88 | 1／3 | 任何 | – | **OOM**（10 GiB） | > 10 | OOM |
| CT-FM | 128×112×144 | 2.06 | 1 | tf0 | 2 | 0.335 | 6.0 | 0.055 |
| CT-FM | 128×128×160 | 2.62 | 1 | tf0（ckpt） | 1 | 0.499 | 6.9 | 0.070 |
| **CT-FM** | **128×128×160** | 2.62 | 1 | **tf2**（ckpt） | 2 | **0.116** | 6.9 | 0.071 |
| CT-FM | 144×128×176 | 3.24 | 1 | tf2（ckpt） | 2 | 0.143 | 8.2 | 0.087 |
| CT-FM | ≥ 160×144×192 | ≥ 4.42 | 1 | 任何 | – | **OOM**（推論也 OOM） | | |
| RADAR E 1×1×5 | 64×256×320 | 5.24 | 1 | tf0（ckpt） | 2 | 0.574 | 5.6 | 0.068 |
| RADAR E 1×1×5 | 64×256×320 | 5.24 | 1 | tf2（ckpt） | 2 | 0.168 | 4.3 | 0.068 |

重點：

- **tf2 比 tf0 便宜 4–5 倍**。成本幾乎都花在 stage 0–1 全解析度的 backward 上。gs15 的實測也是 tf2（OOF .915）優於 tf3（.860）和 tf5／linear probe（.609），沒有理由一開始就全部微調。
- **10 GiB 上限下，單一 volume 的上限**：TS 約 5.3 Mvox，CT-FM 約 3.2 Mvox。肺部 crop 1.5 mm 的中位數是 5.1 Mvox、最大 7.5 Mvox。所以：
  - TS 用固定 176×144×208（264×216×312 mm）。訓練時隨機 crop，超出的部分推論時用 2 個重疊 crop 取 max。
  - CT-FM 只能用全胸 3 mm，或 2 mm 肺部 crop。
- 如果其他 agent 讓出 GPU，有 20–24 GB 時：TS 可以吃完整肺部 crop（6.9 Mvox，推估約 13 GB），也可以用 2–3 窗；CT-FM 可以吃 1.5 mm 肺部 crop。
- B（全胸 1.5 mm，10.9 Mvox）和 D（1×1×3，12.3 Mvox）在 10 GB 內都放不下，不必存。

**推薦**：

1. **主線：TS297-tf2-C**。肺部 crop 1.5 mm、單窗 baseline（nnU-Net CTNorm）。
   - 頭：stage 3／4 的 global mean＋max，加上 5 個肺葉遮罩各自的 mean（遮罩用 M3，對到 C 的格點），concat 後接 dropout 再接 linear 18。
   - 理由：
     - 本專案驗證過的配方：gs15 OOF +.05；spine15 .938。
     - InstanceNorm 適合 bs 2 加梯度累積。
     - 1.5 mm 對小病灶（結節、支氣管擴張、支氣管周圍增厚）有利。
     - 最弱的 6 類都在肺內。
     - 逐葉 pooling 對應錯誤分析的建議：纖維化、塌陷的左右不對稱。
     - 前處理方向已用 Dice 驗證。
2. **第二線：CT-FM-tf2-A**。全胸 3 mm，128×128×160，BatchNorm 凍結在 eval 模式。
   - 理由：預訓練資料不同，是堆疊需要的多樣性。全胸輸入涵蓋縱膈的類別（淋巴結、心包膜、食道裂孔）。凍結時肺部 6 類單獨最好。
   - 替代方案：TS297-tf2-A（3 窗，0.138 s/例），18 類都涵蓋，而且和 OWL 的多窗設定一致。
3. 不做 RADAR 和 Pillar0。

---

## 3. 訓練方案

### 3.1 資料與標籤

- 訓練與選模都用 v6 標籤（`labels_disease18.csv`），和現行堆疊相同。評估時 v6 和官方 `off_*` 都報。
- 載入時 assert split ∈ {train, dev}，**test_locked 列一律過濾掉**。這個 csv 含有 test_locked 列，要特別注意。
- 多標籤 18 類 masked BCE：空字串＝uncertain，不計入 loss。
  - train 中 uncertain 最多的是：動脈壁鈣化 1,214、冠狀動脈鈣化 1,049、醫療器材 641、肺結節 454、肺浸潤 352。
  - 每類的 bias 初始化為 log(先驗)。v1 不加 pos_weight。
- Fold 用 split.csv 的 `fold` 欄（依病人分組的 5-fold，和堆疊的 OOF 相同）。早停用訓練 fold 內依病人分組的 12% inner holdout，看 macro AUROC，和 gs15 一樣。**dev 只在最後評一次**。

### 3.2 最佳化與資料增強

- AdamW：encoder lr 1e-4，頭 1e-3。weight decay 1e-4（gs15），18 類版可以試 1e-2。OneCycle，pct_start 0.15，grad clip 1.0。
- **混合精度**：bf16 autocast（gs15 和 bench 都用 bf16），不需要 GradScaler。
- **梯度累積**：bs 2 × accum 4 = 等效 8。InstanceNorm 沒有 batch 統計量，所以累積是精確的。CT-FM 要凍結 BN。
- **Epoch**：8 個，用 inner holdout 選最佳 epoch。gs15 的 loss 在第 8–10 個 epoch 就掉到 0.1 以下，很快開始過擬合。
- 增強全部在 GPU 上做：
  - 隨機 crop 位移：C 為 ±12 voxel，A 為 ±6
  - 左右翻轉 p=.5（18 類都不分左右）
  - 旋轉 ±10°、縮放 ±10%（affine_grid）
  - HU ×(1±.02)＋±10 HU（gs15）
  - 高斯雜訊 σ 0–15 HU
  - 高斯模糊 σ 0–1 voxel，p=.2（對應 kernel 差異：Siemens 和 sharp kernel 子群會掉分）
  - 不做 elastic
- DataLoader：4 個 worker，**pin_memory=False**（A6000 的規定），blosc2 解壓每例 9 ms。

### 3.3 每 epoch 時間（A6000，10 GiB）

| 方案 | 每 fold 訓練例數 | 訓練 | inner holdout 評估（2,060 例） | **每 epoch** | 每 fold（8 epoch＋OOF／dev／test 評分） |
|---|---|---|---|---|---|
| TS297-tf2-C | 17,187 | 28.1 分 | 2.6 分 | **約 31 分** | **約 4.3 小時** |
| CT-FM-tf2-A | 17,187 | 33.2 分 | 2.4 分 | 約 36 分 | 約 5.0 小時 |
| TS297-tf2-A（3 窗） | 17,187 | 39.5 分 | 3.8 分 | 約 43 分 | 約 6.0 小時 |
| （參考）TS297-tf0-A（3 窗） | 17,187 | 3.1 小時 | | 約 3.2 小時 | 約 26 小時（不建議） |

- 每 fold 的評分：OOF fold 4,297 例＋dev 2,384 例＋test_locked 1,552 例（只存分數、不評估）。TS-C 合計約 11 分鐘。
- 3080（10 GB）沒有實測，因為它正在跑結節 pilot。兩張卡頻寬相近（760 和 768 GB/s），3D conv 主要受頻寬限制，推估速度是 A6000 的 0.5–0.7 倍。同樣的 10 GB 設定可以直接沿用。

### 3.4 整合進堆疊與 5-fold 總時間

- 新基底：每類的微調 logit。train 用 OOF；dev 和 test 用 5 個 fold 模型的平均，**不另外全量重訓**，省一次訓練（gs15、spine15 也是這樣做）。5 個 fold 的權重全部保存（依 save-model-weights 規則）。
- 堆疊：在 stack_radar5_owl3 的 8 個基底上，每類加入 FT logit（kind=same，C=0.1，依 fold 巢狀），比較 S0 和 S0＋FT。
  - 依病人 bootstrap 1000 次算配對 Δ，同時報年齡配對 AUROC 和 <40 歲的敏感度，作法同 age_debias protocol。
  - 另外報 FT 單獨的分數，以及 Q0＋FT（同 3k 的比較，在 pilot 階段）。
- **5-fold 總時間**（TS297-tf2-C）：
  - 只用 A6000：5 × 4.3 ≈ **21.5 小時**
  - A6000 跑 3 fold、3080 跑 2 fold：約 **13–17 小時**
- 省時方案，依建議順序：
  1. **fold 0 先跑**（4.3 小時）當作 go／no-go：比較 fold 0 列上 FT 單獨和 S0＋FT 的增益，夠大再跑 fold 1–4。
  2. **3080 並行**（01:00 之後如果沒有給結節全量用）：牆鐘時間省 30–40%。
  3. **epoch 從 8 降到 6**：再省 25%。gs15 第 6 個 epoch 的 inner AUROC 已經接近最高。
  4. dev 和 test 用 fold 平均，不全量重訓：省約 5 小時。
  5. 不建議的作法：
     - 2-fold 交叉擬合：模型只用 50% 資料訓練，會低估。
     - 快取 stage-1／2 的特徵來訓練後段：每例 21–84 MB，總共 0.5–2 TB；而且做不了資料增強，rib_ft 用稀疏快取時 InstanceNorm 失真、過擬合的教訓也在這裡。

---

## 4. 風險

1. **年齡捷徑**
   - age_debias 在 F 層（OWL E2 探針）的結果：基準 OOF macro .829、年齡配對 .770。加法旁路（.820／.769）、RUBi（.825／.768）、GRL λ=.1（.823／.769）**都沒有提高年齡配對 AUROC**，整體還下降 .003–.009。S 層和 F→S 層還在跑。
   - 對策：微調 v1 不加去捷徑，也不輸入年齡，但每次都報年齡配對 AUROC 和「整體減年齡配對」的差距。
   - 如果 FT 的差距明顯大於 OWL（CNN 可能從骨密度、鈣化學到年齡），v2 再試年齡分層取樣，或在 FT 的倒數第二層表示上加 GRL。FT 有共享的隱藏表示，比線性探針更適合用 GRL。
2. **過擬合**
   - 8.5 M／78 M 參數對 17k 例，標籤又有雜訊。
   - 對策：只訓練 tf2；dropout .3；用 inner holdout 早停；做資料增強；weight decay；監控 train 和 holdout 的 loss 差距。18 類多任務本身有正則化效果。
3. **標籤雜訊**
   - uncertain 已遮罩。unmentioned 陰性的雜訊在支氣管周圍增厚、小葉間隔增厚、食道裂孔疝氣最重；肺結節 ≤4 mm 的標籤也不一致。
   - v1 先不改標籤，以保持和堆疊可比。v2 可以把這幾類的 unmentioned 陰性降權到 0.5（錯誤分析的工作包 3）。
   - 任何標籤規則都只看文字，不看 dev。
4. **HDD 搶用**
   - 快取建置需要約 13.5 小時的 HDD 讀取時間。今天的實測證實兩個讀者會互相拖慢：最大 15.6 s，平均從 1.6 s 變 2.7 s。
   - 結節 pilot 到 01:00 結束。結節全量（GPU 限速，約 11 s/例，25k 例約 3 天）如果接著跑，請二選一：
     - (a) 快取先跑完，再跑結節全量。
     - (b) 兩支程式改用同一把**跨 process 的 flock**（例如 `/media/daikso/Tony/CT-rate/owl18/HDD.lock`），讀檔絕不重疊。結節只佔 HDD 約 15% 的時間，快取建置大約只會慢 15–20%。
   - 不要讓兩支程式各自加鎖同時讀。
5. **磁碟**：A6000 nvme 只剩 124 GB，放不下全量 C（§1.5）。Tony 資料夾已用 533 GB。
6. **顯存與共用**
   - 10 GiB 上限限制了 crop 大小（§2）。A6000 上 opt6／age_debias 的 CPU 負載可能拖慢 DataLoader（12 核 ARM），worker 數要保守。
   - 大型 3D volume 在 cuDNN 上會配置很大的 workspace：完整 decoder 曾一次要求 7.5 GB。所以只用 encoder，並固定 crop 大小。
7. **可比性**：pilot 使用和 CT-FM pilot 相同的 3,000＋500 例、同一套探針與堆疊程式，直接對照 Q0／Q1 表。這 3k 例不是全量，結果偏保守，gs15 當時是在 4k 列上調參。

---

## 5. 分階段計畫與時程

T0 = 11-16 01:00（3080 結節 pilot 預計結束）。

| 階段 | 內容 | 資源 | 時間 | 預計完成 |
|---|---|---|---|---|
| S0 | 寫 `build_cache.py`（優化 bbox、多 worker、共用鎖、可續跑、pilot 例優先）和 `ft_train.py`（從 gs15_ft 改：18 類 masked BCE、fold、inner holdout、OOF／dev／test 分數、存模型）；在 raw20 的 20 例上做 smoke test（不碰 HDD，GPU ≤10 GB） | CPU；A6000 ≤10 GB | 約 4–6 小時 | T0 前 |
| S1a | 快取 pilot 3,500 例 → 拉到 A6000 nvme（約 20 GB） | CT-rate HDD＋CPU | 約 1.9 小時 | 11-16 約 03:00 |
| S1b | 同一個 run 接著建其餘 train＋dev 20,368 例，再建 test_locked 1,552 例的影像 | CT-rate HDD＋CPU | 約 11.6 小時 | 11-16 約 14:30 |
| S2 | **pilot**：TS297-tf2-C，在 3k 上做 5-fold，8 epoch（每 fold 約 36 分鐘）；FT 單獨、Q0＋FT、S0＋FT；dev 500 例評一次 | A6000 | 約 3 小時 | **11-16 約 07:00–08:00（第一個可比較結果）** |
| S2b | （選做）CT-FM-tf2-A 3k pilot | A6000 | 約 3.5 小時 | 11-16 約 11:00 |
| 閘門 | 你依 pilot 的結果決定要不要做全量 | | | 11-16 上午 |
| S3a | 全量 fold 0 | A6000 | 約 4.3 小時 | 11-16 約 19:00 |
| S3b | fold 1–4（A6000 跑 3 個、3080 跑 2 個；或全部在 A6000） | A6000（＋3080） | 9–13 小時（只用 A6000 約 17 小時） | 11-17 約 05:00–08:00（只用 A6000 約 12:00） |
| S4 | dev 和 test 用 fold 平均評分（約 0.5 小時）→ 堆疊整合與報告（CPU，約 1 小時）；dev 只評一次 | A6000 CPU | 約 1.5 小時 | **11-17 上午（全量第一個可比較結果）** |
| S5 | （視結果而定）第二線 encoder 全量、v2 標籤降權或年齡分層、20 GB 以上的大 crop 或多窗 | | | 11-17 之後 |

**pilot 閘門（事先寫定，只看 3k OOF，不看 dev）**：

- 過關條件，滿足其一即可：
  - TS297-tf2-C 單獨的 OOF 肺部 6 類 ≥ **.737**（CT-FM3k 為 .717，加 .02）
  - Q0＋FT 的 OOF macro ≥ Q0＋**.010**，且 95% CI 不跨 0（CT-FM 只有 +.003）
- 都沒過：停止這條路，結論是「端到端微調也受限於同一個天花板」。這時可以考慮 S2b，或改走錯誤分析中的 HU 定量包和結節／氣道特徵。

---

## 6. 小規模測試的檔案

- CT-rate `/media/daikso/Tony/CT-rate/owl18/finetune_plan/`
  - `cache_test.py`、`ids20.txt`
  - `logs/cache_test.{csv,log}`
  - `raw20/`：20 例原始 .nii.gz 的副本，3.7 GB，之後測試不必再讀 HDD；不需要時可以刪
  - `samples/`：A、C、M3 的 blosc2 檔，前 3 例另有 B、D、E，238 MB
- A6000 `~/Desktop/Tony/VLM/ctrate_owl18/finetune_plan/`
  - `bench_gpu.py`、`bench_sweep.py`、`run_bench.sh`、`cache_sanity.py`
  - `logs/bench_gpu.{log,jsonl}`、`logs/bench_sweep*.log`、`logs/bench_sweep.jsonl`、`logs/cache_sanity.log`
  - `samples/`：從 CT-rate 拉過來的副本，238 MB，3 秒拉完
- 所有 GPU 測試都設 10 GiB 上限、nice 10。CTDATA 只讀了 20 例 train。沒有讀標籤：唯一一次讀標籤是在 A6000 統計 train 列 uncertain 的數量，有用 split 過濾，test_locked 列沒有讀。

## 7. 需要決定的事

1. 全量 C 快取放哪裡：§1.5 的 ②（Passport shard）、③（清出 A6000 nvme）、④（改 2 mm）或 ⑤（Spark）。pilot 階段不受影響。
2. 3080 在 11-16 01:00 之後要給結節全量，還是給微調的 fold 並行。
3. HDD 排程：快取先跑（約 13.5 小時）再跑結節全量，或兩者改用共用 flock。
4. 是否同意 §5 的 pilot 閘門和「v1 不加去捷徑」。

---

## 8. 執行紀錄：pilot 結果（2026-11-16）

### 執行經過
- **T0**：11-16 00:27，結節 pilot 寫出 DONE_pilot.json，pid 1040587 也已結束。
- **pilot 快取**：00:27–02:33 建 3,500 例，0 失敗，每例 2.16 s，C 20 GB、A 5.1 GB，存在 CT-rate `ft_cache/`。A6000 拉到 `~/Desktop/Tony/VLM/ctrate_owl18/ft_cache_pilot/`，共 26 GB，花 264 s。
- **train＋dev 全量快取**：同一個 driver 接著建，09:31 時進度 17,150／23,868、0 失敗，每例 1.84 s，ETA 11-16 13:20。所有讀 CTDATA 的動作都經過 flock `/media/daikso/Tony/CT-rate/owl18/hdd.lock`。
- **訓練**：A6000 上兩條並行，各做 5-fold、8 個 epoch。
  - TS297-tf2-C：顯存上限 12 GB，peak 9.35 GB。10 GB 上限下，bs 2 或資料增強時會觸發 cuDNN 一次要 8.5 GB 的 workspace 而 OOM，所以改成 bs 1、梯度累積 8、上限 12 GB。
  - CT-FM-tf2-A：顯存上限 8 GB，peak 5.9 GB。
  - 並行時 TS 每 fold 約 1.3–1.9 小時，CT-FM 每 fold 約 1.1–1.3 小時。全部 02:37–09:32 跑完。
- **評估**：`ft_eval.py`，和 CT-FM pilot 用同一套程式、同樣的 3,000＋500 例；用 CT-FM 的分數重算，可以重現 Q1、S1。

### 門檻（事先寫定，只看 OOF）：**兩條都未通過**

| 模型 | FT 單獨 OOF 肺部 6 類（門檻 ≥ .737） | Q0＋FT − Q0 OOF macro [95% CI]（門檻 ≥ .010 且 CI > 0） | 結果 |
|---|---|---|---|
| TS297-tf2-C | .708 | +.008 [+.007, +.010] | 未通過，接近門檻 |
| CT-FM-tf2-A | .688 | +.001 [+.000, +.002] | 未通過 |

### 主要數字

| 模型 | OOF macro | dev macro（只評一次） | OOF 肺部 6 類 | OOF 年齡配對 |
|---|---|---|---|---|
| FT TS297-tf2-C | **.814** | **.808** | .708 | **.754** |
| FT CT-FM-tf2-A | .786 | .781 | .688 | .709 |
| CT-FM3k 凍結探針 | .810 | .798 | .716 | .747 |
| OWL3k | .806 | .792 | .707 | .744 |
| RADAR3k | .807 | .796 | .698 | .749 |
| Q0 | .824 | .810 | .721 | .772 |
| Q0＋TS-FT | .832 | .822 | .727 | .784 |
| S0（21k 訓練的 8 個基底） | .850 | .837 | .750 | .810 |
| S0＋TS-FT | .851 | .839 | .750 | .812 |
| S0＋兩條 FT | .852 | .840 | .751 | .813 |

### 判讀
- **TS-FT 是同 3k 條件下最強的單一模型**（.814，比凍結探針高 +.004 到 +.008），進 Q0 的增益是 CT-FM 凍結特徵的 2.5 倍（+.008 對 +.003）。
- 進步集中在**局部、高密度的病灶**（OOF，和 CT-FM3k 相比）：
  - 肺浸潤 +.045
  - 實質化 +.047
  - 動脈壁鈣化 +.033
  - 冠狀動脈鈣化 +.034
  - 小葉間隔增厚 +.034
  - 肋膜積液 +.017
- **最弱的肺部 6 類沒有改善**（.708 對 .716）：
  - 肺結節 .647 比 .634 略高，但支氣管周圍增厚 .697 比 .733 低，纖維化後遺症 .678 比 .688 低。
  - 食道裂孔疝氣、心臟肥大比較差，因為肺部 crop 看不到全胸。
- **年齡捷徑沒有更嚴重**：整體減年齡配對的差距，TS-FT 是 .060，CT-FM3k 和 OWL3k 都是 .062–.063；TS-FT 的年齡配對 AUROC 在單一模型中最高。
- **放進 21k 堆疊（S0）只有 +.001**，和 CT-FM 一樣。原因是 pilot FT 只用 3k 訓練，S0 的基底用了 21k。全量訓練的 FT 會更強，但增益多大沒有實測。
- **尚未收斂**：10 個 fold 中有 8 個的最佳 epoch 是最後一個（ep 7），inner holdout 還在上升。8 個 epoch 偏少，結果可能低估。
- CT-FM 微調後明顯比它的凍結探針差（−.024）。在 3 mm 輸入、凍結 BN、tf2 這組設定下不適合，**建議放棄**。

### 檔案
- A6000 `~/Desktop/Tony/VLM/ctrate_owl18/finetune_plan/`
  - `runs/pilot_ts_C/`：5 個 fold 的模型、OOF／dev logit、log
  - `runs/pilot_ctfm_A/`
  - `runs/eval_all/{report.md,results.csv,deltas.csv,gate.json}`
  - `runs/eval_ts_C/`
  - `logs/`
  - 程式：`ft_train.py`、`ft_eval.py`、`run_pilot.sh`
- CT-rate `/media/daikso/Tony/CT-rate/owl18/finetune_plan/`
  - `build_cache.py`、`t0_build.sh`
  - `logs/{driver_cache,build_pilot,build_traindev}.log`
  - 快取：`/media/daikso/Tony/CT-rate/owl18/ft_cache/`

## 9. 全量 fold 0（16 個 epoch）：改到 CT-rate 3080，尚未啟動（2026-11-16）
- 協調者核准用全量資料只跑 fold 0。之後 A6000 要歸還，11-16 10:17 時 A6000 上的搬檔和等待程式已經停止，沒有啟動任何訓練。
- 判準事先寫定，只看 fold 0 OOF 列：S0＋FT − S0 macro ≥ +.005 且 CI > 0，或任一類 ≥ +.02 且 CI > 0。
- 改到 CT-rate 3080：啟動腳本 `/media/daikso/Tony/CT-rate/owl18/finetune_plan/fold0_3080.sh`，說明與檢查清單在 `logs/fold0_3080_launch.md`，協定在 `logs/full_fold0_protocol.md`。
  - 腳本會等三個條件：快取完成、結節全量萃取完成（看 done 檔和 pid）、3080 空閒。
  - 預檢後依序選 crop：176×144×208 → 160×144×192 → 144×128×176。
  - 推估 13–17 小時。
- 評估程式已在 CT-rate 用假 FT 驗證，結果和 A6000 相同：S0 .852，Δ = .000。
