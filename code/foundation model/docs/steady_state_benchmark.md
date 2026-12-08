# MAE 預訓練：1 GPU 真實資料穩態吞吐與資料管線診斷

日期：2026-12-08。環境：taipei1 p01，1×H100 80GB、32 CPU、128G，ViT-B、batch 64、128³ crop、bf16，快取 1.534 TB（見 docs/cache_verify.md）。
訓練池：`select_pool(ssl, include_val=False)` 且快取存在：96,348 個體積、23 個資料集（pool 96,555，扣 207，原因見 §6）。
原始檔：taipei1 `/mnt/shared/p01/Tony/foundation_model/_runs/steady_1gpu/`（基線）、`steady_fast/`、`steady_fast_c/`、`profile/profile_orig.json`。
程式（全為新增，沒有改任何既有檔案）：`scripts/bench_loader_steady.py`、`scripts/profile_loader.py`、`scripts/train_mae_fast.py`、`fm/data/ssl_dataset_fast.py`、`scripts/slurm_steady_bench.sbatch`、`scripts/slurm_steady_fast.sbatch`、`scripts/slurm_profile_loader.sbatch`。

## 1. 結論（先講）

- **現行管線（原 `ssl_dataset.py` + `make_loader`）單卡達不到 540 crop/s**：純 dataloader 最佳 527.6（N=32，已吃滿 32 核），真實訓練 1500 步 step 300 之後穩態約 **477 samples/s（時間加權）**，GPU 使用率整段 nvidia-smi 平均 **65.9%**（約 30% 取樣點為 0%）。
- **改進版管線（`ssl_dataset_fast.py`，不改既有檔案，用 `train_mae_fast.py` 包裝）可達標**：同樣設定下穩態 **678 samples/s**，GPU 使用率平均 **95.4%**（p5 77.7%、無 0% 取樣），約為合成資料上限 774 的 88%。
- 改進來自三件事：(1) `DataLoader(in_order=False)` 消除 head-of-line 停頓；(2) 資料集 CPU 成本降低（子取樣前景檢查、查表正規化、無 float32 中間陣列）；(3) 每體積多個 crop 並對齊 chunk（讀取量減半）。

## 2. (a) dataloader 純吞吐（原管線，N = 每 rank worker 數）

量測：每個 N 至少 700 批（batch 64），丟掉前 100 批（暖機），取穩態；主程序只做 `next()`（有 pin_memory）；CPU 為主程序＋全部 worker 的 /proc 取樣（核數）。

| N | 穩態 crop/s | wait 均值 / p50 / p95 / p99（ms/批） | CPU 核數 均值 / p95 | 首批延遲 |
|---|---|---|---|---|
| 16 | 385.9 | 165.8 / 0.1 / 1303 / 1778 | 13.9 / 16.4 | 5.2 s |
| 24 | 492.3 | 130.0 / 0.1 / 1150 / 1970 | 21.0 / 23.6 | 9.8 s |
| 32 | **527.6** | 121.3 / 0.1 / 133 / 3909 | 24.6 / 30.1 | 17.9 s |

- 吞吐幾乎隨 worker 線性（約 24–25 crop/s/核）；N=32 時 32 個 CPU 已用滿（p95 30.1 核），**原管線 CPU 受限**。最佳 N=32（作業內自動選擇；N 再大需要更多 CPU）。
- p50 wait 0.1 ms、p95 高達 1.2–1.3 s：批次是「成串到達」（worker 各自組完整批、依 worker 編號輪流交付），不是平順串流（見 §4）。
- 附：`train_mae.py --dry-run-data` 只暖機 2 批且不丟暖機批，故另寫 bench 腳本；兩者量的是同一件事。

## 3. (b) 真實資料 1500 步（N=32，`--max-steps 1500`，warmup 100，steps_per_epoch=1500 以避免中途重建 loader）

step 300 之後（到 step 1460）：

| 指標 | 原管線（steady_1gpu，job 2328） | 改進版（steady_fast_c，job 2334） |
|---|---|---|
| 樣本/秒（時間加權） | **477.1** | **678.0** |
| 樣本/秒（每 20 步視窗均值；p5 / p50 / p95） | 510.7（376 / 420 / 707） | 679.9（625 / 690 / 712） |
| GPU 使用率（nvidia-smi 每 2 秒，整段 step 300–1460） | 平均 **65.9%**；p5/p10/p25 = 0/0/0，p50 99.5，p90 100；0% 取樣占 29.5%（n=78） | 平均 **95.4%**；p5 77.7，p10 81.4，p25 94，p50 99，p90 100；0% 占 0%（n=55） |
| data_wait_frac（log，均值 / p50 / p95） | 0.297 / 0.418 / 0.494 | 0.210 / 0.304 / 0.434 |
| 達 540？ | 否 | 是（約 +26%） |

- 基線的吞吐呈**脈衝**：約 700 samples/s（GPU 上限，預取緩衝滿）→ 約 400（緩衝耗盡）→ 約 4–8 秒 GPU 使用率 0% 的完整停頓，如此反覆（見 log.jsonl 各視窗）。
- **data_wait_frac 不能單獨當成資料飢餓指標**：訓練迴圈把 `.to(device)` 的時間也算進等待，GPU 滿載時 H2D 排在已排隊的 kernel 後面，所以改進版 GPU 使用率 95% 時 data_wait_frac 仍有 0.21–0.43。判斷瓶頸請看 GPU 使用率與 loader 純吞吐。
- 改進版訓練是 K=4、align=32（變體 c）。純 loader 在同 N=32 為 688.8 crop/s，而訓練為 678，表示此時**瓶頸在 GPU 與主程序**，不是資料。
- loss 趨勢兩者一致（step 1500 val_loss 0.0636 對 0.0636 等級；僅 1500 步，不作模型品質結論）。

## 4. (c)(d) 瓶頸診斷

### 4.1 單 worker 分解（`profile_loader.py`，單行程 300 樣本，原管線，job 2333，ms/樣本）

| 項目 | ms | 備註 |
|---|---|---|
| 開檔＋讀表頭（`CacheVolume.__init__`） | 4.8 | Lustre open/讀 3 次；每個 crop 都重開 |
| `os.pread`（7,433 次 / 300 樣本，約 25 次/crop） | 8.5 | 各 chunk 沿 z 合併成一次 pread |
| blosc zstd3 解壓（119.6 chunk/crop） | 7.7 | 每個 128³ crop 觸及約 120 個 32³ chunk（對齊時才 64） |
| `read_crop` 其餘（np.full、切片複製、dict） | 2.7 | |
| `_normalize`（float32 轉換、clip、縮放） | 3.7 | 另有 flip 的 ascontiguousarray、fg 檢查 `(arr>fg).mean()`、`.half()` 約 3 ms |
| **合計** | **30.1** | 33 crop/s/核；540 crop/s 需 16.3 核 |

- 實際訓練每 crop 約 47 ms CPU（24.6 核 / 527 crop/s）：多出的約 17 ms 是 collate（worker 內把 64 個 4 MB 疊成 268 MB）、共享記憶體、主程序 pin／取批、冷檔 I/O 與 CPU 搶用。
- **重抽次數**：平均每樣本 1.01 次 `read_crop`（`min_foreground_frac=0.1` 幾乎不觸發重抽），所以重抽不是問題。
- **開檔成本**：每體積只取 1 個 crop，4.8 ms 開檔／表頭無法攤平；`num_crops>1` 在 `train_mae.py` 無法使用（只取 `b["image"]`），改進版改成「同體積連續 yield K 個獨立樣本」。
- **dataset 分佈**：實測抽樣比例與目標（體積數^0.5）吻合（例如 ctrate 0.1297 對 0.1285、merlin 0.1084 對 0.1095、cancerverse 0.0909 對 0.0936；各資料集誤差 <0.5 個百分點，700 批 = 44.8k 樣本）。
- `num_workers` 用到 32 之後主程序也要 CPU（unpickle、pin_memory 執行緒複製 268 MB/批 ≈ 2.5 GB/s）；改進版純 loader 在 12.4 核時就到 689 crop/s，推測單 rank 主程序的上限約 700 crop/s。

### 4.2 head-of-line 阻塞（脈衝成因）

PyTorch 預設 `in_order=True`：多 worker 的批嚴格依 worker 編號輪流交付，任何一個慢 worker（冷檔、被搶 CPU）會讓其他已備妥的批等待，GPU 因此整段停頓。只把 `in_order=False`（torch 2.6 已支援）打開（變體 a），純 loader 吞吐不變（522.2，仍 CPU 受限），但 p99 等待從 3909 ms 降到 147 ms，批次到達變平順。

### 4.3 zstd3 vs lz4（估算，只重壓縮 40 個隨機體積各一個 crop 的 chunk，共 4,705 個 chunk、292 MB 原始資料，單執行緒解壓）

| codec | 壓縮比 | 解壓 ms / crop（≈118 chunk） | 吞吐 |
|---|---|---|---|
| zstd3（現用） | 2.16 | 7.43 | 984 MB/s |
| zstd1 | 2.10 | 7.69 | 950 MB/s |
| lz4 clevel 5 | 1.75 | 2.43 | 3006 MB/s |
| lz4 clevel 1 | 1.74 | 2.61 | 2806 MB/s |
| lz4 clevel 9 | 1.77 | 2.83 | 2585 MB/s |

- lz4 解壓快 3 倍，單 crop 省約 5 ms CPU（原管線 30 ms 的 17%；改進版約 20 ms 的 25%），但檔案大 23%（1.53 → 約 1.89 TB）、讀取量增 23%，且需要重寫整個 1.5 TB 快取（約 3.5 小時 CPU 作業）。**現階段不建議**：CPU 不是改進版的瓶頸；若 8 GPU 時 CPU 受限再考慮。

### 4.4 變體比較（loader 純吞吐，N=32，700 批）

| 變體 | 說明 | 穩態 crop/s | CPU 核（均值） | wait p99 |
|---|---|---|---|---|
| 原管線 | | 527.6 | 24.6 | 3909 ms |
| a | 只換 loader（in_order=False） | 522.2 | 28.2 | 147 |
| b | + 快速資料集（K=1，無對齊） | 598.4 | 19.8 | 137 |
| c | + 每體積 4 crop + chunk 對齊(32) | 688.8 | 12.4 | 120 |

- b 比原管線 +13%、CPU 少 20%，**不改變取樣分佈**（正規化輸出與原版逐位元相同，已用隨機資料驗證 LUT 與 float32 路徑一致）；c 再 +15%，代價是取樣分佈改變（見 §5）。
- 單項貢獻未逐一拆開（只做了累加比較）。

## 5. 建議 patch（尚未套用到既有檔案；已提供可直接使用的新檔）

1. **最小風險、立即可用**：`slurm/train_mae.sbatch` 的啟動指令由 `scripts/train_mae.py` 改成 `scripts/train_mae_fast.py`（參數完全相同；它先 `ssl_dataset_fast.install()` 再呼叫原 `main`）。環境變數控制：`FM_FAST_K`（每體積 crop 數，預設 1）、`FM_FAST_ALIGN`（對齊，預設 0）、`FM_FAST_DS=0` 只換 loader、`FM_FAST_INORDER=1` 恢復原順序。
   - 保守設定（K=1、無對齊）：純 loader 598 crop/s（>540，餘裕 11%），不改分佈。
   - 激進設定（K=4、align=32）：689 crop/s、訓練 678 samples/s、GPU 95%。取捨：(i) crop 起點只剩 32 體素格點（每軸約 (s−128)/32+1 個位置，3 軸合起來仍上千種），(ii) 同一批 64 個 crop 來自同一 worker，因此同體積的 4 個 crop 會落在同一個 batch（16 個體積 × 4）。K=2 是折衷（尚未量測，估計介於 b 與 c 之間）。這兩點對 MAE 的影響未做消融，需使用者決定。
2. 若要把改進併入主線：在 `train_mae.py::make_train_loader` 以 `from fm.data.ssl_dataset_fast import FastCTCropDataset, make_loader_fast` 取代兩個 import；並把 `ssl_dataset.make_loader` 加上 `in_order=False`（一行）。
3. `steps_per_epoch=1000` 時每個「epoch」會重建 loader（`persistent_workers=False`），baseline N=32 首批延遲 17.9 s，約每 90–150 s 就損失 18 s（10–20%）；改進版首批 2.7–3.9 s。建議把 steps_per_epoch 調大（例如 5000–10000；只是重新播種單位）或開啟 persistent workers。本次實測用 steps_per_epoch=1500，**未量到重建開銷**。
4. `data_wait_frac` 的計算只該包住 `next(it)`，不要含 `.to(device)`；否則 GPU-bound 時會誤報「資料瓶頸」（`LowUtilWatch` 的 wait_thr=0.2 因此可能誤觸發）。
5. `load_pools` 的「train_missing 207」中 **203 筆不是缺快取**：它們是 train 池裡「優先序較高的重複影像在 val 池」才得以保留的影像（pants 95、flare_pancancer 79、flare_task4 28、ctspine1k 1），因為 `build_done_maps` 只用 `both`（含 val）建立，這些影像沒有路徑被丟掉。**這個行為恰好避免了 val 洩漏，但是偶然的**；建議在 `load_pools` 明確標示（把 train 與 val 的差異做成顯式規則，並對 `select_pool(include_val=True)` 的去重結果做一次交集檢查）。真正缺快取的只有 4 個（CancerVerse 損毀來源，見 docs/cache_verify.md）。

## 6. 8 GPU 推估與風險

- 單卡改進版已達標（保守 b 的 loader 598、激進 c 的訓練 678），單 rank 資料量需求為 540–690 crop/s。每 GPU 約 10–16 個 worker 即可（c 在 N=32 只用 12.4 核；以 55 crop/s/核估算，540 crop/s 約需 10 核；**N=16 的改進版尚未實測**）。8 GPU 節點 224 核，8×(16 worker+主程序) 約 140 核，CPU 夠。
- **Lustre 讀取量未驗證**：每 crop 讀約 2.0 MB（對齊，壓縮後）或 3.5 MB（不對齊），8 卡 × 600 crop/s ≈ 9.6–17 GB/s 讀取。單卡量測（約 1.3 GB/s）沒有顯示問題，但 8 卡的聚合頻寬、與其他使用者同時佔用共用檔案系統的情況沒有測過；對齊可把讀取量減半，是 8 卡時的重要保護。
- 在擴大前，建議先跑一次 8 GPU 300 步（`NGPU=8`，每 rank 16 worker）檢查 gpu_util 與 loader 吞吐，再正式預訓練。
- 本次量測期間，同帳號另有他人／他次作業（2329–2332，每個 16 CPU）在 cnode2-002／018 執行；我的作業各占自己的核，無法排除對 Lustre 與記憶體頻寬的少量干擾。

## 7. GPU 用量

| job | 內容 | 約時間 |
|---|---|---|
| 2327 | bench 腳本在 `threading.Thread._stop` 命名衝突（我的 bug）一啟動就報錯，約 1.5 分鐘後取消 | 0.03 GPU 小時 |
| 2328 | loader N=16/24/32（≈ 6 min）+ 基線 1500 步（≈ 4.7 min） | 11.8 分鐘 = 0.20 GPU 小時 |
| 2334 | 變體 a/b/c loader + 改進版 1500 步 | 9.3 分鐘 = 0.16 GPU 小時 |
| 合計 | | **約 0.39 GPU 小時**（皆 1 GPU，`--time` 40 分鐘上限；結束後我的作業已清空） |

另有 CPU 作業：2326（驗證，≈4 s）、2333（profile，4 CPU 數分鐘）。
