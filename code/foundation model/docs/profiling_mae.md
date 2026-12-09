# MAE 預訓練 profiling（vitb_100k 同設定，2026-12-09）

## 結論
- GPU 計算本身很健康：同設定、合成資料（無 dataloader）8 卡 **88 ms/步、5,798 samples/s、GPU kernel 忙碌 97%**。正式訓練 270–290 ms/步、約 1,750 samples/s，**GPU 有 2/3 的時間在等資料**。
- 瓶頸是 **dataloader 的 CPU／I/O 產能（每個 rank 約 230–250 crop/s）**，不是模型、AMP、attention、NCCL 或同步。`data_wait_frac≈0.1%` 只反映 rank 0；真正被卡的是「當下最慢的那一個 rank」，其他 7 個 rank 在 backward 的 all-reduce 裡等它。
- 最有效且不改取樣分佈的改動：**每 rank worker 24 -> 12**，step 約 290 -> 224 ms（約 +30%），已實測。K/align 改動更快但改取樣分佈（使用者已決策不採用，僅供參考）。

## 設定
節點 cnode2-003（8×H100、2×Xeon 8480C，224 邏輯核；非 job 2464 的節點），torch 同 ctft 環境。沿用 `_runs/vitb_100k/config.yaml`（ViT-B、crop 128³、patch 16³、遮罩 0.75、每卡 batch 64、bf16 autocast、fused AdamW、K=1／align=0、24 worker／prefetch 4）。工具：`scripts/prof_mae.py`（torchrun，不存 checkpoint，輸出 `_runs/prof8/<run>/`）、`scripts/prof_analyze.py`（chrome trace 分析）、`scripts/prof_loader_cpu.py`（單進程 cProfile）。**未修改 `train_mae.py` 或任何正式訓練會讀的檔案**。同期叢集有他人作業共用 Lustre，真實資料 run 之間有約 ±5–7% 雜訊（基準三次：291／312／288 ms）。

## 1. 基準重現
| run | step_ms | samples/s | 說明 |
|---|---|---|---|
| real_base／base2／base3 | 291／312／288 | 1,761／1,640／1,779 | 真實資料，與正式訓練相同；2464 同期為 260–277 ms／1,850–1,960 |
| syn_base（合成資料） | **88.3** | **5,798** | 只有計算＋DDP all-reduce，上限 |
| 單卡合成 | 85.1 | 752/卡 | 8 卡擴展效率 = 88.3 vs 85.1 → 96% |

`nvidia-smi` 取樣的 GPU 使用率：真實資料約 36–56%（各卡，含啟動期）；2464 日誌 gpu_util_1min 約 44%。這個數字與「GPU 有 2/3 時間在等」一致（NCCL 自旋等待也算「使用中」，實際 kernel 忙碌只有 35%，見下）。

## 2. torch.profiler 時間拆解（穩態 25 步，rank 0）
| 項目（ms/步） | 合成（計算上限） | 真實資料 |
|---|---|---|
| 窗口長度 | 91.4 | 292.7 |
| GPU kernel 忙碌 | 87.1（97.1%） | 約 100（**35.0%**，閒置 65%） |
| gemm／conv | 50.8 | 50.7 |
| elementwise／reduce／copy | 19.7（892 kernel） | 18.7 |
| attention（SDPA flash） | 4.7 | 4.7 |
| layernorm | 2.9 | 2.8 |
| optimizer（fused AdamW） | 1.7 | 1.7 |
| memcpy／memset | 3.6 | 16.1（含 H2D 約 13） |
| NCCL kernel（總／未被重疊） | 6.0／1.6 | 7.4／4.9 |
| kernel 數／平均長度 | 1,753／53 us | 1,750／60 us |
| 主執行緒 CPU：data_next／h2d | 0.2／0.03 | 0.5／0.25（本步 rank 0 沒被卡） |
| 主執行緒 CPU：fwd／bwd | 12.6／70.5（backward 含 launch） | 64／217（**阻塞在 all-reduce，等最慢 rank**） |

真實資料的 GPU 閒置全部是「步與步之間／all-reduce 等待」的大間隙（單一間隙 50 ms–900 ms，平均 158 ms/步），沒有任何發生在計算中的小間隙；計算窗口內間隙合計僅 2.7 ms/步。

## 3. 假說檢查
| 假說 | 結論 | 證據 |
|---|---|---|
| (a) bf16／fused attention／compile | bf16 autocast 已開、SDPA 已用 flash（attention 64 kernel／4.7 ms）；**未用 torch.compile**。計算段已 97% 忙碌，compile 只能省約 10–15 ms（elementwise 19.7 ms 可融合），且目前被資料卡住，收益為零 | 見上表；compile 8 卡與單卡（16 CPU）皆編譯超過 12–20 分鐘（triton 逐 kernel 呼叫 gcc，與先前 job 2204 的 inductor 編譯慢是同一類問題）未能完成，無 A/B 數據 |
| (b) kernel 過碎／launch-bound | **否**。每步 1,753 kernel、平均 53 us、GPU 忙碌 97%，CPU launch 領先 GPU | 見上表 |
| (c) rank 3 尖峰是 straggler | **是 straggler，但不是 rank 3 專屬**。每個時間視窗恰有 1（偶 2）個 rank 的 `wait_ms` 約 150–250 ms，其餘約 0.4 ms；被卡的 rank 在 run 內會換（real_base：2→3→7；numa_bind：4／6／7；先前 tune_A/B/C/D：4／2,6／6／7）。2464 恰好長期停在 rank 3 屬機率／該節點狀況，不是程式或 NUMA 親和性造成 | `wait_ms_per_rank_windows`（`_runs/prof8/*/ab.json`）；本次 15 個視窗中 87–100% 有 rank 的等待 >50 ms。NUMA 綁定（GPU0–3→NUMA0、4–7→NUMA1）**無改善**（291.1 vs 290.8 ms） |
| (d) all-reduce 佔比 | **小**：NCCL kernel 6 ms／88 ms（7%），未被重疊的僅 1.6 ms（1.8%）；bucket 25→100 MB 無差別（88.07 vs 88.31 ms） | trace；`syn_bucket100` |
| (e) 主程序同步點 | 每步無 `.item()`；每 10 步一次 flags all-reduce、每 20 步一次 `cuda.synchronize`＋all_gather，成本可忽略。唯一每步的小浪費：H2D（fp16 268 MB，約 13 ms/步）與 `.float()` 轉換在計算 stream 上序列執行，約佔計算 15%，**但目前被資料卡住，改了沒收益** | trace（真實資料 h2d GPU 13–14 ms/步） |

### 為何 dataloader 是上限
- 單進程 `prof_loader_cpu.py`（K=1、align=0、暖快取）：**30 ms/crop**（pread 11.5、blosc 解壓 6.4、讀表頭 5.1、`take` 3.2…）→ 一個 worker 約 33 crop/s，24 worker 理論 790 crop/s／rank。
- 但 8 卡同時跑時實測每 rank 只有約 230–250 crop/s（約 96 ms CPU/crop，tune_A 紀錄：節點 sys 31%、讀取 16.6 GB/s、cache 讀取放大約 9.5 MB/crop）。共享的 CPU／page cache／Lustre 頻寬在 192 個 worker 同時運作下互相拖慢；單 rank 要 727 crop/s 才能餵滿 88 ms 的計算步，差 3 倍。
- 因為 DDP 同步，全部 rank 被「當下最慢的 rank」限速，所以不平衡的小抖動直接變成整體速度。

## 4. 短跑 A/B（8 卡，300 步，loss 前幾百步與基準一致）
真實資料（基準約 291 ms／1,760 samples/s，三次平均 297 ms／1,727）：
| 改動 | step_ms | samples/s | 對基準 | 取樣分佈 | 備註 |
|---|---|---|---|---|---|
| **num_workers 12／rank** | **224** | **2,286** | **+30%（對平均 +24%）** | 不變 | 最有效；總 worker 192→96 |
| num_workers 16 | 245 | 2,092 | +19% | 不變 | |
| num_workers 8 | 266 | 1,921 | +9% | 不變 | |
| num_workers 6／4 | 310／441 | 1,652／1,160 | 變差 | 不變 | worker 不夠 |
| num_workers 32、prefetch 2 | 333 | 1,536 | 變差 | 不變 | 過多 worker 更慢 |
| NUMA 綁定 | 291 | 1,759 | 0% | 不變 | 無效 |
| K=2、align=32（參考） | 225 | 2,275 | +29% | **改變** | 先前決策不採用 |
| K=4、align=32（參考） | 192 | 2,664 | +51% | **改變** | 先前決策不採用 |

合成資料（只看計算段，基準 88.3 ms／5,798）：
| 改動 | step_ms | samples/s | 對基準 |
|---|---|---|---|
| DDP bucket 100 MB | 88.1 | 5,814 | +0.3%（無差） |
| 每卡 batch 128 | 162 | 6,306 | +8.8%（需 lr_ref_batch／lr 重新評估，且資料更餵不飽） |
| torch.compile | 未完成 | — | 編譯 >12–20 分鐘，作罷 |

正確性：同種子下 bucket 100 的 loss 與基準逐視窗相同（第 1–5 視窗 1.410536／0.320103 完全一致）；真實資料各 worker 數的 loss 曲線一致（第 1 視窗 1.311–1.314、第 5 視窗 0.2178–0.2197，300 步末 0.0978–0.1004；差異在 in_order=False 與非決定性批次順序的範圍內）；K=4 的 loss 在第 5 視窗略高（0.2256 vs 0.2179），符合分佈改變。

## 5. 對 vitb_100k 續訓／下一輪的建議
1. **直接採用：每 rank worker 24 -> 12（或 12–16）**。實測 +19～30%，不動取樣分佈、不動模型、不動數值；風險只在 Lustre 雜訊（本次每個設定只跑 1 次，建議續訓時以 `log.jsonl` 的 `step_ms` 確認）。目前 2464 已跑到約 72k／100k，剩 28k 步×270 ms≈2.1 小時；若續訓／接 2465 時改 `NUM_WORKERS=12`，約省 25–30 分鐘。
2. **預期上限**：資料產能不變時 GPU 計算只佔 88/224 ms（39%）。要接近 5,800 samples/s（3.3 倍）必須把每 rank 的資料產能從約 250 提到 700+ crop/s，只靠 worker 數辦不到。
3. 需要更大幅度加速才值得做的資料端改動（皆未實測，均不改取樣分佈）：降低每 crop 的 CPU／讀取量（cache 讀取放大約 9.5 MB/crop；改為 chunk 對齊儲存或更輕量 codec／不壓縮的熱資料）、在 8 個 rank 的最慢者之間做負載平衡（例如跨 rank 共用 worker pool 或更深的 prefetch 緩衝以吸收抖動）、`prefetch_factor` 不需調。K=4/align=32 能到 +51%，但使用者已決策不採用。
4. **GPU 閒置時間的另一種用法**（會改訓練語意，需決策）：同一個 crop 在 GPU 上產生 2 組不同遮罩／翻轉（repeated masking），資料產能不變、GPU 補滿到約 70%，等效每步看到 2 倍遮罩樣本。
5. **目前不需要做**：DDP bucket、NUMA 綁定、attention／AMP 調整（已最佳）、減少同步點。torch.compile 在這個叢集環境編譯極慢，收益上限約 10–15 ms/步，且在資料瓶頸解除前為零；之後若要做，先解決 triton gcc 編譯（預建編譯快取放共享路徑）。
6. 修正監控：`data_wait_frac` 只計 rank 0，建議改記 `wait_ms_max`（已有）並以它判斷「資料瓶頸」，`LowUtilWatch` 現在不會因 rank 0 觸發。

## 6. 資料與工作
- 輸出：taipei1 `_runs/prof8/`（`<run>/ab.json`、`trace_rank{0,3,7}.json`、`util_*.csv`、`log_*.txt`、`c1/`）；不含任何 checkpoint。
- 使用節點：cnode2-003（8 卡，作業 2583–2589、2632–2633、2637、2640、2661）、cnode2-004（單卡、CPU 作業）。未動 job 2464／2465 與 `_runs/vitb_100k/`、bench16。作業皆已結束或取消。
