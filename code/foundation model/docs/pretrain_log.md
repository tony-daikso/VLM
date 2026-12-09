# 預訓練紀錄

## 2026-12-08 先導預訓練 `pilot_vitb_20k`（Slurm job 2399）

- 提交 2026-12-08 18:18（CST），立即在 cnode2-002 開跑；8×H100、`--time=03:00:00`（腳本 `--time-limit-min 172`＝時限前 8 分鐘存檔）、`--mem=900G`、`--cpus-per-task=224`。
- 設定：ViT-B MAE（103.3M 參數）、crop 128^3@1.5 mm、patch 16^3、遮罩 75%；每卡 batch 64（全域 512）、peak lr 3e-4（base 1.5e-4×512/256）、warmup 1000、cosine、total_steps 20000、steps_per_epoch 5000；每 1000 步 ckpt＋val，每 5000 步里程碑（`ckpt_ms*.pt`），`--resume auto`。
- 取樣：**K=1、align=0**（不改變取樣分佈；決策見 `docs/steady_state_benchmark.md` 8.4），NUM_WORKERS=24，單線程環境變數。
- 資料池：train 93,534 體積（快取皆已存在；另有 4,236 筆因 dup_of_heldout 排除）、val 13,803 體積（固定驗證 424 體積）。ctrate 21,061／merlin 15,309／cancerverse 11,182／flare_task4 7,838／abdomenatlas 7,217／inspect 6,960／其餘。
- 輸出：`/mnt/shared/p01/Tony/foundation_model/_runs/pilot_vitb_20k/`（`log.jsonl`、`log_rank*.jsonl`、ckpt、完成後 `encoder_final.pt`）。
- 預期完成：以約 0.256 s/步（約 3.9 步/s）估，20,000 步約 85–90 分鐘，**約 19:45–19:50 完成**（時限 21:18）。

### 前 20 分鐘監控（18:18–18:41，只讀）

| 項目 | 結果 |
|---|---|
| 作業狀態 | RUNNING，無 NaN、OOM、NCCL 錯誤、Traceback |
| train loss | step 20 0.484 → 100 0.227 → 500 0.068 → 1000 0.0445 → 2000 0.0309 → 3000 0.0281 → 4000 0.0233 → 5000 0.0214，單調下降；grad_norm 0.04–0.35 穩定 |
| val loss | 1000 0.0459 → 2000 0.0307 → 3000 0.0264 → 4000 0.0234 → 5000 0.0216（與 train 同步下降，無過擬合跡象） |
| 全域 samples/s | step>150 時間加權視窗均值約 2,077（step_ms 約 256；初期 1,800–1,950 後升至約 2,100；高於 K=1 調校的 1,753，可能是頁面快取已暖，無法保證長期維持） |
| GPU 使用率 | gpu_util_1min 平均約 46%（全卡平均；低於 70% 屬已知的資料端受限，非資料等待瓶頸警告） |
| data_wait | rank0 視窗平均約 0.4 ms；每個視窗只有一個 rank 高（約 100–290 ms 峰值），固定在 rank 1／5／6／7 之間輪流；data_wait_frac 約 0.002（與 8 卡調校 H4c 描述相符） |
| checkpoint | step 1000–5000 皆存；`ckpt_ms00005000.pt` 里程碑已建立；keep_last=3 |
| 視覺檢查 | `docs/figs/viz_step1000.png`、`viz_step5000.png`（`scripts/viz_mae.py`，登入節點 CPU）；step 1000 重建為區塊狀、低頻，符合早期預期 |

異常：無。

## 2026-12-08/09 先導預訓練 `pilot_vitb_20k` 結果（job 2399，正常完成）

- 20,000 步於 19:45 完成，總耗時 87.3 分鐘（`end` 事件 `stop_reason=null`，未被時限砍）；`encoder_final.pt`（353 MB）、`ckpt_step00020000.pt`、里程碑 5k/10k/15k/20k 皆在 `_runs/pilot_vitb_20k/`。
- 損失（train／val）：1000 步 0.0445／0.0459 → 5000 步 0.0214／0.0216 → 10000 步 0.0164／0.0170 → 15000 步 0.0147／0.0151 → 20000 步 **0.01417／0.01457（最終 val）**。val 全程單調下降、與 train 差距約 3%，無過擬合；cosine 尾段（>15000 步）下降變緩（15k→20k 僅 -3.2%），屬 lr 衰減所致，仍有 scaling 空間。
- 穩態吞吐 2,009 samples/s（step_ms 約 255）；GPU 使用率約 46%、data_wait_frac 0.001（資料端受限，已知）。
- 重建視覺檢查（`docs/figs/viz_step20000.png`，`viz_mae.py --paste`，4 個跨資料集 crop）：結構位置、器官輪廓、肺／空氣邊界、骨骼高亮區皆正確還原；細節偏平滑（MAE 於 20k 步的預期），patch 邊界略有可見接縫；mask MSE 0.007–0.028（肺實質／血管 crop 最高 0.028）。**無嚴重異常，不需排查。**

### 決策（2026-12-09）：提交正式預訓練 `vitb_100k`

- 依據：先導穩定且損失仍在降；吞吐 2,000 samples/s 下 100k 步約 7.1 小時，成本合理。
- 設定：ViT-B MAE、8×H100、K=1／align=0、NUM_WORKERS=24、全域 batch 512、peak lr 3e-4、warmup 2000、cosine、`total_steps=100000`、steps_per_epoch 5000、每 2000 步 ckpt＋val、每 20000 步里程碑、keep_last=3。
- 作業：job **2464**（`--time=09:00:00`，開跑 2026-12-09 約 09:40）＋job **2465**（`--dependency=afterany:2464`，同設定、同 `RUN_NAME=vitb_100k`、`--resume auto`），第二段為保險：若第一段因時限/節點故障中斷會從最後 ckpt 續跑；若第一段已完成則第二段從 100k 步 ckpt 啟動後應立即結束（需確認不重複訓練）。
- 資料池：第一段使用既有 ALL.parquet（93,534 train 體積）。新下載資料（見下節）索引完成後，第二段（續跑）啟動時會重新載入池，屬於預期行為（MAE 對池擴充無需重啟；已於此註明以利日後比對曲線）。
- 輸出：`/mnt/shared/p01/Tony/foundation_model/_runs/vitb_100k/`。

## 2026-12-09 下載收尾與 manifest 增量

- 備份：`fm_index/_bak_20261209/`（ALL.parquet、dup_candidates.parquet、summary.md、舊 cancerverse／flare_pancancer 表）。
- 舊 cancerverse（12,550 筆，索引於 12-08 11:26，影像 20:33 才下載完）與 flare_pancancer（9,813 筆，下載 12-09 06:26 才完成）表已移到備份，重新掃描；另對新增 adapter 資料集（flare_task2、luna25、panorama、uls23 等）做首次掃描：Slurm job 2466（`build_manifest --datasets all --resume`，CPU）。

## 2026-12-09 正式預訓練 `vitb_100k` 完成（job 2464）

- job **2464 COMPLETED**，總耗時 **7h30m**，100,000 步，**final val loss 0.010324**；`encoder_final.pt` 與 `ckpt_step00100000.pt` 在 taipei1 `/mnt/shared/p01/Tony/foundation_model/_runs/vitb_100k/`，里程碑 20k/40k/60k/80k/100k 皆在。
- val loss 關鍵點：20k **0.01343**、48k **0.01129**、70k **0.01065**、90k **0.01033**、100k **0.010324**（先導 20k 步為 0.01457，但兩者 lr 排程長度不同，20k 點不可直接比較）。cosine 尾段下降幾乎持平（90k→100k 僅約 -0.00001），無過擬合跡象。
- job **2465**（`afterany:2464` 備援）為 **no-op**：2464 已完成，2465 從 100k 步 ckpt 啟動後立即結束，未重複訓練。
- 成果圖（重建對照、進度對照、loss 曲線、masked-patch MSE 表）見 `docs/figures/pretrain_vitb_100k_final/README.md`；14 個樣本平均 masked-patch MSE：先導 20k 0.0205 → 本次 20k 0.0187 → 40k 0.0160 → 60k 0.0150 → 100k 0.0141，60k→100k 14 個樣本全部下降。
  - 註：固定驗證集體積數，本檔先導節寫 424，成果圖重現實得 432（樣本 UID 與 70k 版相同）；數字以 `docs/figures/pretrain_vitb_100k_final/README.md` 原文為準。
- 下游驗證（AMOS22 分割、CT-RATE 18 疾病、INSPECT PE）見 `docs/downstream_eval.md`。

### profiling 結論（`docs/profiling_mae.md`，詳見該檔）

- **dataloader 產能是瓶頸**：合成資料 8 卡 88 ms/步、5,798 samples/s、GPU kernel 忙碌 97%；真實資料 270–290 ms/步、約 1,750 samples/s，GPU 約 2/3 時間在等資料。每 rank 資料產能約 230–250 crop/s，需 700+ 才餵得滿。被卡的是「當下最慢的 rank」（輪流，不是 rank 3 專屬；NUMA 綁定無效）。
- **NUM_WORKERS 24→12 實測 +19～30%**（step 約 290→224 ms，2,286 samples/s；16 worker +19%、8 worker +9%；不改取樣分佈）；每設定僅跑 1 次、Lustre 雜訊約 ±5–7%。vitb_100k 本身仍以 24 worker 跑完，建議下一輪採用 12（12–16）。K／align 改動更快（K=4／align=32 +51%）但改變取樣分佈，已決策不採用。
- **16 卡訓練無法起步**（`docs/bench_16gpu.md`）：2 節點 x 8 H100 下 `train_mae.py` 的 DDP 在起步後卡住（約完成 76 次集體通訊後，第 77 次 all-reduce 停滯；合成資料、IB／TCP／GDR／NVLS／Ring 等 8 種變體皆 hang）；獨立 all_reduce 測試正常，根因未定。**維持 8 卡**，100k 步約 7.1 小時（實際 7h30m）。
