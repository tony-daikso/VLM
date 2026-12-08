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
