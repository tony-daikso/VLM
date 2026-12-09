# 16 卡（2 節點 x 8 H100）擴展 benchmark：結論與紀錄

日期：2026-12-09。環境：taipei1 p01，節點 cnode2-015／016（每節點 8 H100、IB 400G HCA x8 + 1 個 RoCE），torch 內含 NCCL 2.21.5+cuda12.4，ViT-B MAE（103.3M 參數）、crop 128^3、bf16、K=1／align=0、每 rank 24 worker。

## 1. 結論

**16 卡訓練程式在本環境無法起步（開始後 0 個 step 紀錄、所有 rank 卡在 DDP），維持單節點 8 卡。** 沒有任何 16 卡吞吐數字，不硬湊擴展效率。

- 跨節點 NCCL 本身是通的：獨立的 `all_reduce` 測試（16 rank、32 MB x 300 次）IB-only 設定 0.33 ms／次（busbw 184 GB/s）、TCP（IPoIB）2.89 ms／次（20.8 GB/s）。
- 但 `train_mae.py` 的 DDP 訓練（真實資料與合成資料皆然）在 2 節點下一律 hang；同一份程式單節點 8 卡正常。
- 8 卡基準夠用：100k 步預訓練約 7.1 小時（見 §4）。

## 2. 8 卡基準（引用，未額外佔卡）

| 項目 | 值 | 來源 |
|---|---|---|
| 8 卡真實資料（K=1、align=0、每卡 64、全域 512） | 約 2,009 samples/s、step 約 255 ms、GPU util 約 46%、data_wait_frac 約 0.001（單一 rank 輪流偏高，其餘約 0.4 ms）→ 資料端（CPU／Lustre）受限 | `pilot_vitb_20k`（job 2399）、`docs/pretrain_log.md`；job 2464 前段同量級（約 2,077） |
| 8 卡合成資料（排除資料端；每卡 64、全域 512；cnode2-015，200 步） | **5,810 samples/s、step 88.1 ms**、data_wait_frac 0.001、nvidia-smi 平均 util 44.9%（176 取樣）| 本次 `_runs/bench16/S8/`（job 2634 的 S8 條件，含 NVLink 通訊，單節點） |

- 合成資料 5,810 vs 真實資料 2,009：8 卡的上限是資料管線（約 35%），不是算力或通訊；即使 16 卡可用，每節點資料產能不變，理論上兩節點約可加倍（各節點各有 CPU），但這一點無法驗證。

## 3. 16 卡嘗試紀錄

共同現象：`train_mae.py` 印出 `start` 事件後沒有任何 step 紀錄；nvidia-smi 顯示 16 卡 util 約 100%、記憶體約 18 GB（NCCL kernel 空轉等待）。

| # | job | 設定 | 結果 |
|---|---|---|---|
| 1 | 2581 | 預設 NCCL（自動選 9 個 HCA，含 RoCE 的 mlx5_7，OOB 走 ibp24s0），真實資料，A=每卡 64 | init 完成（log 為 `NET/IB`、GPU Direct RDMA 啟用），完成 76 次集體通訊後在第 77 次 ALLREDUCE（8,011,264 元素＝DDP bucket）卡住，30 分鐘 watchdog 逾時。log 另有 `libibverbs: couldn't load driver libionic-rdmav59.so`（無害：缺 Pensando NIC 驅動，非實際使用的 mlx5）與 barrier 「using GPU N ... devices unknown」警告（無害） |
| 2 | 2626／2627／2628／2629 | `scripts/nccl_sanity.py`（獨立 all_reduce 測試） | 前三次是我自己的腳本問題（`NCCL_SOCKET_IFNAME=eth0` 在計算節點不存在 → bootstrap 失敗；各節點 `$RANDOM` 埠號不一致 → rendezvous 失敗）。2629 修正後：**V1 IB-only（排除 mlx5_7 RoCE 與 down 的 mlx5_1/2）通，0.33 ms；V2 TCP（`NCCL_IB_DISABLE=1`）通，2.89 ms** |
| 3 | 2630 | 訓練 A（400 步）、B（500 步），`NCCL_SOCKET_IFNAME=ibp`、`NCCL_IB_HCA` 只列 8 個 IB | 皆 5 分鐘逾時，0 step |
| 4 | 2634 | 合成資料 S16（16 卡）、S8、真實資料 A（每 10 步記錄） | **S16 hang；S8（單節點）正常 5,810 samples/s**；A hang → 排除資料端 |
| 5 | 2638 | 合成資料 16 卡 + `NCCL_IB_DISABLE=1`（TCP）／`NCCL_NET_GDR_LEVEL=0`／`NCCL_IB_HCA=mlx5_0`（單 HCA）／`NCCL_IB_QPS_PER_CONNECTION=1 NCCL_CROSS_NIC=0` | 四種全部 hang → 與傳輸層（IB／TCP／GDR／QP）無關 |
| 6 | 2641 | 合成資料 16 卡 + faulthandler 60 秒堆疊傾印（`scripts/_stackdump_wrap.py`） | **16 個 rank 的主執行緒全部停在 `torch/nn/parallel/distributed.py` 第 1511 行 `_pre_forward`（`self.logger.set_runtime_stats_and_log()`，forward 開頭），即第 N 步 forward 在等前一步的 GPU 事件；呼叫端為 `train_mae.py` 第 560 行 `model(x)`**。沒有 rank 卡在資料載入（合成資料）、val 或其他程式碼 |
| 7 | 2660 | 合成資料 16 卡 + `NCCL_NVLS_ENABLE=0`／`NCCL_ALGO=Ring`／`NCCL_CUMEM_ENABLE=0` | 三種全部 hang |
| 8 | 2662 | 換一組節點（排除 015／016）驗證是否特定節點問題 | 未執行（使用者決定收尾，已 scancel，仍 pending 時取消） |

## 4. 卡住位置的判斷（有把握的部分與不確定的部分）

- 有把握：(a) 不是資料端（合成資料同樣 hang）；(b) 不是 IB／TCP／GDR／QP／NVLS／Ring／CUMEM 任一單一設定（8 種變體全部 hang，TCP 也 hang）；(c) 不是 rendezvous 或 init（init、DDP 參數 broadcast 都完成，並已完成約 76 次集體通訊，約為前 4–5 個 step）；(d) 單節點 8 卡的同一程式與設定正常。
- 最可能位置：DDP 梯度 bucket 的 NCCL all_reduce 在跨節點時於前幾個 step 內（bucket 重建之後）停滯，16 rank 皆等待它完成（堆疊停在下一步 forward 的 DDP 統計同步點）。獨立 all_reduce 通過，表示不是單純「跨節點無法通訊」，更像是 DDP 的多 bucket／非預設 stream 並行通訊型態，或兩節點同時進行時的某種資源（例如 GPU 拓撲／PHB 路徑上的 NIC 與 GPU 配對）問題。**根因尚未確定。**
- 未能驗證：是否特定節點對（015／016 全程使用同一組）；是否 DDP 設定（`bucket_cap_mb`、`static_graph`、`gradient_as_bucket_view`）可繞過；NCCL_DEBUG=INFO 全程傾印、NCCL flight recorder（`TORCH_NCCL_TRACE_BUFFER_SIZE`）；單節點內 DDP 以 `NCCL_P2P_DISABLE` 等模擬。

## 5. 100k 步所需時間推估（維持 8 卡）

- 全域 batch 512、step 約 255 ms（真實資料，資料端受限）→ 100k 步約 **7.1 小時**（與 `pretrain_log.md` 一致）。
- 若將來 16 卡可通且資料產能隨節點線性（未驗證）：全域 1024 時 step 時間不變、每 step 樣本加倍，達同樣樣本量只需約一半步數（約 3.5 小時），但需重新評估 lr（線性縮放 6e-4）與品質；這是推估，非實測。

## 6. 建議

1. 正式預訓練（job 2464／2465）維持單節點 8 卡，不再投入 16 卡。
2. 若日後仍想擴展：優先換用 DDP 繞過選項試驗（`static_graph=True`、較大／較小 `bucket_cap_mb`、`gradient_as_bucket_view=True`）、換節點對、並請管理者確認 015／016 的 NIC／GPU 拓撲與 NCCL 版本相容性；先以小型 DDP toy 模型重現，不要再用整個訓練程式。
3. 8 卡的瓶頸在資料端（util 約 46%），比起加卡，改善資料吞吐（例如 K=4／align=32 的選項，約 +44%）更直接，但已決策不採用（見 `steady_state_benchmark.md` §8.4）。

## 7. 可重現指令

```bash
# taipei1（bash --login; module load slurm/slurm/26.05），皆需 --exclude=cnode2-002,cnode2-003（保護 2464 與 prof8）
cd /mnt/shared/p01/Tony/foundation_model
sbatch slurm/nccl_sanity.sbatch                                    # 獨立 all_reduce：IB-only 與 TCP 皆通
MODE=synth sbatch --exclude=cnode2-002,cnode2-003 slurm/bench_16gpu.sbatch   # S16 hang、S8 5,810 samples/s
MODE=var   sbatch --exclude=cnode2-002,cnode2-003 slurm/bench_16gpu.sbatch   # tcp／nogdr／單 HCA／qp1 變體（全 hang）
MODE=var2  sbatch --exclude=cnode2-002,cnode2-003 slurm/bench_16gpu.sbatch   # nvls0／ring／cumem0 變體（全 hang）
MODE=stack sbatch --exclude=cnode2-002,cnode2-003 slurm/bench_16gpu.sbatch   # 60 秒堆疊傾印 -> _runs/bench16/stacks/
```

- 新增檔案：`slurm/bench_16gpu.sbatch`、`slurm/nccl_sanity.sbatch`、`scripts/nccl_sanity.py`、`scripts/_stackdump_wrap.py`（皆未改動既有檔案）。
- 輸出：`/mnt/shared/p01/Tony/foundation_model/_runs/bench16/`（S8、V_*、stacks、sanity_*.log；已刪除自己產生的 ckpt）。
- 目前 `bench_16gpu.sbatch` 的 NCCL 預設已含 `NCCL_SOCKET_IFNAME=ibp` 與 IB-only `NCCL_IB_HCA`（NCCL 傳輸層本身驗證可用）。
- 本次所有 job 均已結束或取消；未動 job 2464／2465／prof8，未寫入 `_runs/vitb_100k/`，未 git commit。
