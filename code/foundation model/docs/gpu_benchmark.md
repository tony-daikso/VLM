# GPU benchmark（合成資料，MAE 前向+反向+AdamW，bf16 autocast）

- GPU：NVIDIA H100 80GB HBM3　torch：2.6.0+cu124　輸入 [B,1,128,128,128]，patch 16³ → 512 token，遮罩 75%（encoder 128 token）
- 日期：2026-12-08 11:50　job：2204
- 欄位：samples/s、step 時間（ms）、peak 顯存（GiB，torch allocated）、GPU util（nvidia-smi 平均 / p10 / p90 %）、warmup（含 compile）秒數
- 合成資料無資料載入開銷，數字是真實資料載入時的**吞吐量上限**；真實管線需達到此值的 ≥70% 才算不被資料載入拖累。

| 模型 | batch | compile | act-ckpt | samples/s | ms/step | peak GiB | util mean/p10/p90 | warmup s |
|---|---|---|---|---|---|---|---|---|
| vit_s | 2 | 0 | 0 | 134.4 | 15 | 0.9 | 52 / 38 / 62 | 0 |
| vit_s | 4 | 0 | 0 | 290.0 | 14 | 1.1 | 67 / 69 / 73 | 0 |
| vit_s | 8 | 0 | 0 | 535.5 | 15 | 1.5 | 78 / 81 / 83 | 0 |
| vit_s | 16 | 0 | 0 | 823.8 | 19 | 2.3 | 92 / 78 / 100 | 1 |
| vit_s | 32 | 0 | 0 | 995.2 | 32 | 4.0 | 96 / 100 / 100 | 1 |
| vit_s | 64 | 0 | 0 | 1104.8 | 58 | 7.5 | 98 / 100 / 100 | 1 |
| vit_b | 2 | 0 | 0 | 128.1 | 16 | 2.1 | 61 / 61 / 68 | 0 |
| vit_b | 4 | 0 | 0 | 247.6 | 16 | 2.3 | 70 / 64 / 80 | 0 |
| vit_b | 8 | 0 | 0 | 483.3 | 17 | 2.8 | 93 / 98 / 99 | 0 |
| vit_b | 16 | 0 | 0 | 609.4 | 26 | 3.8 | 94 / 100 / 100 | 0 |
| vit_b | 32 | 0 | 0 | 692.8 | 46 | 6.0 | 95 / 100 / 100 | 1 |
| vit_b | 64 | 0 | 0 | 774.2 | 83 | 9.7 | 100 / 100 / 100 | 1 |
| vit_l | 2 | 0 | 0 | 77.2 | 26 | 5.9 | 70 / 62 / 73 | 1 |
| vit_l | 4 | 0 | 0 | 155.1 | 26 | 6.3 | 76 / 78 / 82 | 1 |
| vit_l | 8 | 0 | 0 | 290.7 | 28 | 7.0 | 95 / 98 / 99 | 1 |
| vit_l | 16 | 0 | 0 | 383.4 | 42 | 8.5 | 94 / 100 / 100 | 1 |
| vit_l | 32 | 0 | 0 | 450.6 | 71 | 11.5 | 100 / 100 / 100 | 1 |
| vit_l | 64 | 0 | 0 | 503.9 | 127 | 17.5 | 100 / 100 / 100 | 1 |
| vit_s | 64 | 1 | 0 | TIMEOUT | | | | |
| vit_s | 64 | 0 | 1 | 1000.0 | 64 | 4.1 | 100 / 100 / 100 | 2 |
| vit_b | 64 | 1 | 0 | TIMEOUT | | | | |
| vit_b | 64 | 0 | 1 | 702.0 | 91 | 7.5 | 100 / 100 / 100 | 2 |
| vit_b | 64 | 1 | 1 | TIMEOUT | | | | |

## 結論（job 2204，1×H100 80GB，torch 2.6.0+cu124，ctft 環境）

- 參數量（MAE 全模型 / encoder）：ViT-S 37.8M/22.9M、ViT-B 103.3M/88.2M、ViT-L 321.7M/306.5M。
- **吞吐量上限（合成資料，無載入開銷）**：batch 64 時 ViT-S 1105、ViT-B 774、ViT-L 504 samples/s（128³ crop）。batch 32 已達 batch 64 的 90%（S）/ 89%（B）/ 89%（L）。
- **GPU 使用率**：batch ≥16 時 nvidia-smi 平均 92–100%；batch ≤4 時 ViT-S/B 只有 52–70%（kernel 太小、CPU 發射受限，每步固定約 14–16 ms）。使用率 ≥70% 的最小 batch：ViT-B 為 8（483 samples/s）、ViT-L 為 4。
- **資料載入需求**：要讓 1 張 H100 跑 ViT-B 不被載入拖累，需 ≥約 540 samples/s（≥70% × 774）→ 每張 GPU 約每秒 540 個 128³ crop（int16 約 4 MB/個，約 2.2 GB/s 解壓後資料）；8 GPU 節點約 4300 samples/s。這是真實 dataloader 的達標線。
- **顯存很寬鬆**：ViT-B batch 64 僅 9.7 GiB（allocated；nvidia-smi 15.7 GB），ViT-L batch 64 僅 17.5 GiB，沒有任何設定 OOM（掃描上限 64）。MAE 的 encoder 只吃 128 個可見 token，所以 activation checkpointing 在此幾乎不需要。
- **activation checkpointing**（batch 64）：ViT-S 1105→1000 samples/s（-9.5%）、顯存 7.5→4.1 GiB；ViT-B 774→702（-9.3%）、顯存 9.7→7.5 GiB。結論：不需要時關閉。ViT-L 未量測（預算用完）。
- **torch.compile：未成功量測**。ViT-S/B（batch 64）各自 10 分鐘子程序逾時仍未編完（推測 inductor 依節點 224 核開 worker，但 cgroup 只給 16 核；**未驗證**），ViT-L 因預算耗盡跳過。sbatch 已加 `TORCHINDUCTOR_COMPILE_THREADS=8` 與本地 cache 目錄，但沒有重跑驗證。預訓練先不用 compile。
- 量測方式：每設定獨立子程序；5 步 warmup 後至少 20 步且至少 8 秒計時；nvidia-smi 每 0.5 秒取樣（每次呼叫約 0.5 秒，8 秒內約 16 個樣本，分位數粗略）。第一次提交的 job 2203 因計時只有 0.3 秒、使用率取樣無效而取消重跑為 job 2204。
