# train_tr.py 單機多卡（torchrun）

## 做法
- 不用 DDP wrapper。每個 rank 各跑一份模型，每個 optimizer step 前把「requires_grad 參數」（LoRA、unit tokenizer、aux heads，數十 M）的梯度做一次 flat all-reduce 取平均（`mgpu.py`）。好處：gradient checkpointing、W 組對比 loss 的第二次 forward、未用到的參數都不需特殊處理；通訊量小，一個 step 只一次。
- 起始權重由 rank0 broadcast，確保各 rank 一致；dropout / cue 抽樣的隨機種子依 rank 錯開。
- 不用 torchrun（`WORLD_SIZE` 未設）時，所有多卡程式碼都是 no-op，路徑與原本相同。

## 使用
```bash
# 在 sbatch 上同時要卡與設 NGPU（NGPU 預設 1）
sbatch --gres=gpu:h100:4 --export=ALL,ARM=W1,NGPU=4 W_train.sbatch
sbatch --gres=gpu:h100:2 --export=ALL,ARM=W1,N=20,NGPU=2 bench.sbatch     # 每卡使用率 + 平均
sbatch --gres=gpu:h100:2 --export=ALL,NGPU=2 M2_train.sbatch               # Y1：grad-accum=4，NGPU 只能 1/2/4
# 直接指令
python -m torch.distributed.run --standalone --nproc_per_node=N train_tr.py <原本的參數>
```
- GPU 小時 = 牆鐘時間 × 配置卡數（`SLURM_GPUS_ON_NODE`），`logs/gpu_hours.md` 另記每卡與平均使用率。
- DataLoader worker 為「每個 rank」的數量：`NW` 預設 NGPU=1 時 8、否則 16/NGPU；要更多請加大 `sbatch -c`。
- infer / eval 腳本仍是單程序（NGPU=1）。

## 有效 batch 的語意
- 預設 `--dist-accum split`：每 rank 的 grad-accum = `--grad-accum` / world。全域有效 batch = micro-bs × grad-accum（不變），step 數、warmup、cosine LR 都與單卡相同，超參數意義不變。`--grad-accum` 必須能被卡數整除（W：8 → 1/2/4/8；Y1/X 系列：4 → 1/2/4），否則直接報錯。
- `--dist-accum keep`：每 rank 保留 `--grad-accum`，有效 batch ×world、step 數 ÷world。此時 LR 請自行縮放（見下）。
- 梯度 = 各 rank 的 micro-batch loss 平均再跨 rank 平均，與單卡「累積 N 個 micro-batch 取平均」數學上相同（浮點順序不同，差約 1e-8）。

## 與單卡的差異
- 固定順序模式（W 的 `--ckpt-every` / `--resume`）：每個 optimizer step 使用的樣本與單卡完全相同（micro-batch j 分給 rank j mod world）；resume 的位置只取決於 step，所以可「換卡數續跑」（split 模式）。已用假資料驗證 1 / 2 / 4 卡結果一致，以及 2 卡 → 1 卡 resume。
- 隨機順序模式（其他 arm）：改用 DistributedSampler（seed 固定、每 epoch set_epoch），每 epoch 的樣本順序與單卡不同；每 epoch step 數可能因 drop_last 差 0–1。屬統計等價，非逐位元相同。
- 對比 loss（W）：負樣本本來就取「同一個 micro-batch 內」（micro-bs 2 時為另一列；micro-bs 1 時為上一個 micro-batch），多卡下沒有改變，不需 all_gather，語意與單卡相同。aux loss 為樣本內計算，亦不受影響。
- val：每個 micro-bs 的 batch 輪流分給各 rank，各算一次後 all_reduce 加權（總 CE / 總 target token 數；aux 為「各 batch 平均的平均」），結果與單卡相同；best 判定全 rank 一致。
- log.csv 的 loss / lm / aux / con 為所有 rank 的平均；sec/step、peak GB 為 rank0。存檔（epoch*/best/final/ckpt/step_*）只有 rank0 寫，格式與單卡相同，可直接給單卡 infer 載入。manifest 的 args 多了 `dist_accum`、`world_size`。
- stdout 只有 rank0 印（要看全部：`TR_ALL_RANKS_PRINT=1`）。

## LR 與卡數建議
- 預設 split 不需改 LR。需要更高吞吐、願意改變有效 batch 時用 `keep`，LR 依 sqrt 縮放起手（2 卡 ×1.4、4 卡 ×2），同時觀察 val；LoRA 常見容忍度較大，但這會與舊結果不可直接比較。
- 先用 bench.sbatch 量 1 卡與 2 卡的 step/s 與使用率（≥70% 才加卡）。micro-bs 小（2）時每卡計算量小，8 卡通訊與長度不均（padding 同步等待）會拉低使用率；建議先試 2–4 卡。
- split 模式卡數增加，每卡的 grad-accum 變小，單卡記憶體不變。

## 尚未驗證
- 多節點未支援。code_R、code_Y2 的 train_tr.py 沒改。已改：train_tr.py、code_W、code_Y1、code_Z 各一份，並各附一份 `mgpu.py`。
- Y1（target-prefix unitlist）、W 的對比 loss 分支（--plan）在多卡下尚未實跑；gradient checkpointing 開啟的多卡也未跑（smoke 用 --no-grad-ckpt）。

## taipei1 H100 煙霧測試結果（2026-12-02，cnode2-013，合成 64 例 5 mm 特徵，Lingshu-7B + LoRA，code_W，arm W1 無 plan）
資料夾 `$ROOT/smoke_mgpu/`（code/ m5mm/ m4/ root/ runs/ logs/ smoke.sbatch）；`sbatch --gres=gpu:h100:G --export=ALL,NGPU=G,STAGE=1|2,STEPS=n,TAG=x[,XARGS="..."] smoke.sbatch`。
- NCCL 初始化成功（torchrun --standalone，單節點 2 / 8 卡），無需任何環境變數調整（未設 NCCL_SOCKET_IFNAME / IB）。只有無害警告：barrier() 未指定 device_id、PYTORCH_CUDA_ALLOC_CONF 已改名 PYTORCH_ALLOC_CONF。結束無 hang，rc 0，只有 rank0 寫出 best/epoch*/final。
- 一致性（固定順序、`--cue-dropout 0 --lora-dropout 0`、有效 batch 16、5 步）step1 lm：1 卡 0.4107 / 2 卡 0.4105 / 8 卡 0.4092；aux 0.72627 三者相同；step2 lm 0.2823/0.2818/0.2816；step5 lm 0.0416/0.0397/0.0393（bf16 / 浮點順序差，step 5 差 ~5% 相對屬 LoRA 更新累積的小差）。val lm 0.0570/0.0559/0.0563。
  - 注意：預設（cue-dropout 0.3、lora-dropout 0.05）下各 rank 隨機種子錯開，lm 會差 0.005~0.015，屬正常，不是 bug。
- 速度（s/step，穩態）：1 卡 2.4、2 卡 1.2、8 卡 0.31~0.41（近線性）；peak 記憶體每卡 ~37 GB。
- 使用率：此煙霧測試每 job 僅 ~35 s，nvidia-smi 平均被模型載入主導（1 卡 33~37%、2 卡 14~28%、8 卡 2.5%），不代表長跑使用率；長跑前仍需 bench.sbatch 以較多步數量測（nano5b 同設定曾 93%）。8 卡每步只 0.3 s，資料載入 / padding 同步與 checkpoint 會成為瓶頸，建議長跑先 2~4 卡。

## 第一次 2 卡 smoke test（taipei1）
```bash
# 1) 先確認程式已同步到 $ROOT/code_W、code_Y1（含 mgpu.py）與 $ROOT/sbatch
# 2) 2 卡 bench（20 step，看是否跑完、每卡使用率、step/s、loss 是否有下降）
sbatch --gres=gpu:h100:2 --export=ALL,ARM=W1,N=20,NGPU=2 bench.sbatch
# 3) 對照 1 卡 bench：sbatch --export=ALL,ARM=W1,N=20 bench.sbatch   （比 s/step 與前 20 step 的 loss）
# 4) 確認 runs/bench_W1_<job>/final 能被單卡 infer 載入（infer_tr.py --run <該目錄>/final）
```
