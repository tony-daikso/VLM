# 小病灶預訓練改進研究（2026-12-09）

狀態：**程式已備妥、實驗尚未提交**。taipei1 的 ssh ControlMaster 已失效，cloudflared 需瀏覽器 MFA 重新驗證（12 小時一次），本 agent 無法完成，故未提交任何 GPU job。驗證後即可依下方指令執行。

## 1. 候選改動排序

基準：ViT-B、128^3、p16^3（512 token）、遮罩 75%，約 88 ms/步純計算、實際 224 ms/步（NUM_WORKERS=12，被 dataloader 卡）。

| 排序 | 改動 | 理由 | 成本估計 |
|---|---|---|---|
| 1 | patch 8^3＋遮罩 90%＋輕 decoder（384x2） | token 大小直接決定能分辨的結構尺度；小血管／結節多小於 16^3 patch，被抹平 | token 4096、可見 410；encoder 約 3.2x、decoder（4096 token）約 3–4x；估 400–450 ms/步，20k 步約 2.5 h（需先實測） |
| 2 | patch 內 3D 梯度損失（高頻／邊緣） | MSE 偏向低頻，小病灶低對比；零額外算力、與主線可疊加 | 約 0（受 dataloader 限制，約 224 ms/步） |
| 3 | per-patch 標準化目標（eps=1e-3） | 強調局部結構而非絕對 HU；MAE 原文有增益；eps 防止放大空氣雜訊 | 0，且 train_mae 已支援 |
| 4 | 異向 patch（8x16x16，1024 token） | p8 的折衷；資料為各向同性 1.5 mm，動機弱 | 約 2x |
| 5 | 病灶中心 crop 過採樣（LUNA16/LNDb/ULS23/MSD/ReXGroundingCT） | 直接增加小病灶曝光；但需遮罩對齊快取座標、各資料集授權與 held-out 去重（ReXGroundingCT test 已 test_locked 須排除）、改變取樣分佈 | 工程量大（遮罩快取＋sampler），非先導首選 |
| 6 | 多尺度／金字塔 MAE、DINOv2 式混合 | 需大改架構與資料增強，20k 步先導難以公平比較 | 高 |
| 7 | 降遮罩比例／block mask | 對重建更易、對表徵增益不確定 | 0，但預期收益低 |
| 8 | 更大 crop／更高解析度 | 算力平方成長；病灶小不一定受益 | 高 |

選定先導：**A=pilot_p8、B=pilot_grad、C=pilot_normpix**。最多同時 2 個 8 卡：先 A+B，其一完成後提交 C。

## 2. 已完成的程式改動（預設行為不變，未 commit）

- `fm/ssl/mae.py`：`MAE3D` 新增 `grad_loss_weight`（預設 0）與 `norm_pix_eps`（預設 1e-6）；本機 CPU 煙霧測試三種設定皆可前向／反向。
- `scripts/train_mae.py`：`build_model` 讀取上述兩個 model 欄位。
- `fm/eval/seg.py`：`SegModel.feats` 對 patch<16 的編碼器做 avg_pool3d 回 stride-16 網格（patch 16 為 no-op），使 AMOS 解碼頭可比。
- 尚未同步到 taipei1（需 rsync），也尚未在 GPU 上驗證。

## 3. 提交指令（驗證 ssh 後）

```
cd /mnt/shared/p01/Tony/foundation_model
COMMON="train.total_steps=20000 train.warmup_steps=1000 train.steps_per_epoch=5000 train.val_every=1000 train.save_every=1000 train.milestone_every=5000"
# A
RUN_NAME=pilot_p8 NUM_WORKERS=12 EXTRA_ARGS="--set $COMMON model.patch_size=[8,8,8] model.mask_ratio=0.9 model.decoder_dim=384 model.decoder_depth=2 model.decoder_heads=12" sbatch --time=03:00:00 slurm/train_mae.sbatch
# B
RUN_NAME=pilot_grad NUM_WORKERS=12 EXTRA_ARGS="--set $COMMON model.grad_loss_weight=2.0" sbatch --time=03:00:00 slurm/train_mae.sbatch
# C（A 或 B 完成後）
RUN_NAME=pilot_normpix NUM_WORKERS=12 EXTRA_ARGS="--set $COMMON model.norm_pix_loss=true model.norm_pix_eps=1e-3" sbatch --time=03:00:00 slurm/train_mae.sbatch
```
注意：p8 先用 `--max-steps 50` 的短跑確認 ms/步，若 >500 ms 則改 crop 或縮步數。p8 下游特徵抽取為 4096 token，成本約數倍，需 `SBATCH_TIMELIMIT=06:00:00`。下游：`scripts/eval_run_all.sh`、`scripts/eval_run_ctrate.sh`（見 downstream_eval.md）。

## 4. 比較基準（pilot_vitb_20k，單一預訓練種子）

| 任務 | pilot_vitb_20k | vitb_100k（參考） |
|---|---|---|
| CT-RATE 18 疾病 mean AUC（全量） | 0.797 | 0.815 |
| 肺結節 | 0.630 | 0.650 |
| 支氣管周圍增厚 | 0.713 | 0.735 |
| 肺纖維化後遺症 | 0.692 | 0.705 |
| INSPECT PE（全量） | 0.619 | 0.635 |
| AMOS22 frozen Dice | 0.773 | 0.840 |

雜訊：預訓練只有 1 個種子；CT-RATE 探針 sd 約 0.001（僅探針），INSPECT AUC CI 寬約 0.16，單一預訓練種子差異 <0.02 不宜解讀為改善。

## 5. 結果與建議

狀態更新：ssh 恢復後三個先導皆已完成（各 20k 步，8×H100，NUM_WORKERS=12；A job 2925、B 2926、C 2927；A 實測 277–330 ms/步、總 88 分鐘，比估計便宜）。評估鏈改由登入節點直接提交（計算節點沒有 lmod，自動鏈失敗）。第 1、2 節的狀態描述以本節為準；config 以 `--set` 覆寫（見第 3 節），未新增 yaml。pilot_normpix 的 val loss 在標準化目標空間，不可與其他比。

### 5.1 預訓練 val loss（20k 步）
基準 pilot_vitb_20k 0.01457；pilot_p8 0.01306（遮罩 90%、p8，不同目標難度，僅供參考）；pilot_grad 0.02405（含梯度項）；pilot_normpix 0.2994（標準化空間）。

### 5.2 小病灶任務（全量訓練 21,131；INSPECT 全量 6,955；AMOS 2,000 iter × 3 種子）

| 任務 | pilot_vitb_20k（基準） | A p8 | B grad | C normpix |
|---|---|---|---|---|
| CT-RATE 18 疾病 mean AUC | 0.797 | 0.798 | 0.797 | 0.796 |
| 肺結節 | 0.630 | 0.619 | 0.629 | 0.624 |
| 支氣管周圍增厚 | 0.713 | 0.711 | 0.717 | 0.713 |
| 肺纖維化後遺症 | 0.692 | 0.686 | 0.686 | 0.683 |
| 支氣管擴張 | 0.700 | 0.715 | 0.714 | 0.720 |
| INSPECT PE（L12 mean+max，全量） | 0.619 | 0.590 | 0.596 | 0.593 |
| AMOS22 frozen Dice | 0.773 | 0.717 | 0.755 | 0.797 |
| AMOS22 ft Dice | 0.812 | 0.799 | 0.801 | 0.810 |

1k 樣本 mean AUC：0.750／0.746／0.751／0.745；5k：0.781／0.780／0.781／0.778。

### 5.3 判讀（單一預訓練種子）
- 每個設定只有 **1 個預訓練種子**；CT-RATE 的 sd（約 0.001）只反映探針，不含預訓練種子變異。INSPECT val 僅 60 個陽性、AUC 信賴區間寬約 0.16；AMOS 種子 sd 約 0.006–0.015（只含解碼頭種子）。依規定，**差異 <0.02 不解讀為改善**。
- 小病灶（肺結節、支氣管周圍增厚、纖維化後遺症）三個候選與基準相差皆在 ±0.011 內，**沒有任何可靠改善**；肺結節甚至略低。支氣管擴張 +0.014～+0.020 為唯一稍大的差，仍低於門檻，不下結論。
- INSPECT PE 三者皆較基準低 0.023–0.029（0.59–0.60 vs 0.619），略超過 0.02，但 CI 寬 0.16，無法判定為退步，只能說沒有改善。
- AMOS：p8 frozen 退步（0.717 vs 0.773，-0.056，超過種子 sd）：p8 特徵經 avg-pool 回 stride-16 網格，可能不利，且 20k 步下細粒度 token 尚未收斂；normpix frozen 0.797 較基準 +0.024（種子 sd 0.015，邊緣）。ft 模式四者皆 0.80–0.81，無差別。
- 結論：在 20k 步先導規模，**p8、梯度損失、per-patch 標準化目標都沒有讓凍結線性探針的小病灶表徵變好**。這支持「瓶頸不在重建目標／patch 大小」，而可能在 (a) 探針用 tile 平均／最大池化稀釋局部訊號、(b) 重建式預訓練本身對病灶語意弱、(c) 這些標籤是報告衍生且含雜訊（肺結節 AUC 連隨機初始化都只有 0.585）。

### 5.4 建議
1. 下一輪正式預訓練**不需因小病灶而改配置**：沿用 p16 基準（成本最低）。梯度損失與 normpix 為零成本，但無證據有益；若要疊加，建議只在正式規模補 1 個種子再判斷。p8 成本約為基準 1.2–1.5 倍（本次 88 分 vs 87 分，因 dataloader 受限），但特徵抽取與下游成本高數倍，且無增益，不建議。
2. 替代路線（優先）：以**下游微調或 attention pooling／小型 MIL 探針**取代 tile mean/max 線性探針，並用病灶中心 crop 做監督微調（資料可用 LUNA16/LNDb/ULS23/ReXGroundingCT train，注意授權與 test_locked 排除）。vitb_100k 在小病灶上也只比 20k 好約 0.01–0.02，說明增加預訓練步數亦非主因。
3. 若仍要試預訓練端：病灶中心過採樣（候選 5）與 DINOv2 式對比混合（候選 6）是尚未驗證的方向，需工程投入。
4. 風險：單一種子、20k 步先導、探針設計限制；以上結論僅為「沒有可靠證據顯示改善」，不是「確定無效」。

輸出：taipei1 `_runs/pilot_p8|pilot_grad|pilot_normpix/`（含 encoder_final.pt）、`_runs/eval_ctrate/probe_pilot_*.csv`、`_runs/eval_inspect_pe/probe_pilot_*.csv`、`_runs/eval_amos_seg/result_pilot_*`。成本探測 run `_runs/pilot_p8_cost/`（100 步，可忽略）。
