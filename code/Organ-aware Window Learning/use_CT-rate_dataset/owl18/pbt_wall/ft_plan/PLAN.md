# 支氣管周圍增厚（＋氣道類疾病）：看得到管壁的高解析度微調方案（規劃與成本，2026-11-18）

這份文件只做規劃與成本估計。沒有訓練、沒有用 GPU、沒有改標籤、沒有寫入任何伺服器上的實驗資料夾。test_locked 沒有讀。
GPU 主平台依協調者指示改為 **nano5（H100 25 NT／H200 30 NT 每 GPU 小時）**，遵守 nano5 使用率原則：先單卡 benchmark，每卡使用率 ≥70% 才擴卡，成本＝GPU 數 × 小時 × 費率。

唯讀查過的資料：
- 本機 `owl18/finetune_plan/PLAN.md`、`pbt3/`（labels v3、train3、eval_existing）、`peribronchial_thickening_analysis/`、`det5mm/results/`
- CT-rate `owl18/airway_emb_pilot/`（11-18 剛完成的 Dataset117 凍結嵌入 pilot）、`fibrosis_mil/report.md`、`bronchiectasis_analysis/README.md`、`finetune_plan/logs`
- nano5 `/work/james128333/Tony/` 用量（`du`）、`ctrate_ft/logs`、`fibrosis_mil` 成本表

---

## 0. 結論摘要

- **先前 FT 失敗的根本原因**：用 3 mm 預訓練的通用 encoder（TS297），輸入是 1.5 mm 的整個肺；凍結了只有全解析度才看得到細結構的 stage 0–1；整肺 global pooling；18 類一起訓練，而且只用 3k 例。這種設計物理上就看不到 1–2 mm 的管壁。det5mm 成功的條件剛好相反：**任務對齊的預訓練模型**（結節偵測器）、**薄切片解析度**、**密集的 voxel 級監督**（偽標籤）、5k 例全權重微調。
- **推薦方案 A1**：沿氣道中心線，在原始解析度（0.703×0.703×1.0 mm，等於 Dataset117 的 plan）切 3D 小 patch，backbone 用 **TS lung_vessels（Dataset117）的 encoder**（這個模型本來就分割「氣道管腔／氣道壁」），用多實例學習（MIL）聚合到病人層級。壁厚量測（C）當作 patch 層級的輔助監督。
- **最小 pilot 不需要讀 HDD，也不需要傳輸**：nano5 `/work/.../airway_emb_pilot/stage/` 已經有 3,567 例原解析度的肺部 crop（137 GB；train 2,700 例＝確定 700／可能 699／陰性 1,300；dev 868 例）。預估 5–7 GPU 小時，約 **130–190 NT，上限 250 NT**，約 1–1.5 天。
- **全量 A1**：在 CT-rate 用 3080 的氣道遮罩切 patch（約 120 GB），經 Mac 串流轉傳到 nano5（約 35–60 分鐘），訓練約 16 GPU 小時，約 **400 NT（H100）／480 NT（H200），範圍 250–800**。決策之後約 2–3 天完成。
- **先後順序**：
  1. 先用 CPU 免費確認：凍結的 Dataset117 嵌入在 pbt3 L1 標籤和防捷徑指標下有沒有「不是共病 proxy」的訊號。
  2. A1 pilot 和壁厚量測 pilot 可以並行，因為兩者不共用資源。
  3. **全量 A1 要等兩個 pilot 都出結果才決定**。
- **誠實的上限**：不看影像的 proxy 已經有 .886，單純增厚只有 63 例，陰性中還有大量「沒寫到」的病例。就算模型真的看得到管壁，L1 的確定 vs 陰性實際天花板大概是 .85–.88。**.90 不太可能靠影像本身達到**。

---

## 1. 先前 FT 為何失敗、det5mm 為何成功

### 1.1 FT pilot（11-16，TS297-tf2-C 與 CT-FM-tf2-A，3k 例）

| 面向 | 當時的設定 | 對支氣管周圍增厚的問題 |
|---|---|---|
| 輸入解析度 | 肺部 crop **1.5 mm iso**（176×144×208）；CT-FM 用全胸 3 mm | 亞段支氣管壁厚約 0.5–1.5 mm。在 1.5 mm 格點上，管壁不到 1 個 voxel，只剩部分容積造成的模糊亮度。原始 CT 平面解析度是 0.32–0.75 mm，資訊在重採樣時就丟了 |
| backbone 預訓練 | TS297 是 **3 mm** 的 117 類器官分割，沒有學過氣道壁 | 預訓練特徵是器官等級的粗特徵，和管壁無關 |
| 凍結層數 | **tf2**：stage 0–1 凍結，只訓練 stage ≥2（stride ≥4，等於 6 mm 以上） | 能分辨細結構的只有全解析度的 stage 0–1，而這兩層剛好被凍結。stage ≥2 的感受野裡，管壁只佔極小比例 |
| 聚合 | 整肺 global mean＋max，加上 5 個肺葉的 mean | 支氣管只佔肺體積的幾個百分點。全域 pooling 會被實質和其他病變稀釋，模型自然改學「其他肺病多寡」這種 proxy |
| 任務 | 18 類多任務 BCE | 容量和梯度主要給強訊號的類別（肺浸潤、實質化、鈣化進步 +.03–.05）。支氣管周圍增厚反而退步：.697，CT-FM 凍結是 .733 |
| 資料量／收斂 | 3k 例，8 個 epoch；10 個 fold 中有 8 個最佳 epoch 是最後一個 | 沒收斂。nano5 上的全量 fold 0（11-16，job 474366）在第 4 個 epoch 被取消，hold-out 支氣管周圍增厚 .783，仍在 proxy 的水準 |
| 標籤 | v6 L0：陰性 83% 是「沒提到」，「可能」組也當陰性 | 「可能」4,017 例裡大多是支擴、TIB、馬賽克，模型學的是共病。pbt3 已證實，只換標籤就可以從 .781 升到 .828 |
| 閘門 | 18 類 macro 與肺部 6 類 | 沒有本病專屬的防捷徑指標，看不出模型有沒有看到管壁 |

### 1.2 det5mm（11-17，肺結節確定 vs absent 達到 .911／dev .895）成功的條件

1. **backbone 和任務對齊**：Dataset913 本來就是肺結節偵測器，微調只是讓它適應新的輸入（5 mm）。
2. **密集監督**：用薄切片偵測器的偽標籤做 voxel 級的分割 loss（加上 ignore label），不是病人層級的報告標籤。每例提供上千個監督點，雜訊也比報告標籤低。
3. **解析度足夠**：答案來自薄切片，3–5 mm 結節的 recall 從 33% 升到 58%。
4. **全權重微調**，從收斂的模型開始、LR 降 0.4 倍；5,000 例，nano5 單卡 2.7 小時，約 69 NT，使用率 92%。
5. **評估和訓練分開**：偵測器的訓練例完全不進分類器評估（病人不重疊），並且預先寫定閘門。

### 1.3 其他相關證據

- **纖維化局部 patch MIL**（fibrosis_mil，11-17／18）
  - 設計：只取胸膜下的局部 patch，192 個 instance，每個 96×96×3 的 2.5D，ImageNet ResNet18 全部微調，attention MIL。
  - 結果：堆疊後年齡配對 **+.032**，OOF 從 .819 升到 .842。
  - 成本：每個設定的 5-fold 約 0.5–0.65 H100 小時，使用率 95–98%。
  - 教訓：把輸入限制在病灶所在的局部，簡單的 2D backbone 也能學到凍結全域特徵沒有的訊號。
- **凍結的 Dataset117 氣道嵌入**（airway_emb_pilot，11-18，3,567 例，v6 標籤；`logs/eval_oof.log`）
  - 方法：原解析度，用氣道壁、環帶、中心線遮罩做 pooling。
  - 支擴：.733 →（＋嵌入）.782，**+.049**。
  - 支氣管周圍增厚：.764 → .776，**+.012**；氣道定量特徵單獨只帶來 +.006。
  - 解讀：原解析度、氣道導向的特徵對支擴明顯有效；對增厚只有小幅訊號，而且**還沒有用 pbt3 L1 標籤和防捷徑指標檢驗過**。
  - 成本：nano5 3 個 job 共 1.9 GPU 小時、52 NT。每例 1.84–2.0 s，GPU 使用率 96%。
- **舊的氣道壁定量**之所以無用，是因為整數 chamfer 距離（98% 的病例都是 1.19 mm），不是解析度不夠。這個問題由平行進行的 FWHM 量測處理。

### 1.4 萃取出的教訓（後面的設計都照這幾條）

| # | 教訓 | 對應的設計約束 |
|---|---|---|
| L1 | 解析度：管壁要在 ≤0.75 mm 的平面解析度下才看得到 | 一律在原解析度，或 Dataset117 的 0.703×0.703×1.0 格點上取影像 |
| L2 | 看的地方：全域 pooling 會被稀釋，模型改學 proxy | 只看氣道附近（中心線 patch、遮罩導向 pooling），再用 MIL 聚合 |
| L3 | backbone 和任務對齊，比模型大小重要 | 首選 Dataset117（本身就分割氣道壁），不用 TS297 或 CT-FM |
| L4 | 監督密度：病人層級的報告標籤太稀疏 | 加 patch 層級的密集輔助目標（FWHM 壁厚、WA%、支氣管／動脈比） |
| L5 | 微調全解析度的 stage | 小 patch 的成本很低，可以全部微調（tf0），不要凍結 stage 0–1 |
| L6 | 標籤用 pbt3 L1，「可能」遮掉（H·B 的最佳作法） | 確定 vs 陰性的 BCE；「可能」不計入 loss，只拿來報告 |
| L7 | 閘門要用本病的防捷徑指標 | 主閘門看 pbt3_eval 的「proxy 十分位層內」與「肺病數配對」，不只看主 AUROC |

---

## 2. 設計方案

三個方案共用以下設定：
- 標籤：`/media/daikso/Tony/CT-rate/owl18/pbt3/labels/pbt3_labels.csv` 的 y3_L1（2＝確定、1＝可能、0＝陰性），**不修改**。
- fold：split.csv（病人分組 5-fold），train 做 OOF；dev 只用最終設定評一次；test_locked 一律在載入時過濾掉。
- 堆疊：新分數加進 H·B stacker 的輸入（`pbt3/train3/final_config.json` 的 8 個基底＋heads），依 fold 巢狀擬合，C 照原本設定。
- 權重全部保存，包括每個 fold、final refit 和 inference manifest（save-model-weights 規則）。

### 2.1 設計 A：沿氣道中心線的原解析度 patch＋MIL（推薦）

**輸入規格**
- 格點：0.703×0.703×1.0 mm（Dataset117 的 plan spacing，和 airway_emb_pilot 的 stage 相同）。
- 中心點取樣：
  - 從 Dataset117 管腔遮罩的中心線取點（`ae_extract.py` 已經有 skel 的作法：管腔 chessboard 侵蝕深度的局部極大值）。
  - 只取肺內的點；排除氣管、主支氣管，以及管腔直徑 >12 mm 的點。
  - 沿樹做非極大值抑制，點與點間距 ≥8 mm。
  - 依 5 個肺葉 × 4 個管腔直徑區間（<3、3–5、5–8、>8 mm）分層，抽出 **K＝96 個**中心點。點不夠時重複抽樣，同時記錄實際點數。
- **A1（3D）**：
  - 每個 instance 是 32×48×48 voxel（32×34×34 mm）。
  - 通道 1：HU 窗 [−1024, 176] 轉成 uint8，每階約 4.7 HU，足以分辨管壁 −100～+50 HU 和管腔空氣。
  - 通道 2：Dataset117 的 argmax（管腔／管壁／動脈／靜脈），以 2-bit 打包。這個通道可以做開／關的 ablation。
- **A2（2.5D，便宜的對照）**：
  - 沿中心線切線方向重組成垂直於支氣管的截面，0.5 mm、64×64，取 3 片（−1.5、0、+1.5 mm）當 3 個通道。
  - backbone 用 ImageNet ResNet18，沿用 fibrosis_mil 的配方。
- 每個點附帶的 meta（小 CSV）：肺葉、管腔直徑、分支深度的近似、到胸膜距離、切線方向；有 FWHM 量測時，再附 WT、WA%、支氣管／動脈比。

**backbone 與可用權重**

| 選項 | 權重位置 | 說明 |
|---|---|---|
| **A1 主線：Dataset117 encoder** | nano5 `/work/james128333/Tony/nodule_enc/ts_home/nnunet/results/Dataset117_lung_airways_arteries_veins_282subj/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres`（ae_job.sbatch 用的就是這份） | PlainConv，5 個 encoder stage，32–320 ch。用 InstanceNorm，bs 小也穩。它本來就在分割氣道壁，等於 det5mm「任務對齊 backbone」的類比。**全部 stage 都微調**，encoder LR 3e-4、頭 1e-3。也可以保留 decoder 的 d1（stride 1，32 ch）當輔助輸出 |
| A2：ImageNet ResNet18（2.5D） | fibrosis_mil `weights/` | 已在本專案驗證：5-fold 約 0.5 H100 小時 |
| 不建議 | TS297（3 mm）、CT-FM（FT 比凍結還差）、Pillar0（gated） | |

**MIL 聚合**
- instance encoder → 128 維 → 每個 instance 一個 logit。
- 主要聚合方式，事先指定：**肺葉內 soft top-25% 平均，再對 5 個肺葉取平均**。增厚常是瀰漫或雙側的，用 top-k 比 attention 穩；在 3k 例上，attention MIL 曾在肺結節 pilot 過擬合。
- 對照：gated attention，寫在 prereg 裡，只用 OOF 挑選。
- 訓練時每個 epoch，每例從 96 個 instance 隨機抽 32 個；推論時 96 個全用。

**標籤用法**
- 主任務：pbt3 L1 確定 vs 陰性 BCE，「可能」遮掉（等同 H·B 的變體 B）。
- 次任務（同一個 backbone，各自有 MIL 頭）：
  - 支擴：v6 二元。bronchiectasis_analysis 的乾淨定義如果定案，就改用乾淨定義。
  - 可選：馬賽克衰減。
  - 這些都是報告標籤，各自訓練、各自評估。
- 變體（只當敏感度分析，不另外選模）：
  - 「可能」當 0.5 軟標籤
  - L3
  - 只用 clear 確定當陽性

**防捷徑設計**
1. **視野限制**：patch 只有 34 mm 見方，看不到整肺的病變分布。MIL 分支不接任何全域特徵、年齡或其他類的分數。
2. **proxy 平衡取樣**：先算出不看影像的 proxy（其他 17 類標籤的 OOF logistic），依 proxy 十分位做分層，讓訓練時陽性和陰性的 proxy 分布一致（逆傾向權重）。這樣模型就不能靠「這例肺病多」來分類。這是主設定；不加權的版本當對照。
3. **支擴分層**：增厚頭額外報「支擴陰性病例內」的 AUROC；支擴頭額外報「增厚陰性病例內」的 AUROC。避免兩個頭互相搭便車（41% 的支擴同時有增厚）。
4. **kernel**：中心線點數和小氣道可見度都受 kernel 影響，所以 K 固定、點數不當特徵；報 kernel 層內 AUROC。增強時加入高斯模糊和銳化，模擬 kernel 差異。
5. **可選的對抗頭**：在病人表示上加 GRL，預測 proxy 分數，λ＝0.1。age_debias 在凍結探針上用 GRL 無效，所以只當 ablation，不是主設定。

**評估指標**：沿用 `pbt3/eval_existing/src/pbt3_eval.py` 和 `pbt3/train3/src/anti_shortcut.py` 的定義。
- 主：確定 vs 陰性 AUROC。
- 防捷徑：
  - 年齡配對
  - kernel 層內
  - 肺病數配對
  - 年齡＋肺病數配對
  - **proxy 十分位層內**
  - 肺病組合相同層內
  - 確定 vs 有其他肺病的陰性
  - 單純確定 vs 陰性（n＝63），以及 spec .80 時單純確定的敏感度
- 同時報 MIL 單獨、H·B＋MIL 堆疊，以及相對 H·B 的配對 bootstrap Δ（病人層級，1,000 次）。

### 2.2 設計 B：0.7 mm 高解析整肺 crop，微調 3D encoder 的後段

- **輸入**：整個肺部 crop，重採樣到 0.703×0.703×1.0（和 airway_emb_pilot stage 相同，每例 blosc2 約 39 MB，中位形狀約 420×310×280，約 36 Mvox）。
  - 整個 volume 放不進單卡訓練：FT pilot 在 5.3 Mvox 時 peak 已經 9.4 GB。
  - 所以每例每步隨機取 4 個 96×160×160 的 tile（Dataset117 的 patch），偏重取有氣道的位置。
- **backbone**：Dataset117 encoder，只微調 stage ≥2（tf2，比照 FT pilot 的成本結構）。用 **氣道壁＋環帶遮罩加權**的 pooling（`ae_extract.py` 的 wall／ring 區域），避免整肺 pooling 被稀釋。
- **標籤與防捷徑**：同 A。但輸入 tile 涵蓋大片實質，防捷徑能力比 A 弱。
- **和 A 的差別**：B 保留比較多的上下文，例如支氣管和血管的相對關係，但 GPU 花在實質上的比例高；而且仍然凍結了全解析度的 stage，違反教訓 L5。如果要全部微調，成本會再乘 4–5 倍，參考 FT pilot 的 tf0／tf2 比。

### 2.3 設計 C：壁厚量測當輔助監督，或當弱標籤做預訓練

- **資料**：平行 agent 的 FWHM 量測。每個中心線點有 WT（壁厚）、WA%、管腔直徑、Pi10 型的整體指標，以及相鄰動脈直徑（可算支氣管／動脈比）。來源是 CT-rate `owl18/pbt_wall/masks/`，11-18 查看時這個資料夾**還沒有建立**。
- **C1（推薦併入 A）**：在 A1 的每個 instance 上加回歸頭，用 Huber loss 預測該點的 WT、WA%、log(管腔直徑)，λ＝0.3。
  - 這是 det5mm「密集監督」的類比，每例有 96 個監督點，而且**不來自報告**，所以不會帶入共病捷徑。
  - 量測失敗的點，例如分割斷裂或 FWHM 不收斂，設為 ignore。
- **C2（預訓練）**：先只用量測目標，在全部 train＋dev 的 patch 上預訓練 instance encoder，不用任何報告標籤；再接 MIL 微調。好處是編碼器先學會「看壁」。
  - 風險：預訓練目標本身受 kernel 影響（sharp kernel 會讓 FWHM 偏薄），和 LAA-950 被 kernel 主導是同一個問題。所以目標要先在 kernel 族內做 z-score。
- **C3（不訓練深度模型）**：直接把每例的量測摘要（分肺葉、分直徑區間的 WT／WA% 分位數）和 H·B 融合，這就是量測 agent 的路線。在第 4 節當作比較基準。

### 2.4 比較表

| | A1（推薦） | A2 | B | C1／C2 | C3（量測＋融合） |
|---|---|---|---|---|---|
| 輸入 | 中心線 3D patch 32×48×48 @0.7×0.7×1.0，K＝96 | 垂直截面 2.5D，64×64×3 @0.5 mm，K＝96 | 整肺 0.7 mm crop，隨機 4 個 96×160×160 tile | A1＋每點 FWHM 目標 | 每例量測摘要（數十維） |
| backbone | Dataset117 encoder，全部微調 | ImageNet ResNet18，全部微調 | Dataset117 encoder，tf2 | 同 A1 | GBM／LR |
| 符合的教訓 | L1–L7 | L1、L2、L6、L7（backbone 未對齊） | L1、L3（L2、L5 只部分符合） | ＋L4 | L1、L4（不學影像） |
| 前處理資料量（全量） | patch 約 120 GB（100–170） | 約 30 GB | 約 930 GB | 和 A1 相同＋量測 CSV | 量測 CSV（MB 級） |
| 讀 HDD | 4.3 TiB 一次，約 12 小時；可以和 3080 分割合併成同一趟 | 同 A1 | 同 A1＋CPU 重採樣 | 同 A1 | 由量測 agent 負責（已在跑） |
| 傳到 nano5 | 約 35–60 分鐘（Mac 串流，約 60 MB/s） | 約 10 分鐘 | **約 4.5 小時**，/work 恐怕超過配額 | 同 A1 | 不需要 |
| nano5 GPU（全量 5-fold＋final） | 約 16 GPU 小時（10–30） | 約 3–4 | 約 25（16–40） | A1＋0；C2 ＋約 5 | 0 |
| NT（H100 25／H200 30） | **約 400／480（250–800）** | 約 75–120 | 約 625–750（400–1,200） | ＋0／＋約 125–150 | 0 |
| pilot（3,567 例，已在 nano5） | 約 2–3 GPU 小時 | 約 0.5 | 約 4–6，而且 stage 已經在 | 需要 pilot 例的量測 | CPU |
| 預期增益（相對 H·B，主 AUROC .832） | **+.01–.03**；proxy 十分位層內 +.01–.04；支擴 +.03–.06 | +.00–.02 | +.00–.02 | 在 A1 之上再 +.00–.01 | +.005–.02（支擴參考 +.031） |
| 主要風險 | 中心線分割在小氣道會斷，或 kernel 影響取點；MIL 在 700 個陽性上過擬合；標籤天花板 | backbone 沒學過 CT；需要重組截面的 CPU | 成本高、I/O 可能限制 GPU 使用率（違反 ≥70%）、稀釋 | FWHM 受 kernel 影響和失敗點 | 只看得到大中型氣道，部分容積 |
| 過閘機率（主觀） | 約 40–50% | 約 25% | 約 20–30% | 依量測品質 | 約 40% |

預期增益的依據：
- 凍結 Dataset117 嵌入對支氣管周圍增厚 +.012、對支擴 +.049（v6，pilot 例）。
- fibrosis 局部 MIL 微調比凍結多 +.02–.03。
- det5mm 的微調增益 +.027。
- 這些都是推估，不是實測。

---

## 3. 成本與資料搬運

### 3.1 已知實測數字

| 項目 | 數值 | 來源 |
|---|---|---|
| CT-RATE 原檔 train＋dev | 4.31 TiB，23,868 例，HDD 單讀者約 118 MB/s，讀完約 10.6 小時 | finetune_plan §1.1 |
| CT-rate 原解析度肺部 crop 前處理 | 每例約 1.8–2.5 s（4 個 worker、HDD 共用鎖），每例 39 MB | airway_emb_pilot `logs/prep*.log` |
| CT-rate → Mac → nano5 串流 | 約 60 MB/s（70 個檔 × 39 MB／45 s） | airway_emb_pilot `logs/relay.log` |
| Dataset117 完整推論（原解析度整肺） | H100／H200 每例 1.84–2.0 s，使用率 96%；3080 每例 GPU 3–8 s | `from_nano5/logs/cost.md`、`log_smoke3080.csv` |
| fibrosis 2.5D MIL 訓練 | 每個設定 5-fold 約 0.48–0.65 H100 小時，使用率 95–98% | fibrosis_mil `logs/nano5_cost.md` |
| nano5 /work 用量（Tony） | 約 343 GB：airway_emb_pilot 138 G、fibrosis_mil 138 G、atelectasis_severe_img 53 G、其他約 15 G | 11-18 `du` |
| /work 配額 | 沒有 `lfs`，查不到。依手冊，NSTC 計畫是 1.5 TB（MST113181 應屬於此類），**需要用 `wallet`／入口網站確認** | nano5 memory |

### 3.2 資料搬運方案（核心原則：在 CT-rate 先切 patch，只把 patch 傳到 nano5）

**pilot（零 HDD、零傳輸）**
- 直接用 nano5 `/work/james128333/Tony/airway_emb_pilot/stage/` 的 3,567 例（hu＋lobe，blosc2，0.703×0.703×1.0）。
- 在一個 1-GPU job 內做完：Dataset117 分割，存 argmax（uint8）→ 在 GPU 上用 torch 算中心線並切 patch → 寫出每例 `patches/<id>.npz`，約 5 MB，共約 18 GB。
  - 這一步和 ae_extract 一樣是 GPU 瓶頸（使用率 96%），符合「GPU job 只做 GPU 瓶頸工作」的原則。
- 如果要做 C1，還需要這 3,567 例的 FWHM 值：
  - 方法一：**請量測 agent 優先處理這 3,567 個 id**（`CT-rate owl18/airway_emb_pilot/lists/ids_pilot.txt`），把每個點的結果（mm 座標）傳過來，再對到 patch 中心。
  - 方法二：在 nano5 上用 Dataset117 的 wall class 算簡化壁厚（距離轉換＋次體素內插），當暫代目標。

**全量（A1）**
1. **CT-rate CPU 切 patch**：讀原檔 → 套 3080 產出的 `pbt_wall/masks/`（原解析度 TS lung_vessels）→ 重採樣到 0.703×0.703×1.0 → 取中心線 → 切 K＝96 個 patch → 存 uint8＋2-bit 遮罩，每例約 5 MB。
   - 用 `owl18/hdd.lock`，絕不和 3080 分割同時讀 HDD。約 23.9k × 1.8 s ≈ **12 小時**（HDD 限速）。
   - **省一次 4.3 TiB 讀取的作法**：如果 3080 分割還沒全面開跑，建議由協調者決定，是否在分割程式裡順便輸出原解析度的中心線 patch，這樣 HDD 只讀一趟。這是建議，本計畫不動那支程式。
2. **打包**：每 500 例一個 shard（約 2.5 GB），共約 48 個，總計約 **120 GB**（範圍 100–170 GB），每個 shard 附 md5。
3. **傳輸**：沿用 airway_emb_pilot 的 Mac 中繼串流，`ssh CT-rate tar … | ssh nano5 tar …`，**Mac 不落地**（遵守 no-large-files-on-mac）。約 60 MB/s，120 GB 約 35 分鐘，含重試約 1 小時。
   - 需要 nano5 ControlMaster 在線（使用者的 OTP）。登入節點和資料傳輸節點（port 2222）都要 2FA，CT-rate 不能直接連 nano5。
4. **/work 配額**：
   - 新增約 140 GB（patch 120 GB＋pilot 18 GB）。
   - 建議在 pilot 結束後，**經使用者同意**，刪除 `airway_emb_pilot/stage`（137 GB，CT-rate 上還有前處理程式可以重建）。
   - 不需要把原檔或整肺 crop 搬到 nano5。
5. **訓練資料載入**：
   - 全量 uint8 patch：23.9k × 96 × 73.7 KB ≈ 169 GB，放不進單張 GPU（H100 80 GB、H200 141 GB）。
   - 作法：每個 epoch 開始時，從 /work memmap 為每例隨機抽 32 個 instance，約 56 GB，一次放上 GPU。增強在 GPU 上做，沒有 dataloader 瓶頸，這是 fibrosis_mil 的作法。
   - 每個 epoch 從 Lustre 讀約 56 GB，數十秒就能完成。

**B 的搬運**（不推薦）：整肺 crop 23.9k × 39 MB ≈ **930 GB**。傳輸約 4.5 小時；加上現有用量會逼近或超過 1.5 TB；訓練時每個 epoch 要從 Lustre 讀取和解壓約 660 GB，每張 GPU 只有 12 顆 CPU，很可能讓 GPU 使用率掉到 70% 以下。

### 3.3 GPU 時數與 NT（nano5；先單卡 benchmark）

**單卡 benchmark**（dev partition，≤15 分鐘，約 0.25 GPU 小時，約 6 NT）
- 在 pilot patch 上量以下項目，每種設定跑 50 步：
  - A1 每例的訓練時間
  - 推論時間
  - peak 記憶體
  - nvidia-smi `-l 30` 的使用率
- 照 det5mm／ae 的 sbatch 樣板：只 `wait` worker 的 pid，**不用裸 `wait`**；記錄 GPU 使用率的 csv；cost.md 每個 job 一列。

**A1 時間的推算**（benchmark 前的估計）：
- Dataset117 完整網路推論每個 96×160×160 tile 約 18 ms（實測）。encoder 只算前向約一半，訓練的前向加反向約 3 倍，所以約 10 ms／Mvox。
- 每例每步 32 個 patch，約 2.4 Mvox，約 25–40 ms。
- 全量每個 fold：17.2k 例 × 35 ms ≈ 10 分鐘／epoch，15 個 epoch 加上 OOF／dev 推論約 2.6 小時。
- 5 個 fold＋final refit（約 3.2 小時）≈ **16 GPU 小時**。

| 階段 | GPU 小時 | NT（H100 25） | NT（H200 30） | 3080 替代 |
|---|---|---|---|---|
| pilot P0 smoke（dev partition） | 0.2 | 5 | 6 | 可以 |
| pilot P1：3,567 例 Dataset117 分割＋切 patch（GPU 內完成） | 1.9 | 48 | 57 | 約 5–8 小時，但 3080 正被量測分割佔用 |
| pilot P2 benchmark | 0.25 | 6 | 8 | |
| pilot P3：A1 主設定＋1 個 MIL 對照（各 5-fold＋final＋dev 一次） | 2–4 | 50–100 | 60–120 | 約 10–20 小時 |
| pilot P3'：A2 對照 | 0.5 | 13 | 15 | |
| **pilot 合計** | **5–7** | **約 130–175** | **約 150–210** | 上限 250 NT，到上限就停 |
| 全量 A1（5-fold＋final） | 約 16（10–30） | **約 400（250–750）** | 約 480（300–900） | 約 60–100 小時，不實際 |
| 全量 C2 預訓練（可選） | 約 5 | 125 | 150 | |
| 全量 B（比較用） | 約 25（16–40） | 約 625 | 約 750 | 不實際 |

**擴卡規則**
- 5 個 fold 是 5 個獨立的單卡訓練。benchmark 的每卡使用率 ≥70% 時，才在**同一個 job** 裡用 5 張卡平行（每人最多 2 個 running job）。總 GPU 小時不變，牆鐘從約 16 小時縮到約 3.5 小時。
- 使用率 <70% 時：先把 patch 解壓、增強改到 GPU 上做，或把整個 epoch 的資料預先放上 GPU；仍然不夠就維持單卡依序跑。

**費用的語境**：使用者說過「錢其實不是大問題」，重點是避免 GPU 閒置浪費。全量 A1 的 400–480 NT，和 det5mm 的 472 NT 同級。

### 3.4 時程（「決策」以使用者或協調者核准的時間點算）

| 步驟 | 內容 | 資源 | 時間 |
|---|---|---|---|
| S0 | 用 CPU 把現有凍結 Dataset117 嵌入（airway_emb_pilot `emb_matrix.pkl`）改用 **pbt3 L1 標籤＋防捷徑指標**重新評估（ae_eval 的框架加上 pbt3_eval 的指標） | CT-rate CPU，0 NT | 約 1–2 小時 |
| S1 | 寫 prereg.md、pilot 程式（切 patch 的 GPU 程式、MIL 訓練、評估），在 5 例上做 smoke | 本機／CT-rate CPU；nano5 dev 約 0.2 GPU 小時 | 約 4–6 小時 |
| S2 | pilot P1–P3 | nano5 1 GPU | 約 4–6 小時牆鐘 |
| S3 | pilot 評估、閘門判定，和量測 pilot 在同一批例子上比較 | CPU | 約 1–2 小時 |
| 決策 D1 | 全量做或不做，以及要不要加 C1 | | pilot 開始後約 1–1.5 天 |
| S4 | 全量切 patch（等 3080 遮罩完成；共用 HDD 鎖） | CT-rate CPU＋HDD | 約 12 小時（如果併入分割那一趟，就是 0） |
| S5 | 傳輸＋驗證 | Mac 串流 | 約 1 小時 |
| S6 | 全量訓練（先 benchmark，再依使用率擴卡） | nano5 | 約 3.5–16 小時牆鐘 |
| S7 | 堆疊、評估、dev 一次、存權重 | CPU | 約 2 小時 |
| 合計 | | | D1 後約 2–3 天 |

---

## 4. 和「壁厚量測＋融合（C3）」的比較與先後建議

| | 壁厚量測＋融合（平行 agent） | A1 原解析度 patch MIL |
|---|---|---|
| 新增成本 | 3080 分割（免費，約 26 GPU 小時）＋CPU FWHM；不花 NT | pilot 約 130–210 NT；全量約 400–480 NT；HDD 再讀一趟約 12 小時（可以避免） |
| 看到的東西 | 能被分割出來的大中型氣道（約 ≥2–3 mm 管腔）的壁厚數字 | 同一批氣道周圍 34 mm 的所有影像紋理，包括 cuffing、周圍浸潤、支氣管和動脈的關係 |
| 可解釋性 | 高，有 mm 單位，臨床可解讀 | 中等，只能看 instance 分數或熱圖 |
| 預期增益 | 增厚 +.005–.02；支擴已有 +.031 的參考 | 增厚 +.01–.03；支擴 +.03–.06 |
| 主要風險 | kernel 偏差、部分容積、分割斷裂；報告定義的增厚可能在小氣道 | 過擬合、標籤天花板、成本 |
| 失敗的訊號 | 量測分數對 proxy 十分位層內沒有增益 | 同左，再加上 pilot 不贏凍結嵌入 |

**建議順序**
1. **現在（0 NT）**：做 S0，用凍結 Dataset117 嵌入在 pbt3 L1 下評估「proxy 十分位層內」和「肺病數配對」。
   - 如果連一點非 proxy 訊號都沒有（Δ proxy 十分位層內 ≤ +.005），A1 的先驗就要下修。這時 pilot 只跑 A1 主設定一個，不跑 A2 和 attention 對照。
2. **並行**：A1 pilot（nano5）和量測 pilot（CT-rate）同時進行，兩者不共用 GPU 或 HDD。pilot 用的是已經在 nano5 上的 stage。
   - **請量測 agent 優先跑 `airway_emb_pilot/lists/ids_pilot.txt` 這 3,567 例**，兩個方案才能在同一批病例上配對比較，A1 也能同時測 C1。
3. **D1 決策規則**：

   | 量測 pilot | A1 pilot | 決策 |
   |---|---|---|
   | 過閘 | 沒過 | 只做量測＋融合，A1 停止 |
   | 過閘 | 過閘，且 A1＋量測比只用量測的增益 ≥ +.01（CI > 0，proxy 十分位層內） | 全量 A1＋C1 |
   | 過閘 | 過閘，但 A1＋量測比只用量測的增益 < +.01 | 只做量測（便宜） |
   | 沒過 | 過閘 | 全量 A1（不加 C1，或把 C1 換成 Dataset117 wall 的簡化壁厚） |
   | 沒過 | 沒過 | 結論：在報告標籤下，這一類已經碰到天花板。停止，改談標籤定義（例如只用 clear） |

4. 支擴：A1 pilot 的支擴頭如果過了支擴閘門（下面的 G3），就算增厚沒過，全量 A1 也值得做，因為支擴是第三低分的疾病。

---

## 5. 最小 pilot 設計（A1，預先登錄）

- **樣本**：nano5 現有 stage 的 3,567 例，全部 train／dev，test_locked 為 0。

  | 集合 | 確定 | 可能 | 陰性 | 單純確定 | 無其他肺病的陰性 | 支擴（v6） |
  |---|---|---|---|---|---|---|
  | train | 700 | 699 | 1,300 | 22 | 260 | 698 |
  | dev | 105 | 170 | 593 | 1 | 95 | 115 |

  - 這是富集樣本：支擴和增厚的陽性全部收進來，其他例隨機抽。防捷徑指標照樣可以算，但單純確定只有 22 例，只報告，不當閘門。
  - 已知偏差：這個子集就是 quant 7.4k 子集，所以「現行最佳」在這些例子上的分數和全量不同。所有比較都在**同一批例子上配對**進行。
- **設定**（最多 3 個，事先寫定）：
  - 主設定：A1 top-25% 肺葉聚合＋proxy 平衡取樣，再加支擴頭。
  - 對照 1：A1 改用 attention 聚合。
  - 對照 2：A2 2.5D ResNet18。
  - 有 FWHM 的話，再加 A1＋C1。
  - 只用 OOF 挑選。
- **訓練**：
  - fold 用 split.csv，5-fold OOF。
  - epoch 數由 fold 內 12% 病人的 inner holdout 決定，上限 20。
  - final 用全部 2,700 例，epoch 取 5 個 fold 的中位數；dev 評一次。
  - 權重全部保存。
- **比較對象**：
  - H·B 現行最佳分數（同一批病例）。
  - 凍結 Dataset117 嵌入融合（S0 的結果）。
  - 量測 pilot 的融合分數（如果有）。
- **閘門**（只看 pilot train OOF，配對病人 bootstrap 1,000 次）：
  - **G1 過關（增厚）**：H·B＋A1 堆疊相對 H·B，主 AUROC Δ ≥ **+.010** 且 CI > 0，**而且**「proxy 十分位層內」Δ ≥ **+.015** 且 CI > 0。
  - **G2 必須贏凍結**：A1 堆疊減去「H·B＋凍結嵌入」，在 proxy 十分位層內的 Δ ≥ +.005。沒做到，就表示微調沒有比凍結多帶來東西。
  - **G3 支擴**：H·B 支擴分數＋A1 支擴頭相對 H·B，Δ ≥ +.02 且 CI > 0，而且年齡配對的 Δ 也 > 0。
  - **停損**：
    - G1 主 AUROC Δ < +.005，或 proxy 十分位層內 Δ 的 CI 跨 0，而且 G3 也沒過 → 停止 A 方案。
    - 任一個 job 的平均 GPU 使用率 < 50%，或 pilot 累計達 250 NT → 先停下來檢討，不追加。
  - dev 只確認方向，不改判定。
- **pilot 成本**：約 5–7 GPU 小時，約 130–210 NT，上限 250 NT。牆鐘約 1–1.5 天（含寫程式）。

---

## 6. 風險清單

1. **標籤天花板**：陰性有大量「沒寫到」的病例，報告用語又隨 kernel 和模板族群變化（neg_wording）。就算看得到管壁，L1 確定 vs 陰性的上限估計是 .85–.88，不是 .90。
2. **中心線品質**：Dataset117 在 sharp 和 smooth kernel、1.5 mm 層厚上，小氣道的分割程度不同。取點分布受 kernel 影響，可能形成新的捷徑。對策：K 固定、kernel 層內指標、增強時模擬 kernel 差異。
3. **過擬合**：pilot 只有 700 個陽性。對策：小 patch、強增強、inner holdout 早停、MIL 頭小。
4. **增厚和支擴互相搭便車**：用兩個獨立的頭，各自在對方陰性的病例內評估。
5. **HDD 搶用**：全量切 patch 必須和 3080 的分割共用 `hdd.lock`，或直接併入同一趟讀取。
6. **nano5 操作**：
   - 需要 OTP（ControlMaster 在線）。
   - sbatch 不能用裸 `wait`。
   - 最多 2 個 running job。
   - /work 配額未確認。
   - 刪除 `airway_emb_pilot/stage` 需要使用者同意。
7. **成本估計的不確定性**：A1 訓練時間是由推論吞吐量推算出來的，可能差 ±2 倍。benchmark 後要更新這份文件的 §3.3。

## 7. 需要決定的事

1. 是否核准 S0（CPU，0 NT）和 A1 pilot（nano5，上限 250 NT）。
2. 是否請量測 agent 優先處理 pilot 的 3,567 例，讓兩案在同一批例子上比較。
3. 3080 的分割如果還沒全面開跑，要不要在同一趟順便輸出中心線 patch（省一次 4.3 TiB 的讀取，約 12 小時）。
4. pilot 結束後，是否刪除 nano5 `airway_emb_pilot/stage`（137 GB），釋出 /work 配額。
5. §5 的閘門和停損門檻是否同意。
