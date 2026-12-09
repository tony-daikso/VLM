# M3 分割頭：設計、類別表與原型（2026-12-09）

狀態（2026-12-09 更新）：類別表、損失、頭、資料與對齊工具已實作，**84 項單元測試在本機與 taipei1 皆通過**；
taipei1 上 1 GPU sanity（AMOS22 + TotalSegmentator v2 子集，預訓練 vitb_100k vs random:0）已跑完並回報（§5）；
sanity 過程抓到並修正一個設計缺陷（病灶吸收造成共享葉，§2.1）。未修改 `fm/models/vit3d.py`、`fm/eval/seg.py`、任何訓練 job；未 commit／push。
所有數字都標明來源；taipei1 輸出在 `_runs/m3_*`。

## 1. 統一類別表

檔案：`fm/seg/labels.py`（單一事實來源）→ `configs/label_map/canonical.json`（節點樹）、`configs/label_map/datasets.json`（各資料集映射、政策）；
`scripts/m3_build_label_map.py --stats` 重產並印統計；`tests/test_seg_labels.py` 檢查 JSON 與 Python 同步。

### 1.1 結構
- **節點樹**：葉節點＝softmax 互斥輸出類（外加 0=背景）；內部節點＝葉聯集（`liver` ⊃ `liver_parenchyma`、`liver_tumor`；`lung_left` ⊃ 肺葉；`rib` ⊃ `rib_left` ⊃ `rib_left_1..12`；`vertebrae` ⊃ 頸/胸/腰椎各節 + `sacrum_complex`；`colorectum` ⊃ colon、rectum；`kidney` ⊃ 左右腎、腫瘤、囊腫）。
- **tier**：tier 1＝核心；tier 2＝精細（肝段 1–8、胰頭/體/尾、心腔、L6/T13/尾骨）。`max_tier=1` 時 tier-2 節點收合，其父成為葉；映射到被收合節點的原生標籤被丟棄（視為未標註，由 marginal loss 吸收），不會誤當父類。
- **host 機制**：病灶/肝內血管（`liver_tumor`、`kidney_tumor/cyst`、`lung_nodule/tumor`、`colon_tumor`、`hepatic_vessel`、`rib_fracture`…）宣告宿主器官。資料集若標了宿主但沒標該病灶，**且某群組涵蓋整個宿主器官的非病灶部分**（TS/AMOS 的 liver、胰臟、colon），該群組才吸收這些葉。單側腎、單一肺葉等局部群組**不**吸收。
  - 原因（sanity 實測）：最初版本讓每個腎/每個肺葉群組都吸收病灶葉，同一個葉被多個群組共享，網路可把機率全放在共享葉上而免於分辨左右——結果 AMOS left kidney Dice＝0、left adrenal＝0（右側 0.59 是因為評估時並列群組取第一個）。修正後同一資料集的群組互斥（測試強制），left kidney 0.925。
- 二元腫瘤標註（PancancerCT、ULS23）映射到虛擬節點 `lesion_any`（所有病灶葉聯集），不用猜器官。

### 1.2 規模（tier 1，由程式計算）
- 節點 182；**tier-1 葉 141（softmax 142 通道含背景）**；tier-2 葉 157。tier-1 葉依類別：骨 63、器官 25、血管 21、病灶 19、肌肉 10、中樞神經 3。
- **已映射資料集 24 個**（名稱皆已對 taipei1 實檔或官方 labelmap 核對，僅 CHAOS 的 png 序列與 KiTS 的值域未實測）：TS v1（104）／v2（117）、AMOS22（15）、MSD 6 個 task、KiTS、CTSpine1K（id 1–25）、VerSe（1–28）、RibFrac、CHAOS、FLARE22／Task2（13）、PancancerCT、LUNA16 肺 mask（值 3/4/5）、**AbdomenAtlas 3.0（44 檔中映射 40，3 個語意不明不映射）、CADS（167 類中映射 110，其餘為頭頸/組織結構類）、Merlin Plus 器官（同 AbdomenAtlas 命名）、CancerVerse（13 個 *_lesion）、PanTS（26 個 per-class）**。
- 仍 `pending_names`（loader 預設拒絕）7 個：Merlin Plus 腫瘤檔名、RadGenome（197 區域）、ReXGroundingCT、HaN-Seg、LNDb、ULS23、Seg-CQ500；僅登記禁止訓練 1 個（FLARE Task4 公開標註）。
- 覆蓋：已映射且可訓練的資料集下，tier-1 每個葉至少有一個來源；14 個葉只有單一來源（上下腔靜脈周邊血管、頭頸血管、顱骨、肋軟骨等只有 TS v2；`lung_nodule`、`lesion_unspecified` 只有二元病灶標註）；無「只有偽標註」的葉。
- 實檔核對的發現：AbdomenAtlas／Merlin Plus／PanTS 的 per-class 檔值是 float（pancreas_body 等為 1.0000000591），需以 >0.5 二值化；axcodes 混合（AbdomenAtlas IPL/RAS、Merlin Plus 全為 LAI、PanTS IPL/LPS）。CADS 的 9 個 part 各有獨立 index（合成 id＝(part−550)×100＋index）。
- 完整表用 `python scripts/m3_build_label_map.py --stats` 產生。

### 1.3 衝突與缺漏（已在映射中處理者標「處」，需人工確認者標「待」）
| 項目 | 處理 |
|---|---|
| liver 語意：TS/AMOS 含腫瘤與肝內血管；MSD Task03 不含腫瘤；Task08 另標 hepatic_vessel 與「肝內腫塊」 | 處：TS/AMOS → `liver`（聯集 + host 吸收）；MSD03 → `liver_parenchyma`+`liver_tumor`。待：Task08 tumor 含轉移，與 Task03（HCC/轉移混合）語意相近但不完全同，先併入 `liver_tumor` |
| 腎：KiTS 不分左右且不含腫瘤/囊腫；TS 分左右且囊腫另標 | 處：KiTS kidney → `kidney_left`+`kidney_right` 聯集；cyst → `kidney_cyst` 聯集（TS 為 `kidney_cyst_left/right` 葉） |
| 大腸/直腸：TS colon 含直腸；AbdomenAtlas 另有 rectum | 處：TS colon → `colorectum`（colon+rectum） |
| 攝護腺/子宮：AMOS 為 prostate/uterus 單一類；TS 只有 prostate | 處：統一成 `prostate_uterus`（性別混合，記為已知不精確） |
| 薦骨：TS 有 `sacrum` 與 `vertebrae_S1`；VerSe 26 的範圍是否含 S1 不明 | 處：VerSe 26 → `sacrum_complex`（兩者聯集） |
| 椎體額外變異：VerSe L6、T13、尾骨 | 處：tier 2；tier 1 丟棄 |
| 心臟：TS v2 為整顆 `heart`；v1 有 5 個心腔與 `pulmonary_artery` | 處：心腔為 tier 2（tier 1 丟棄、與背景合併）；`pulmonary_artery` 只有 v1，v2 的定義不同（待：v2 是否含入 heart） |
| TS v1 與 v2 影像大幅重疊（ID 不同） | 處：v1 權重 0.5；內容去重由 manifest dedup（`dup_of_heldout`、`dup_group=ts_v1_v2`）負責，未在此重做 |
| 左右：AMOS right/left kidney、adrenal 的編號；各資料集 L/R 是影像方位還是患者方位 | 處：`lrcheck` 質心檢查（RAS 右 > 左），AMOS／TS 100% 通過；其他資料集建表後須跑（§6-2） |
| AbdomenAtlas／Merlin Plus／PanTS：intestine、celiac_aa、veins 語意不明；各類為互相重疊的 binary 檔；肝段/胰部位與整個器官同時標註 | 處：三者不映射；`compose_binary_masks` + `compose_priority`；tier 1 合成時**不寫入**肝段/胰部位（否則會覆蓋 liver/pancreas 而被丟棄）；tier 2 時解析器自動把父標籤減去子標籤（細者優先） |
| 肺結節：LUNA16/LUNA25 只有點座標，不能當 mask；LNDb 才有 mask | 處：LUNA16 只映射肺/氣管 mask；結節 mask 待 LNDb、ReXGroundingCT、ULS23 名稱取得 |
| ReXGroundingCT 是 finding 文字對應的多通道 mask（14 類 finding，非解剖） | 待：需把 finding 類別映射到 `lung_nodule`/`lesion_unspecified`；目前不映射 |
| 腫瘤完整性：PancancerCT 只標主要病灶 | 處：`bg_weight=0.3`（背景 CE 降權），不當作可靠陰性 |
| 缺漏：沒有任何來源的類別（臟器如脾動脈、腸繫膜血管、淋巴結、肺血管、氣管分支等） | 缺：不納入；淋巴結/結節的來源要等 ULS23/LNDb/RadGenome 名稱 |

### 1.4 授權與驗證集政策（`select_training_items` 強制，已有測試）
- FLARE Task4-CT-FM 公開標註 `policy.train=False`，`resolve_dataset` 直接 `PermissionError`；PancancerCT 的 `Validation-Public-*` 標 `no_val_for_train` 旗標，被過濾；ND/NC/DUA 資料只在 `policy.note` 登記，不影響設計。
- **AMOS22 val 100 例**是下游驗證集：`amos22.policy.heldout_splits=["val"]`；訓練表入口 `select_training_items(heldout_uids=驗證 uid)` 剔除；注意 AbdomenAtlas／CADS／FLARE 內含同名 AMOS 影像，需用 manifest 的 `dup_of_heldout` 或同名比對把它們也加入 heldout_uids（腳本 `m3_seg_train.py` 已把 val 表所有 uid 當 heldout；**跨資料集同影像不同 uid 的去重仍需在建訓練表時處理**）。
- test、test_locked 一律在過濾時剔除（Merlin Plus 235 個 locked 腫瘤、ReXGroundingCT 401 筆隱藏 test）。

## 2. Head 設計

### 2.1 輸出與損失（為什麼是 softmax 葉 + marginal loss）
- 輸出：logits `[B, 131, D, H, W]`，softmax 互斥。階層不靠重疊通道，而靠群組聯集：資料集群組機率 `m_g = Σ_c G[g,c]·p_c`，群組 0＝背景 ∪ 該資料集未標註的所有葉。
- **部分標註**：資料集沒標的器官落在群組 0，不被當成負樣本（測試證實：資料集只標脾臟時，網路在背景體素預測 liver 的 CE≈0；預測脾臟則 CE>5）。**階層**：標 `liver` 的資料集接受預測 liver_tumor（CE≈0），標成獨立 tumor 的資料集則會罰（兩個測試）。
- 替代方案：(a) 每類 sigmoid 多標籤 + masked BCE——階層自然，但 130 個獨立通道在互斥器官上校準較差、沒有 softmax 的競爭，且需要為每個父節點存 multi-hot 目標；(b) 條件於文字/類別提示的 query 式頭——最彈性，但 M3 要先有可比較的基線，M4/M5 再接。
- 損失 = marginal CE + 群組 Dice（逐樣本、只對該資料集有效群組算；Dice 用 scatter_add 不展開 one-hot）；樣本權重（偽標註 < 人工）與 `bg_weight`。
- 顯存估算（未在 GPU 驗證）：131 通道 fp32 softmax 每個 128³ 樣本約 1.1 GB，bs 4 加梯度約 10–20 GB，H100 80 GB 可容納；`marginal_seg_loss` 另需 `[B,K,D,H,W]` 群組機率（TS K=117 時約 1 GB/樣本）。

### 2.2 解碼器比較（`fm/seg/head.py`，三種都有單元測試）
| 頭 | 結構 | 優點 | 缺點 |
|---|---|---|---|
| linear | z12 → 1×1×1 conv → 三線性上採樣 | 最簡單，凍結編碼器的真正下界；探針用 | 解析度＝token（24 mm），小結構不可能 |
| unetr | z12 + z9/z6/z3（皆 1/16 網格）逐級 ×2 轉置卷積；最後全解析度 stem | 沿用既有 AMOS 探針（凍結 0.840／微調 0.873）已驗證可行 | 所有 skip 都在 8³ 網格，細節只靠最後一個 stem |
| **hybrid（建議）** | unetr + 輕量 CNN 金字塔（原影像 1/1、1/2、1/4、1/8），各解碼級 concat | 高解析度路徑獨立於 ViT；ViT 只管語意與脈絡；參數增量小（CNN 通道 16/32/64/128） | 比 unetr 多約一個影像前處理分支的計算；需實驗證明對大器官不退步 |
採用 hybrid 作預設；linear 與 unetr 當消融。與既有 `UNETRHead` 相比，新 head 泛化到任意 2 的冪 patch、任意類別數，並有 `param_groups` 做分層學習率。

### 2.3 patch 16³ 的解析度限制與對策
事實：1.5 mm 下 patch 16³＝24 mm 一個 token，128³ crop 只有 8×8×8＝512 個 token。肺結節（直徑 4–10 mm，<token 的一半）、肋骨（厚度數 mm）、小血管（1–3 mm）在 token 內只佔一小部分；token 特徵必須同時編碼它的「存在與位置」，MAE 重建預訓練雖保留空間資訊（AMOS 5 器官凍結 0.84），但不保證編碼次 token 級細節。
對策（由低成本到高成本；A、B 已實作）：
- **A. hybrid 的 CNN 高解析路徑**（`kind="hybrid"`，已實作）：小結構的邊界來自 1.5 mm 解析度的卷積特徵，ViT 提供「這附近是肺結節/肋骨」的脈絡。這是首選，因為不需重新預訓練。
- **B. 較小 patch（`resize_patch_embed`，已實作且有形狀/響應測試）**：把 patch-embed 核以三線性插值縮小到 8³（乘 (p/p')³ 保持平滑響應），其餘權重不動、sincos 位置編碼依新網格現算。128³ 得 16³＝4096 token，注意力 FLOPs 約 8–10 倍；這是近似轉換，**必須微調**，凍結不可用；是否優於 A 未驗證。
- **C. 較高解析度輸入**（0.75–1.0 mm）：token 變 12–16 mm，但與預訓練的 1.5 mm 尺度不一致（位置編碼、感受野），且快取需另建；建議作為 §6 的兩階段精修：第一階段 1.5 mm 找 ROI，第二階段在 ROI 上以 0.75 mm 用同一編碼器 + 新頭微調。
- **D. 重新預訓練較小 patch**（vitb patch 8 或 (8,16,16)）：成本最高，只在 A、B 都不足時才做。
- 多尺度 skip 已含：z3/z6/z9 皆接入；若需要可加入 z1/z2 或 CNN 的 1/16 路徑，但同一網格的多層 skip 對解析度無幫助。
評估這些對策應用「小結構」指標：肺結節、肋骨、腹腔動脈/小血管（TS 對應類別）逐類 Dice，不只看平均。

### 2.4 訓練策略
- 階段 1（凍結 5–10% 步數或 1–2k iter）：編碼器凍結且保持 eval，只訓練頭（lr 1e-3，cosine）。
- 階段 2（微調）：編碼器 lr＝頭 lr × 0.1，再依層深乘 `layer_decay^(depth+1−layer)`（預設 0.9；patch_embed 最小；bias/norm 不做 weight decay）。`SegNet.param_groups` 已實作並有單元測試。
- 取樣：70% crop 以「隨機選一個出現的群組 → 隨機體素」為中心（類別平衡，利於稀有類）；30% 均勻。
- 多資料集混訓：以資料集權重（人工 1.0、偽標註 0.3–0.5）做取樣與損失權重；先 TS + AMOS，再逐步加入 MSD/KiTS/VerSe/RibFrac。
- **不做翻轉增強**：左右類別翻轉會標籤錯置；既有 `fm.eval.seg.AmosCropDS` 預設對三軸翻轉且不交換左右標籤（§5.4 實測：使已報告的 AMOS22 Dice 低估 0.02–0.04；未更動既有檔與結果）。
- bf16 autocast；梯度裁剪 1.0；ft 時可開 `grad_ckpt`。

## 3. mask 對齊與軸序（`fm/seg/align.py`）
- 一律以各自 header 的 affine 經 `to_ras` 重排（z 以 axcodes，不假設 axis 2）。測試涵蓋 LAI→RAS（Merlin Plus 型）、IPL（KiTS 型）及形狀不符報錯。
- `ALIGN_POLICY` 記錄 header 不可信者的手動翻轉：Merlin Plus 薄切翻 z、對 5 mm npz 翻 x+z 並以 any 降採樣 z；ReXGroundingCT/RadGenome 翻 X、Y 並 2×2 binning + z any。**這些翻轉來自 PLAN §3.3，尚未用實檔核對**；一律必須用 `verify_alignment`（8 種翻轉下 mask 內 HU 落在軟組織範圍的比例；合成資料測試可偵測 z 翻轉）抽樣驗證後才入表。
- 值域：`normalize_mask_values`（binary 或 allowed 集合；Merlin Plus gallbladder 出現 0/1/2 時要明確處理）；多檔 binary → 單一 id 體積：`compose_binary_masks`（優先序）；小目標降採樣用 `downsample_any`，不可 nearest。
- CancerVerse 的置換軸向、VerSe 的矢狀向體積：影像與標註各自走 affine，不需特例；但必須在建表時檢查 mask 形狀 == 影像快取形狀，不符者剔除（`m3_make_tables.py` 已實作此檢查）。

## 4. 資料流程
`.fmc` 影像（RAS、1.5 mm、int16）＋同格點的原生 id mask `.fmc`（`label_to_cache_grid` / `mask_to_ct_grid` 產生；AMOS 直接沿用既有 `_runs/eval_amos_seg/masks/`）→ `SegCropDS` 讀 crop → 資料集 LUT（原生 id→群組）→ `collate_groups` 填充群組矩陣 G → `marginal_seg_loss`。TS 的 117 個 per-class 檔由 `scripts/m3_make_tables.py` 合成單一 id 體積（腳本無法在 Mac 對實檔測試）。評估：`metrics.sliding_window_groups` 只累加群組機率（K+1 通道，而非 131 通道），Dice 以資料集的標註群組計算，與訓練語意一致。

## 5. 驗證結果（taipei1，2026-12-09）

### 5.1 單元測試與檢查
- `tests/test_seg_*.py` 84 項：本機 CPU 與 taipei1（ctft 環境）皆通過。
- **左右一致性檢查**（`fm/seg/lrcheck.py`、`scripts/m3_lr_check.py`；RAS 中右側質心 x 應大於左側）：AMOS22 10 例 20 對、TS v2 10 例 204 對（31 種成對器官，含肋骨、肺葉、腎、肩胛…），**通過率 100%**（`_runs/m3_seg/lr_check.json`）。其他資料集待各自建表後用同一腳本檢查。
- 類別名稱核對：TS v1 104／v2 117 個檔名與 `labels.py` 完全一致（zip 目錄）；AMOS 值域 1–15；FLARE22 值域 1–13，體素量級符合預期；CTSpine1K 抽樣 41 例 id 1–25；VerSe 1–12 起於 C1；MSD 各 task 值域 1/2；LUNA16 肺 mask 值 0/3/4/5。

### 5.2 sanity：預訓練 vs 隨機初始化（1 GPU H100，各一個作業，30 分鐘上限內完成）
設定：hybrid 頭＋ft（編碼器 lr×0.1、layer decay 0.9）、142 通道輸出、bs 4、crop 128³、AdamW lr 1e-3 cosine、bf16；
訓練 320 例（AMOS22 train 200 + TS v2 train 120）、驗證每集前 10 例（AMOS22 val、TS v2 val，與訓練 uid 零重疊，val 的 uid 全加入 heldout）。Dice 為各資料集「標註群組」上的 Dice（K+1 群組機率 argmax 的滑動視窗，重疊 50%）。

| 編碼器 | 訓練 iter | AMOS22 15 類 mean Dice | TS v2 117 類 mean Dice | 備註 |
|---|---|---|---|---|
| **vitb_100k（預訓練）** | 2600 | **0.756** | **0.232** | 左腎 0.925、右腎 0.926、肝 0.952、脾 0.925、主動脈 0.906、胰 0.692、腎上腺 0.52–0.61、膽囊 0.652 |
| random:0 | 2600 | 0.609 | 0.158 | 左右腎 0.89／0.91、肝 0.935、腎上腺 0（兩側）、膽囊 0.467 |
| vitb_100k | 900 | 0.357（吸收缺陷版） | 0.066 | 缺陷版，僅供對照 |
- 預訓練＞隨機在 AMOS +0.147、TS +0.074；最終 loss（EMA）0.873 vs 1.052。**絕對值遠低於既有 5 類探針（AMOS 凍結 0.840／微調 0.873）**，因為這裡是 142 類混訓、僅 2,600 iter（約 1 萬個 crop）、每集 10 例驗證；TS 117 類中肋骨 24 類與椎體 25 類尚未學會（Dice≈0–0.06），肝 0.85、主動脈 0.79、右腎 0.74 等大結構已出現——這是欠訓練而非資料錯誤（已檢查：TS mask 與 CT 同形狀，肋骨/椎體 mask 內 CT 中位數約 170–200 HU，為骨）。sanity 結論只有「loss 下降、預訓練＞隨機、頭實作正確（缺陷修正前後 left kidney 0→0.925）」，不能當最終分數。
- 隨機初始化 hybrid 仍有 0.61，是因為 hybrid 的 CNN 金字塔本身就是一個小 U-Net（風險 4）。
- 缺陷版輸出保留在 `_runs/m3_seg_flawed_absorb/`、`_runs/m3_seg_900it/`、`_runs/m3_seg_2600it/`；正式 sanity 輸出在 `_runs/m3_seg3/`（也複製於 `_runs/m3_seg/`）。

### 5.3 速度與顯存（實測）
- 142 通道 hybrid＋marginal loss（TS 群組 K=117），bs 4、128³：**峰值顯存 27.3 GB**（訓練含評估皆如此）；**16.6 samples/s**（約 4.2 iter/s）；頭 12.7 M 參數；評估 10+10 例約 63 s。
- 第一輪（900 iter）只有 7.7 samples/s、GPU 利用率 47%：原因是 `SegCropDS` 對每個新體積全解析度逐類掃描前景點（117 類時極慢）；改為 2× 降採樣掃描後提升到 16.6 samples/s（修正已在 `fm/seg/data.py`）。仍可再優化（把前景點預先存成 sidecar）。

### 5.4 翻轉增強對既有 AMOS22 結果的影響（只評估，未改既有結果檔）
`fm.eval.seg.AmosCropDS` 預設對三軸隨機翻轉且不交換左右標籤。以 `scripts/m3_flip_ablation.py`（monkeypatch，其餘與 `eval_seg_train.py` 完全相同：2000 iter、bs 4、vitb_100k、3 個種子，輸出 `_runs/m3_flip/`）重跑 flip=False：

| 模式 | flip=True（既有報告） | flip=False | 差 |
|---|---|---|---|
| 凍結 mean Dice（3 種子） | 0.8401±0.0061（0.8325/0.8474/0.8406） | **0.8765±0.0015**（0.8766/0.8783/0.8747） | **+0.036** |
| 微調 mean Dice | 0.8728±0.0024 | **0.8948±0.0023** | **+0.022** |
逐器官（凍結 flip=True→False）：脾 0.879→0.912、右腎 0.872→0.904、左腎 0.890→0.919、肝 0.926→0.943、胰 0.633→0.705。逐種子完全不重疊。
解讀：已報告的 AMOS22 Dice 被翻轉增強**低估**約 0.02–0.04，且不只左右腎——脾、肝、胰也升，因為翻轉產生不真實解剖（肝在左側）並稀釋訓練。預訓練 vs 隨機的相對結論不變（隨機組也用 flip=True，差距 +0.36～+0.51 遠大於此效應），但**絕對數字與 M3 比較基準應採用 flip=False**；若要把 0.840／0.873 當作論文數字，建議改報 0.877／0.895。

## 6. 風險與未解問題
1. 病灶吸收的共享葉缺陷（已修）暴露出一般性風險：任何讓多個群組共享葉的設計都會讓網路免於分辨它們。現在以測試強制群組互斥；新增資料集映射時必須過 `test_groups_are_mutually_exclusive`。
2. 左右判定：AMOS／TS 已通過質心檢查；其他資料集（AbdomenAtlas、Merlin Plus、CADS、PanTS、VerSe、CancerVerse）建表後必須跑 `scripts/m3_lr_check.py`。尤其 Merlin Plus 全為 LAI，PLAN 說的「翻 z / 翻 x+z」是否仍需要（若兩邊 affine 都可信，affine 重排已足夠）必須用 `verify_alignment` 與 lr_check 實測決定。
3. 偽標註（TS、AbdomenAtlas、CADS、Merlin Plus 器官）品質未知；需「人工 vs 偽標註」消融。CADS 是模型偽標註，自帶 9 個 part 各自的 index，已合成單一體積但各 part 重疊處的 compose 優先序未驗證。
4. hybrid 的 CNN 路徑本身就能做不錯的分割（隨機初始化 0.61），預訓練的收益被稀釋；要判斷 ViT 預訓練的價值，應同時報告 unetr／linear 頭與凍結結果。
5. 142 通道的 `[B,K,D,H,W]` 群組機率在 K=117 時顯存吃緊（27 GB/bs 4）；若加入 AbdomenAtlas 的全部群組並擴大 bs，可能需要先降到 1/2 解析度算損失或改成逐樣本計算。
6. 跨資料集重複影像（AMOS 同時在 AbdomenAtlas／CADS／FLARE／Merlin 衍生資料）造成 val 洩漏的風險仍未處理；`m3_seg_train.py` 只比對 uid。
7. 評估集尚未固定（PLAN §7）：此 sanity 僅用 AMOS val 前 10 例與 TS val 前 10 例。
8. 欠訓練：2,600 iter 對 117 類太少；正式訓練需 ≥數萬 iter，且需要稀有類取樣策略的實測（目前群組均勻取樣中心點，肋骨/椎體等細小類是否足夠未知）。

## 7. 重現指令（taipei1；`_runs/m3_*`）
```bash
cd /mnt/shared/p01/Tony/foundation_model; export PYTHONPATH=$PWD:$PWD/_pylib
# 類別名稱 dump（CPU）：python scripts/m3_dump_native_labels.py --out _runs/m3_labels [--only ts_v2,abdomenatlas_masks,...]
# 建表（CPU 作業）：sbatch --export=ALL,CMD='$PY scripts/m3_make_tables.py --amos-table _runs/eval_amos_seg/masks/amos_table.csv --out-dir _runs/m3_seg/tables --ts-train 120 --ts-val 12' slurm/m3_cpu.sbatch
# 左右檢查：$PY scripts/m3_lr_check.py --table _runs/m3_seg/tables/seg_train.csv --n 10 --out _runs/m3_seg/lr_check.json
# sanity（各 1 GPU）：sbatch --export=ALL,ENC_NAME=vitb_100k,ITERS=2600 slurm/m3_seg.sbatch；sbatch --export=ALL,ENC_NAME=random0,ENC_SPEC=random:0,ITERS=2600 slurm/m3_seg.sbatch
# 翻轉消融：sbatch --export=ALL,RUN=frozen:0 slurm/m3_flip.sbatch（mode:seed）
```
`m3_seg.sbatch` 的輸出目錄固定為 `_runs/m3_seg`（重跑會覆蓋同名結果，先複製）。

## 8. 下一步建議
1. 用 `m3_lr_check` 與 `verify_alignment` 為 AbdomenAtlas／CADS／Merlin Plus／PanTS／CancerVerse 建表並檢查左右與對齊，再補 `merlinplus_tumor`、RadGenome、ReXGroundingCT、LNDb、ULS23 的名稱。
2. 拉長訓練（≥2 萬 iter、多 GPU DDP）並做消融：linear／unetr／hybrid、patch 16／8、人工 vs 偽標註權重；小結構指標（肺結節、肋骨、小血管）。
3. 把前景點預先存成 sidecar 以消除取樣開銷；視顯存改群組損失的計算方式。
4. 固定評估集與 heldout_uids（含跨資料集重複影像）。
5. 既有 AMOS 探針重跑採 flip=False 作為新基準，並更新 `docs/downstream_eval.md` 的數字（需使用者同意，未動既有檔）。
