# CT Foundation Model 訓練規劃（v0，2026-12-08）

範圍：`code/foundation model` 專案。目標是一個通用 CT foundation model，能做 segmentation、detection、report generation。
本專案免 5 mm 規則（薄切資料與其 mask 可用）；產物不得帶回其他專案（CT-RATE 分類、Merlin 14 類等仍照 5 mm 規則）。

## 0. 已定案的決策（2026-12-08 使用者確認）

| 項目 | 決定 |
|---|---|
| 主架構 | 共用 3D 編碼器 + 多任務解碼頭（分割解碼器、偵測頭、報告生成用 projector 接 LLM） |
| 第一個里程碑 | 資料層 + 自監督預訓練（資料還在下載，這步不必等下載完） |
| 框架與位置 | PyTorch + MONAI，程式放在 `code/foundation model/`，多 GPU 用 torchrun/DDP，Slurm 提交到 taipei1 |

## 1. 運算與時程限制

- 主要資源：taipei1（Slurm partition p01，15 節點 × 8 H100，登入節點無 GPU）。資料與訓練都在 `/mnt/shared/p01/Tony/`。
- **taipei1 資料在 2027-01-06 20:00 清空**，距今約 4 週。所有要保留的東西（程式、權重、處理後的索引）必須在此之前備份出去；原始公開資料可重新下載，但訓練好的權重不行。
- 程式在 Mac 寫、用 git 管理（直接 commit 到 main，只 stage 明確路徑），執行在 taipei1。
- GPU 使用原則：先用 1 張 GPU 做 benchmark，記錄 `nvidia-smi` 使用率與每秒樣本數，使用率 ≥70% 才擴大。資料載入通常才是瓶頸，不是算力。
- 頻寬與 I/O：Lustre 共用檔案系統，大量小檔會很慢；訓練資料要先轉成少量大檔的快取格式（見 §3）。
- 時程估計（待 benchmark 後修正）：
  - 第 1 週：資料層（索引、前處理、快取）。
  - 第 2 週：預訓練 smoke test 與 scaling。
  - 第 2–3 週：正式預訓練（約 3–5 天）。
  - 第 3–4 週：分割頭微調與評估，偵測頭與報告生成視剩餘時間。
  - 最後 3 天：權重與結果備份。

## 2. 資料盤點（taipei1 上的位置與用途）

用途欄：SSL = 自監督預訓練；SEG = 分割監督；DET = 偵測；RPT = 報告／VQA。

| 資料集 | 規模 | 用途 | 狀態（2026-12-08） | 備註 |
|---|---|---|---|---|
| CT-RATE | 約 25.7k 胸部 CT + 報告 | SSL、RPT | 已有（5 mm 版 vol5_5mm） | 薄切原檔不在 taipei1；ReXGroundingCT／RadGenome 的 mask 對的是薄切格點，見 §3.3 |
| Merlin | 約 20.4k（5 mm npz 與薄切 nii.gz 兩份） | SSL、RPT | 已有 | 薄切在 `/mnt/home/tony.tu/Tony/merlin_m4/raw`；test_locked 不可用 |
| Merlin Plus | 腫瘤 mask 1,199 個（886 例）、44 類器官偽標註 | SEG | 已完成 | mask 與薄切 CT 差 z 翻轉（LAI vs LAS），與 5 mm npz 差 x、z 翻轉 |
| AbdomenAtlas 3.0 Mini | 9,262 CT + mask + 報告 | SEG、RPT | 已完成 | 中繼 CSV 的 spacing 欄有 489 例軸序錯誤 |
| DeepTumorVQA 2.0 | 438K QA，影像 ID 全對 AbdomenAtlas | RPT（VQA） | 已完成 | train 與 val_pool 有 230 個 CT 重疊，與 benchmark 有 68 個重疊 |
| CADS | 14 子集，約 253 GB，167 類偽標註 | SEG | 已完成 | 偽標註 |
| CancerVerse | 24,422 CT，12,529 個非空人工腫瘤標註（9,639 個 CT）、13 器官 | SEG、SSL | 下載中（48%） | 至少 618 例軸向置換（z 不在 axis 2）；CC BY-NC-ND |
| FLARE Task4-CT-FM | 約 10k CT | SSL | 下載中（71%） | 訓練時不得使用公開標註，只能用 raw images |
| FLARE PancancerCTSeg | 17k+ 標註癌症 CT | SEG | 下載中（27%） | 公開驗證集不得用於訓練；各子集授權不同 |
| FLARE Task2-LaptopSeg | 2,050 CT（2,000 偽標註） | SEG | 未開始 | |
| INSPECT | 23,248 CTPA + impression + 標籤 | SSL、RPT | 下載中（33%） | DUA：禁止散布與衍生，釋出權重前需確認 |
| BIMCV-R | 約 8k 胸部 CT + 機器翻譯報告 | SSL、RPT | 已下載，檢查中 | 僅限學術；需向作者申請核准 |
| RadGenome-ChestCT | 在 CT-RATE 上的 197 區域 mask + 定位報告 | SEG、RPT | 已完成 | mask header 是占位值（1×1×1、單位矩陣） |
| ReXGroundingCT | 在 CT-RATE 上的人工 finding mask | SEG、DET | 已完成 | 需翻 X、Y，並面內縮放與 Z 合併 |
| TotalSegmentator v1/v2、KiTS、MSD(CT)、AMOS22、CHAOS、ULS23、LUMOS、LNDb、RibFrac、VerSe、CTSpine1K、HaN-Seg、Seg-CQ500 | 各 40–2,000 例 | SEG | 已完成 | 在 `public_ct/` |
| PANORAMA、LUNA16 | 進行中 | SEG、DET | 下載中 | |
| PanTS | ImageTr 已完成，標註 98% | SEG | 下載中 | CC BY-NC-ND |
| DLCS、RAD-ChestCT、AMOS-MM、FLARE26-MLLM-3D、RAOS | — | DET／RPT／SEG | 等核准或配額 | 到手再加入 |
| STOIC、RSNA-PE／ICH、PreCT-160K、DeepLesion、TCIA 後段 | — | SSL／DET | 暫停 | 視主要下載完成後的時間再決定 |

## 3. 資料層設計（Milestone M0–M1）

### 3.1 統一索引（manifest）

每個影像一列，存成 parquet，放 `/mnt/shared/p01/Tony/fm_index/`。

| 欄位 | 說明 |
|---|---|
| `uid` | `<dataset>/<case_id>`，全域唯一 |
| `dataset`, `case_id`, `patient_id` | 切分時以 patient 為單位，避免洩漏 |
| `img_path` | 原始影像路徑 |
| `shape`, `spacing`, `axcodes` | 一律由 NIfTI header／affine 算出，不信任外部中繼資料 |
| `z_axis` | 由 axcodes 判斷 S/I 軸在陣列的哪個 axis，不假設 axis 2、不用 `pixdim[3]` |
| `modality_region` | 胸／腹／全身／頭頸／脊椎 |
| `label_sources` | 該影像有哪些標註（路徑與類型：人工／偽標註） |
| `report` | 報告或 impression 的路徑（若有） |
| `license_flags` | NC／ND／DUA／no-public-annotation 等限制旗標 |
| `split` | train / val / test_locked，沿用資料集官方切分；沒有時以 patient 雜湊決定 |
| `qc` | QC 結果（HU 範圍是否合理、方向、是否可讀、是否空） |

### 3.2 前處理與快取

- 方向：統一 reorient 到 RAS（`nib.as_closest_canonical`），再取 z 軸。
- 強度：確認每個資料集是否已是 HU（看 min/max/median、rescale slope/intercept）；CT-RATE v1 與修正版 HU 的差異要用同一標準處理。
- 重採樣：預設目標 spacing 1.5×1.5×1.5 mm 等向（待 benchmark 與記憶體預算確認；備案 1.0 / 2.0 mm）。大於 3 mm 的厚切影像只在 z 方向插值，並在索引記錄原始厚度，訓練時可依厚度加權。
- 快取格式：每個影像一個壓縮 `.npy`／zarr chunk（blosc 或 zstd），按資料集分 shard，避免數百萬小檔。訓練只讀快取，不讀原始 nii.gz。
- 預估快取量：約 100k 影像 × 平均 100–200 MB（壓縮後）等級，需要 benchmark 後定案；若太大則降到 2 mm 或只快取子集。

### 3.3 已知陷阱（必須在前處理中處理並寫單元測試）

1. **軸向置換**：CancerVerse 至少約 618 例（例如 CV_00005427、CV_00007587）陣列軸與 axcodes 不一致；標註與 CT 同樣置換。
2. **AbdomenAtlas 中繼 CSV** 的 spacing 欄有 489 例軸序錯誤，改由 header 取。KiTS 同理。
3. **Merlin Plus mask**：對薄切 CT 要翻 z；對 5 mm npz 要翻 x 與 z，再把 z 降採樣到 5 mm（用 any，保留小腫瘤）。
4. **ReXGroundingCT／RadGenome mask**：header 是占位值，格點是原始薄切格點；對 5 mm 版要翻 X、Y，面內 2×2 binning，Z 向合併（any 或平均，不可 nearest）。最穩的做法是用原始 CT-RATE NIfTI 的 affine 套到 mask；taipei1 沒有薄切原檔，覆蓋率有限（原 train 1,078／2,992）。
5. **VerSe** 有矢狀面體積；LNDb、LUNA 的標註是點或結節座標，要轉成統一格式。
6. **mask 值域**：多數為 0/1，但有例外（例如 Merlin Plus 的 gallbladder 出現 0/1/2），載入時要檢查並正規化。
7. **多標籤堆疊**：ReXGroundingCT 是 (F,H,W,D) 的多通道，F 對應 findings 文字。
8. **BIMCV-R（實測 2026-12-08）**：8,069 個 CT 全部可讀，但
   - 約 19%（LSP 1,312、PSR 244）的 affine 把陣列第 2 軸標成 S、第 3 軸標成 P／R，疑似 affine 被置換而影像實為軸向；此時用 axcodes 判 z 會抓到平面 spacing。另有 948 例（11.7%）第 3 軸 zoom >20 mm（如 22、217、460 mm），z 厚度無效。這類影像需要額外的方向驗證（例如以肺／心臟位置判斷頭腳方向與切片順序），驗證前不可直接用 axcodes。
   - HU 需要套用 `scl_inter`（-1024、-8192、0 三種）；用忽略 scl 的工具讀 raw int16 會差 1024 或 8192。nibabel `get_fdata` 會自動套用。padding 值有 -2048、-3024、-8192，需裁切。
   - 平面大小 512²（7,439 例）、768²（267 例）、1024²（35 例）；切片數 97–3,167。
   - 報告配對：BIMCV-R.csv 只有 7,518 筆；meta_1.zip 的 curated_ct_report_path_En.csv 有全部 8,069 筆報告，應以後者為準。meta 的 `path` 欄是作者伺服器路徑，不可用。切分以 PatientID 分組（同一檢查有多個 run／acq）。
9. **INSPECT（實測 2026-12-08）**：厚度以 NIfTI affine 的實際 z 間距為準，不要用 series_metadata 的 SliceThickness（一致率僅 16/20）；部分檔以 -3024／-2048 填充，int16 檔有極端值需 clip；12 張影像沒有自己的標籤（labels 檔以相鄰 id 的整列重複代替），須排除。

### 3.4 切分與洩漏防護

- 以 patient 為單位切分；沿用官方 train/val/test 切分。
- **Merlin test_locked、CT-RATE 測試集、各挑戰的隱藏 test 一律不碰。**
- FLARE Task4-CT-FM：預訓練只用 raw images，不載入任何公開標註。
- FLARE PancancerCTSeg：公開驗證集不得用於訓練。
- DeepTumorVQA：train 與 val_pool／benchmark 有 CT 重疊，評估用 benchmark 時必須先從訓練集中剔除這些 CT。
- Merlin Plus 的 235 個 test_locked 腫瘤 mask 對應的 CT 不可用。
- 評估集（每個任務至少一個）先固定下來，再開始訓練，並在索引中標記。

## 4. 模型設計（Milestone M2–M5）

### 4.1 編碼器

- 候選 A：3D ViT（patch 16³ 或 (8,16,16)）+ 相對位置編碼，適合 MAE 預訓練與接 LLM。
- 候選 B：3D ResEnc U-Net 風格編碼器（nnU-Net ResEnc），分割最強，但接 LLM 較不自然。
- 建議：以 A 為主（foundation model 與報告生成需要 token 序列），同時保留多尺度特徵輸出給分割解碼器（類 UNETR／SwinUNETR 的 skip）。先在小規模做 A／B 的 1 GPU 對照（相同 FLOPs 下的預訓練重建損失與 1 個分割下游的 Dice），再決定。
- 規模：先 ViT-B（約 90M 參數）驗證流程，確認 GPU 使用率與資料吞吐後再看是否放大到 ViT-L。
- 輸入 patch：預設 128³ voxel（1.5 mm → 192 mm 視野），可調。

### 4.2 自監督預訓練（M2）

- 方法：masked autoencoder（遮罩比例 75%，重建 HU 正規化後的體素）為主；視資源加對比／蒸餾目標（類 DINO 的 global-local crop）。
- 資料：CT-RATE、Merlin、INSPECT、BIMCV-R、CancerVerse、FLARE Task4-CT-FM、AbdomenAtlas、CADS／TotalSegmentator 等的影像；按資料集做溫度取樣，避免單一資料集（如 CancerVerse）主導。
- 不使用任何有標註限制的資料違反其條款（見 §6）。
- 驗收：重建損失收斂；固定 3 個下游任務的 linear-probe／小量微調分數高於隨機初始化。

### 4.3 分割頭（M3）

- 解碼器：多尺度 skip，輸出頭為文字／類別提示條件或固定類別集合；先用固定的統一類別表（TotalSegmentator 117 類 + 腫瘤類）。
- 標註整合：把各資料集的類別映射到統一類別表（mapping 檔放 `configs/label_map/`），對沒標註的類別用 partial label 損失（只對有標註的類別算損失）。
- 偽標註（CADS、Merlin Plus 器官、AbdomenAtlas）權重低於人工標註；記錄 label 來源以便消融。
- 評估：TotalSegmentator 官方測試、KiTS、MSD、AbdomenAtlas 內部 val、CancerVerse 腫瘤 val；固定 split。

### 4.4 偵測頭（M4）

- 資料：DLCS（3D 框，等核准）、LUNA16／LUNA25、ReXGroundingCT、由分割 mask 產生的連通域框（腫瘤）。
- 做法：由分割結果產生候選＋輕量框迴歸頭，或 DETR 式 3D query 頭；先用「mask → 連通域框」做最小可行版本。

### 4.5 報告生成（M5）

- 影像編碼器凍結或低學習率，經 projector（Q-Former 或 MLP）接 LLM（候選：Qwen3 系列，LoRA 微調）。
- 資料：CT-RATE、Merlin、AbdomenAtlas 報告、INSPECT impression、BIMCV-R（機器翻譯）、DeepTumorVQA、RadGenome 定位報告。
- 訓練階段：(1) 影像–文字對齊（projector 預訓練），(2) 報告／VQA 指令微調。
- 評估：臨床效能指標（有標籤的疾病 F1）優先於純 n-gram 指標；測試集用 CT-RATE 官方 valid 之外未見的資料。

## 5. 程式結構

```
code/foundation model/
  PLAN_foundation_model.md
  public_ct_datasets.md            # 資料集調查總表
  configs/
    data/        # 各資料集的設定與 label_map
    model/       # 編碼器、解碼頭設定
    train/       # 預訓練、分割、偵測、報告設定
  fm/
    data/        # manifest 產生、前處理、快取寫入、Dataset/DataLoader
    models/      # encoder、decoder、heads、projector
    ssl/         # MAE（及後續 DINO）
    seg/ det/ rpt/
    utils/       # 分散式、log、checkpoint
  scripts/       # 建索引、建快取、驗證腳本（可獨立執行）
  slurm/         # sbatch 模板
  tests/         # 軸向、HU、mask 對齊、洩漏檢查等單元測試
```

## 6. 授權與合規

| 類型 | 資料集 | 影響 |
|---|---|---|
| CC BY-NC／NC-SA | AbdomenAtlas、PanTS（NC-ND）、FLARE 各集、KiTS、ULS23、CT-RATE、BIMCV-R 等 | 研究可用，不得商用；權重釋出前逐一確認 |
| CC BY-NC-ND | CancerVerse、Merlin Plus、DLCS、PanTS | 「禁止衍生」對模型訓練與權重釋出是灰色地帶；內部研究使用，釋出前確認或聯絡授權方 |
| DUA | INSPECT（禁止散布與衍生，違規須刪除所有副本）、Merlin（個人非商業研究） | 最嚴；釋出權重前一定要確認；不得分享資料 |
| 使用限制 | FLARE Task4：預訓練不得用公開標註；PancancerCTSeg 驗證集不得訓練 | 在資料層用旗標強制 |

- 在 manifest 以 `license_flags` 記錄，訓練設定檔中明確列出使用了哪些資料集，輸出權重時一併產生「資料來源與授權」清單。
- 每個資料集使用前讀其 README 與 DUA 原文；釋出任何權重或衍生資料前，先和使用者確認。

## 7. 里程碑與驗收

| 里程碑 | 內容 | 驗收標準 |
|---|---|---|
| M0 | manifest 產生器 + QC（header、軸向、HU） | 所有已下載資料集在索引中，QC 失敗清單可追蹤；軸向／對齊單元測試通過 |
| M1 | 前處理與快取管線（含 benchmark） | 1 GPU 資料載入吞吐達標（GPU 使用率 ≥70%）；快取量估算確認 |
| M2（**2026-12-09 完成**） | MAE 預訓練（1 GPU smoke → 多 GPU → 正式） | 重建損失收斂；checkpoint 可續訓；下游小測試優於隨機初始化。結果：vitb_100k val loss 0.010324；AMOS22 Dice 0.840／0.873（frozen／ft）、CT-RATE 18 疾病 AUC 0.815，皆優於隨機（`docs/downstream_eval.md` §9） |
| M3 | 分割頭 + 多資料集 partial label 訓練 | 在固定評估集上 Dice 達到公開基線的合理比例；有消融（預訓練與否、偽標註權重）；另需：充分訓練的從零訓練基準、公開強基線（TotalSegmentator／nnU-Net、CT-CLIP）比較 |
| M4 | 偵測頭 | 最小可行版本在 LUNA／ReXGroundingCT 上有可量測的召回 |
| M5 | 報告生成 | 疾病 F1 可量測，與既有基線比較 |
| 備份 | 2027-01-03 前 | 程式、權重、索引、結果備份到 taipei1 以外 |

## 8. 風險與待決事項

1. **I/O 與快取量**：快取格式與目標 spacing 需先 benchmark；若總量過大，降解析度或只快取子集。
2. **時間**：4 週內要同時完成預訓練與下游，優先 M0–M3，M4–M5 視進度。
3. **偽標註品質**：CADS、AbdomenAtlas、Merlin 器官 mask 為模型產生，需以人工標註集評估是否帶來雜訊。
4. **授權**：ND 與 DUA 資料釋出權重的風險（見 §6）。
5. **資料未到齊**：DLCS、AMOS-MM、RAD-ChestCT、FLARE26-MLLM-3D 等等核准；管線需能增量加入新資料集。
6. **CT-RATE 薄切缺失**：影響 ReXGroundingCT／RadGenome mask 的對齊與覆蓋率；是否補抓薄切原檔待決。

待使用者決定：
- 目標 spacing（建議 1.5 mm 等向）與 patch 大小（建議 128³）。
- 編碼器 A（ViT）與 B（ResEnc）是否要先做對照，還是直接定 A。
- LLM 選型與參數規模（M5 前決定即可）。
- 是否補抓 CT-RATE 薄切原檔（為了 ReXGroundingCT／RadGenome 對齊）。
- 預訓練是否納入尚在下載的大型資料集（CancerVerse、INSPECT），還是先用已完成的資料開始。
