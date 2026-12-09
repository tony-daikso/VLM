# 預訓練下游驗證（M2 驗收：預訓練編碼器 vs 隨機初始化）

建立日期 2026-12-09。目的：驗證預訓練編碼器的下游表現優於同架構隨機初始化。階段 A 用先導編碼器 `pilot_vitb_20k` 把流程跑通；**階段 B（正式 `vitb_100k`，100k 步，final val loss 0.010324）已完成，結果見 §9**（原始報告：`eval_report_vitb_100k.md`、`eval_ctrate_report_vitb_100k.md`）。
所有評估只用 train／val（沿用 manifest 的 split，以 patient 為單位）；**test、test_locked 未載入**（`inspect_data.py` 只回傳 train/val 並 assert 無 patient 洩漏；AMOS 只取有標註的 Tr/Va）。

## 1. 任務與選擇原因

| 任務 | 資料 | 原因 |
|---|---|---|
| 分類探針 | INSPECT `pe_positive`（CTPA，肺栓塞）；DUA / ND / NC | 使用者指定優先；`.fmc` 快取已有 7,371／8,629，足夠；官方切分 train／valid |
| 分割探針 | AMOS22（CT 300 例人工標註）：脾、右腎、左腎、肝、胰 | 人工標註、單檔多類、zip 隨機存取容易；官方 Tr 200→train、Va 100→val（Ts 隱藏標註→test_locked，不用）。TotalSegmentator 為每類一檔（117 檔／例）、AbdomenAtlas 在 tar.gz 內需串流，工程量大，留待階段 B 之後 |

快取覆蓋（taipei1 `fm_cache`）：INSPECT manifest 8,629 → train/val 7,377 → 排除 orient_flag≠ok 7、z 切片 <64（定位片）5 → **train 6,955（陽性 1,080，6,232 patients）、val 410（陽性 60，359 patients）**，快取皆存在（test 1,252 不碰）。AMOS22 CT 300 例快取皆存在，標註轉換 300/300 成功且形狀與影像快取一致（train 200／val 100）。
已知排除項（任務書所列 8 張缺檔、12 筆缺標籤、6 檔 z 退化、17 定位片）：缺檔不在 manifest／快取，12 筆缺標籤已在 adapter 排除，z 退化為 orient_flag=z_invalid，定位片以 z<64 切片濾除；重複標籤另以 `drop_duplicates(case_id)`。

## 2. 方法

### 2.1 INSPECT 線性探針（凍結編碼器）
- 整個 .fmc（1.5 mm RAS）以 128³ tile（stride 128，邊緣補空氣；前景比例 <5% 的 tile 丟掉，最多 48 個）掃描，編碼器為預訓練同一個（128³、patch 16、sincos pos）。強度正規化同預訓練（clip [-1000,1000] HU → [-1,1]）。
- 每 tile 取 L6／L9／L12（最後 LayerNorm 後）的 token 平均，跨 tile 取 mean 與 max → 每層 1,536 維；主結果用 L12 mean+max（1,536 維）。
- 探針：標準化 + L2 logistic regression（class_weight=balanced；C 在訓練子集內 3 折 CV 從 {1e-4…1} 選，不看 val）。
- 訓練樣本數 3 級：1,000／3,000／全量 6,955（以 patient 為單位抽子集）。種子 s=0,1,2：預訓練用子集種子 s；隨機初始化用「第 s 個隨機編碼器（random:s）+ 同一子集種子」配對。全量時子集固定，預訓練三個種子結果相同（sd=0 是確定性，不是 3 個獨立樣本）。
- 一個 pass 同時餵 4 個編碼器（預訓練 + rand0/1/2），資料只讀一次；特徵存 `feat_<name>.npz`，隨機初始化特徵可跨預訓練版本重用。
- 未做微調版（可選項，階段 B 視需要補）。

### 2.2 AMOS22 分割探針
- 解碼頭：UNETR 式（z3/z6/z9/z12 四個中間層特徵，ConvTranspose 逐級 ×2 上採樣到 128³，與全解析度 3×3×3 stem 相加；約數百萬參數），5 器官 + 背景。
- 模式：`frozen`（編碼器凍結且保持 eval，只訓練解碼頭）與 `ft`（編碼器 lr = 0.1×解碼頭 lr）。2,000 iter、batch 4、128³ crop（67% 以器官體素為中心）、AdamW lr 1e-3、cosine、bf16、CE+soft Dice。
- 標註 → RAS → 最近鄰重採樣到 1.5 mm，與影像快取同格點（`label_to_cache_grid`，單元測試對齊軸向翻轉與形狀）。
- 評估：val 100 例整個體積滑動視窗（128³、重疊 50%、softmax 平均），每例每器官 Dice，再平均（該器官 GT 與預測皆缺席者略過）。
- 種子 0,1,2：預訓練用 3 個種子（解碼頭初始化與 crop 取樣）；隨機初始化用 random:s 編碼器 + 種子 s。
- 注意：解碼頭的全解析度 stem 直接看輸入影像，因此「隨機初始化 frozen」不是零資訊基線（它仍能學到簡單的強度分割，例如肝）。

## 3. 資源記錄（1 GPU benchmark，規則：使用率 ≥70% 才擴大）

| 項目 | 結果 |
|---|---|
| 特徵抽取 benchmark（1,000 體積、4 個編碼器同遍，job 2469） | 14.6 體積/s、**595 tile-encode/s**（≈149 tile/s/編碼器）；迴圈內 GPU busy 92%、data wait 7.7%；nvidia-smi 取樣平均 63.5%（含 20 s 啟動，p90 71%）。全量正式跑（job 2471，7,365 體積／75,273 tile）：606 tile-encode/s、busy 93.8%、**nvidia-smi 平均 67.6%（中位 69%、p90 72%）**，8.3 分鐘 |
| 分割 benchmark（job 2470，300 iter） | frozen 38.2 samples/s、ft 35.1 samples/s；nvidia-smi 平均 73%（中位 92%）；data wait 6–7% |
| 分割正式（2,000 iter） | 41 samples/s（≈10 iter/s）、data wait 4.4%；nvidia-smi 平均 72–83%（中位 92%，含 val 滑窗與啟動） |

結論：兩者 GPU 都接近飽和（>=70%）且 data wait <8%，維持單卡作業；每個作業 1 GPU，同時在飛 GPU ≤4（4 個作業並行，無多卡 DDP）。節點為 cnode2-003（與預訓練 2464 在不同節點）。

GPU 小時（階段 A，h100×1h；含 benchmark）：benchmark 3 個作業約 0.05；特徵抽取 0.14；分割 9 個作業約 1.06（pilot frozen 0.25、pilot ft 0.27、隨機 frozen×3、隨機 ft×3 各約 0.09）；**合計約 1.25 GPU 小時**。線性探針為 CPU 作業（16 核約 4.5 分鐘）。

## 4. 階段 A 結果（編碼器：pilot_vitb_20k）

編碼器 checkpoint：`/mnt/shared/p01/Tony/foundation_model/_runs/pilot_vitb_20k/encoder_final.pt`（ViT-B、MAE 20k 步、final val loss 0.01457）。對照：同架構 `random:0/1/2`。

### 4.1 INSPECT pe_positive 線性探針（val AUC；train 6,955／val 410，val 陽性 60）

| 訓練樣本數 | 訓練陽性 | 預訓練 AUC（mean±sd，3 種子） | 隨機初始化 AUC | 差 | 預訓練逐種子 |
|---|---|---|---|---|---|
| 1,000 | 162 | 0.565±0.028 | 0.507±0.014 | +0.058 | 0.575, 0.526, 0.593 |
| 3,000 | 482 | 0.579±0.016 | 0.496±0.010 | +0.083 | 0.569, 0.566, 0.602 |
| 6,955（全量） | 1,080 | 0.619±0.000（確定性） | 0.512±0.016 | +0.108 | 0.619 |

層／特徵消融（全量、mean±sd）：L12 mean+max 0.619 vs 隨機 0.512；L12 mean 0.602 vs 0.519；L9 0.602 vs 0.524；L6 0.614 vs 0.499；L6+L9+L12 串接 0.605 vs 0.543。

判讀：預訓練增益隨標籤量增加（+0.06 → +0.08 → +0.11），隨機初始化全程接近 0.5（隨機水準），方向符合 M2 驗收；**但絕對值低（0.62）**：肺栓塞是小的局部病灶，MAE 預訓練特徵經 tile 平均後凍結線性讀出，訊號弱，這是已知的 MAE linear probe 弱點，不代表編碼器無用（分割探針顯示它保有強空間資訊）。單次 AUC 的 bootstrap 95% CI 寬度約 0.16（val 僅 60 個陽性），所以 1k 與 3k 之間的差異在雜訊內；預訓練 vs 隨機的差（≥0.06）在 3 個種子上方向一致，但仍應以階段 B 的 vitb_100k 與微調版確認。

### 4.2 AMOS22 分割探針（val 100 例 Dice；train 200 例；3 種子）

| 模式 | 編碼器 | mean Dice（mean±sd） | 脾 | 右腎 | 左腎 | 肝 | 胰 | 逐種子 |
|---|---|---|---|---|---|---|---|---|
| frozen | **預訓練 pilot** | **0.773±0.011** | 0.809 | 0.788 | 0.802 | 0.898 | 0.566 | 0.763, 0.766, 0.788 |
| frozen | 隨機初始化 | 0.259±0.091 | 0.150 | 0.297 | 0.134 | 0.717 | 0.000 | 0.195, 0.195, 0.388 |
| ft（enc lr 0.1×） | **預訓練 pilot** | **0.812±0.006** | 0.843 | 0.859 | 0.847 | 0.914 | 0.597 | 0.807, 0.808, 0.820 |
| ft | 隨機初始化 | 0.449±0.009 | 0.493 | 0.469 | 0.442 | 0.842 | 0.000 | 0.440, 0.446, 0.461 |

判讀：預訓練在 frozen（+0.51）與 ft（+0.36）兩種模式都遠勝隨機初始化，逐種子無重疊；胰臟最難（0.57–0.60，隨機為 0）。2,000 iter 的小預算下隨機初始化 ft 尚未收斂（ft 隨機的胰臟為 0），因此差距部分反映「收斂速度」而非最終上限；階段 B 若要更嚴謹，可加長 iter（例如 8,000）或加一個 from-scratch 長訓練對照。

### 4.3 M2 驗收結論（先導編碼器）
「下游小測試優於隨機初始化」：分割（Dice +0.36～+0.51）與分類（AUC +0.06～+0.11）皆成立；分類絕對值偏低，需用 vitb_100k／微調確認。

## 5. 程式與設定檔

- `fm/eval/`：`encoder_io.py`（載入預訓練／`random:SEED`）、`features.py`（tile 掃描與聚合）、`inspect_data.py`（INSPECT 任務表與排除規則）、`probe.py`（線性探針、子集抽樣、AUC bootstrap）、`seg.py`（UNETR 頭、AMOS dataset、Dice、滑窗、標註格點轉換）
- `scripts/`：`eval_extract_features.py`、`eval_linear_probe.py`、`eval_build_amos_masks.py`、`eval_seg_train.py`、`eval_report.py`、`eval_util_summary.py`、`eval_run_all.sh`（一鍵）
- `slurm/`：`eval_extract.sbatch`、`eval_probe.sbatch`、`eval_masks.sbatch`、`eval_seg.sbatch`
- `configs/eval/downstream.yaml`（設定記錄）；`tests/test_eval_probe.py`、`tests/test_eval_seg.py`（17 項，taipei1 上以 `_pylib` pytest 通過）
- 未修改任何既有檔案；未 git commit。程式以 rsync 同步到 taipei1 `/mnt/shared/p01/Tony/foundation_model/`（該處無 git 工作樹，既有作法如此）。
- 輸出（taipei1）：`_runs/eval_inspect_pe/`（`inspect_table.csv`、`feat_*.npz`、`probe_*.csv/md`、`util_*`）、`_runs/eval_amos_seg/`（`masks/`、`result_*.json`、`dice_*.npy`、`log_*.jsonl`、`util_*`）、`_runs/eval_bench/`（benchmark）、`_runs/eval_report_pilot_vitb_20k.md`。

## 6. 已知限制

1. INSPECT 標籤是 NLP 自報告衍生（pseudo），val 僅 60 個陽性，AUC CI 寬（約 ±0.08）；全量時預訓練三個種子相同（只有隨機初始化有變異）。
2. 分類只做凍結線性探針（mean/max tile 池化），沒有微調版；PE 這類小病灶任務對 MAE 特徵不友善，若要更有說服力的分類驗證可加：CT-RATE 多標籤（5 mm，需另建快取與標籤檔）或微調／attention pooling 探針。
3. 分割只有 5 個大器官、200 訓練例、2,000 iter；隨機初始化 ft 未收斂；解碼頭 stem 使 frozen 隨機基線不是零基線。未做 TotalSegmentator／AbdomenAtlas。
4. 授權：INSPECT 為 DUA（禁止散布與衍生），此處僅作內部驗證；**結果、特徵檔與任何由其訓練的權重若要公開，需先確認授權**（INSPECT 的 `feat_*.npz` 為衍生資料，勿外流）。AMOS22 為 CC BY-SA 4.0。預訓練資料池包含 amos22／inspect 的 train 影像（無標註、不含 val／test），無標註洩漏。
5. 先導編碼器僅 20k 步；數值只代表流程通過。

## 7. 階段 B：一鍵用 vitb_100k 重跑

vitb_100k 完成後（`_runs/vitb_100k/encoder_final.pt`），在 taipei1 登入節點：

```bash
ssh taipei1
bash --login
cd /mnt/shared/p01/Tony/foundation_model
bash scripts/eval_run_all.sh /mnt/shared/p01/Tony/foundation_model/_runs/vitb_100k/encoder_final.pt vitb_100k
# 完成後彙整（結果同時寫入 _runs/eval_inspect_pe/probe_vitb_100k.csv 與 _runs/eval_amos_seg/result_vitb_100k_*.json）
PYTHONPATH=$PWD:$PWD/_pylib /mnt/shared/p01/Tony/envs/ctft/bin/python scripts/eval_report.py --name vitb_100k
```

腳本行為：提交特徵抽取（只算 vitb_100k；隨機初始化特徵與隨機分割結果已存在則重用）→ 線性探針（afterok 依賴）→ 預訓練 frozen／ft 各 3 種子分割；GPU 同時在飛 ≤4（超過者以 afterany 依賴前面的作業）。可用環境變數：`SEEDS="0 1 2"`、`ITERS=2000`。預估階段 B 約 0.9 GPU 小時（不含重跑隨機對照）。若要同時比較先導與正式，pilot 的結果檔保留不動。

## 8. CT-RATE 18 疾病多標籤線性探針（補充分類任務）

動機：INSPECT 肺栓塞探針絕對 AUC 僅約 0.62（單一小病灶、val 僅 60 陽性），不利於評估 MAE 特徵；改用病灶種類多、標籤量大的 CT-RATE 多標籤作為主要分類驗證（INSPECT 保留）。流程沿用 §2.1：特徵抽取（L12 mean+max，128³ tile）→ 線性探針 → 報告。

### 8.1 切分、標籤與快取覆蓋
- 影像：CT-RATE 5 mm 模擬版（vol5_5mm）的 `.fmc` 快取（1.5 mm RAS）。標籤：`CT-RATE/labels/labels_disease18_v6_traindev.csv`（專案內由報告衍生的 18 疾病 0/1；空白＝uncertain，該疾病在該病例上遮罩，訓練與評估皆略過）。18 類：醫療器材、動脈壁鈣化、心臟肥大、心包膜積液、冠狀動脈鈣化、食道裂孔疝氣、淋巴結腫大、肺氣腫、肺塌陷、肺結節、肺浸潤、肺纖維化後遺症、肋膜積液、馬賽克灌注、支氣管周圍增厚、肺實質化、支氣管擴張、小葉間隔增厚。
- **切分偏離任務書之處（重要）**：taipei1 的 vol5_5mm 只含官方 CT-RATE train（21,484）與專案內切出的 dev（2,384）；**官方 validation 與 test 都不在 taipei1**。因此「val」＝manifest 的 dev（自官方 train 以 patient 為單位切出），不是官方 validation；官方 test 不存在、也未使用。ReXGroundingCT 隱藏 test 病例（401 筆）manifest 已標 test_locked，一律排除。
- manifest ctrate 23,868：train 21,132／val 2,335／test_locked 401；排除 orient_flag≠ok（1，affine_suspect）、快取缺失（0）、無標籤列（0）→ **train 21,131（17,557 patients）、val 2,335（1,951 patients）**，快取皆存在；patient 無洩漏（assert）。val 每疾病陽性 166–1,186（遠多於 INSPECT 的 60）。
- 預訓練池稽核（`ctrate_table_stats.json` 的 pool_audit，以目前 ALL.parquet 的 `select_pool` 計）：val 2,335 張**無一**在 MAE 訓練池；train 21,131 張中 21,061 在訓練池、70 張因 dup_of_heldout 被排除（與 val／held-out 有重複指紋）。注意：訓練池以 train 影像做無標籤 MAE（可接受的無標籤預訓練）；val 影像只在「val 池」，MAE 的固定驗證集（424 體積、依資料集分層，ctrate 約數十張以內）只計 val loss、不更新權重——這是唯一的接觸，風險極低但如實記錄。vitb_100k 若換了池（新資料集）需用 `REBUILD_TABLE=1` 重新稽核。

### 8.2 方法
- 與 §2.1 相同的 L12 mean+max 1,536 維特徵（128³ tile、stride 128、最多 48 tile，前景 <5% 丟棄；CT-RATE 平均約 12 tile／體積）；每疾病一個標準化 + L2 logistic regression（class_weight=balanced；C 於 {1e-4…1} 用訓練子集內 3 折 CV 選，為控制成本 CV 每疾病最多取 4,000 樣本，不看 val；最後用全部有效訓練樣本重擬合）。
- 訓練樣本 1,000／5,000／全量 21,131（以 patient 為單位抽子集）；種子 0,1,2（預訓練：子集種子；隨機初始化：random:s 編碼器 + 同一子集種子）。**全量時子集固定，預訓練三個種子相同，只跑一次（sd=0 是確定性，不是獨立樣本）**；val 固定為同一 2,335 張，故 1k／5k 的 sd 只反映訓練子集與探針差異，不含 val 抽樣變異。
- 指標：18 疾病 val AUC 的 mean（macro），並列逐疾病 AUC。

### 8.3 資源（1 GPU benchmark，規則：使用率 ≥70% 才擴大）
- benchmark（1,000 體積、4 編碼器同遍，job 2506）：12.3 體積/s、604 tile-encode/s，迴圈 GPU busy 93%、data wait 6.8%；nvidia-smi 平均 57.8%（含啟動，僅 102 s 的短作業；p90 73%）。
- 正式（job 2507，23,466 體積、約 28.7 萬 tile、4 編碼器）：12.8 體積/s、1,851 s，nvidia-smi 平均 **69.6%**（中位 70%、p90 74%），**0.514 GPU 小時**。使用率約在門檻，且全程僅 31 分鐘，故維持 1 GPU（未擴大；同時在飛 GPU 1 張 ≤4）。線性探針為 CPU 作業（job 2508，32 核 2.4 分鐘）。合計約 0.55 GPU 小時（含 benchmark 0.03）。

### 8.4 結果（編碼器 pilot_vitb_20k；val 2,335）

| 訓練樣本數 | 預訓練 mean AUC（mean±sd，n 種子） | 隨機初始化 mean AUC | 差 | 預訓練逐種子 | 隨機逐種子 |
|---|---|---|---|---|---|
| 1,000 | 0.750±0.002 (3) | 0.670±0.007 (3) | +0.081 | 0.748, 0.754, 0.749 | 0.661, 0.671, 0.678 |
| 5,000 | 0.781±0.001 (3) | 0.713±0.003 (3) | +0.068 | 0.780, 0.782, 0.780 | 0.708, 0.716, 0.715 |
| 21,131（全量） | 0.797±0.000 (1，確定性) | 0.735±0.001 (3) | +0.063 | 0.797 | 0.733, 0.734, 0.736 |

逐疾病 val AUC（全量；預訓練／隨機／差）：醫療器材 0.847/0.753/+0.094；動脈壁鈣化 0.893/0.814/+0.079；心臟肥大 0.943/0.909/+0.034；心包膜積液 0.793/0.720/+0.073；冠狀動脈鈣化 0.879/0.809/+0.070；食道裂孔疝氣 0.739/0.684/+0.055；淋巴結腫大 0.840/0.780/+0.060；肺氣腫 0.759/0.673/+0.086；肺塌陷 0.729/0.684/+0.045；肺結節 0.630/0.585/+0.045；肺浸潤 0.781/0.712/+0.069；肺纖維化後遺症 0.692/0.627/+0.065；肋膜積液 0.963/0.911/+0.052；馬賽克灌注 0.832/0.786/+0.047；支氣管周圍增厚 0.713/0.662/+0.052；肺實質化 0.795/0.717/+0.078；支氣管擴張 0.700/0.645/+0.055；小葉間隔增厚 0.822/0.752/+0.069。1k、5k 的逐疾病表見 `_runs/eval_ctrate/report_pilot_vitb_20k.md`。

判讀：預訓練在 18 類**全部**、三個樣本等級都高於隨機（差 +0.03～+0.12；平均 +0.06～+0.08），且動態範圍遠大於 INSPECT（0.62）。**隨機初始化基線本身偏高（0.73）**：隨機 ViT 的 patch 嵌入＋tile 平均/最大池化已能抓到強度與器官大小等低階統計（心臟肥大 0.91、肋膜積液 0.91 幾乎不需學到的特徵），所以絕對 AUC 不宜與「從零學特徵」混談，應看「預訓練增益」；增益在低標籤量（1k）最大（+0.081），全量仍有 +0.063；細小病灶類（肺結節 0.63、支氣管周圍增厚 0.71、肺纖維化 0.69）仍偏低，與 MAE 線性探針弱點一致。

**vitb_100k 欄（同一流程、同一 val 2,335；原始數字見 `eval_ctrate_report_vitb_100k.md`）**：

| 訓練樣本數 | 隨機初始化 | 先導 20k | **vitb_100k** | 100k 對隨機 | 100k 對先導 |
|---|---|---|---|---|---|
| 1,000 | 0.670±0.007 (3) | 0.750±0.002 (3) | **0.773±0.002 (3)** | +0.103 | +0.023 |
| 5,000 | 0.713±0.003 (3) | 0.781±0.001 (3) | **0.802±0.001 (3)** | +0.089 | +0.021 |
| 21,131（全量） | 0.735±0.001 (3) | 0.797±0.000 (1，確定性) | **0.815±0.000 (1，確定性)** | +0.080 | +0.018 |

完整逐疾病（含 1k／5k）見 §9.2 與報告檔。

### 8.5 已知限制
1. val 是專案內 dev 切分，不是官方 validation；官方 test 不可得、未使用。標籤為報告衍生（LLM／規則，非人工），含 uncertain 遮罩。
2. 只有凍結線性探針（tile 平均／最大池化），無微調；隨機基線偏高（見上）；val 固定故 sd 不含 val 抽樣變異（可另做 bootstrap）。
3. 先導編碼器僅 20k 步；vitb_100k 以同指令重跑（§8.6）。
4. 預訓練池含 CT-RATE train 影像（無標籤 MAE）；val 影像僅可能經 MAE 固定驗證集（只算 loss）接觸，見 §8.1。
5. C 的 CV 用至多 4,000 樣本（成本折衷）。

### 8.6 程式與一鍵重跑
- 新增檔案：`fm/eval/ctrate_data.py`（任務表、排除規則、池稽核、masked AUC）、`fm/eval/ml_probe.py`（多標籤探針）、`scripts/eval_ctrate_table.py`／`eval_ctrate_extract.py`／`eval_ctrate_probe.py`／`eval_ctrate_report.py`／`eval_run_ctrate.sh`、`slurm/eval_ctrate_extract.sbatch`／`eval_ctrate_probe.sbatch`、`configs/eval/ctrate_cls.yaml`、`tests/test_eval_ctrate.py`（4 項，taipei1 通過）。未修改任何既有檔案（未併入 `eval_run_all.sh`，改為獨立腳本；兩者可各自執行）；未 git commit。
- 輸出（taipei1）：`_runs/eval_ctrate/`（`ctrate_table.csv`、`ctrate_table_stats.json`、`feat_*.npz`、`probe_<name>.csv`、`report_<name>.md`、`util_summary_*.json`、`bench_extract.json`）。隨機初始化特徵（`feat_rand0/1/2.npz`）已存在，重跑時自動重用。
- vitb_100k 一鍵重跑（登入節點；約 0.15 GPU 小時＋CPU 3 分鐘，只抽新編碼器特徵）：

```bash
ssh taipei1
bash --login
cd /mnt/shared/p01/Tony/foundation_model
REBUILD_TABLE=1 bash scripts/eval_run_ctrate.sh /mnt/shared/p01/Tony/foundation_model/_runs/vitb_100k/encoder_final.pt vitb_100k
# 作業完成後
PYTHONPATH=$PWD /mnt/shared/p01/Tony/envs/ctft/bin/python scripts/eval_ctrate_report.py --name vitb_100k | tee _runs/eval_ctrate/report_vitb_100k.md
```


## 9. 階段 B 結果（編碼器：vitb_100k）

編碼器 `_runs/vitb_100k/encoder_final.pt`（ViT-B、MAE 100k 步、final val loss 0.010324）；對照：同架構 `random:0/1/2`、先導 `pilot_vitb_20k`。流程、切分、種子規則與 §2、§8 完全相同。原始報告：`docs/eval_report_vitb_100k.md`（INSPECT、AMOS22）、`docs/eval_ctrate_report_vitb_100k.md`（CT-RATE）。

### 9.1 AMOS22 分割探針（val 100 例 Dice；3 種子）

| 模式 | 隨機初始化 | 先導 20k | **vitb_100k** | 100k 逐種子 |
|---|---|---|---|---|
| frozen | 0.259±0.091 | 0.773±0.011 | **0.840±0.006** | 0.832, 0.841, 0.847 |
| ft（enc lr 0.1×） | 0.449±0.009 | 0.812±0.006 | **0.873±0.002** | 0.870, 0.874, 0.875 |

vitb_100k 逐器官 Dice：

| 模式 | 脾 | 右腎 | 左腎 | 肝 | 胰 |
|---|---|---|---|---|---|
| frozen | 0.879 | 0.872 | 0.890 | 0.926 | 0.633 |
| ft | 0.907 | 0.901 | 0.916 | 0.943 | 0.697 |

判讀：100k 較先導 frozen +0.067、ft +0.061，較隨機 frozen +0.58、ft +0.42；胰臟仍最難（0.63／0.70），較先導（0.57／0.60）進步約 +0.07～+0.10。隨機初始化 ft 在 2,000 iter 下未收斂（胰臟 0），差距部分反映收斂速度而非最終上限（見 §9.4）。

### 9.2 CT-RATE 18 疾病線性探針（val AUC，mean；摘要見 §8.4 的 vitb_100k 欄）

全量（21,131）逐疾病（vitb_100k／先導 20k／隨機；先導與隨機取自 §8.4）：

| 疾病 | vitb_100k | 先導 20k | 隨機 | 100k 對隨機 |
|---|---|---|---|---|
| 醫療器材 | 0.880 | 0.847 | 0.753 | +0.127 |
| 動脈壁鈣化 | 0.908 | 0.893 | 0.814 | +0.094 |
| 心臟肥大 | 0.943 | 0.943 | 0.909 | +0.034 |
| 心包膜積液 | 0.800 | 0.793 | 0.720 | +0.081 |
| 冠狀動脈鈣化 | 0.892 | 0.879 | 0.809 | +0.083 |
| 食道裂孔疝氣 | 0.739 | 0.739 | 0.684 | +0.055 |
| 淋巴結腫大 | 0.850 | 0.840 | 0.780 | +0.070 |
| 肺氣腫 | 0.790 | 0.759 | 0.673 | +0.117 |
| 肺塌陷 | 0.745 | 0.729 | 0.684 | +0.061 |
| 肺結節 | 0.650 | 0.630 | 0.585 | +0.065 |
| 肺浸潤 | 0.825 | 0.781 | 0.712 | +0.112 |
| 肺纖維化後遺症 | 0.705 | 0.692 | 0.627 | +0.078 |
| 肋膜積液 | 0.971 | 0.963 | 0.911 | +0.060 |
| 馬賽克灌注 | 0.836 | 0.832 | 0.786 | +0.050 |
| 支氣管周圍增厚 | 0.735 | 0.713 | 0.662 | +0.073 |
| 肺實質化 | 0.828 | 0.795 | 0.717 | +0.111 |
| 支氣管擴張 | 0.729 | 0.700 | 0.645 | +0.083 |
| 小葉間隔增厚 | 0.847 | 0.822 | 0.752 | +0.094 |

- 對隨機：18 類全部為正，全量增益 +0.034（心臟肥大，隨機基線已高）至 +0.127（醫療器材）；增益較大的還有肺氣腫 +0.117、肺浸潤 +0.112、肺實質化 +0.111。低標籤量（1k）時各類增益更大（例如醫療器材 +0.149、動脈壁鈣化 +0.145、冠狀動脈鈣化 +0.141）。
- **小病灶弱項**：肺結節 0.650、支氣管周圍增厚 0.735、肺纖維化後遺症 0.705（另有食道裂孔疝氣 0.739、支氣管擴張 0.729），絕對 AUC 仍偏低，與 MAE 凍結線性探針對細小局部病灶的已知弱點一致。
- 100k 對先導：幾乎各類皆升（肺浸潤 +0.044、肺實質化 +0.033、肺氣腫 +0.031 最多）；心臟肥大 0.943 與食道裂孔疝氣 0.739 持平。
- 1k、5k 的逐疾病表見 `eval_ctrate_report_vitb_100k.md`。

### 9.3 INSPECT pe_positive 線性探針（val AUC；train 6,955／val 410，陽性 60）

| 訓練樣本數 | 隨機初始化 | 先導 20k | **vitb_100k** |
|---|---|---|---|
| 1,000 | 0.507±0.014 | 0.565±0.028 | **0.565±0.009** |
| 3,000 | 0.496±0.010 | 0.579±0.016 | **0.589±0.029** |
| 6,955（全量） | 0.512±0.016 | 0.619±0.000 | **0.635±0.000** |

- 全量 +0.123（對隨機）；層消融（全量）：L12 mean+max 0.635、L12 mean 0.629、L9 0.617、L6 0.587、串接 0.623（隨機約 0.50–0.54）。
- **單次 AUC 的 bootstrap 95% CI 寬度約 0.160（val 僅 60 個陽性）：1k／3k／全量之間、以及 100k 與先導之間的差異都在雜訊內**；只有「預訓練 vs 隨機」（+0.06～+0.12，隨機約 0.5）方向一致。PE 絕對值低（0.635）。
- 不一致註記：報告檔全量列標「(3)」但逐種子三個值皆 0.635（確定性、非獨立樣本）。

### 9.4 揭露事項

1. **dev 切分**：CT-RATE 的 val 是專案內自官方 train 以 patient 為單位切出的 dev（2,335），不是官方 validation；官方 test 不在 taipei1、未使用。結果不可與官方 validation／test 的文獻數字直接比較。
2. **sd=0 不是獨立樣本**：全量訓練集固定，預訓練（先導與 100k）三種子相同（CT-RATE 全量只跑 1 次；INSPECT 全量逐種子皆 0.635），sd=0 是確定性；val 固定，1k／5k 的 sd 不含 val 抽樣變異。
3. **標籤由報告衍生**：CT-RATE 18 疾病與 INSPECT pe_positive 皆為報告 NLP／規則衍生（非人工），CT-RATE 含 uncertain 遮罩。
4. **隨機基線偏高**（CT-RATE 0.735）：隨機 ViT 的 patch 嵌入＋tile 平均／最大池化已能抓到強度與器官大小等低階統計（心臟肥大 0.909、肋膜積液 0.911），應看「預訓練增益」而非絕對 AUC。
5. **分割隨機 ft 未收斂**：2,000 iter 下隨機初始化 ft 的胰臟 Dice 為 0，隨機對照差距部分反映收斂速度；frozen 隨機的解碼頭 stem 能直接看輸入，也不是零基線。未做更長訓練（如 8,000 iter）或 from-scratch 長訓練對照。
6. 只有凍結線性探針與 5 個大器官分割；INSPECT 為 DUA，其特徵檔與衍生權重勿外流；預訓練池含 CT-RATE train／AMOS22／INSPECT train 影像（無標註），val 影像僅可能經 MAE 固定驗證集（只算 loss）接觸（見 §8.1）。
7. 固定 val 集體積數：成果圖 README 重現為 432，`pretrain_log.md` 先導節為 424；以成果圖 README 原文為準。

### 9.5 M2 驗收結論（正式編碼器）
「下游小測試優於隨機初始化」成立且比先導更強：AMOS22 Dice +0.42～+0.58（對隨機）、CT-RATE 18 疾病 mean AUC +0.080～+0.103、INSPECT PE +0.06～+0.12（雜訊範圍較寬）；100k 對先導一致小幅提升（Dice +0.06、CT-RATE AUC +0.02）。
