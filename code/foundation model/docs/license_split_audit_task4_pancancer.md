# 授權／切分唯讀稽核：FLARE Task4-CT-FM 與 PancancerCTSeg（2026-12-10）

範圍：僅讀取，未改任何資料、未改 ALL.parquet、未提交 Slurm。本機無競賽官網規則頁／HF 卡以外的文件（無 LICENSE 檔；codabench 規則頁未取得）。

## 一、結論（先行）

1. **可否保留在預訓練池**：可。兩集皆 HF 授權為 cc-by-nc-4.0（非商用），僅用影像做 MAE 自監督、研究用途，與 README 文字不衝突。Task4 唯一明文限制是「訓練時不使用公開標註」，我們的 adapter 已 `label_sources=[]` 並加 `no_public_annotation`。
2. **權重釋出風險**：中（Task4/PancancerCTSeg 本身）、中高（含 ND 的部分）。理由：NC 限制會傳遞到權重釋出的授權選擇（至少須標非商用）；Task4 為多個公開集的彙整，各來源授權不同（含 CC BY-NC-SA 的 KiTS、CC BY-SA 的 MSD），README 沒有逐來源表；PancancerCTSeg 含 PanTS（CC BY-NC-ND）876 例、池內 CancerVerse（CC BY-NC-ND）訓練 21,960 例，「ND 與模型權重」屬灰色地帶（PLAN §6 已列）。無任何本地文字明確禁止再散布或自監督使用，但也無明確允許釋出模型權重，故標「待確認」。
3. **是否要修正切分：要**。發現官方 validation 影像有 77 例落在 train 池（見第三節），另有 Task4 val_downstream 與池內其他訓練影像同源的重疊。不要改 manifest，建議見第三節。
4. **license 欄**：CancerVerse 24,422 列全標 `NC+ND`；Task4 12,655 列全標 `NC+no_public_annotation`；Pancancer 的 PanTS 876 列標 `NC+ND`、validation 322 列標 `no_val_for_train`。缺漏見第四節（主要是 SA 未標）。

## 二、Task4-CT-FM 授權與規則（證據）

- 授權：`/mnt/shared/p01/Tony/FLARE/Task4-CT-FM/README.md` YAML `license: cc-by-nc-4.0`。為 NC；**非 ND**；README 與 README_download.md 皆未提及再散布限制（也未明載允許）。
- 規則原文（同檔 Remarks）：「During training, please don't use any of the (public) annotations. Only raw images are allowed.」
- 範圍解讀：只限制「標註」，明文「Only raw images are allowed」，所以影像可作自監督／預訓練；未寫期間限制（是否僅競賽期間：文件未載明，**待確認**）。此句是 FLARE25 Task4 競賽的訓練規則，對非參賽的內部研究是否具約束力也未載明。
- 資料組成（README 表）：下游為 AMOS（CC 4.0）、FLARE23 腹部病灶（CC-BY-NC 4.0）、FLARE22（CC-BY-NC 4.0）、LUNA25（CC 4.0）；README「References: TBD」，訓練集 10,000+ CT 的逐來源授權**沒有列**。我們 manifest 以檔名前綴推得來源（amos、Panorama、Chest_LIDC-IDRI、KiTS、MSD_* 等）。
- 「僅用影像做 MAE」判定：**合規**（符合上述 Remarks）。
- 「釋出預訓練權重」：中風險。NC 須承襲；來源混合（含 SA 類）；README 未表態。**待確認**：向 FLARE 主辦（HF FLARE-MedFM 討論區或 flare-medfm.github.io 聯絡信箱）詢問「用 Task4 影像做 SSL 的模型權重能否公開、需何種授權」，並請其提供 10,000+ CT 逐來源授權表。
- 本地 `public_ct_datasets.md` 6.3 節（約第 476 行）與 README_download.md 僅轉述上述原文，沒有額外規則。

## 三、PancancerCTSeg 切分

### 官方定義（`.../PancancerCTSeg/README.md`）
- 無官方 train/val 切分檔（沒有 CSV／清單）；官方只有資料夾劃分：`train_label`、`train_per_cancer_type`（= train_label 的攤平複本，adapter 已略過）、`train_unlabel`、`new_cancer_datasets_after202606`、`validation/{Validation-Public-Images, Validation-Public-Labels, HealthyImages-noLesion, Validation-Hidden-Images}`。
- 限制原文：「validation-public: Both images and annotations are provided. Please do not use them for model training!」；hidden 標註不釋出。
- train_unlabel：「may optionally be used for model training」，且「Participants are also encouraged to use other large-scale public datasets, such as CT-RATE and Merlin, for self-supervised pretraining.」——主辦明確鼓勵外部大型資料自監督預訓練，對我們有利。
- 授權：`license: cc-by-nc-4.0`，各子集不同（README 表；PanTS 為 CC BY-NC-ND 4.0，KiTS／PanTrack 為 NC-SA，MSD／SegRap 為 SA）。

### manifest 的 split 如何來（adapter `fm/data/adapters/flare_pancancer.py`）
- train_label、train_unlabel、new_cancer（imagesTr）：`C.hash_split(case_id)` 隨機雜湊分 train/val/unassigned。**所以 manifest `val`（1,096）是我們自己雜湊切出的內部驗證，不是官方 validation**；`unassigned`（1,063）也是雜湊產生的保留段。
- 官方 validation：Public-Images 與 Healthy → `test`（50＋172）並加 `no_val_for_train`；Hidden → `test_locked`（100）。另 new_cancer 的 imagesTs（Longitudinal 64、HCUCH 20）→ `test`（共 306 test）。
- 統計（`ALL.parquet`，dataset=flare_pancancer，21,669 列）：train 19,104／val 1,096／unassigned 1,063／test 306／test_locked 100。
- 備註：train_unlabel/MSD-506 在 manifest 中 0 列（adapter 有寫，疑未納入或檔名不符；**待查**，非授權問題）。

### 重疊稽核
- 以 case id（去前綴後的 stem）比對：validation 322 例與其餘 21,347 例 **0 重疊**（id 層面乾淨）。
- 但以影像指紋（affine_fp＋shape）全池比對，發現**官方 validation 影像在 train 池有 77 列**（manifest 皆 `split=train`）：
  - Hidden-Images 62 例 ↔ `train_label` 的 `Liver-Colorectal-Metastases_*`（CRLM）：抽中間切片逐像素**完全相同**（62/62 identical）。即官方 hidden validation 的影像，同時以 CRLM 之名放在 train_label（連標註都在）。
  - Public-Images 14＋Healthy 1 例 ↔ `train_label` 的 `Pancreas_PanTS_*`：幾何指紋相同但中間切片數值不同（15/15 differs），**不確定是同一掃描（強度重縮放）或巧合，待確認**。
  - 清單：`docs/audit_pancancer_val_in_train_ids.csv`（77 列，欄位 uid、manifest_split、官方 validation case、官方群組、content=identical/differs）。
- 影響：對「僅影像 MAE 預訓練」影響小（無標註、官方 hidden 本來也沒釋出標註）；但若下游以 Pancancer validation 當評估，這 77 例的影像在預訓練見過，且 train_label 的標註若用於微調則是真洩漏（62 例的 hidden 標註＝CRLM 公開標註）。
- 另：Task4 `val_downstream`（manifest `test` 1,835）的影像與池內其他訓練列同源/同指紋共 1,099 列（其中 train split 共 ~938：pancancer 322、task4 209、amos22 145、msd 109、luna25 96、panorama 49、ctspine1k 16、task2 2、abdomenatlas 1，大多是同一批公開集在不同打包中重複出現，如 FLARE23Ts 同在 Task4 與 Pancancer 的 test）。清單：`docs/audit_task4_valdownstream_fp_overlap.csv`（同指紋，未逐一驗證像素）。

### 建議修正（請使用者決定，未動 manifest）
1. 對 77 例（至少 62 例已驗證相同者）改 `split=test`（或加 `no_val_for_train` 旗標並排除於 train）；若要最小動作，可只在訓練 dataloader 以該 csv 做排除清單。
2. 以影像指紋去重為正式步驟：預訓練池中凡與任何 `test`／`test_locked` 指紋相同者，一律降為 test（含 Task4 val_downstream 的 1,099 列對應；訓練池會少約數百至上千例，影響 135,824 體積不大）。
3. 若下游任務會評估 Task4 val_downstream／Pancancer validation，上述去重是必要；若只做純 SSL 且不用這些評估集，可延後。

## 四、manifest license 欄抽查
- cancerverse：24,422／24,422 皆 `["NC","ND"]`——正確（HF 卡 `license: cc-by-nc-nd-4.0`，`CancerVerse/` README 第 134 行 CC BY-NC-ND 4.0；商用聯絡 hello@thebodymaps.com）。缺漏：無。
- flare_task4：12,655 皆 `["NC","no_public_annotation"]`，與 README 一致。缺漏：未標來源個別授權（KiTS NC-SA、MSD SA 等），因 README 未提供表。
- flare_pancancer：PanTS 876 列 `NC+ND` 與 README 876 例吻合；ScienceDB 1,167 列為 `[]`（CC0）、cc_by 197；HCUCH 為保守 NC。缺漏：**KiTS／PanTrack（NC-SA）、MSD／SegRap（SA）未標 SA**（adapter 只標 NC，PanTS 外無 ND/SA 細分）；train_label 中其他來源（AbdomenAtlas CC BY-NC、MSWAL NC）已含於 NC。
- 池內 train split 帶 ND 的列共 38,524／175,395（cancerverse、pants、pancancer-PanTS、inspect、han_seg、lndb 等），釋出權重前這是需決定的主要風險面。

## 五、待確認事項（需使用者決策／對外詢問）
1. FLARE 主辦：Task4 影像 SSL 權重可否公開？競賽規則「不用公開標註」是否僅限競賽期間／參賽者？10,000+ CT 逐來源授權表？（向 HF FLARE-MedFM／flare-medfm.github.io 聯絡人；對外詢問須使用者核准。）
2. CancerVerse／PanTS 的 ND：自監督權重是否算 derivative？（可請示 BodyMaps／thebodymaps.com 聯絡信箱。）決策選項：權重釋出前排除 ND 資料重訓，或釋出僅限內部。
3. 是否同意第三節的切分修正（建議做：77 例降 test，並加全池指紋去重）。
4. 競賽規則頁（codabench 7149／7150）本機未取得，僅能引 HF README；若需精確「競賽期間」條款，需有人登入查閱。

## 附：檔案
- `docs/audit_pancancer_val_in_train_ids.csv`、`docs/audit_task4_valdownstream_fp_overlap.csv`（Mac 專案內；未 commit）
- 證據來源：taipei1 `/mnt/shared/p01/Tony/FLARE/{Task4-CT-FM,PancancerCTSeg}/README.md`、`README_download.md`；`/mnt/shared/p01/Tony/fm_index/ALL.parquet`；`fm/data/adapters/flare_task4.py`、`flare_pancancer.py`；`PLAN_foundation_model.md` 第 169–170 行。
