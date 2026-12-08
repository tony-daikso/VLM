# SSL／下游資料池實測（真實 ALL.parquet）

- 來源：taipei1 `/mnt/shared/p01/Tony/fm_index/ALL.parquet`（148961 筆）＋ `dup_candidates.parquet`；產生程式：`fm.data.pool.select_pool`（預設參數）。
- 體素估計：shape×spacing 換算到 1.5 mm 等向（`estimate_voxels`）；CT-RATE 家族（ctrate/radgenome/ctrate_rexg）manifest 的 shape 只是 npz 外層位元組長度，改用 300 個 npz 的真實 shape×affine 抽樣平均物理體積 48.06 L（平均 Z 層數 68.5）代入，為估計值。
- 1.5 mm 等向下 1 G voxel = int16 約 2 GB（未壓縮）；快取為壓縮格式，實際較小。

## 2026-12-08 更新：dup_of_heldout 與 source_corrupt（以下為最新；下方原表為更早版本，未含別名切分同步與這兩項，僅供參考）

`select_pool` 新增兩條明確規則（見 fm/data/pool.py 檔頭）：(1) `source_corrupt`：讀 configs/data/exclude_uids.txt（5 筆：CancerVerse 4、totalsegmentator_v1/s0864）；
(2) `dup_of_heldout`（include_val=False）：train 記錄的指紋群組內任何成員屬於 val／test／test_locked（別名同步後的 split）即排除。
實測（ALL.parquet 148,961 筆＋dup_candidates，程式 `_runs/cmp_heldout_1208.py`；「前」= commit f2b5238 的 pool.py）：

| task=ssl | 前 | 後 |
|---|---|---|
| include_val=False 池大小 | **96,555** | **93,534**（-3,021：-3,017 為 dup_of_heldout 淨增＋4 為 source_corrupt；其餘 dup_lower_priority 因保留者被排除而減少 1,220） |
| 排除原因 | dup_lower_priority 27,863；split_not_allowed 16,091；split_test 5,476；orient_not_ok 2,976 | dup_lower_priority 26,643；split_not_allowed 16,091；split_test 5,476；**dup_of_heldout 4,236**；orient_not_ok 2,976；**source_corrupt 5** |
| include_val=True 池大小 | 107,341 | 107,337（-4：CancerVerse 損毀來源） |
| 檢查：train 池與 heldout 同指紋群組的交集 | （偶然靠 build_done_maps 避開）| **0** |

dup_of_heldout 4,236 筆的資料集分布：totalsegmentator_v2 1,082、totalsegmentator_v1 1,081、flare_task4 755、abdomenatlas 538、pants 341、flare_pancancer 281、msd 144、ctspine1k 9、ctrate 2、radgenome 2、luna16 1。
相對舊池淨移除 3,021：totalsegmentator_v2 1,082（整個資料集：其 TS v1 對應影像在 val）、flare_task4 699、abdomenatlas 538、pants 341、flare_pancancer 208、msd 144、cancerverse 4（損毀）、ctspine1k 2、ctrate 2、luna16 1；無新增。
（舊文件的「train_missing 207 中 203 筆」現在由 dup_of_heldout 明確排除；train_mae.load_pools 的 info 另分 `train_missing`（真缺快取）、`train_excluded_dup_of_heldout`、`train_not_in_both`。）

## task=ssl, include_val=False

- 池大小：**99,388** / 148,961；估計總體素 **1798.6 G**（無法估計的列 0）
- 排除原因（每筆只記第一個命中的原因）：dup_lower_priority 25,329、split_not_allowed 15,798、split_test 5,470、orient_not_ok 2,976
- 去重：考慮群組 22963，因群內同資料集多筆而保守略過 32，優先序外資料集的重疊群 2403
- 因去重排除（資料集）：radgenome 21,128、pants 1,802、ctrate_rexg 1,317、totalsegmentator_v1 1,082

| dataset | 體積數 | 估計 voxel (G) | 平均 voxel (M/例) |
|---|---|---|---|
| ctrate | 21,131 | 300.88 | 14.2 |
| merlin | 15,309 | 337.07 | 22.0 |
| cancerverse | 11,186 | 284.79 | 25.5 |
| flare_task4 | 9,153 | 268.75 | 29.4 |
| flare_pancancer | 8,753 | 122.41 | 14.0 |
| abdomenatlas | 7,755 | 131.74 | 17.0 |
| inspect | 6,960 | 73.16 | 10.5 |
| pants | 6,645 | 56.08 | 8.4 |
| bimcv_r | 5,297 | 102.34 | 19.3 |
| cads | 2,447 | 44.76 | 18.3 |
| totalsegmentator_v2 | 1,082 | 16.83 | 15.6 |
| msd | 900 | 14.09 | 15.7 |
| luna16 | 641 | 7.59 | 11.8 |
| ctspine1k | 583 | 11.61 | 19.9 |
| ribfrac | 420 | 7.60 | 18.1 |
| kits | 351 | 7.15 | 20.4 |
| lumos | 252 | 0.96 | 3.8 |
| amos22 | 200 | 5.08 | 25.4 |
| ctrate_rexg | 163 | 2.32 | 14.2 |
| verse | 54 | 1.19 | 22.1 |
| seg_cq500 | 45 | 0.14 | 3.1 |
| han_seg | 39 | 1.88 | 48.3 |
| chaos | 20 | 0.15 | 7.3 |
| radgenome | 2 | 0.03 | 14.2 |

## task=ssl, include_val=True

- 池大小：**110,179** / 148,961；估計總體素 **2004.8 G**（無法估計的列 0）
- 排除原因（每筆只記第一個命中的原因）：dup_lower_priority 28,153、split_test 5,470、orient_not_ok 2,976、split_not_allowed 2,183
- 去重：考慮群組 25500，因群內同資料集多筆而保守略過 35，優先序外資料集的重疊群 2591
- 因去重排除（資料集）：radgenome 23,461、pants 2,002、ctrate_rexg 1,551、totalsegmentator_v1 1,139

| dataset | 體積數 | 估計 voxel (G) | 平均 voxel (M/例) |
|---|---|---|---|
| ctrate | 23,466 | 334.13 | 14.2 |
| merlin | 20,364 | 446.13 | 21.9 |
| cancerverse | 11,794 | 299.92 | 25.4 |
| flare_task4 | 9,648 | 283.63 | 29.4 |
| flare_pancancer | 9,263 | 129.40 | 14.0 |
| abdomenatlas | 8,160 | 138.29 | 16.9 |
| inspect | 7,370 | 77.52 | 10.5 |
| pants | 6,902 | 57.82 | 8.4 |
| bimcv_r | 5,581 | 108.02 | 19.4 |
| cads | 2,597 | 47.61 | 18.3 |
| totalsegmentator_v2 | 1,139 | 17.67 | 15.5 |
| msd | 945 | 14.73 | 15.6 |
| luna16 | 677 | 7.98 | 11.8 |
| ctspine1k | 610 | 12.17 | 19.9 |
| ribfrac | 500 | 8.82 | 17.6 |
| kits | 366 | 7.45 | 20.4 |
| amos22 | 300 | 7.30 | 24.3 |
| lumos | 263 | 1.00 | 3.8 |
| verse | 115 | 2.80 | 24.3 |
| seg_cq500 | 48 | 0.15 | 3.1 |
| han_seg | 41 | 1.96 | 47.9 |
| chaos | 20 | 0.15 | 7.3 |
| ctrate_rexg | 6 | 0.09 | 14.2 |
| radgenome | 4 | 0.06 | 14.2 |

## task=seg, include_val=False

- 池大小：**67,585** / 148,961；估計總體素 **1180.0 G**（無法估計的列 0）
- 排除原因（每筆只記第一個命中的原因）：task_no_label 43,778、split_not_allowed 15,798、task_no_public_annotation 9,153、split_test 5,470、dup_lower_priority 4,201、orient_not_ok 2,976
- 去重：考慮群組 3151，因群內同資料集多筆而保守略過 31，優先序外資料集的重疊群 88
- 因去重排除（資料集）：pants 1,802、radgenome 1,317、totalsegmentator_v1 1,082

| dataset | 體積數 | 估計 voxel (G) | 平均 voxel (M/例) |
|---|---|---|---|
| radgenome | 19,813 | 282.12 | 14.2 |
| merlin | 15,298 | 336.83 | 22.0 |
| cancerverse | 8,588 | 209.42 | 24.4 |
| abdomenatlas | 7,755 | 131.74 | 17.0 |
| pants | 6,645 | 56.08 | 8.4 |
| cads | 2,447 | 44.76 | 18.3 |
| ctrate_rexg | 1,480 | 21.07 | 14.2 |
| flare_pancancer | 1,224 | 24.67 | 20.2 |
| totalsegmentator_v2 | 1,082 | 16.83 | 15.6 |
| msd | 900 | 14.09 | 15.7 |
| luna16 | 641 | 7.59 | 11.8 |
| ctspine1k | 583 | 11.61 | 19.9 |
| ribfrac | 420 | 7.60 | 18.1 |
| kits | 351 | 7.15 | 20.4 |
| amos22 | 200 | 5.08 | 25.4 |
| verse | 54 | 1.19 | 22.1 |
| seg_cq500 | 45 | 0.14 | 3.1 |
| han_seg | 39 | 1.88 | 48.3 |
| chaos | 20 | 0.15 | 7.3 |

## task=rpt, include_val=False

- 池大小：**67,791** / 148,961；估計總體素 **1231.6 G**（無法估計的列 0）
- 排除原因（每筆只記第一個命中的原因）：task_no_label 55,609、split_not_allowed 15,798、split_test 5,470、orient_not_ok 2,976、dup_lower_priority 1,317
- 去重：考慮群組 1317，因群內同資料集多筆而保守略過 0，優先序外資料集的重疊群 1
- 因去重排除（資料集）：radgenome 1,317

| dataset | 體積數 | 估計 voxel (G) | 平均 voxel (M/例) |
|---|---|---|---|
| radgenome | 19,813 | 282.12 | 14.2 |
| merlin | 15,309 | 337.07 | 22.0 |
| cancerverse | 11,177 | 284.12 | 25.4 |
| abdomenatlas | 7,755 | 131.74 | 17.0 |
| inspect | 6,960 | 73.16 | 10.5 |
| bimcv_r | 5,297 | 102.34 | 19.3 |
| ctrate_rexg | 1,480 | 21.07 | 14.2 |

## SSL（train）溫度取樣機率 p_d ∝ n_d^0.5

| dataset | n | 機率 | 若 T=1（按量）|
|---|---|---|---|
| ctrate | 21,131 | 12.5% | 21.3% |
| merlin | 15,309 | 10.7% | 15.4% |
| cancerverse | 11,186 | 9.1% | 11.3% |
| flare_task4 | 9,153 | 8.2% | 9.2% |
| flare_pancancer | 8,753 | 8.1% | 8.8% |
| abdomenatlas | 7,755 | 7.6% | 7.8% |
| inspect | 6,960 | 7.2% | 7.0% |
| pants | 6,645 | 7.0% | 6.7% |
| bimcv_r | 5,297 | 6.3% | 5.3% |
| cads | 2,447 | 4.3% | 2.5% |
| totalsegmentator_v2 | 1,082 | 2.8% | 1.1% |
| msd | 900 | 2.6% | 0.9% |
| luna16 | 641 | 2.2% | 0.6% |
| ctspine1k | 583 | 2.1% | 0.6% |
| ribfrac | 420 | 1.8% | 0.4% |
| kits | 351 | 1.6% | 0.4% |
| lumos | 252 | 1.4% | 0.3% |
| amos22 | 200 | 1.2% | 0.2% |
| ctrate_rexg | 163 | 1.1% | 0.2% |
| verse | 54 | 0.6% | 0.1% |
| seg_cq500 | 45 | 0.6% | 0.0% |
| han_seg | 39 | 0.5% | 0.0% |
| chaos | 20 | 0.4% | 0.0% |
| radgenome | 2 | 0.1% | 0.0% |

## 排除原因 × 資料集（ssl, train）

- dup_lower_priority: radgenome 21,128、pants 1,802、ctrate_rexg 1,317、totalsegmentator_v1 1,082
- split_not_allowed: merlin 5,055、ctrate 2,335、radgenome 2,335、cancerverse 1,268、flare_task4 1,043、flare_pancancer 973、bimcv_r 587、pants 457、inspect 410、abdomenatlas 405、cads 290、amos22 100、ribfrac 80、ctrate_rexg 77、luna16 70、verse 61、totalsegmentator_v1 57、totalsegmentator_v2 57、msd 45、kits 30、ctspine1k 27、lumos 27、seg_cq500 6、han_seg 3
- split_test: inspect 1,251、abdomenatlas 994、pants 884、msd 465、ctrate 401、radgenome 401、ctspine1k 395、amos22 200、ribfrac 160、totalsegmentator_v2 89、flare_pancancer 84、totalsegmentator_v1 65、verse 61、chaos 20
- orient_not_ok: bimcv_r 2,185、lndb 294、pants 113、abdomenatlas 108、kits 108、cancerverse 96、verse 38、cads 18、inspect 8、flare_pancancer 3、flare_task4 2、ctrate 1、radgenome 1、lumos 1

## 別名同步（2026-12-08 新增，防洩漏）

- ctrate／radgenome／ctrate_rexg 共用同一批 CT-RATE 影像（`ALIAS_OWNER`；檔案只在 ctrate/ 下）。case_id 規則：三者 case_id 字串完全相同即同一影像（真實 ALL.parquet 驗證：radgenome 23,867／23,867、ctrate_rexg 1,557／1,557 皆對得上 ctrate，對應率 100%）。
- 問題：ctrate_rexg 的 split 是 ReXGroundingCT 自己的 train／val，與 ctrate 的 split 不同，原本有 6 筆 ctrate 的 test_locked 影像在 ctrate_rexg 被標 train（include_val=True 的池內）；ssl 池內 ctrate_rexg 的 163 筆對應的 ctrate 影像不在 ctrate train。
- 修正：`select_pool` 開頭（排除規則之前）呼叫 `sync_alias_splits`：同一影像所有記錄的 split 取最嚴格者（test_locked > test > val > unassigned > train）；別名在 owner 找不到對應者標 unassigned（實測 0 筆）；test／test_locked 不降級。可用 `sync_alias=False` 關閉（僅供比對）。`stats['alias_sync']` 記錄筆數與原因。
- 實測（全量 manifest）：共改動 302 筆（`alias_strictest_split` 302）：ctrate_rexg 166、ctrate 68、radgenome 68；轉換 train->val 296、train->test_locked 3、val->test_locked 3。（rexg 的 val 影像會把 ctrate／radgenome 的同一影像也提升為 val，避免 rexg 驗證集與 ctrate 訓練重疊。）
- 洩漏檢查：池內 radgenome／ctrate_rexg 記錄對應到 ctrate test／test_locked 影像的筆數：同步前 3（include_val=False）／6（include_val=True），同步後 **0**。

## 新增去重（2026-12-08 新增）

- 優先序補進 flare_task4、flare_pancancer、msd、ctspine1k、cads、amos22、verse、ribfrac（常數 `SSL_DUP_CHAIN`／`SEG_DUP_CHAIN`；CT-RATE 家族另成一條）：
  - ssl：AbdomenAtlas > PanTS > KiTS > MSD > AMOS22 > TotalSegmentator_v2 > TotalSegmentator_v1 > CTSpine1K > VerSe > RibFrac > CADS > FLARE_task4 > FLARE_pancancer（原始公開集優先於彙整集）。
  - seg／rpt：同鏈但 FLARE_pancancer 在 FLARE_task4 前；flare_task4 因 no_public_annotation 先被排除，絕不進 seg 池（已測：seg 池 flare_task4 = 0）。
- 維持保守規則：同資料集內不刪；指紋群組內優先序清單內的同一資料集多於一筆者視為規格巧合、整群略過；清單外資料集（luna16、merlin 等）不處理，只計入 `dup_unhandled_groups`（現只剩 1 群）。
- 實測：考慮群組 25,297（原 22,963），因同資料集多筆略過 320（原 32），清單外 1（原 2,403）。
- 新增因去重排除（ssl, train）：flare_pancancer 1,898、flare_task4 616、ctspine1k 88（原有 radgenome、pants、ctrate_rexg、totalsegmentator_v1 的筆數幾乎不變；radgenome 21,128→21,060 是別名同步後已先被排除的差）。seg：ctspine1k 88（與 MSD 重複，保留 MSD）。

### 池大小前後對照（include_val=False）

| task | 修正前 | 只加別名同步 | 別名同步＋新增去重（現行） |
|---|---|---|---|
| ssl | 99,388 | 99,157 | **96,555** |
| seg | 67,585 | 67,354 | **67,266** |
| rpt | 67,791 | 67,560 | **67,560** |

include_val=True：ssl 110,179 -> **107,341**；seg 76,502 -> **76,405**；rpt 76,730 -> **76,724**。

ssl（include_val=False）各資料集變動：ctrate 21,131->21,063、ctrate_rexg 163->0、ctspine1k 583->495、flare_pancancer 8,753->6,855、flare_task4 9,153->8,537，其餘不變。seg：ctrate_rexg 1,480->1,317、radgenome 19,813->19,745、ctspine1k 583->495。rpt：ctrate_rexg 1,480->1,317、radgenome 19,813->19,745。

註：上方各 task 的資料集明細表為修正前的數字（保留供對照），現行數字以本節為準。重算腳本：taipei1 `foundation_model/_bench/cmp_pool.py`（輸出 `_bench/cmp_pool.json`）。ALL.parquet 的 list 欄位以 JSON 字串存放，須經 `fm.data.schema.read_table` 讀入再傳給 `select_pool`（直接 `pd.read_parquet` 會使 seg／rpt 池為 0）。

## 其他備註
- intensity_kind 預設全為 'hu'（CT-RATE 5 mm 的 npz 內為 int16 真 HU，見 docs/ctrate_quantization.md）。
- unassigned split（共 2316 筆）預設不用（含 bimcv_r 411、cancerverse 666、flare_task4 548 等）；若要使用需另行指派切分。