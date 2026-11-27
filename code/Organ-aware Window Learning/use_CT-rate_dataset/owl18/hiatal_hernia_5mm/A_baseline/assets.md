# 食道裂孔疝氣 5 mm 重做：5 mm 資產盤點（A agent，2026-11-24）

**規則**：只用模擬 5 mm 影像（all5mm vol5）和由它衍生的東西。下面「可用」欄的每一項，血統都用程式驗證過（`src/a_lineage.py` → `tables/lineage_assets.csv`）。「不可用」欄的東西碰過薄切，B／C 不可以讀。

根目錄：CT-rate `/media/daikso/Tony/CT-rate/owl18`（下面寫 `owl18/`）；Spark `~/Desktop/Tony`。範圍是 train 21,484＋dev 2,384＝23,868 例。test_locked 和官方 valid 都不在這些清單裡，也沒有被打開。

## 1. 5 mm 影像（vol5）

| 項目 | 內容 |
|---|---|
| 路徑 | CT-rate `owl18/all5mm/vol5/`：10,700 例（`all5mm/lists/ids_ct.txt`）；Spark `~/Desktop/Tony/all5mm/vol5/`：13,168 例（`ids_spark.txt`）。兩台不重疊，合計 23,868 例（`ids_all.txt`），正好是全部 train/dev。 |
| 格式 | 主要是 `.npz`，裡面有 `hu`（blosc2 壓縮的 int16）、`shape`、`affine`、`native_zooms`、`sim`。另有少數 legacy `.nii.gz`（CT-rate 55 例、Spark 805 例）。**一律用 `all5mm/src/a5_prep.py` 的 `load_vol5(path)` 讀**，它會回傳 `nib.Nifti1Image`（int16），並在必要時做平面 2×2 binning。 |
| 模擬方式 | 原始 CT → canonical RAS → det5mm `thick_slab` 5 mm boxcar slab（T_mm=5.0，fine 0.5 mm）。平面維持原解析度，像素 < 0.6 mm 時做 2×2 binning。這是整條 pipeline 裡唯一碰到薄切的步驟。 |
| spacing | z＝5.0 mm：CT-rate 10,700 例、Spark 13,168 例都逐例驗證過（Spark 有 4 例 z 是 4.9999999，屬於浮點誤差）。平面是原生 0.5–1.0 mm，或 binning 後的大小。 |
| 其他 | Spark 上的 `all5mm/vol5_redo`、`vol5_rerun` 是 binning 修正的重跑暫存，沒有盤點，也不要用。 |

## 2. 5 mm TotalSegmentator mask

| 項目 | 內容 |
|---|---|
| 路徑 | CT-rate `owl18/all5mm/features/masks/<volume>.nii.gz`，共 23,868 例（Spark 沒有完整副本）。 |
| 來源 | `all5mm/src/a5_gpu.py`（nano5 job 482364）。輸入是 vol5，跑 `totalsegmentator(..., ml=True, fast=True)`（total、fast、3 mm 模型），也就是在 5 mm 影像上重跑。nano5 log 裡正式輸出到 `out` 的 shard 都是 `thin=False`；`thin=True` 只出現在輸出到 `out_thin` 的 4 例重現測試，那些不在 masks 裡。 |
| 格式 | uint8，網格和 affine 與 `load_vol5` 回傳的影像相同；z＝5.0 mm。 |
| class map | TS `total`，117 類（`totalsegmentator.map_to_binary.class_map["total"]`）。和本病相關的有：**5 liver、6 stomach、15 esophagus、51 heart、52 aorta**，另有 1 spleen、19 duodenum、10–14 肺葉。 |
| 器官涵蓋率 | 見 `tables/a0_organ_coverage_5mm.csv`（下面 §2b，數字由 a_lineage.py 產生）。 |

§2b 器官涵蓋率（`tables/a0_organ_coverage_5mm.csv`；逐例資料在 `work/organ_presence_5mm.csv`）

| 器官（TS 標籤） | radar5 organ_present（23,868 例全部） | radar5 voxel 中位數 | OWL5 單元 present（抽查 4,004 例） | 抽查 400 例 mask 有此標籤 |
|---|---|---|---|---|
| esophagus（15） | 99.996% | 6,768 | 99.95% | 100% |
| stomach（6） | 99.87% | 48,480 | 99.80% | 99.75% |
| heart（51） | 99.99% | 104,989 | 99.98% | 100% |
| liver（5） | 99.95% | 294,437 | 沒有這個單元 | 100% |
| aorta（52） | 99.996% | 38,896 | 99.98% | 100% |

- mask 驗證：23,868 例全部都存在。header 抽查 4,004 例（含 nano5 薄切重現測試的 4 例），z 都是 5.0 mm、uint8，層數和 vol5 相同。CT-rate npz 中已是最終網格的 1,697 例，affine 和 vol5 完全一致。
- 23,868 例全量的 mask z 間距、網格、affine 逐例驗證，已由 `redo5mm/atelectasis/src/lobe5_feats.py` 做過（0 例缺漏）。這次因為 CT-rate 磁碟和別人的 job 共用，只做抽查。
- 抽查 400 例 mask，實際出現的標籤數中位數是 87 類。

## 3. 5 mm 特徵

| 項目 | 路徑 | 內容 |
|---|---|---|
| RADAR+ 5 mm | `all5mm/features/radar5.h5`（`radar5/ctrate_radar5.h5` 是指向它的 symlink）；逐例 npz 在 `all5mm/features/radar/` | 23,868 列。`organ_emb` 36 器官 × 256（含 esophagus、stomach、heart、liver、aorta、duodenum）、`whole_emb`、`organ_present`、`organ_voxels`。`source_dir`＝all5mm/features/radar，也就是同一支 a5_gpu 用 5 mm mask 算出來的。 |
| OWL TS297 5 mm（`owl5` 是指向 `all5mm/features/owl` 的 symlink，兩者都是 a5_gpu 的 5 mm 輸出） | `all5mm/features/owl5/emb/{baseline, bone_L400_W1800, lung_L-600_W1500, mediastinal_L40_W400}/<volume>.npz` | 每窗 23,868 例。每例 16 單元 × 448 維，單元包含 heart、aorta、esophagus、stomach，**沒有 liver**。這是**器官層級的平均**：整條食道或整個胃的 mask 平均，不是裂孔局部特徵。 |
| OWL 5 mm 矩陣 | `all5mm/heads/U5_opt6/data5mm/emb_matrix_5mm.npz` | (23868, 16, 4, 448)。另有 `radar_traindev.h5`、`labels_traindev.csv`、`opt6_aux_traindev.csv`、`split_used.csv`。 |
| 裂孔局部 5 mm 特徵 | **沒有** | 5 mm 的遠端食道截面積、疝囊／胃上緣幾何、裂孔 crop 都不存在。舊分析的這些東西是薄切的，已作廢。這是 B（定量）和 C（局部 CNN）要補的部分，只能從 vol5＋5 mm mask 算。 |

## 4. 5 mm 模型（OOF／dev 分數）

| 層 | 路徑 | 有沒有食道裂孔疝氣 |
|---|---|---|
| RADAR base × 5（lin_gate、mlp_gate、shared_mlp、organ_attn、xgb） | `all5mm/heads/U3_radar_base/out5mm/<b>/{oof,dev}_scores.csv` | 有（18 類）。OOF .779–.820，dev .778–.830 |
| OWL base × 3（E0、E2、E3_late `__sel__stdunit`） | `all5mm/heads/U4_owl_probe/out5mm/<b>/{oof,dev}_scores.csv` | 有（18 類）。OOF .819–.825，dev .810–.823 |
| opt6 head（U5 `out5mm`、redo5mm `opt6_5mm/runs`） | mt6／mt11／ens8／fs／nod／at／bx | **沒有**。這些 head 的 tasks 全是肺部疾病。原本 opt6 的設計就沒有食道裂孔疝氣專用 head（choice_v1 不含本病），所以不需要補訓練。 |
| stack_radar5_owl3 5 mm | `owl18/redo5mm/atelectasis/opt6_5mm/final/stack_radar5_owl3_{oof,dev}_scores.csv`；權重 `redo5mm/atelectasis/models/stack_radar5_owl3_5mm.pkl` | 有。設定 kind＝same、C＝0.1，也就是只用 8 個 base 的食道裂孔疝氣 logit。**OOF .839、dev .841** |
| opt6 final 5 mm（Platt 校準） | `…/opt6_5mm/final/scores_{train_oof,dev}_prob.csv`；`models/opt6_final_5mm.pkl` | 有。本病＝Platt(stack)，排序和 stack 完全相同 |
| **本病專用抽出** | `hiatal_hernia_5mm/A_baseline/models/hh_stack5mm.pkl` | 本病的 5 個 fold 模型、full 模型、Platt (a=0.956, b=−1.803)、8 個 base 路徑 |
| **每例基準分數** | `hiatal_hernia_5mm/A_baseline/baseline_scores.csv` | 欄位 case_id、split、fold、label、score（Platt 後）、age、sex、score_stack_raw。共 23,868 列；train 的 fold 與 split.csv 一致；dev 的 fold 留空 |

標籤：`owl18/labels_disease18.csv`（v6）＋`_status.csv`。程式已驗證它和 5 mm head 訓練用的 `data5mm/labels_traindev.csv` 在本病欄完全相同。本病沒有 uncertain。train 陽性 3,013／21,484，dev 陽性 353／2,384。

## 5. 不可用（薄切血統，B／C 不要讀）

- `owl18/ft_cache/`（A／C／M3）：從薄切 resample 出來，M3 是薄切 TS。
- `/media/daikso/Tony/A6000/ctrate_radar/masks`、`ctrate_radar.h5`：薄切 TS 與薄切 RADAR。
- `owl18/patches/*.json`：3 mm canonical，是薄切 TS 的單元 bbox。舊分析的「幾何特徵」就來自這裡。
- `owl18/masks/`：共 25,693 例，含 test，是全資料集的薄切 TS 結果，不要用。
- `owl18/hiatal_hernia_analysis/work/*`（master.pkl、derived.pkl、quant_*.pkl、crops_*.npy、cnn/、fused_scores.pkl）和 tables 裡所有分數、定量、CNN 數字。只能沿用 `src/hh_build.py`、`hh_analyze.py` 裡**報告文字和標籤**的規則。
- A6000 備份 `Tony_backup_20261116/.../opt6`、`owl_probe/full/runs`、`radar_models`：薄切的 base、head、stacker。
- `all5mm/heads/U5_opt6/runs_thin*`、`U6_stacks/out_thinhw`、`out_repro`、`U3_radar_base/out_thin`、`*thinhw*.pkl`／npz，以及 nano5 的 `out_thin`。
- `redo5mm/atelectasis/deprecated/`。
