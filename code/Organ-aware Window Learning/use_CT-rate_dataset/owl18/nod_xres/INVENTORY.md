# nod_xres 盤點（2026-11-26，A 組 probe agent）

薄切只用於本交叉解析度比較。test_locked／官方驗證集一律不讀、不列。

## 共用：fold、列、標籤
- **fold（三組共用）**：`/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18/data/split.csv` 的 `fold`（只用 split==train）。
  與 `owl18/split.csv`、`all5mm/lists/split_traindev.csv` 的 train fold 逐列相同（21,484 列，已驗證）；
  也等於 nod5/det5mm 的 `Z["fold"]`（`nodule_enc/s3/cache/data.npz`，主集 15,421 列逐列相同、patient_id 相同）。fold 以病人分（patient-disjoint）。
- **評估列（nod5 主集）**：train ∩ `owl18/det5mm/lists/rest_clean_ids.txt`（15,421 個 train 卷；與偵測器訓練資料 batch1_5k 病人不重疊）。
  程式：`all5mm/src/a5_nod_final.py` 的 `rows_main(S7.load_all())`，取 S=="train"。
- **nod5 標籤**：`owl18/nodule_enc/labels/labels_nodule_v3_train_dev.csv`（cls_v3：0 陰性／1 可能／2 確定；NaN＝uncertain 341 例排除），
  status（absent=明確否認）來自 v2 檔 `labels_nodule_v2_train_dev.csv`（經 S7.load_all）。主集 train：確定 2,127、absent 4,721、陰性（含沒提到）7,482、可能 5,471。
  主指標＝確定 vs absent；次＝確定 vs 陰性（含沒提到）。bootstrap＝`radar_models.boot_weights`（病人層級），本實驗 2,000 次、seed 0。
- probe 訓練標籤（base 原樣）：`.../ctrate_owl18/data/labels_disease18.csv`（v6，18 類一起訓練，只取 lung_nodule 輸出計分）。

## 特徵（train 21,484 卷，兩版病例集合一致）
| 模型 | 解析度 | 路徑 | 來源確認 |
|---|---|---|---|
| RADAR | 薄切 | `/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18/data/ctrate_radar.h5`（25,692 列含官方 valid，只按 train 卷名取列） | attrs source_dir=/home/advantech/ctrate_radar/embeddings（原 A6000 薄切 RADAR）；U3 out_thin 用它重現原 lin_gate 位元相同 |
| RADAR | 5 mm | `owl18/all5mm/features/radar5.h5`（23,868 = train+dev） | attrs source_dir=all5mm/features/radar（由 all5mm/vol5 模擬 5 mm 卷抽取；nano5 a5_gpu log `thin=False`）；與薄切 whole_emb 相關 0.885（不同） |
| OWL | 薄切 | `owl18/all5mm/heads/U4_owl_probe/build_check/cache/emb_matrix.npz`（由 `owl18/emb/` 組成，E [N,16,4,448]；與原 A6000 matrix 完全相同） | logs/build_check.log emb_dir=owl18/emb |
| OWL | 5 mm | `owl18/all5mm/heads/U4_owl_probe/out5mm/cache/emb_matrix.npz`（由 `all5mm/features/owl5/emb/` 組成） | logs/out5mm_cache.log；`features/owl/emb` 與 `owl5/emb` 內容相同 |
維度：RADAR organ_emb 36×256（base 保留 26 器官，兩版相同 organ_index）、whole 256；OWL 16 units × 4 窗 × 448（E0 用 baseline 窗）。

## 偵測器（B 組參考，僅盤點）
- d913 = TotalSegmentator Dataset913 lung_nodules fold_0 checkpoint_final（md5 331a0e29…），外部預訓練模型（非 CT-RATE 訓練）。
- det5v2 = 從 d913 fold_0 final（全部權重）fine-tune 到 Dataset952 C5（5 mm 輸入；答案＝d913 在薄切 crop 上的清理後輸出搬到 C5 格點）。→ 本質是「薄切預訓練＋5 mm FT」。
- 現有推論：`nod5/feats/{d913_c5,det5v2_c5}/cases`（真 5 mm C5 輸入，17,804 卷＝主集 train+dev）。
  `nodule_enc/cases_t5`（23,868）＝ d913 在**薄切 crop（舊 C 快取，薄切 mask）上 boxcar 模擬 5 mm**——不是乾淨 5 mm，也不是薄切原生。`from_nano5/cases_full_*` 與 cases_t5 位元相同。
  `nodule_feats/cases`（7,402）＝ d913 原生薄切輸入的統計（舊格式）。主集薄切原生（thick 0）完整候選特徵：未找到。
- 舊薄切 C 快取：`owl18/ft_cache/C`（23,868）；5 mm C5 快取：`nod5/ft_cache5/C`（CT-rate 上 10,700，其餘在 nano5）。
