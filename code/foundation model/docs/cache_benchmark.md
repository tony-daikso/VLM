# 快取格式 benchmark、決策與容量估算（M1 前處理＋快取）

日期：2026-12-08。程式：`fm/data/cache.py`、`fm/data/preprocess.py`、`scripts/build_cache.py`、`scripts/bench_cache.py`、`scripts/estimate_cache.py`。
原始數據：taipei1 `/mnt/shared/p01/Tony/foundation_model/_bench/bench.json`（格式比較）、`/mnt/shared/p01/Tony/fm_cache_sample/`（300 個樣本快取）、`_bench/estimate.json`（外推表）。

## 1. 快取規格

- 目標 spacing 1.5×1.5×1.5 mm 等向（`--target` 可改），int16 HU，clip 到 [-1024, 3071]，RAS，軸序 (X,Y,Z)。
- 一個體積一個檔：`<cache-root>/<dataset>/<case_id 安全化>.fmc`；crop 128³ 由訓練端隨機取。
- 別名：`radgenome`、`ctrate_rexg` 與 `ctrate` 共用同一批 5 mm npz，只存一份在 `ctrate/` 下（`cache.cache_path()` 會自動映射）。
- 任何 manifest 記錄把該影像標為 test／test_locked 者，不快取（例如 ctrate 的 test_locked 在 ctrate_rexg 被標成 train，共 6 筆）。

## 2. 格式 benchmark（9 個真實 CT，taipei1 Slurm CPU 節點，16 CPU）

樣本：INSPECT×2、Merlin 薄切×2、AbdomenAtlas（tar.gz 串流）×2、AMOS22（zip 內 5 mm）、CT-RATE 5 mm npz、MSD（未壓縮 tar 內）。
處理成 1.5 mm 後共 315 MB（int16 原始），每個體積的前處理 0.3–3.7 秒（單行程，含讀檔）。
每個格式各取隨機 128³ crop（起點允許少量越界補 -1024）。「open+crop」＝每次重新開檔再取一個 crop（dataloader 每個樣本的實際成本）。
冷讀取用 `posix_fadvise(DONTNEED)` 丟棄 client 端 page cache（Lustre 伺服器端快取無法清，數字仍偏樂觀）。

| 格式 | 總大小 | 壓縮率 | 寫入 s（9 體積） | open+crop 熱 ms | open+crop 冷 ms | 8 worker 熱 crops/s | 8 worker 冷 crops/s |
|---|---|---|---|---|---|---|---|
| (a) npy 未壓縮 mmap | 315 MB | 1.00 | 0.27 | 3.3 | 38.7 | 599 | 225 |
| (b) fmc 64³ zstd3 | 116 MB | 0.37 | 1.56 | 11.6 | 26.3 | 507 | 211 |
| (b) fmc 64³ zstd1 | 123 MB | 0.39 | 0.62 | 13.2 | 25.8 | 482 | 232 |
| (b) fmc 64³ lz4 | 145 MB | 0.46 | 0.36 | 5.9 | 20.4 | 816 | 325 |
| (b) **fmc 32³ zstd3（採用）** | 115 MB | 0.36 | 1.60 | 9.1 | 23.9 | 663 | 242 |
| (b) fmc 128³ zstd3 | 120 MB | 0.38 | 1.58 | 16.8 | 30.1 | 324 | 205 |
| (c) zarr v2 ZipStore 64³ blosc-zstd3 | 118 MB | 0.37 | 1.77 | 16.2 | 28.1 | 487 | 261 |

（fmc＝自訂格式，blosc 內部 codec；zarr 用 zarr 2.18.3 + numcodecs 0.15.1 裝在 `_pylib_zarr`，僅供 benchmark，正式流程不需要。）

### 決策：fmc，chunk 32³，blosc(zstd, level 3, byte-shuffle)

- 壓縮率 0.36：比未壓縮 npy 省 64%。全量 1.36 TB 對 npy 約 3.8 TB。
- 讀取：單 crop 約 9 ms（熱）、24 ms（冷）；8 worker 約 660 crops/s（熱）。一個 128³ int16 crop 是 4 MB，所以 8 worker 約 2.6 GB/s 的有效讀取，遠超過 GPU 節點需求（每 GPU 每秒數十個 crop）。冷讀取時壓縮反而比 npy 快（IO 量減少）。
- 勝過 zarr：略小、略快、單檔、無額外依賴（只用 python-blosc，ctft 環境已有；沒有 blosc 時自動退回 zlib）。zarr ZipStore 開檔與 metadata 解析成本較高，且需要額外套件。
- lz4 讀得更快（熱 5.9 ms）但大 26%；因為讀取吞吐已遠超需求，選容量較省的 zstd3。若之後發現 dataloader CPU 吃緊，可以只重寫 codec（header 記錄 cname，讀取端自動識別，`--cname lz4` 即可，同一目錄可混用）。
- 128³ chunk 較慢（一次解壓 8 MB chunk、取 crop 時浪費多）；32³ 因為 crop 邊緣對齊更細所以浪費最少。沿 z 相鄰的 chunk 在檔案中連續，`read_crop` 會合併成一次 `pread`。
- 隨機存取不必整檔解壓：header＋chunk 表（每個 chunk 12 bytes）在開檔時一次讀入，之後每個 crop 只 `pread` 需要的 chunk。fork 安全（fd 依 pid 重開）。

## 3. 容量與建構時間估算

方法：`build_cache.py --sample-per-dataset 12`（每資料集依 z spacing 排序後等距抽 12 個，涵蓋薄／厚切），共 **298 個體積**，在 Slurm 1 個作業（16 CPU、16 worker）完整跑前處理與寫入：**101 秒、0 失敗、3.48 GB**。
外推：全量影像數 × 樣本平均 bytes／耗時。全量影像 = `select_pool(task='ssl', include_val=True, exclude_dup=False)` 後再扣掉 test 影像、以 img_path 去重＝**113,310 個體積**（別名 25,016 筆不另存）。
tar.gz 串流解壓實測約 1.2 GB/s（解壓後位元組）；每個 tar 只串流一次，總串流時間 <0.3 小時，可忽略。

| 資料集 | 全量體積 | MB／體積 | 秒／體積 | 全量 TB | CPU 小時 |
|---|---|---|---|---|---|
| abdomenatlas | 8,160 | 13.0 | 4.1 | 0.11 | 9.5 |
| amos22 | 300 | 16.9 | 3.7 | 0.01 | 0.3 |
| bimcv_r | 5,581 | 14.8 | 5.7 | 0.08 | 8.8 |
| cads | 2,597 | 12.2 | 4.4 | 0.03 | 3.1 |
| cancerverse | 11,794 | 14.6 | 8.5 | 0.17 | 27.9 |
| chaos | 20 | 6.2 | 2.4 | 0.00 | 0.0 |
| ctrate（含 radgenome／rexg 別名） | 23,466 | 10.8 | 1.2 | 0.25 | 7.5 |
| ctspine1k | 610 | 16.2 | 8.2 | 0.01 | 1.4 |
| flare_pancancer | 9,263 | 10.0 | 2.9 | 0.09 | 7.4 |
| flare_task4 | 9,648 | 11.5 | 3.9 | 0.11 | 10.5 |
| han_seg | 41 | 18.3 | 9.5 | 0.00 | 0.1 |
| inspect | 7,370 | 8.0 | 3.9 | 0.06 | 8.0 |
| kits | 366 | 18.4 | 5.5 | 0.01 | 0.6 |
| lumos | 263 | 3.7 | 3.0 | 0.00 | 0.2 |
| luna16 | 677 | 9.1 | 4.0 | 0.01 | 0.8 |
| merlin | 20,364 | 15.7 | 6.3 | 0.32 | 35.6 |
| msd | 945 | 8.9 | 2.8 | 0.01 | 0.7 |
| pants | 8,904 | 6.6 | 1.9 | 0.06 | 4.9 |
| ribfrac | 500 | 13.9 | 6.5 | 0.01 | 0.9 |
| seg_cq500 | 48 | 2.3 | 2.9 | 0.00 | 0.0 |
| totalsegmentator_v1 | 1,139 | 13.4 | 2.4 | 0.02 | 0.8 |
| totalsegmentator_v2 | 1,139 | 7.5 | 1.0 | 0.01 | 0.3 |
| verse | 115 | 19.3 | 7.4 | 0.00 | 0.2 |
| bimcv_r 等「orient_flag 非 ok」者 | 不處理 | | | | |
| **合計** | **113,310** | 平均約 12 | 平均約 4.1 | **約 1.36 TB** | **約 130** |

- **全量快取約 1.4 TB**（PLAN 原估 100k × 100–200 MB = 10–20 TB，高估一個數量級：1.5 mm 等向體素數中位數只有 10–20 M，且 5 mm 資料升採樣後極平滑、壓縮率高）。
- **建構時間**：約 130 CPU 小時。一個 16 CPU 的作業約 8 小時；用 `--array=0-3`（4 個 shard）約 2 小時。Lustre 寫入吞吐不是瓶頸（樣本跑時約 35 MB/s，遠低於上限）。
- 外推誤差：每資料集只 12 個樣本，個別資料集 ±30%，合計 ±10–15%。樣本是在 16 worker 同時競爭下量到的單體積耗時。

## 4. 疑慮與備註

- **CT-RATE npz 的 `hu` 不是 uint8 視窗量化**：是 blosc2 打包的 int16 HU（`vol5_loader.py` 與實測 `blosc2.unpack_array2` 皆確認，值域 -1122…2139）。manifest 的 dtype=uint8、shape=[16575807] 只是讀外層位元組的假象，`nifti_utils.hu_sample_npz` 的「uint8_quantized_not_judged」判斷因此是誤標。`preprocess.load_volume` 正確解包；只有在 blosc2 解不開且資料真為 uint8 時才標 `quantized_uint8=True` 並 Skip（視窗未知，無法還原 HU）。
- CT-RATE 為模擬 5 mm（z 厚 5.0）：快取時 z 升採樣 3.3 倍到 1.5 mm（線性）；meta 的 `orig_spacing`、`flags=['thick_z']` 保留原厚度供訓練加權。這些體積的 z 方向資訊量其實只有 1/3.3。
- 面內 <0.6 mm 的 CT-RATE 原流程做過 2×2 binning（`vol5_loader.bin_inplane`）；本流程不重複 binning，而是直接用抗混疊 tent 核降採樣到 1.5 mm（效果等價或更平滑）。
- 重採樣為「每軸抗混疊線性（tent 半寬 = max(原 spacing, 目標 spacing)）」，不是 `grid_sample`；薄層降採樣不混疊，厚層（z>3 mm）只在 z 軸升採樣（面內若已等於目標則不動）。label 用 `order=0` 最近鄰（M3 用）。
- 方向：用 `io_orientation` 對 affine 規範化（等同 `as_closest_canonical`）。已用 SimpleITK 對 LUNA16（mhd）、HaN-Seg（nrrd）、LUMOS／CHAOS（DICOM）做世界座標與體素值對照（見 §5）。
- 預設只處理 `orient_flag=='ok'`；`affine_suspect`／`z_invalid`／`unreadable` 回傳 Skip（原因字串 `orient_<flag>`）。
- 不支援（Skip，原因字串）：`rar_other`（`unsupported:rar`）、`.nhdr` 分離式 NRRD、`ElementDataFile` 為 LIST 的 MetaImage、非 3D 的 NRRD、uint8 視窗量化 npz（`unsupported:npz_uint8_quantized_unknown_window`）。manifest 內其餘影像（nifti、npz、zip_nifti、tar_nifti、mhd、nrrd、dicom_dir）全部實測可處理（樣本 298 個 0 失敗）。
- HU 規則：原始值用 `dataobj.get_unscaled()` 再套 `dataobj.slope/inter`（BIMCV-R scl_inter -1024／-8192 已測）；-2048／-3024／-8192 padding 因 clip 到 -1024 而視為空氣；樣本中 `low_values_clipped` 旗標標出有此情況的體積。
- 單檔記憶體：3,000+ 切片的體積 HU 縮放、重採樣皆分塊（slab ≤ 256 MB float32），但 NIfTI 讀取本身會載入完整 int16（最大約 1.5 GB）＋解壓緩衝；`--workers 16` 配 64 GB 對這類極端檔需留意，必要時降 worker 數。
- `build_cache.py` 的 `select_pool` 用 `include_val=True, exclude_dup=False`：快取是超集，去重由 pool 端決定；`unassigned` split（約 2,300 筆）不快取。

## 5. 驗證

- 單元測試：tests/test_cache.py、tests/test_preprocess.py（taipei1：36 個通過）：round-trip 精確一致（三種 codec、三種 chunk）、crop 越界補值、RAS 重新定向後的體素對應與軸置換、scl_inter -1024／-8192／0 的 HU 還原、padding 值（-8192／-3024／-2048）與高值 clip、重採樣 shape／常數／線性斜坡／抗混疊／order=0、帶狀實作與稠密矩陣一致、zip／未壓縮 tar（member_offset 與 tar_index）／tar.gz 串流三者讀出相同、npz（blosc2 int16 與 uint8 量化）、mhd／nrrd／DICOM。
- 真實資料交叉驗證（SimpleITK 為參考，隨機 40–60 個體素，以世界座標對應後比對值）：LUNA16（mhd）、HaN-Seg（nrrd）40/40；LUMOS、CHAOS（DICOM）60/60。含 spacing 與 SimpleITK 一致。

## 6. 全量建構紀錄

- 日期：2026-12-08（約 12:25 提交）。Slurm job **2211**（array 0-3，`DATASETS=all NSHARD=4`），p01、每任務 16 CPU／64G／無 GPU、時限 8 h；log：`/mnt/shared/p01/Tony/fm_cache/_logs/fm_cache_2211_<i>.log`；輸出 `/mnt/shared/p01/Tony/fm_cache/`。
- 提交前 dry-run（登入節點，`--datasets all --resume --dry-run`）：manifest 148,961 筆 -> 篩選後 138,326；**96,295 個工作單元、113,310 張影像**（別名列 25,016 不另存檔），與 §3 估計（113,310 張、約 1.36 TB、約 130 CPU 小時）一致。4 個 shard 並行原預估約 2 小時；實測前 11 分鐘每 shard 1.8–2.4 單元/秒（4 shard 合計約 9/秒、0 失敗），每 shard 約 28–29k 單元，修正預估約 3.5 小時（約 16:00 完成）。
- 涵蓋範圍：**僅 manifest（M0 掃描快照，2026-12-08 11:37 的 ALL.parquet）內的記錄**。下載仍在進行（CancerVerse 約 55%、INSPECT 約 38%、FLARE Task4／PancancerCTSeg、PANORAMA 等未完成），adapter 只收「已完成且大小一致」的檔案，因此這次只快取到當時已完成的部分；PANORAMA 等尚未進 manifest 的資料集不在其中。
- 之後增量補齊：
  1. 下載完成後先重跑 manifest（新檔不在舊快照中）：`build_manifest --resume`（Slurm 範本 `scripts/slurm_build_manifest.sbatch`），產生新的 ALL.parquet 與 dup_candidates。
  2. 再補快取（已存在的 .fmc 會略過）：
     `cd /mnt/shared/p01/Tony/foundation_model && DATASETS=all NSHARD=4 sbatch --array=0-3 scripts/slurm_build_cache.sbatch`（預設 EXTRA=`--resume`；只補特定資料集可 `DATASETS=cancerverse,inspect`）。
  3. 全部 shard 結束後合併完成清單：`python scripts/build_cache.py --cache-root /mnt/shared/p01/Tony/fm_cache --index /mnt/shared/p01/Tony/fm_index/ALL.parquet --merge-done`。
- 備註：快取是超集（`include_val=True, exclude_dup=False`；別名同步在池端，快取不受影響）；ctrate 的 test_locked 與 `unassigned` 不快取。
