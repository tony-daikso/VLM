# 全量快取整理與驗證（job 2211 完成後）

日期：2026-12-08。程式：`scripts/verify_cache.py`、`scripts/slurm_verify_cache.sbatch`（Slurm CPU 作業 2326，16 CPU，約 4 秒完成掃描與抽驗）。
原始輸出：taipei1 `/mnt/shared/p01/Tony/foundation_model/_runs/cache_verify.json`。快取根目錄：`/mnt/shared/p01/Tony/fm_cache/`。

## 1. 合併完成清單

- 4 個 array 任務（job 2211）全部 COMPLETED。合併前各資料集目錄是 `_done.s0..s3.tsv`（尚未合併）。
- 已執行（登入節點，純 tsv 合併，數秒）：
  `python scripts/build_cache.py --cache-root /mnt/shared/p01/Tony/fm_cache --index /mnt/shared/p01/Tony/fm_index/ALL.parquet --merge-done`
  結果：25 個資料集目錄各有一個 `_done.tsv`，`_done.s*.tsv` 已刪除（現存 0 個）。`train_mae.read_done_union` 與 `ssl_dataset.read_done_paths` 都讀 `_done*.tsv`，合併後行為不變。
- `_failed.s*.tsv` 未合併（merge_done 只處理 `_done*`），保留原檔。

## 2. 每資料集檔數與位元組

別名資料集 radgenome、ctrate_rexg 只有 `_done.tsv`（路徑指向 `ctrate/` 下的同一批檔案），不佔空間。

| 資料集 | .fmc 檔數 | GB（10^9） | `_done` 列數 | 與 `_done` 差異 |
|---|---|---|---|---|
| abdomenatlas | 8,160 | 116.5 | 8,160 | 0 |
| amos22 | 300 | 4.4 | 300 | 0 |
| bimcv_r | 5,581 | 78.5 | 5,581 | 0 |
| cads | 2,597 | 34.7 | 2,597 | 0 |
| cancerverse | 11,790 | 219.4 | 11,790 | 0（另 4 個失敗，見 §3） |
| chaos | 20 | 0.1 | 20 | 0 |
| ctrate | 23,466 | 266.1 | 23,466 | 0 |
| ctrate_rexg（別名） | 0 | 0 | 1,551 | 指向 ctrate |
| radgenome（別名） | 0 | 0 | 23,465 | 指向 ctrate |
| ctspine1k | 610 | 10.1 | 610 | 0 |
| flare_pancancer | 9,263 | 101.2 | 9,263 | 0 |
| flare_task4 | 9,648 | 146.8 | 9,648 | 0 |
| han_seg | 41 | 0.8 | 41 | 0 |
| inspect | 7,370 | 68.4 | 7,370 | 0 |
| kits | 366 | 5.4 | 366 | 0 |
| lumos | 263 | 0.9 | 263 | 0 |
| luna16 | 677 | 6.6 | 677 | 0 |
| merlin | 20,364 | 354.0 | 20,364 | 0 |
| msd | 945 | 10.4 | 945 | 0 |
| pants | 8,904 | 69.5 | 8,904 | 0 |
| ribfrac | 500 | 7.1 | 500 | 0 |
| seg_cq500 | 48 | 0.1 | 48 | 0 |
| totalsegmentator_v1 | 1,138 | 15.4 | 1,138 | 0（另 1 個失敗） |
| totalsegmentator_v2 | 1,139 | 15.4 | 1,139 | 0 |
| verse | 115 | 2.3 | 115 | 0 |
| **合計** | **113,305** | **1,534.1（= 1.534 TB = 1.395 TiB；du 顯示 1.4T）** | | |

- 對照預估：docs/cache_benchmark.md §3 估計 113,310 張／約 1.36 TB。實際 113,305 張（= 預估 − 5 個失敗），位元組為預估的約 +2.6%（若 1.36 為 TiB）；若 1.36 為 10^12 則 +12.8%，預估單位未在文件內註明，量級吻合。
- `_done` 列的路徑全部存在於磁碟（`done_paths_missing_on_disk = 0`）；沒有 .fmc 不在 `_done` 內（`fmc_not_in_done = 0`）；沒有 `.tmp` 殘留。

## 3. 失敗清單：共 5 個（不是 1 個），皆為來源檔損毀，不是程式問題

| uid | 原因（_failed） | 診斷 |
|---|---|---|
| cancerverse/CV_00000989 | read_error:error | `gzip -t`：invalid compressed data--format violated（下載損毀，46 MB） |
| cancerverse/CV_00001641 | read_error:error | 同上（47 MB） |
| cancerverse/CV_00004290 | read_error:OSError | gzip 串流可解但內容被截斷：NIfTI 預期 336,592,896 位元組，只讀到 57,147,392 |
| cancerverse/CV_00005128 | read_error:OSError | 同上：預期 200,802,304，只讀到 37,224,448 |
| totalsegmentator_v1/s0864 | read_error:BadZipFile | zip 內該成員 bad CRC（cca32844，應為 08acde52）；zip 檔本身損毀 |

處理建議（尚未動作）：CancerVerse 4 例重新下載對應檔（大小與官方清單比對）；TotalSegmentator v1 s0864 在 v2 資料集中應有同一病例（v2 已快取），可由去重處理，不必補。這 5 例不影響訓練（缺的就是不在 `_done`）。

## 4. 抽驗（分層，276 個檔，0 個壞檔）

- 每個實體資料集（23 個）隨機抽 12 個，共 276 個（別名不重複抽）。每個檔：用 `CacheVolume` 開檔，`read_crop` 隨機 3 個 128³（共 828 個 crop），檢查 dtype=int16、shape=(128,128,128)、值域落在 [-1024, 3071]、crop 不是常數、meta 的 spacing 皆為 1.5 mm 且不是 quantized_uint8。
- 另有 94 個（shape ≤ 400³ 者，約 1/3）做 `read_all` 全體積檢查：shape 與 header 一致、非常數、前景（> -500 HU）比例 ≥ 1e-4、值域合法。
- 結果：**壞檔 0；常數 crop 0；全空氣體積 0；shape／值域／dtype／spacing 異常 0。**
- 限制：12/資料集的抽樣只能偵測系統性問題；盛行率低於約 1% 的壞檔仍可能漏掉。下游每個 `ssl_dataset` 讀檔失敗會被跳過並計數（`runtime_skipped`），訓練不會因此中斷。
