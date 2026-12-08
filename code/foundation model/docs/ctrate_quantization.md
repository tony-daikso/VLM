# CT-RATE 5 mm 版（vol5_5mm）量化調查

調查日期 2026-12-08（唯讀）。結論先講：**它不是視窗量化 uint8，而是 blosc2 壓縮的 int16 真 HU；不需要視窗映射，可以直接納入 SSL，也不必排除。**

## 為什麼看起來像「攤平 uint8」
npz 內 `hu` 這個鍵的 dtype 是 uint8、shape 是一維（例如 `(16575807,)`），那是 `blosc2.pack_array2` 打包後的**壓縮位元組流**（BITSHUFFLE filter），不是影像本身。
manifest 的 `dtype='uint8'`、`shape=[16575807]` 就是直接讀 npz 外層得到的假象；真正的 shape 在 npz 的 `shape` 鍵（例如 `[512 512 58]`）。

## (a) 產生腳本
- 腳本：`code/Organ-aware Window Learning/use_CT-rate_dataset/owl18/all5mm/src/a5_prep.py`（另有 `d117_5mm_full/src/a5_prep.py` 同名版本）。
  - 5 mm 模擬 = `det5mm ne_stage2_copy.thick_slab()`（md5 be36439556a949cf5250d5c6e310409b）：沿 Z 的 boxcar 平均（T=5 mm、fine=0.5 mm、slab 邊緣對齊第一個原生體素邊緣），輸出保留 slab 本身（Z 間距 5.0 mm）。
  - 平均後 `np.clip(np.rint(v), -32768, 32767).astype(np.int16)`：**只有 int16 的飽和，沒有任何 HU 視窗 clip**。
  - 面內像素 < 0.6 mm 者做一次 2×2 box average（`bin_inplane`，affine 面內 ×2）。
  - 存檔：`blosc2.pack_array2(int16, cparams={..., filters:[BITSHUFFLE]})` 的 bytes 以 uint8 存進 npz 的 `hu`。
- 讀取：`/mnt/shared/p01/Tony/CT-RATE/vol5_loader.py` 的 `load_vol5(path)`（取自 a5_prep.py，邏輯未改）；README 也明寫「hu（blosc2 壓縮 int16 HU）」。

## (b) 抽樣 5 個 npz（taipei1，train_10000_a_1 … train_10004_a_1）
npz 鍵：`hu`（uint8 位元組流）、`shape`（int64[3]）、`affine`（4×4）、`native_zooms`（3）、`sim`（JSON 字串：recipe、T_mm=5.0、fine_mm=0.5、axis、dtype=int16 rint）。沒有 window／lo／hi 之類的鍵。

| 檔案 | 解壓 dtype／shape | HU min / p1 / p50 / p99 / max | 備註 |
|---|---|---|---|
| train_10000_a_1 | int16 (512,512,58) | -1122 / -1020 / -861 / 572 / 2139 | 面內 0.611，native Z 1.0 |
| train_10001_a_1 | int16 (512,512,62) | -8192 / -8192 / -896 / 443 / 1662 | 有 -8192 padding（>1% 體素） |
| train_10002_a_1 | int16 (512,512,63) | -8192 / -1030 / -883 / 409 / 6736 | -8192 padding；高值金屬 |
| train_10003_a_1 | int16 (256,256,64) | -1024 / -992 / -92 / 480 / 2535 | 面內 1.13（原生 0.566 已 bin） |
| train_10004_a_1 | int16 (512,512,59) | -8192 / -1021 / -943 / 355 / 2081 | -8192 padding |

每個體積抽樣的相異 HU 值約 2,300–2,700 個（不是 256 階）；值域超出 [-1024,3071] 的情形（-8192 padding、>3071 金屬）顯示**沒有視窗裁切**。

## (c) 映射與資訊損失
- 不需要 `HU≈lo+v/255*(hi-lo)`：解壓後即為 int16 HU，量化步長 = 1 HU（只有 `rint` 的取整），無視窗損失。
- 真正的資訊損失是 **Z 向 5 mm boxcar**（薄切細節被平均，非強度量化）與部分影像面內 2×2 binning。
- 與其他資料集相同，需要在快取階段做：clip 到 [-1024, 3071]（處理 -8192 padding 與金屬極端值）。-8192 填充區 clip 後等同空氣，建議 crop 取樣用前景比例檢查避開。
- 結論：CT-RATE 5 mm 可直接當 `intensity_kind='hu'` 納入 SSL／seg／rpt。注意它是「厚層 5 mm」，重採樣到 1.5 mm 等向後 Z 向是插值而來（影像在 Z 上偏平滑），建議在 SSL 中依 `z_spacing` 做資料集溫度或厚度加權（plan §3.2），不要拿它的 Z 向細節當監督目標。
- A 的快取程式必須用 blosc2 解壓（`blosc2.unpack_array2(npz['hu'].tobytes())`），不能把 `hu` 當一般 uint8 陣列；shape 取 npz 的 `shape` 鍵。manifest 內 ctrate／radgenome／ctrate_rexg 的 `shape`、`dtype` 欄位不可信（shape 只是位元組長度）。
- 副作用：manifest 的 header 指紋對這三個資料集用的是位元組長度當 shape，因此 ctrate↔radgenome 的指紋重疊群組（22,307 群）仍成立（兩者同一組 npz bytes 長度＋affine），但不能拿來和其他資料集比對。

## 其他版本線索（只讀 taipei1；CT-rate 機器不嘗試連線）
- README 明寫此資料夾「不含」薄切原檔（`ctrate/raw` 刻意未複製）；官方 valid／test_locked 也不在此（只有 train 21,484 + dev 2,384）。
- taipei1 上相關資料夾（未深入、只列名稱）：`/mnt/shared/p01/Tony/ctrate_5mm_retest`（320G；det_5dz、final_v2、inputs…）、`ctrate_ft5`（590G；cache_v5、cache_v5_1p0…，疑為不同重採樣的快取）、`ctrate_xres`（8.4G）、`CT-RATE_extra`（1.2G，VQA／下載腳本）、`RadGenome`、`ReXGroundingCT`、`CADS_meta/0041_ctrate`（CADS 對 CT-RATE 的對應表）。
- 這些資料夾內是否有薄切 HU 或不同間距的 CT-RATE 影像需另行確認；根據 README，薄切原檔位於 CT-rate 機器（`/media/daikso/CTDATA`，使用者記憶中的位置），taipei1 連不到。薄切在 CT-RATE 屬 5 mm 規則下不可用於非 foundation-model 專案；此專案已豁免（使用者 12-07）。
- 重要：此專案的資料池中，來源 `/mnt/home/tony.tu/Tony/ctrate/all5mm/vol5/` 為原路徑（taipei1 已複製到 `/mnt/shared/p01/Tony/CT-RATE/vol5_5mm/`）。
