# vitb_100k 預訓練成果圖

產生方式：`scripts/viz_vitb_100k.py`（沿用 `viz_mae.py` 的載入／遮罩／重建流程；taipei1 1 GPU，job 2584，輸出於 `_runs/viz_vitb_100k/`）；`scripts/plot_loss_vitb_100k.py`（loss 曲線）。`python scripts/viz_vitb_100k.py --replot --out <含 recon_data.npz 與 meta.json 的資料夾>` 可在 CPU 重畫圖 1、2。

## 設定（從 config／ckpt 讀出的實際值）
- 模型 ViT-B 3D MAE，crop 128x128x128，patch 16x16x16（8x8x8=512 個 patch），mask_ratio 0.75（每樣本實測遮罩比例 75%），decoder dim 512／depth 4，norm_pix_loss=false。
- 輸入值域 HU -1000..1000 線性映射到 [-1,1]；loss／MSE 皆為此正規化單位下「被遮罩 patch」的 MSE（誤差圖換回 HU，色階 0–300 HU）。
- 驗證集：訓練時定義的固定驗證集（val_volumes=424，val_seed=12345，每體積固定 crop）。從中各取一個資料集一個樣本，共 14 個，樣本挑選種子 2026，不看影像品質；各 ckpt、各樣本使用同一遮罩種子，所以遮罩相同。
- 遮罩圖灰色 = 被遮住；重建圖為「可見 patch 貼回原值」的標準 MAE 圖示，誤差只在被遮 patch 計算。
- 切面：陣列軸序 (X,Y,Z)；axial 取 Z、coronal 取 Y、sagittal 取 X 的中央切面（已目視驗證；axial 前在上，coronal／sagittal 頭在上，sagittal 前在左）。
- 顯示窗：胸（ctrate、inspect、luna16）肺窗 -1000..400；骨／頭頸類（ctspine1k、verse、ribfrac、totalsegmentator_v2、seg_cq500、han_seg）-400..600；其餘軟組織 -160..240 HU。

## Checkpoint
| 名稱 | 步數 | 檔案 |
|---|---|---|
| pilot 20k | 20000 | `_runs/pilot_vitb_20k/ckpt_ms00020000.pt` |
| 100k-run 20k / 40k / 60k | 20000／40000／60000 | `_runs/vitb_100k/ckpt_ms000{20,40,60}000.pt` |
| latest | 70000 | `_runs/vitb_100k/ckpt_step00070000.pt`（mtime 超過 5 分鐘、確定寫完的最新者；訓練仍在進行） |

## 圖
- `fig1_recon_part1..4.png`：重建對照（latest, step 70000）。每個樣本 3 切面 x 4 欄「原圖｜遮罩後輸入｜重建｜誤差圖」，每張 4 個樣本（#1–4、#5–8、#9–12、#13–14）。
- `fig2_progress_part1..4.png`：訓練進展對照，同樣本同遮罩，欄為 原圖｜pilot 20k｜100k-run 20k｜40k｜60k｜latest(70k)，每樣本 axial＋coronal 兩列，黃字為 masked-patch MSE。
- `fig3_loss_curves.png`：log.jsonl 的 train loss（移動平均）與 val loss（每 2000 步），疊上先導 20k；左線性、右對數。vitb_100k 畫到 72000 步，val 0.0106。
- `mse_table.json`、`meta.json`：各 ckpt 各樣本 masked-patch MSE，樣本 UID／ckpt 路徑。

## 樣本與 masked-patch MSE（正規化單位）
| # | 資料集 | UID | pilot 20k | run 20k | 40k | 60k | 70k |
|---|---|---|---|---|---|---|---|
| 1 | ctrate | ctrate/train_7379_b_1 | 0.0093 | 0.0080 | 0.0061 | 0.0059 | 0.0056 |
| 2 | inspect | inspect/PE4524297 | 0.0292 | 0.0272 | 0.0217 | 0.0203 | 0.0196 |
| 3 | luna16 | luna16/1.3.6.1.4.1.14519.5.2.1.6279.6001.107109359065300889765026303943 | 0.0188 | 0.0180 | 0.0158 | 0.0152 | 0.0149 |
| 4 | merlin | merlin/AC424167c | 0.0109 | 0.0096 | 0.0083 | 0.0076 | 0.0077 |
| 5 | flare_task4 | flare_task4/p1__WAWTACE_Portal_0088 | 0.0078 | 0.0066 | 0.0058 | 0.0060 | 0.0053 |
| 6 | abdomenatlas | abdomenatlas/BDMAP_00003419 | 0.0203 | 0.0194 | 0.0163 | 0.0150 | 0.0148 |
| 7 | pants | pants/PanTS_00000607 | 0.0309 | 0.0281 | 0.0236 | 0.0220 | 0.0219 |
| 8 | cancerverse | cancerverse/CV_00003757 | 0.0119 | 0.0113 | 0.0084 | 0.0082 | 0.0079 |
| 9 | ctspine1k | ctspine1k/COLONOG__1.3.6.1.4.1.9328.50.4.0392 | 0.0264 | 0.0239 | 0.0212 | 0.0210 | 0.0210 |
| 10 | verse | verse/sub-verse549 | 0.0053 | 0.0048 | 0.0039 | 0.0035 | 0.0034 |
| 11 | ribfrac | ribfrac/RibFrac494 | 0.0172 | 0.0174 | 0.0162 | 0.0146 | 0.0151 |
| 12 | totalsegmentator_v2 | totalsegmentator_v2/s1134 | 0.0605 | 0.0546 | 0.0485 | 0.0453 | 0.0445 |
| 13 | seg_cq500 | seg_cq500/CQ500-CT-489 | 0.0331 | 0.0288 | 0.0231 | 0.0212 | 0.0201 |
| 14 | han_seg | han_seg/case_12 | 0.0059 | 0.0050 | 0.0045 | 0.0036 | 0.0034 |
| 平均 | | | 0.0205 | 0.0187 | 0.0160 | 0.0150 | 0.0147 |

注意：14 個樣本只是小樣本，單一固定遮罩，MSE 有隨機性；#4、#5、#9、#11 在相鄰 ckpt 間有小幅回升或持平，屬正常波動，非趨勢。#14 han_seg 的 crop 幾乎是空氣／床板，#1、#10 以軟組織為主，MSE 低不代表重建困難度低。
