# vitb_100k 預訓練成果圖（最終 100k 步）

產生方式：`scripts/viz_vitb_100k.py --out _runs/viz_vitb_100k_final --latest _runs/vitb_100k/ckpt_step00100000.pt`（taipei1 1 GPU，job 2805，由 `scripts/slurm_viz_vitb_100k.sbatch` 以環境變數 `LATEST_CKPT`／`VIZ_OUT` 指定；未設定時行為不變）；loss 曲線由 `scripts/plot_loss_vitb_100k.py` 在 Mac 重畫。70k 版保留於 `../pretrain_vitb_100k/`。

## 設定（實際值）
- ViT-B 3D MAE（103.3M 參數），crop 128^3，patch 16^3（512 個 patch），mask_ratio 0.75（實測 75%），decoder dim 512／depth 4，norm_pix_loss=false。
- 輸入 HU -1000..1000 線性映射到 [-1,1]；MSE 為此單位下被遮 patch 的 MSE；誤差圖換回 HU（色階 0–300）。
- 驗證集：訓練時固定驗證集（config val_volumes=500、val_seed=12345；本次重現實得 432 個體積，70k 版 README 寫 424，樣本 UID 與 70k 版完全相同）。14 個樣本（每資料集一個，樣本種子 2026，不看影像品質），各 ckpt 使用同一遮罩種子 => 同一遮罩。
- 切面：axial 取 axis 2、coronal axis 1、sagittal axis 0 的中央切面；axial 前在上，coronal／sagittal 頭在上，sagittal 前在左。顯示窗：胸（ctrate、inspect、luna16）-1000..400；骨／頭頸（ctspine1k、verse、ribfrac、totalsegmentator_v2、seg_cq500、han_seg）-400..600；其餘 -160..240 HU。
- 最終 val loss 0.010324（step 100000）。

## Checkpoint
pilot 20k：`_runs/pilot_vitb_20k/ckpt_ms00020000.pt`；本次 20k／40k／60k：`_runs/vitb_100k/ckpt_ms000{20,40,60}000.pt`；final：`_runs/vitb_100k/ckpt_step00100000.pt`（step=100000）。

## 圖
- `fig1_recon_part1..4.png`：step 100000 重建對照（原圖｜遮罩後輸入｜重建｜誤差）。
- `fig2_progress_part1..4.png`：欄 原圖｜先導20k｜本次20k｜40k｜60k｜100k，每樣本 axial＋coronal，黃字為 MSE。
- `fig3_loss_curves.png`：train（移動平均）與 val 到 100k，疊先導。
- `mse_table.json`、`meta.json`。

## 樣本與 masked-patch MSE
| # | 資料集 | UID | 先導20k | 本次20k | 40k | 60k | 100k |
|---|---|---|---|---|---|---|---|
| 1 | ctrate | ctrate/train_7379_b_1 | 0.0093 | 0.0080 | 0.0061 | 0.0059 | 0.0054 |
| 2 | inspect | inspect/PE4524297 | 0.0292 | 0.0272 | 0.0217 | 0.0203 | 0.0190 |
| 3 | luna16 | luna16/1.3.6.1.4.1.14519.5.2.1.6279.6001.107109359065300889765026303943 | 0.0188 | 0.0180 | 0.0158 | 0.0152 | 0.0143 |
| 4 | merlin | merlin/AC424167c | 0.0109 | 0.0096 | 0.0083 | 0.0076 | 0.0072 |
| 5 | flare_task4 | flare_task4/p1__WAWTACE_Portal_0088 | 0.0078 | 0.0066 | 0.0058 | 0.0060 | 0.0050 |
| 6 | abdomenatlas | abdomenatlas/BDMAP_00003419 | 0.0203 | 0.0194 | 0.0163 | 0.0150 | 0.0142 |
| 7 | pants | pants/PanTS_00000607 | 0.0309 | 0.0281 | 0.0236 | 0.0220 | 0.0211 |
| 8 | cancerverse | cancerverse/CV_00003757 | 0.0119 | 0.0113 | 0.0084 | 0.0082 | 0.0076 |
| 9 | ctspine1k | ctspine1k/COLONOG__1.3.6.1.4.1.9328.50.4.0392 | 0.0264 | 0.0239 | 0.0212 | 0.0210 | 0.0203 |
| 10 | verse | verse/sub-verse549 | 0.0053 | 0.0048 | 0.0039 | 0.0035 | 0.0032 |
| 11 | ribfrac | ribfrac/RibFrac494 | 0.0172 | 0.0174 | 0.0162 | 0.0146 | 0.0142 |
| 12 | totalsegmentator_v2 | totalsegmentator_v2/s1134 | 0.0605 | 0.0546 | 0.0485 | 0.0453 | 0.0431 |
| 13 | seg_cq500 | seg_cq500/CQ500-CT-489 | 0.0331 | 0.0288 | 0.0231 | 0.0212 | 0.0191 |
| 14 | han_seg | han_seg/case_12 | 0.0059 | 0.0050 | 0.0045 | 0.0036 | 0.0034 |
| 平均 | | | 0.0205 | 0.0187 | 0.0160 | 0.0150 | 0.0141 |

註：小樣本、單一固定遮罩。#11 ribfrac 先導20k→本次20k（0.0172→0.0174）與 #5 flare_task4 40k→60k（0.0058→0.0060）為小幅回升；60k→100k 14 個樣本全部下降。
