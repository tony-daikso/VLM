# fib_xres/model：肺纖維化 MIL 模型層級 薄切 vs 5 mm 交叉解析度（2026-11-27 建立）

**薄切只在本比較內使用**；fib5／all5mm／nod_xres 只讀不改。不讀 test_locked／官方 valid，不做 dev 評估（只有 train 5-fold OOF）。

## 6 格定義（train 解析度 / test 解析度）
| 格 | train | test | MIL 來源 | 狀態 |
|---|---|---|---|---|
| 1 | thin | thin | runs/thin_c1/oof_thin.csv（nano5b d1） | 待 GPU |
| 2 | thin | 5mm | runs/thin_c1/oof_5mm.csv（同一個 job） | 待 GPU |
| 3 | 5mm | thin | runs/xinfer_5mm_c1/oof_thin.csv（fib5 full_c1_5mm fold0-4.pt 推論薄切；3080 免費） | 待薄切 patch |
| 4 | 5mm | 5mm | fib5/runs/full_c1_5mm/oof.csv（已有；M1 .8327） | 完成 |
| 5 | mix | thin | runs/mix_c1/oof_thin.csv（nano5b d2） | 待 GPU |
| 6 | mix | 5mm | runs/mix_c1/oof_5mm.csv（同一個 job） | 待 GPU |

- 主比較＝**MIL 單獨**（fib5 full_c1 配方逐項不變：ResNet18 gated attention-MIL，12 epoch，n_train 128，bs 8，seed 0，inner val 10% 病人，best epoch by val loss）。
- mix＝每個 epoch 每個訓練病例抽一次，解析度用平衡 50/50 隨機指派（另一個 rng，病例順序與 thin／5mm 相同），步數與單一解析度相同；mix 的 inner val loss＝薄切與 5 mm 平均。
- 堆疊（次要）：`STACK_Q`＝MIL＋quant（Qn → LR 頭，巢狀 OOF），`STACK_QP`＝再加 probe 組的 RADAR lin_gate／OWL E0 纖維化 logit（同格）。
  所有學習部分（Qn 轉換、Q 頭、probe、stacker）都在 train 解析度的其他 fold 擬合、套到 fold k 的 test 解析度；mix＝薄切列＋5 mm 列一起擬合。
  註：fib5 正式堆疊用 r3x R3/R2（28 個 base 輸入＋Xm＋Qn），要交叉解析度得重跑 8 個 base head，不可行；STACK_QP 是最接近的可行版本。格 4 的正式堆疊 OOF M1 .845 照舊引用。

## 薄切 patch（成對設計，`src/fx_thin_extract.py`）
- 每個病例的薄切 bag 與 fib5 5 mm bag **同一批 192 個 instance**（同 slab 中心、同平面中心、同 0.70 mm 網格、3 通道＝−5/0/+5 mm、同 HU 窗）；**只差 slab 厚度**：5 mm＝0.5 mm 細取樣 10 個平均（a5_prep 配方），thin＝同中心 3 個平均＝1.5 mm（與 nod_xres thin 1.5 mm 一致）。平面處理同 vol5（像素 <0.6 mm 時 2×2 bin）。
- 每例都用同一程式重建 5 mm patch 並與 fib5 patch 比對：pilot 6 例 + 前幾百例 **mad5＝0（逐位元相同）**；mad5>1 的病例標 check_fail、排除（`lists/ids_pair_ok.txt` 由 `src/build_pair_list.py` 產生）。
- 薄切 vs 5 mm patch：相關 .995，薄切梯度高約 20%（較銳利）。
- 舊 `fibrosis_mil/runs/full_c1`（看似「薄切 MIL」）其實是**由薄切模擬的 5 mm slab＋薄切 mask**，不是薄切輸入 → 不能當格 1；本比較不使用。
- 薄切 quant：fib5 r3x `fib_quant5.features()` 逐字複製，用原生薄切 canonical 卷＋薄切 TS mask（owl18/masks）→ `work/quant_thin/<vol>.json` → `tables/quant_thin.csv`。

## 執行
- CT-rate CPU：`src/run_thin_chain.sh`（11-27 11:25 開跑）：(1) 薄切 patch 8 workers（HDD 讀取瓶頸，約 1.6 s/例 → 約 9–10 h）→ build_pair_list → (2) 薄切 quant 10 workers（約 15–20 h）。停止：`touch logs/STOP_extract`。進度：`logs/thin_extract_progress.txt`、`logs/thin_extract_cases.jsonl`、`logs/chain.log`。
- 格 3：`src/run_xinfer_3080.sh`（CT-rate 3080，0 NT，約 1 h；patch 完成後跑）。smoke 已驗證：fold 模型在 5 mm 重預測與 fib5 oof.csv 最大差 7e-4（bf16 雜訊）。
- nano5b（`nano5b/`，**未送出**）：`push_to_nano5b.sh` 串流 tar 上傳（可續傳），`sbatch/fx_job.sbatch`（1 GPU、`--exclude=hgpn05`、CUDA 1024×1024 matmul precheck 失敗 exit 1、GPU util／NT 記錄到 logs/cost.txt）、drivers d0–d3。
- 評估：`src/fx_eval.py`（CPU；MIL／STACK_Q／STACK_QP；M1【主】／M1abs／M2／M3，病人 bootstrap 2,000、配對 Δ：2−1、3−4、5−1、6−4、4−1、6−5）→ `tables/xres_model_auroc.csv`、`tables/xres_model_delta.csv`。格 4 dry-run 重現 fib5 MIL5（M1 .8327、M1abs .8939、M2 .7200、M3 .7454）。

## nano5b 送出順序與 NT 估計（H100 25 NT/GPU-h）
| 步驟 | 指令（在 /work/u3254574/Tony/fib_xres/sbatch） | 預估 | 上限（-t） |
|---|---|---|---|
| 0 bench | `sbatch -t 00:20:00 --mem=120G fx_job.sbatch "fib_xres bench 1xH100" d0_bench.sh`（上傳 ≥4,000 例即可跑） | ~0.1 h ≈ 3 NT | 8.3 NT |
| 1 thin CV（格 1、2） | `sbatch -t 01:30:00 fx_job.sbatch "fib_xres thin MIL 5-fold CV" d1_cv_thin.sh` | ~0.65 h ≈ 16 NT | 37.5 NT |
| 2 mix CV（格 5、6） | `sbatch -t 01:30:00 --mem=250G fx_job.sbatch "fib_xres mix MIL 5-fold CV" d2_cv_mix.sh` | ~0.75 h ≈ 19 NT | 37.5 NT |
| 3 格 3（選用） | 預設在 3080 跑（0 NT）；nano5b 版 d3 ≈ 2 NT | 0 | — |
| 合計 | | **≈ 38 NT** | 83 NT |
依據：fib5 full_c1_5mm（job 497209）CV 2,135 s、32 s/epoch、54k img/s、112 GB 載入 11 s。1 與 2 可並行（兩個 1-GPU job）。
mix 需兩份 cache 進 RAM（~225 GB）；若 250G 被拒：`FX_MIX_RAM=thin`（5 mm 半數從磁碟讀，先看 bench_mix_disk5 速度）。
