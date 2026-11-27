# fib_xres 盤點（2026-11-27，肺纖維化 薄切 vs 5 mm 交叉解析度：base probe 層級）

薄切只用於本交叉解析度比較。test_locked／官方驗證集一律不讀、不列；dev 不評估（只用 train OOF）。

## 設計（與 nod_xres/probe 完全相同，只換計分疾病與評估定義）
- 6 格：train {thin, 5mm, mix} × test {thin, 5mm}：1 thin/thin、2 thin/5mm、3 5mm/thin、4 5mm/5mm、5 mix/thin、6 mix/5mm。
- probe 訓練：`probe/src/xres_probe_fib.py` 的 train 部分＝`nod_xres/probe/src/xres_probe.py` 逐字複製（只改 OUT、scored 名稱）。
  RADAR base＝radar_probe organ_gate lin_gate（wd 0、40 epochs、lr 1e-3、bs 512、seed 0、26 器官）；OWL base＝owl_probe E0__mean__stdunit（lr 1e-3、wd 1e-3、60 epochs）。
  18 類一起訓練（v6 `labels_disease18.csv`，21,484 train 卷），只取 `pulmonary_fibrotic_sequela` 輸出計分。mix＝同一批訓練卷的薄切列＋5 mm 列、同 fold、標準化在聯集、同 epochs（優化步數 2 倍）。
- fold：`/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18/data/split.csv`（split==train）；已驗證與 fib5 cohort fold 逐列相同。
- 特徵來源（同 nod_xres/INVENTORY.md）：RADAR 薄切＝A6000 備份 `ctrate_radar.h5`；RADAR 5 mm＝`all5mm/features/radar5.h5`；
  OWL 薄切＝`all5mm/heads/U4_owl_probe/build_check/cache/emb_matrix.npz`；OWL 5 mm＝`all5mm/heads/U4_owl_probe/out5mm/cache/emb_matrix.npz`。

## 評估（＝ fib5 final_5mm / fib5/base_eval 的定義）
- 列：`fib5_stack.load_frame(train)`＝`fib5/work/cohort_full.csv` ∩ r3x R3 ∩ r3x R2 ∩ MIL full_c1_5mm＝21,167 train 卷（與 `fib5/stack/final_5mm/stack_oof.npz` 逐列相同，已 assert）。
- 標籤：fib3（0 陰性／1 輕微疤痕或條帶／2 明顯纖維化；`fibrosis_3class/labels_fib3_v1.csv` 核對），status_v6（absent＝明確否認）。年齡缺值排除。
- 指標（fib5_stack.METRICS）：M1 明顯 vs 陰性【主】（1,502 / 12,955）；M1abs 明顯 vs 明確否認陰性（1,502 / 3,096）；M2 輕微 vs 陰性（4,568 / 12,955）；M3 任一陽性 vs 陰性（6,070 / 12,955）；另報 ±2 歲年齡配對 AUROC。
- 分數＝logit(probe 纖維化機率)，ov/mild/any 同一分數（同 fib_base_eval）。
- bootstrap＝fib5_stack.boot_counts 病人層級 2,000 次 seed 0（fib5 原本 1,000 次，故 CI 與 fib_base_metrics 略不同，點估計相同）；配對 Δ 用同一組抽樣。

## 核對（out/checks.csv）
- 6 格 OOF 與 nod_xres 同格的纖維化欄位元相同（max diff 0）→ 同一批模型。
- 格 4 與 all5mm base out5mm oof_scores 最大差 ≤5e-6；格 4 M1 AUROC（RADAR .7623、OWL .7639）＝ fib5/base_eval 的 base(RADAR)/base(OWL)。

## 檔案
- `probe/src/xres_probe_fib.py`、`probe/src/run_all.sh`
- `probe/out/{radar,owl}/train_{thin,5mm,mix}/`：oof_test_{thin,5mm}.csv（18 類 OOF）、model_folds.pt、model_full.pt、meta.json
- `probe/out/xres_fib_oof_auroc.csv`（每格×指標 AUROC、CI、±2 歲配對）、`probe/out/xres_fib_oof_delta.csv`（配對 Δ）、`probe/out/checks.csv`
- `probe/logs/`：train_radar.log、train_owl.log、eval.log

## 注意
- RADAR 薄切與 5 mm 特徵出自不同抽取流程（A6000 原薄切 embeddings vs nano5 all5mm 由模擬 5 mm 卷抽取；whole_emb 相關 0.885），解析度與抽取流程混雜。
- 5 mm 是由薄切模擬的 5 mm，不是真實掃描厚切。
- 只到 base probe；fib5 最終堆疊（MIL＋R3＋R2）的交叉解析度未做。

## 同資料夾其他部分
- `model/`（11-27 11:16 起由另一個工作建立：薄切 MIL／quant 抽取，模型層級交叉解析度）不屬於本 probe 部分，本盤點未涵蓋；該部分請自行補充本檔。


# model/ 部分（2026-11-27，MIL 模型層級交叉解析度；詳見 model/README.md）
- MIL 現況：格 4（5mm/5mm）＝fib5/runs/full_c1_5mm（oof.csv、fold0-4.pt、final.pt；OOF M1 .8327）。其餘 5 格皆無現成。
  `fibrosis_mil/runs/full_c1` 不是薄切輸入（薄切卷模擬 5 mm slab＋薄切 mask），不可當格 1。nano5b `nod_xres/data_thin`（1.5 mm iso 肺 crop、15,420 例）平面 1.5 mm、病例集不同 → 不相容。
- 新薄切 patch：model/work/patches_thin（與 fib5 5 mm bag 同 192 個 instance，只差 slab 厚度 1.5 vs 5 mm；每例重建 5 mm 逐位元比對，mad5=0）。CT-rate CPU 11-27 11:25 開跑（~10 h）。之後薄切 quant（~15–20 h）→ model/tables/quant_thin.csv。
- 格 3＝fib5 fold 模型推論薄切（3080，0 NT）；格 1、2、5、6＝nano5b 兩個 1-GPU job（thin CV、mix CV；未送出，合計約 38 NT）。
- 堆疊（次要）在 model/src/fx_eval.py：STACK_Q＝MIL＋quant；STACK_QP＝再加 probe/out 的 RADAR／OWL 纖維化 logit（同格，讀 probe/out/{radar,owl}/train_*/oof_test_*.csv）。
