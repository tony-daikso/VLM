# U5 opt6 heads (all5mm) — 報告 2026-11-19

## 原始碼與設定
- 原始：A6000 備份 `ctrate_owl18/opt6/opt6.py`（與 `ctrate_owl18_v61/opt6/opt6.py` 相同），各 run 設定取自 `opt6/runs/<run>/meta.json`、`hp_grid.csv` 與 `queue*.txt`。
- 下游讀取的原始輸出：`/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18/opt6/runs/<run>/{oof_scores,dev_scores}.csv`
  - fib3（`fibrosis_3class/src/fib3.py`；U6 `u6_fib3.py`、`u6_fib_r2.py`）：`ens8_mt_age`、`mt6_rules`、`fs_meanr2_w0` 的 pulmonary_fibrotic_sequela 欄
  - nodule3（`nodule3/src/n3_stack.py`）：`opt6/runs` 下**所有** tasks 含 lung_nodule 的 run（U6 5mm 用 `U5_opt6/out5mm`）
- 複本：`src/opt6_u5.py` 只改 I/O，邏輯不動。改動如下：
  - 路徑改成 CLI 參數：`--emb_matrix --owl_emb_dir --radar_h5 --split --labels --aux --out_dir`。
  - `load_rows` 改讀 train/dev-only 的 split 與 labels，不再列 emb 目錄。
  - RADAR h5 只讀 train/dev 列；`rflat` 沒給 OWL 時用零佔位，因為 `Head("rflat")` 不用 OWL。
  - 新增 `matrix` 子命令，與 `owl_probe.load_matrix` 同邏輯；60 例自測與原 `emb_matrix.npz` 逐位元相同。
  - 移除 stack / greedy / final / xeval 子命令。
  - 未改動：fold（split.csv 病人分組 5-fold）、超參數網格、seed、OOF → 全 train refit → dev 的流程、輸出格式。
- 資料（train/dev only）：`data/labels_traindev.csv`、`data/radar_traindev.h5`；Spark 另有 `emb_matrix_thin.npz`（md5 與原檔相同）。

## 輸出（每個 run 一個目錄 `<out_dir>/<run>/`）
- 檔案：`oof_scores.csv`（volume, fold, <tasks>，train 21,484 列）、`dev_scores.csv`（volume, <tasks>，dev 2,384 列）、`meta.json`、`hp_grid.csv`、`model_full.pt`、`model_folds.pt`。
- `ens8_mt_age` 只有 scores 與 meta（權重在 8 個成員 run 裡）。
- 各 run 的欄位：
  - mt6_*：6 類
  - mt11_*：11 類
  - ens8_mt_age：6 類
  - fs_meanr2_w0：pulmonary_fibrotic_sequela
  - nod_*：lung_nodule
- 薄切驗證：`runs_thin/`；5 mm：`out5mm/`（U6 預設讀這裡）。

## 重現表（薄切 features，Spark GB10，torch 2.9.1；原始 = A6000）
LBFGS 頭（10 個）：λ 相同（皆 0.3），OOF AUROC 到小數第 4 位都相同。每列預測全部在 5e-3 內，Spearman 1.0000；mean |Δ| ≤ 4e-4，OOF max |Δ| 1.0–3.8e-3。
| run | OOF AUROC 原→新 | OOF mean/max |Δ| | dev max |Δ| | ≤5e-4 列比例 OOF/dev |
|---|---|---|---|---|
| nod_rflat2_w0 | .6895→.6895 | 1.1e-4 / 1.0e-3 | 2.0e-4 | .989/1.00 |
| nod_rflat2_age | .6810→.6811 | 1.9e-4 / 3.8e-3 | 4.4e-4 | .906/1.00 |
| nod_rflat2_kg_age | .6736→.6735 | 3.1e-4 / 2.5e-3 | 8.8e-4 | .799/.970 |
| nod_rflat2_nodmass_weak | .6888→.6888 | 2.1e-4 / 1.4e-3 | 8.9e-4 | .931/.949 |
| nod_rflat2_nodsmall_dw | .6843→.6843 | 1.4e-4 / 1.0e-3 | 6.3e-4 | .980/.994 |
| nod_rflat2_nodsmall_dw_nodmass_weak | .6841→.6841 | 1.4e-4 / 1.3e-3 | 2.2e-4 | .974/1.00 |
| nod_rflat2_unm05 | .6860→.6860 | 1.7e-4 / 1.3e-3 | 1.0e-3 | .957/.970 |
| nod_rflat_lb_w0 | .6895→.6895 | 2.1e-4 / 3.2e-3 | 2.0e-4 | .866/1.00 |
| nod_rflat_lb_kg | .6825→.6825 | 2.7e-4 / 2.8e-3 | 9.1e-4 | .844/.978 |
| fs_meanr2_w0 | .6952→.6952 | 3.8e-4 / 3.8e-3 | 7.6e-4 | .713/.983 |

mt 頭（SGD＋dropout）：逐列**不能**重現到第 3 位。AUROC 差在 ±.008 內，mt6_age_s1 的超參數選擇翻轉。
| run | wd/ep 原→新 | 肺結節 OOF | 纖維化 OOF | OOF mean |Δ| | Spearman（OOF） |
|---|---|---|---|---|---|
| mt6_age | .001/4 → 同 | .6343→.6341 | .6636→.6628 | .014 | .989 |
| mt6_age_s1 | .001/4 → **.01/12** | .6339→.6317 | .6554→.6506 | .083 | .768 |
| mt6_age_s2 | .001/8 → 同 | .6408→.6411 | .6506→.6520 | .029 | .964 |
| mt6_age_s3 | .001/6 → 同 | .6421→.6423 | .6625→.6625 | .019 | .985 |
| mt6_age_s4 | .001/8 → 同 | .6266→.6260 | .6625→.6624 | .029 | .967 |
| mt11_age | .001/6 → 同 | .6361→.6355 | .6557→.6555 | .017 | .985 |
| mt11_age_s1 | .001/4 → 同 | .6377→.6385 | .6560→.6568 | .011 | .992 |
| mt11_age_s2 | .001/6 → 同 | .6346→.6333 | .6494→.6496 | .016 | .988 |
| ens8_mt_age | – | .6531→.6530 | .6752→.6757 | .013 | .995（纖維化欄） |
| mt6_rules | .001/4 → 同 | .6376→.6367 | .6878→.6880 | .012 | .995（纖維化欄） |

原因：
- CUDA RNG 已驗證相同：randperm 與 dropout mask 在 GB10/torch 2.9.1 與 RTX 3080/torch 2.7.1 上 md5 相同。
- 差異來自不同 GPU 架構與 torch/cuBLAS 的浮點運算順序（A6000 sm86 對 GB10 sm121），被 SGD 與 dropout 放大。
- mt6_age_s1 的翻轉是 OOF 網格近乎平手：原 (.001,4) .68890 對 (.01,12) .68742；新 (.001,4) .68818 對 (.01,12) .68822，差 4e-5。
- Spark 本身逐位元可重現：mt6_age 與 nod_rflat2_w0 重跑一次 `runs_thin_rerun/`，差異為 0。所以 5 mm 結果在 Spark 上是確定性的。若要比較薄切與 5 mm 的差異，應以 `runs_thin/`（同硬體）作為薄切基準，而不是 A6000 原檔。
- 未測：CT-rate 3080（sm86，與 A6000 同為 GA102）可能可以逐位元重現原檔。當時 3080 被別人的 `fmts_frozen3080.py` 佔用（99%），所以沒跑。

## 依賴
- 這些頭只用 base features（OWL emb_matrix、RADAR h5）加上 aux/labels/split，**不依賴** U3（RADAR base）或 U4（OWL probe）的輸出。
- RADAR 頭（nod_*）只需 radar5，不必等 OWL5。
- `fs_meanr2_w0` 需要 OWL5 與 radar5；mt 頭需要 OWL5。
- `ens8_mt_age` 依賴 8 個 mt *_age run。
- 下游：U6 讀 `U5_opt6/out5mm`。
  - fib3 只讀 3 個纖維化 extras。
  - nodule3 的 `n3_stack` 會掃描 opt6_runs 裡**所有含 lung_nodule 的 run**。out5mm 中 mt6/mt11/ens8/mt6_rules 也有 lung_nodule 欄，而原 opt6/runs 有約 120 個 run。若 U6 要與原版一致，請以白名單指定 run。

## 時間
在 Spark 上同時跑 6 條（另有 U3/radar5 共用 GPU，CPU load 約 30）：
- LBFGS 頭：每個 14–25 分
- mt 頭：每個 15–23 分
- 兩條 queue 總長約 70 分
- 原 A6000：LBFGS 70–180 s，mt 325–440 s

## 5 mm
11-19 17:00 時 features 尚未產出：`all5mm/features/` 是空的，vol5 只有 2,971/23,868。
- 從 Mac relay 執行：`bash <(ssh CT-rate cat /media/daikso/Tony/CT-rate/owl18/all5mm/heads/U5_opt6/src/run5mm.sh)`
  - 可用環境變數覆蓋：`RADAR5=`（預設 `features/radar5.h5`；不存在時改用 `features/radar5/ctrate_radar5.h5`）、`EMB5=`（預設 `features/owl5/emb`）、`LANES=3`。
- 內容：
  1. 在 CT-rate 執行 `opt6_u5.py matrix` 組 OWL5 cache；任何一窗缺檔的列會被剔除，產生 `split_traindev_owl.csv`，所有頭共用這個 split（與原版相同）。接著用 `prep_data.py` 取 radar5 的 train/dev 子集。
  2. md5 校驗後 relay 到 Spark。
  3. 在 Spark 跑 `runq.sh queue_radar.txt` 與 `queue_owl.txt`，最後產生 `ens8_mt_age`。
  4. 把 `out5mm/` 與 logs 拷回 CT-rate `U5_opt6/out5mm/`。
