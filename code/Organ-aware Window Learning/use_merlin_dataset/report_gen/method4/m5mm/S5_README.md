# S5：14 類分數、threshold、cue_gt、量測校正（T1 統一 head，5 mm）

依 DESIGN.md §2.3 / §3 的 S5 列與決定點 D2（第一輪做 T1）。**只有 CPU，不用 GPU。** 只讀 train／val，test 不開檔。
舊 thin 特徵、`token_route/features`、`runs/W1` 完全沒碰；唯一的舊路徑輸入是 `token_route/data_Z/labels_d14_trval.jsonl`（報告文字推導的標籤，只含 train+val，與影像無關，可用 `--labels` 換掉）。

## 做什麼
1. **s5a_feats.py**（array，CPU）：讀 `feat5/main/<id>.npz`（tok fp16 [914,448] + mask），依 `feat5/token_meta.csv` 把 token 做 mask 平均，得到 182 個 slot × 448 維（`oof5/s5feat/part_i_of_N.npz` 與 `blocks.json`）。block：`o_<unit>`（organ3 十二個器官各 5 window）、`b_all/b_lum/b_ribs`（bone3，3 window × mean/max）、`r_all`（rib3）、`u_<group>`（九個 region-unit 群，K、R 收成一個，W × mean/max）。
2. **s5b_heads.py**（單機 CPU）：固定 `folds.csv`（train 隨機 5 折，seed 0；val = -1）。每病一個 head：該病指定的 block（`s5_common.SPEC`）＋S3 量測值（可關）→ 標準化（absent slot 補均值）→ L2 logistic regression（C = 0.01、class_weight balanced）。train = 5 折 OOF，val = 全 train refit。val 標籤只用來報 AUROC，不參與任何選擇。
3. **s5c_post.py**（秒級）：Platt（僅 train OOF）→ `scores_trval_prob.csv`、`calib.json`；threshold（`t_neg` 敏感度 .95、`t_pos` 特異度 .95、`t_f1`，與舊 `m1_thresholds.py` 同公式、同欄位）；量測校正（AAA 直徑 `abd_eq_rmax/10`、脾長 `sp_cc_main_cm` 對 train 報告數值線性回歸，同舊 `calib_measure`）；`cue_gt.json`（同舊 `build_cue_gt.py`，只含 train 標籤，pool 取 train OOF 機率 round 2 位）。

## 輸入
| 檔 | 內容 |
|---|---|
| `lists/ids_trval.txt`, `lists/split_trval.csv` | 白名單（20,364：train 15,309／val 5,055），分割中出現 train／val 以外的值會 assert 失敗 |
| `feat5/main/<id>.npz`, `feat5/token_meta.csv` | S4 輸出（914 token） |
| `feat5/{measure_trval,bd_hu,hu_feats,sp_geom,aaa_geom}.csv` | S3 輸出 |
| `--labels`（預設 `token_route/data_Z/labels_d14_trval.jsonl`） | `study_id, split, answer{disease:{category,detail,…}}`；定義 A：yes/probably_yes = 1，no/probably_no/not_mentioned = 0，unclear = NaN |

## 輸出（`$M5` 下）
| 檔 | 格式 |
|---|---|
| `oof5/folds.csv` | study_id, split, fold |
| `oof5/labels14_trval.csv` | study_id + 14 欄 0/1/NaN + split |
| `oof5/scores_trval.csv` | study_id, split, 14 欄 logit（train OOF／val refit；沒分數 = 空） |
| `oof5/scores_trval_prob.csv`, `oof5/calib.json` | Platt 機率（同舊檔格式）、每病 a,b,prev,brier |
| `oof5/check.csv` | disease, split, n, n_labeled, pos, auroc（驗收表） |
| `oof5/sources.json` | 每病 head 的 block、量測、C、維度 |
| `method1_5/thresholds.csv` | disease, 疾病, t_neg, t_pos, t_f1, train_f1_at_tf1, train_n_pos, … |
| `method1_5/train_decision_metrics.csv` | 每病 × split × variant（A 雙門檻／B 單門檻）敏感度、特異度、PPV、F1、critical error |
| `method1_5/measure_calibration.json` | `{aaa_cm|spleen_cm: {col,a,b,n,mae_train}}` |
| `method1_5/cue/cue_gt.json` | `{labels_train, thresholds, pools, meta}`（同舊格式；含病例 id，不進 git） |

注意：DESIGN 寫 `cue/cue_gt.json`、`calib.json` 的確切位置未定，這裡放 `method1_5/cue/` 與 `oof5/`；S6 的 `build_tr_data.py` 要用哪個路徑請在 S6 指定（舊的 `token_route/data/cue_gt.json` 是 thin 版，**不可用**）。

## 設定開關
| 開關（s5b） | 預設 | 說明 |
|---|---|---|
| `--C` / `--c-grid 0.003,0.01,0.03` | 0.01 / 無 | grid 只用 train OOF AUROC 選 C（成本 ×格數） |
| `--class-weight balanced|none` | balanced | Platt 之後機率仍校正 |
| `--no-measure` | 關 | 不用 S3 量測值（hepatic_steatosis、splenomegaly、AAA、atherosclerosis、biliary 會用） |
| `--spec spec.json` | 內建 SPEC | 每病 block／量測欄位清單（結構同 `s5_common.SPEC`） |
| `--diseases a,b` / `--n-folds` / `--seed` / `--min-pos` | 14 病 / 5 / 0 / 5 | 單病重跑會使用 `s5_scores/<d>.csv` 快取機制重組 |
| s5c：`--threshold-col t_f1`、`--pool-round 2`、`--no-measure-calib`、`--cue-out` | t_f1 | 與舊 build_cue_gt 預設相同 |

## 執行（全量；尚未執行，由使用者決定）
```
ssh taipei1
bash /mnt/home/tony.tu/Tony/merlin_m4/code/m5mm/s5_submit.sh    # a(array 0-39%8) -> b(16 CPU, 96G) -> c，afterok 串接
# 或分段：
cd $M5/code/m5mm; module load slurm/slurm/26.05
sbatch --array=0-39%8 --export=ALL,STAGE=a s5.sbatch
sbatch --dependency=afterok:<a> -c 16 --mem=96G --export=ALL,STAGE=b s5.sbatch
sbatch --dependency=afterok:<b> -c 2 --mem=16G --export=ALL,STAGE=c s5.sbatch
```
前置：S4 完成（`logs/DONE_s4_*of40.json` ×40、`feat5/main` = 20,364、`feat5/manifest.csv`）、S3 完成並 merge（`feat5/measure_trval.csv`）。2026-12-02 12:10 檢查時以上已齊備。`oof5/s5feat` 可重複使用；`oof5/folds.csv` 一旦產生就固定（之後所有 head 共用）。

## 估計資源
- GPU-h = **0**（沒有 GPU）。
- s5a：smoke 實測 1,000 例 ≈ 7 s（4 CPU）→ 全量 ≈ 20,364 例 ≈ 2–3 CPU-min × 40 shard，數分鐘即完。輸出約 3.3 GB（fp16）。
- s5b：smoke（3,000 train + 1,000 val、8 CPU）14 病共 3 分 46 秒；全量 train 15,309 例，預估 ×5–8，約 20–40 分鐘（16 CPU）。`--c-grid` 三格約 ×3。
- s5c：數秒。

## Smoke test 結果（4,000 例子集：3,000 train／1,000 val，隨機抽自白名單；僅聚合數字）
train OOF／val AUROC：脂肪肝 .78/.76、膽囊切除術後 .97/.98、脾腫大 .96/.98、腎水腫 .86/.85、AAA .97/1.00（train 僅 36 陽性）、動脈粥狀硬化 .86/.85、骨質減少 .85/.85、腸阻塞 .95/.93、闌尾炎 .80/.85、腹水 .89/.87、游離氣體 .83/.84、膽結石 .78/.77、膽管擴張 .82/.80、骨折 .73/.75。這是 1/5 資料量，全量會較高但不保證追上舊 stack（舊 14 病 val 平均約 .92）。cue pools 14 病 pos/neg 皆非空。

## 未決問題與目前預設（需使用者決定）
1. **D4 骨折**：舊 .897 依賴 1.5 mm，不可重現。目前預設 = 與其他病同一個 T1 pooled-LR（block：lumbar、bone3 全部、ribs、rib3、pelvis_fx），smoke AUROC .73–.75，明顯偏低。若要 .85+ 需要另做 MIL／token 層級 head（expB E3_late_max 配方），GPU 小工作，另案。
2. **head 型式**：DESIGN 寫「LR 或 HistGB」；先用 LR（快、穩）。HistGB 可日後以新檔加上。
3. **折（fold）**：目前以 study_id 隨機 5 折，沒有 patient id 可分組；若同一病人有多個 study，OOF 可能略樂觀。
4. **標籤來源**路徑在 `token_route/` 底下（舊資料夾內的文字標籤檔）；內容為報告推導的 train/val 標籤，非影像衍生，但仍請使用者確認可用。
5. **骨質減少**：依 DESIGN 改為 5win only（organ3 lumbar_spine ＋ bone3 L1–L5 5 mm token），不含 v15。
6. **量測校正**：AAA 與脾長的 5 mm 版量測值與報告數字偏差較大（smoke：脾長 MAE 約 1.2 cm、AAA 約 0.35 cm）；是否仍在報告生成使用，待使用者決定。
7. 驗收欄位：`check.csv` 與 `cue_gt.json meta.empty_pools`（必須為空）。
