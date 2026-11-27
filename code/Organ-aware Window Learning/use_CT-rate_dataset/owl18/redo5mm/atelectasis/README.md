# 肺塌陷 5 mm 結果（純 5 mm 血統，依 2026-11-23 規則）

日期：2026-11-23｜資料：train 21,484 例（5-fold OOF，沿用 split.csv 的 fold，主分析）、dev 2,384 例（只看方向）。test_locked 與官方 valid 都沒有開啟。

**規則**：薄切影像只用來產生模擬 5 mm（all5mm 的 vol5）。之後所有 mask、裁切、特徵、模型都必須來自 5 mm，並在 5 mm 上訓練。本資料夾的結果全部符合這個規則。`deprecated/` 裡的舊檔違反規則，已作廢。

## 一句話結論

- 主指標 S1（嚴重 對 陰性）：堆疊 `stkSev_lobe` 5 mm 的 OOF 是 **.969** [.961, .975]，年齡配對 **.949**，dev .971。
- 比 R3 v2 5 mm（.965）高 +.004 [+.002, +.007]，比 opt6 final 5 mm 的肺塌陷分數 s5（.944）高 +.025 [+.020, +.031]。

## 1. 血統驗證（程式內逐項驗證，全部通過；`tables/lineage.csv`）

| 輸入 | 來源 | 驗證依據 |
|---|---|---|
| 5 mm 影像 vol5 | all5mm `a5_prep.py` | 原始 CT → canonical → det5mm 5 mm boxcar slab。程式不讀 ft_cache 或任何 mask，平面只做 2×2 binning（像素 < 0.6 mm 時）。這是唯一碰到薄切的步驟。 |
| 5 mm mask | all5mm `features/masks`（a5_gpu，nano5 job 482364，`thin=False`） | TotalSegmentator total fast 在 5 mm 影像上重跑。每例都驗證 mask 的 z 間距＝5.0 mm，且 mask 和影像的網格、affine 一致。 |
| RADAR／OWL 5 mm 特徵 | 同一支 a5_gpu | RADAR+（凍結）和 OWL TS297 encoder（凍結）套在 5 mm 影像＋5 mm mask 上。 |
| 8 個 base | all5mm U3（5 個 RADAR）、U4（3 個 OWL） | U3 的輸入是 radar5.h5，器官清單依 5 mm 資料規則決定（organs＝rule）。U4 的輸入是 emb_matrix_5mm.npz，在 5 mm 上重新搜尋 lr／wd。兩者都在 5 mm 上重新訓練；OOF 21,484／dev 2,384，fold 與 split.csv 一致。 |
| opt6 head（20 個） | U5 `out5mm`，加上本資料夾 `opt6_5mm/runs`（新跑 11 個） | 同一支 opt6_u5.py，輸入是 5 mm emb_matrix 和 5 mm RADAR h5，在 5 mm 上重新選超參數；aux 只有報告衍生欄位和掃描參數。 |
| stack_radar5_owl3、opt6 final（18 類）、Platt | 本資料夾 `atel5_pure.py` | 只用上面的 5 mm OOF。 |
| R3 v2、肺葉 GBM、stkSev_lobe | 本資料夾 | 只用 5 mm 輸入。 |
| 肺葉特徵 | 本資料夾 `src/lobe5_feats.py` | vol5 影像＋5 mm mask，共 23,868 例，0 例缺漏。肺部範圍取自 5 mm mask，沒有用任何薄切裁切框。 |
| 標籤 | v6、v7_atel、atel3 v2 | 全部來自報告文字。atel3 v2 的改動（心旁、骨刺壓迫）是用報告引句的規則判定，不是用影像或 mask 判定。 |

- **附註**：超參數網格、choice_v1 的 extras 組合、R3 的 C＝0.1、肺葉 GBM 參數，都沿用先前設計的「設定」。所有模型權重都在 5 mm 上重新訓練，沒有用到任何薄切模型或資料。
- **附註**：U4 的 log 裡有一個 root 參數指向舊目錄，但 matrix、labels、split 三個參數都指向 5 mm／data_v6。這點只核對了 log 參數，沒有在程式碼裡逐行確認 root 的用途。

## 2. 結果（OOF，atel3 v2 標籤；`tables/metrics_5mm.csv`、`deltas_5mm.csv`）

| 指標 | 陽／陰 | s5（opt6 final 5 mm） | R3 v2 5 mm | 肺葉 GBM 5 mm（單獨） | **堆疊 stkSev_lobe 5 mm** |
|---|---|---|---|---|---|
| **S1 嚴重 對 陰性【主】** | 1,031／14,341 | .944 [.934, .952] | .965 [.957, .971] | .954 [.945, .962] | **.969** [.961, .975] |
| 　年齡配對 | | .910 | .942 | .930 | **.949** [.937, .959] |
| S1a 嚴重 對 明確正常 | 1,031／3,348 | .969 | **.984** [.979, .989] | .977 | **.984** [.978, .988] |
| S1b 排除積液 | 171／14,321 | .829 [.794, .860] | .806 | .773 | **.832** [.794, .864] |
| 無積液肺葉性 | 97／14,321 | .876 | .859 | .810 | **.885** [.851, .911] |
| S2 不嚴重 對 陰性 | 5,136／14,341 | **.776** | **.776** [.768, .783] | .745 | .760 |
| S3 嚴重 對 不嚴重 | 1,031／5,136 | .809 | .882 [.869, .894] | **.888** [.876, .900] | .882 |
| v6 二元 | 6,013／15,256 | **.777** [.769, .783] | .770 | .744 | .756 |
| v7_atel 二元 | 6,167／14,341 | .804 | **.808** [.801, .814] | .781 | .795 |

**配對 Δ（OOF）**

| 指標 | 堆疊 − R3 v2 | 堆疊 − s5 | R3 v2 − s5 |
|---|---|---|---|
| S1 | +.004 [+.002, +.007]（年齡配對 +.007） | +.025 [+.020, +.031] | +.021 [+.015, +.028] |
| S1b | +.026 [+.012, +.040] | +.003 [−.012, +.018] | −.023 [−.043, −.003] |
| 無積液肺葉性 | +.026 [+.007, +.044] | +.009 [−.011, +.028] | −.017 [−.041, +.007] |
| S2 | −.016 [−.019, −.013] | −.016 | −.000 |
| S3 | −.000 | +.073 [+.063, +.083] | +.073 |

**dev（只看方向）**

| 指標 | s5 | R3 v2 | 堆疊 |
|---|---|---|---|
| S1 | .959 | .965 | .971 |
| S1b（15 例） | .853 | .777 | .814 |
| S2 | .774 | .776 | .758 |
| S3 | .825 | .882 | .883 |
| v6 二元 | .768 | .763 | .746 |
| v7_atel 二元 | .802 | .805 | .790 |

- **採用建議**：
  - 嚴重分數用堆疊 `stkSev_lobe` 5 mm。
  - 三類輸出、S2、S3 用 R3 v2 5 mm。
  - 二元：v6 定義用 s5（.777）；v7_atel 定義下 R3 v2 略高（.808 對 .804）。
- **opt6 final 5 mm 的 18 類**（`tables/opt6_final_5mm_per_finding.csv`）：OOF macro .857，肺塌陷欄 .777（未校準 OOF）。

## 3. 計算

- **Spark GB10**：補跑 11 個 opt6 head（mt6_w0×5、mt11_w0×3、at_max_w0、bx_mean_lb_agematch／focal）。約 9 分鐘，nvidia-smi 平均使用率 81%，log 在 `opt6_5mm/logs/gpu_heads.csv`。
  - 肺葉特徵也在 Spark 上抽：其中 10,636 例的 vol5 和 mask 逐例從 CT-rate 取回，用完即刪。
- **CT-rate CPU**：堆疊、final、R3、GBM、評估，約 4 分鐘；另外抽了一部分肺葉特徵（和 Spark 重複的部分已去除）。
- 沒有用 nano5，沒有用 3080。

## 4. 檔案與權重

- `models/`：`stack_radar5_owl3_5mm.pkl`、`opt6_final_5mm.pkl`（6 類 stacker＋Platt）、`atel3_v2_R3_5mm.pkl`、`stkSev_lobe_v2_5mm.pkl`（肺葉 GBM＋堆疊）。
- `opt6_5mm/runs/`：11 個 5 mm head（含 `model_full.pt`、`model_folds.pt`）。
- `opt6_5mm/final/`：18 類 5 mm 校準分數（`scores_train_oof_prob.csv`、`scores_dev_prob.csv`）、stack 分數、各 ensemble。
- `work/`：`lobe5_*.jsonl`（逐例 5 mm 肺葉特徵，含血統欄位）、`scores_5mm.csv`、`metrics_5mm.pkl`。
- `tables/`：`lineage.csv`、`metrics_5mm.csv`、`deltas_5mm.csv`、`opt6_final_5mm_per_finding.csv`。
- `src/`：`lobe5_feats.py`、`atel5_pure.py`。
- `deprecated/`：違反 11-23 規則的舊檔，作廢。
