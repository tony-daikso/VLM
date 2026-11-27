# 階段 1 補充：recall 與 GBM 否決分析（2026-11-16，主對話直接計算）

來源：CT-rate `/media/daikso/Tony/CT-rate/owl18/nodule_enc/s1/pred_oof.csv`、`pred_dev.csv`、`features_stats.csv`。
子集：確定（cls3=2）對 absent（v6 status=absent）。OOF 確定 938／absent 2077；dev 確定 134／absent 243。
閾值一律在 train OOF 上選，dev 直接套用。

## recall／特異度／PPV（OOF / dev）

| 模型 | AUROC | Youden recall | Youden 特異度 | 特異度≥.90 recall | 特異度≥.95 recall | recall≥.90 時特異度 |
|---|---|---|---|---|---|---|
| a_R4（只用 RADAR） | .806 / .766 | .696 / .634 | .790 / .786 | .571 / .500 | .434 / .410 | .396 / .391 |
| b_LR（只用統計） | .865 / .847 | .825 / .828 | .789 / .753 | .634 / .672 | .472 / .537 | .680 / .663 |
| b_GBM（只用統計） | .881 / .843 | .827 / .806 | .790 / .765 | .670 / .694 | .543 / .560 | .680 / .621 |
| c_GBM（RADAR＋統計） | .892 / .870 | .853 / .828 | .795 / .765 | .727 / .709 | .565 / .545 | .681 / .646 |

## GBM（b_GBM_B，只用統計）否決偵測結果（train OOF，Youden 閾值 -2.222）

偵測器有 ≥5 mm 結節（nod_n_ge5≥1）共 1,972 例，其中 GBM 判「沒有」297 例：

| 報告標籤 | 模型:有 | 模型:沒有 |
|---|---|---|
| 確定 | 503 | 26 |
| 可能 | 513 | 69 |
| 陰性-absent | 245 | 54 |
| 陰性-unmentioned | 414 | 148 |

| 特徵 | 模型說沒有（297） | 模型說有（1,675） |
|---|---|---|
| 有亞實心偵測 | 30% | 3% |
| ≥5 mm 偵測 3 顆以上 | 49% | 37% |
| 偵測總體積中位數 | 1,876 mm³ | 1,448 mm³ |
| 跨肺葉數中位數 | 3 | 2 |
| 最大徑中位數 | 12.6 mm | 12.3 mm |

註：報告關鍵字（實質化/毛玻璃/肺炎/浸潤/塌陷）比例 98% vs 92%，但 regex 未排除否定句，參考價值低。

## 其他出處
- 細粒度 OWL 肺部 MIL 加入堆疊 +.000：CT-rate `/media/daikso/Tony/CT-rate/owl18/fine_lung_pilot/results/results.md`。
- 微調第 5 個 epoch 肺結節 holdout .661：nano5 `/work/james128333/Tony/ctrate_ft/logs/main_fold{0-4}.log`（5 fold 平均，job 474366，已中止）。
- 微調費用：job 474366，H200×5 × 40 分 ≈ 3.3 GPU 小時 ≈ 100 元（國科會 H200 30 元/GPU 小時）。
