# U3：RADAR 5 個基礎模型（lin_gate / mlp_gate / shared_mlp / organ_attn / xgb），18 類

## 程式
- `src/radar_models.py`：原 A6000 備份版的複本（Tony_backup_20261116/.../ctrate_owl18/src）。路徑改成 CLI/env（`--h5/U3_H5`、`--split/U3_SPLIT`、`--labels/U3_LABELS`、`--ref-organs/U3_REF_ORGANS`、`--organs rule|ref`、`--out/U3_OUT`），不讀 test_locked、不寫 test_locked_scores。
  新增 `lingate` 子命令：照 radar_probe.py organ_gate 重訓（原版只複製 baseline_organ_gate）。`report`/`baseline` 移除。模型、fold、超參數網格、seed、OOF/refit 流程不變。
- `src/run_u3.sh <h5> <out> [ref]`：在 Spark 上 4 個 GPU job ＋ xgb（CPU, nthread 8）平行，最後跑 `u3_eval.py`。
- `src/run_5mm_from_mac.sh`：從 Mac 執行，CT-rate→Spark 複製 radar5.h5、跑、結果拷回 CT-rate `out5mm/`。
- 執行環境：Spark GB10，`~/Desktop/Tony/radar_env`（torch 2.9.1+cu130）＋ `pylib/` 內 xgboost 2.1.4（從原 venv_xgb 複製，同版本）。

## 輸出格式（與下游 opt6 讀的相同）
`<out>/<exp>/oof_scores.csv`（volume, fold, 18 類機率；train 21,484）、`dev_scores.csv`（volume, 18 類；dev 2,384）；lin_gate 為 %.5f，其他 %.6f。
另有 `model_full.pt|pkl`、`model_folds.pt|pkl`、`hp_grid.csv`、`meta.json`；`<out>/auroc_summary.csv`、`auroc_per_class.csv`。

## 驗證（原薄切 ctrate_radar.h5，`out_thin/`，對照原 radar_models 輸出）
| 模型 | OOF macro 原→重跑 | dev macro 原→重跑 | 每類 |ΔAUROC| 最大（OOF/dev） | 分數 |
|---|---|---|---|---|
| lin_gate | .8322→.8322 | .8302→.8302 | 0/0 | 位元完全相同 |
| xgb | .8221→.8221 | .8193→.8193 | 0/0 | 位元完全相同 |
| mlp_gate | .8348→.8349 | .8336→.8331 | .0009/.0036 | 平均絕對差 .011 |
| shared_mlp | .8318→.8316 | .8295→.8297 | .0022/.0051 | 平均絕對差 .038 |
| organ_attn | .8237→.8233 | .8258→.8241 | .0100/.0139 | 平均絕對差 .066；選到 epochs 15（原 25，新網格兩者差 .00002） |

原因：有 dropout 的三個 NN 不同；無 dropout 的 lin_gate（同 randperm、同初始化、同 einsum）完全一致，所以差異來自 GPU 上 dropout 亂數流（A6000 vs GB10 的 Philox 分配不同），不是程式邏輯。Spark 上同設定重跑兩次 mlp_gate 輸出 bit-identical，所以 5 mm 對照請用 `out_thin/`（同硬體）當基準。
執行時間：全部平行 6,347 s（xgb 6,334 s，Spark CPU 與其他 session 共用；organ_attn 3,076 s；shared_mlp 424 s；lin_gate 281 s；mlp_gate 259 s）。
