# token_route on taipei1（Slurm p01 / H100）

由 nano5b 版改寫：移除 `-A`、partition 改 `p01`、`--gres=gpu:h100:N`、路徑全部改 `ROOT`、不計價（只記 GPU-小時與使用率）。原 nano5b 檔案未動。只跑 val，沒有任何 test 路徑。

## 腳本
| 檔案 | 用途 |
|---|---|
| env.sh | 共同環境（ROOT、`VENV_ACTIVATE`、precheck、GPU 使用率記錄） |
| bench.sbatch | 1 張 H100 跑訓練前 N 步（ARM=W1/W2/Y1），每 10 秒記 nvidia-smi，結尾印平均使用率與 step/s |
| M2_train.sbatch | M2 本身沒有獨立訓練；M2 = Y1 模型 + 混合 list 前綴。此腳本訓練 Y1（需 S1/final）。已有 runs/Y1/best 可略過 |
| M2_eval.sbatch | Y1 greedy → mix_list.py（CPU）→ 強制前綴產生 val600 報告（greedy + ng8），再 tag_repair |
| W_train.sbatch | W1（或 W2）：由 Z1/best 續訓 1 epoch（可 RESUME=1 續跑） |
| W_eval.sbatch | W 的 QA（held-out / trained / presence）與可選 val600 greedy 報告 |

## 啟動順序
先 `mkdir -p $ROOT/logs/{bench,W,M,Y1}`（腳本也會建，但 sbatch 的 `-o` 目錄需事先存在，第一次請手動建）。
1. bench：`sbatch --export=ALL,ARM=W1,N=20 bench.sbatch`（看使用率 ≥ 70% 再往下）
2. M2：（必要時）`sbatch M2_train.sbatch`，然後 `sbatch M2_eval.sbatch`
3. W1：`sbatch --export=ALL,ARM=W1 W_train.sbatch`
4. eval：`sbatch --export=ALL,RUN=W1,REPORT=1 W_eval.sbatch`
全部預設 1 張 GPU（`NGPU=1`）。訓練（bench / M2_train / W_train）已支援單機多卡（torchrun，`NGPU=2..8`），用法與語意見 `MULTIGPU.md`；infer / eval 腳本仍是單程序，只能 `NGPU=1`（`require_1gpu` 仍保留在 W_eval / M2_eval）。多卡需把 `mgpu.py` 與更新後的 `train_tr.py` 一併複製到 code_W/、code_Y1/。

## 輸入清單（皆放 ROOT 下）
- 共用：`data/`（train.jsonl、val.jsonl、val600.jsonl、unit_layout.json…）、`features/`（20,361 個 npz）、`tokenizer_lingshu/`、`models/Lingshu-7B/`、`DECODE.json`
- 程式：`code_Y1/`、`code_T/`、`code_W/`（含其 m4lib）、`sbatch/`（本資料夾）
- M2：`runs/Y1/best`（或 `runs/S1/final` 供 M2_train）、`infer/val600/T2/prefix_T2_val600.jsonl`、`logs/T/list_T2_val600.json`
- W1：`runs/Z1/best`（含 `lora/`，Z1 又是由 Y2/S1/final 訓練而來，直接複製 nano5b 的 Z1 權重即可）、`data_W/plan_W1.jsonl`
- W eval：`data_Z/heldout_val_questions.jsonl`、`data_Z/qa_val600_trained.jsonl`、`data_W/presence_val600_questions.jsonl`
- 不得放 test 相關檔案（precheck 會檢查檔名含 test 與 jsonl 的 split 欄位）

## ROOT 結構
```
/mnt/home/tony.tu/Tony/merlin_m4/
  data/ data_W/ data_Z/ features/ tokenizer_lingshu/ models/Lingshu-7B/
  code_Y1/ code_T/ code_W/ DECODE.json sbatch/
  runs/ (S1 Y1 Z1 W1 bench_*)  infer/ (val600/, qa/)  logs/ (gpu_<job>.csv、gpu_hours.md)
  env/venv/  hf_home/
```
## 備註
- 評分（Qwen3.8-27B，Spark 上的 eval_arm.sh）不在 taipei1 跑；這裡只產生 gen jsonl，再拿去 Spark 評。
- venv 啟用方式用變數 `VENV_ACTIVATE` 覆寫，例：`VENV_ACTIVATE="module load ...; source ..." sbatch --export=ALL,...`。

## 與實際 taipei1 目錄的落差（2026-12-02）
- env.sh 預設 `VENV_ACTIVATE` 已改為 `env/m4tr/bin/activate`；sbatch 全部加 `#SBATCH -x cnode2-001`（M2_train / M2_eval / W_train / W_eval / bench，原檔就地修改）。
- 這些 sbatch 假設 `$ROOT/{code_W,sbatch,data,features,data_W,...}`，但 taipei1 現況是舊 nano5b 拷貝在 `$ROOT/token_route/code_*`，且沒有 `$ROOT/sbatch`、`runs/Z1`、`data_W`。5 mm 新資料應放 `$ROOT/m4_5mm/tr`（DATA 要指到那裡），Z1/S1 init 也須重訓；install_overrides.sh 尚未執行。
