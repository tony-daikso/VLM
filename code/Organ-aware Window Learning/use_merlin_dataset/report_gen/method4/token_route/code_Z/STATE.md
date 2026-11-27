# Z 組（Z1 / Z1-shuffle / Z2）執行狀態 STATE.md

nano5b 正本：`/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/Z/STATE.md`；本機鏡像：`report_gen/method4/token_route/code_Z/STATE.md`
ROOT = `/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/`

## 決定（2026-11-26）
- 使用者核准 Z1（「直接開始做Z1吧」）與 Z2（「直接跑Z2」）。預算上限 320 NT（Z1 + Z1-shuffle + Z2，含抽取、推論）。
- Tokenizer：Y2 raw（`--tok-mode raw`），從 `runs/Y2/S1/final` 起訓 stage 2（報告＋問答一起訓，2 epoch，同 Y2 stage 2：2×8、no grad-ckpt、`--no-cudnn-sdp`、aux 14/27 w0.5、`--aux-fx-other neg`）。max-len 2816（多出問答 token）。
- Z0 = Y2（已有結果，不另花錢）。
- Z1-shuffle：設計定義為「同 Z1 權重，推論時把影像 token 換成別的病例」→ 只做推論時 shuffle，不另訓練。
- 問答格式：一個病例一段多輪對話。每個樣本隨機 50% 「報告先、問答後」、50% 「問答先、報告最後」（設計原為報告先；改動理由：held-out 直接問答評估時把問題放第一輪，不必先生成整份報告，省推論費用，也避免答案只是抄自生成報告）。
- 屬性抽取：nano5b vLLM 0.10.1.1 + Qwen3-32B-FP8（dense，thinking off；原選 Qwen3-30B-A3B MoE 失敗：vLLM _moe_C 需 GLIBC 2.29，nano5b 為 2.28；A3B 模型已下載於 models/ 未刪）（Spark Qwen 被 mixed-list 評估占用約 2 h，且 Spark 全量需數十小時；nano5b driver 550 無法跑 Spark 的 vLLM 0.31/Qwen3.8）。
- Held-out 過濾：Qwen 標記 + 規則（屬性 key + 問題用詞）。Z1 = 過濾後；Z2 = 全部（含 held-out 題）+ train labels 的 5 個 held-out 標準題。
- held-out 評估：val 全量 5,055 中參考有寫該屬性的病例，第一輪直接問；答案以規則對應到類別。基線：多數類別、Z1-shuffle。test 鎖住不讀。

## 檢查：bare `wait` bug（11-26 主 session 警告，M_gen 501497 因此 TIMEOUT）
- Z_extract.sbatch、Z_train.sbatch 所有步驟都在前景執行，沒有 `&` 也沒有 bare `wait`；唯一的 wait 是 env.sh gpu_log_end 的 `kill $GPULOG_PID; wait $GPULOG_PID`（指定 PID）。501553 不受影響。之後新增 sbatch 一律前景或 `wait $PID`。

## 進度
- [x] Notion 設計讀完
- [x] data_Z/reports_trval.jsonl（train 15,309 + val 5,055 報告；test 未寫出）、data_Z/labels_d14_trval.jsonl（同上，21 屬性標籤）由 CT-rate `/media/daikso/Tony/VLM/OWL/report_gen/m4/token_route_Z/` 傳來
- [x] 模型下載 `/work/u3254574/Tony/models/Qwen3-30B-A3B-Instruct-2507-FP8`（logs/Z/model_dl.log）
- [x] vLLM env：`envs/vllm`（py3.11，失敗：計算節點缺 Python.h，triton 無法編譯；保留未刪）→ 改用 `envs/vllm312`（m4tr conda python 3.12 venv；vllm 0.10.1.1、transformers 4.55.4、torch 2.7.1+cu126）
- [x] 程式：code_Z/{extract_qa.py, build_qa.py, tr_data_z.py, train_tr.py(+--qa-train), infer_qa.py, score_qa.py, Z_extract.sbatch, Z_train.sbatch}
- [x] 抽取 dev 測試 501540（200 例，74 s，平均 11.9 題/例，725 out tok/例，0 失敗）
- [x] 全量抽取 501553：15,906 例（含 dev 200），4,290 s，1.212 GPU-h，30.3 NT，util 93%，5 例解析失敗
- [x] build_qa.py → data_Z/{qa_train_Z1.jsonl (153,068 題/15,301 例), qa_train_Z2.jsonl (Z1 + 23,889 移除題 + 5,513 題 labels 標準 held-out 題, must=1), qa_removed_heldout.jsonl, heldout_val_questions.jsonl (1,763 題), qa_val600_trained.jsonl (1,799 題), qa_build_stats.json, qa_z1_sample200.md}
- [x] 抽查：保留題 grep held-out 字詞後加嚴腹腔出血規則（+263 題移除）；隨機 200 題人工檢查 0 題 held-out
- [x] 1-GPU benchmark 501526（合成 QA，每例固定 6 題，2×8，max-len 2816）：4.8–5.1 s/step，峰值 54.4 GB，util 74%（含載入）。估價：每組 1,912 步 × ~4.8 s ≈ 2.6 h + 推論 0.4 h ≈ 3 GPU-h ≈ 75 NT；Z1+Z2 ≈ 150 NT＋抽取 ≈ 45 NT ≈ 200 NT < 320
- [x] Z1 501728（2.908 GPU-h, 72.7 NT）、Z2 501729（2.599 GPU-h, 65.0 NT）訓練＋推論（501726/501727 在 hgpn05 上 "No CUDA GPUs are available" 秒退，0.005 GPU-h；hgpn05 疑似壞卡，重送加 --exclude=hgpn05）（normal, -t 04:30:00，平行；含 val600 報告 greedy/ng8、held-out 問答、Z1-shuffle）
- [x] 推論：infer/val600/{Z1,Z2}/gen_val600_{greedy,dec}.jsonl；infer/qa/{Z1,Z2}/（heldout_val, trained_val600, Z1 另有 *_shuffle）
- [x] Spark Qwen 評估（spark_eval_Z.sh）→ results/{Z1,Z1dec,Z2,Z2dec}_val600, compare_Z_val600.md, extra_ci_Z_val600.md；問答評分 logs/Z/qa_results.{md,json}；總結 Z_results.md（nano5b logs/Z、Spark results、本機 token_route_eval/results/Z）

## Job IDs
- 501515 dev 抽取試跑（失敗，Python.h；0.005 GPU-h）
- 501526 dev 訓練 benchmark（合成 QA 6 題/例，20 步，2×8，max-len 2816）
- 501527 dev 抽取試跑 64 例（vllm312，失敗：MoE GLIBC）
- 501540 dev 抽取 200 例 Qwen3-32B-FP8 OK（0.069 GPU-h）
- 501553 全量抽取（normal）1.212 GPU-h 30.3 NT
- 501726/501727 FAILED（hgpn05 無 GPU）
- 501728 Z1、501729 Z2（--exclude=hgpn05）
- Z2 已於 11-26 由使用者核准：同 Z1，但 QA 含 5 個 held-out 屬性（train only），預算上限改 320 NT

## 下一步
全部完成（2026-11-26 17:20）。Z1 未通過判準（直接問答 0/5）；Z2 只膽管部位、腸阻塞類型高於多數類別。合計 6.860 GPU-h／171.5 NT。權重：runs/Z1、runs/Z2（best/epoch1/epoch2/final）。

## 暫存檔清單
- nano5b `data_Z/devbuild/`（dev 200 例的 build 測試輸出）、`data_Z/qa_raw_dev.jsonl`、`runs/Z1_bench_501526/`（benchmark 權重）、`models/Qwen3-30B-A3B-Instruct-2507-FP8`（未用上）
- nano5b `data_Z/qa_bench_synth.jsonl`（benchmark 用合成 QA）、`envs/vllm`（失敗的 py3.11 env）
- nano5b `~/.cache/pip`（pip 安裝 vLLM 的下載快取，非 Tony 資料夾；系統預設位置）
