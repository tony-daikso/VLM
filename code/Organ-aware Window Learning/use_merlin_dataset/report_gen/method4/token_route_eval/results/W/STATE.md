# W 組（W1／W2：逼模型讀 OWL embedding）執行狀態 STATE.md

nano5b 正本：`ROOT/logs/W/STATE.md`；本機鏡像：`report_gen/method4/token_route/code_W/STATE.md`
ROOT = `/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/`

## 決定（2026-11-26）
- 使用者核准（「直接進行下一步吧 逼模型讀 embedding」）。預算上限 150 NT（W1＋W2，含推論）。test 鎖住不讀。
- W1 從 runs/Z1/best 續訓（Z1 問答集，held-out 屬性排除）；W2 從 runs/Z2/best 續訓（Z2 問答集＋held-out 屬性平衡題，train only）。1 epoch。
- 每樣本二選一：50% 只寫報告（gt cue，dropout 0.3，同 Y2／Z）；50% 只問答（**整行 cue 刪除**），再加少數多數平衡用的額外問答樣本。
  - 和主 session 的「其餘 50% 用舊格式」不同：舊格式的問答輪仍帶 cue，會違反「問答 100% 無 cue」，所以其餘 50% 改成純報告樣本。
- 答案平衡：14 病有無題（label；No 先用明確陰性，不夠才用未提及；No 題一半用其他病例的 Qwen 問法＝反事實）；類別屬性每值目標數相同（多數截斷、少數最多 2 倍）；Qwen 有無題每樣本最多 1 個 yes、2 個 no。
- 影像對比 loss：QA 樣本同步多跑一次換影像（同 micro-batch 另一病例的 OWL token）前向；margin 1 nat／答案，權重 0.5。
- 學習率為 Z 的一半（LoRA 1e-4、tokenizer 5e-5、aux 5e-4），理由：從已收斂模型續訓。

## 進度
- [x] code_W：build_qa_w.py、tr_data_w.py、train_tr.py（--plan/--init-lora/--con-*）、tr_data.py collate、tr_model.py（回傳 ce/sel）、W_train.sbatch、W_eval.sbatch、dry_w.py
- [x] data_W/plan_W1.jsonl（18,660 樣本，1,166 步）、plan_W2.jsonl（19,403 樣本，1,212 步）、plan_*_stats.json、presence_val600_questions.jsonl（1,556 題）
- [x] CPU dry check（dry_w.py）：QA 列無 cue 行、答案 span 正確
- [x] 502480 W1 benchmark（contrastive p 1.0）：6.5 s/step，峰值 74.4 GB（nvidia-smi 78.5 GB），util 77%，0.042 GPU-h／1.0 NT；初始 gap（own−other log p）只有 0.09–0.25 nat
- [x] 502497 W2 benchmark（contrastive p 0.5）：約 5.5 s/step，峰值 74.5 GB，util 78%，0.035 GPU-h／0.9 NT
- [x] 502481 Z2 基線 eval：heldout／trained nocue＋presence nocue／shufimg_nocue（MODES 的逗號被 --export 切掉，shufimg_nocue 沒跑到 → 已改用 '+' 分隔，待補）0.132 GPU-h／3.3 NT
- 決定：contrastive 只套用在 50% QA 樣本（設計允許的時間不足時做法）。p 1.0 時 W1＋W2 約 4.3 GPU-h，會超過 dev 2 h 上限；normal 佇列被使用者自己的 job 占滿。另加可續跑 checkpoint（每 100 步，含 optimizer）。
- 估價：訓練約 3.8 GPU-h（95 NT）＋推論約 1.4 GPU-h（35 NT）＋已花 5.2 NT ≈ 135 NT ≤ 150
- [x] 502505 W1 訓練：1,166 步，1.654 GPU-h／41.3 NT，util 97%，val 報告 LM .4652（Z1 .4588），runs/W1/{best,epoch1,final,ckpt}
- [x] 502506 W2 訓練：1,212 步，1.724 GPU-h／43.1 NT，util 97%，val 報告 LM .4637（Z2 .4584），runs/W2/...；結尾 gap 約 1.5–1.8 nat（起始 0.1–0.3），viol 約 50%
- [x] 502703 W1 eval（0.605 GPU-h／15.1 NT）、502704 W2 eval（0.474／11.8）、502705 Z1 presence（0.058／1.4）、502706 Z2 shufimg_nocue（0.079／2.0）
- [x] 問答評分（login CPU，run_score_w.sh）→ logs/W/W_qa_{heldout,trained_types,trained_pairs}.{md,json}；本機鏡像 token_route_eval/results/W/
- 注意：實際訓練用的 plan 是第一版（Qwen 有無題每樣本最多 2 題，不分 yes/no；全部是非答案 yes 65%／no 35%）。yes≤1／no≤2 的版本（54/46）只寫到 data_W/try/，沒用上。
- Spark：merlin-qwen-fp8 以 0.7 記憶體比例啟動失敗（他人程序占約 24 GB，只剩 82.7 GiB）→ 另開暫時容器 merlin-qwen-fp8-w（同 image、同 port 8003，gpu-memory-utilization 0.62）。evict_pagecache.py 88 曾把 MemAvailable 壓到 3.4 GB；查過他人 i2_train／lung_opacity 前一個 run 都是 rc 0 正常結束。
- [x] Spark spark_eval_W.sh W1 W2 → results/{W1,W2}_val600、compare_W_val600.md、extra_ci_W_val600.md；merlin-qwen-fp8-w 已 docker stop
- [x] 總結 W_results.md（nano5b logs/W、本機 token_route_eval/results/W）。合計 4.803 GPU-h／119.9 NT

## 下一步
全部完成（2026-11-26 21:xx）。W1 held-out 1/5、W2 2/5，未達 ≥3/5；影像依賴已大幅出現（14 病平衡 BA .77 vs 換影像 .48–.52）；報告 macro F1 W1 .665、W2 .654。權重：runs/W1、runs/W2（best/epoch1/final＋ckpt）。

## 暫存檔
- nano5b `data_W/try/`（T 參數／yes-no 上限比較用的 plan，未用於訓練）
- nano5b `runs/W1_bench_502480/`、`runs/W2_bench_502497/`（benchmark 權重）、`runs/W{1,2}/ckpt/`（可續跑狀態，含 optimizer）
- nano5b `code_W/dry_w.py`（CPU dry check）
- Spark docker 容器 `merlin-qwen-fp8-w`（已停止；為了在 0.62 記憶體比例啟動 Qwen 另開，原 merlin-qwen-fp8 未改動）
- Spark `token_route_eval/gen/W{1,2}_val600.jsonl`、`logs/{spark_eval_W,eval_W1,eval_W2,compare_W,extra_ci_W}.log`
