# R 組（報告逐字對比：report-token image-contrastive loss）執行狀態 STATE.md

nano5b 正本：`ROOT/logs/R/STATE.md`；本機鏡像：`report_gen/method4/token_route/code_R/STATE.md`
ROOT = `/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/`

## 決定（2026-11-27）
- 使用者核准（「先試試看這個方法」）。預算上限 140 NT（R1＋R0，含 eval）。test 鎖住不讀。
- R1：從 runs/W1/best 續訓，W1 plan（data_W/plan_W1.jsonl，1 epoch 1,166 步），W1 的 QA 對比照舊（margin 1 nat、權重 0.5、50% QA 樣本），
  **新增報告逐字對比**：
  - 套用在 50% 報告樣本（每個 plan index 用固定 seed 決定，R0／R1 相同的樣本順序 seed 20261127）。
  - donor：隨機另一個 train 病例，報告 token 必須不同且至少 1 個 diff token（最多抽 8 次）。
  - 兩次對比前向（自己 OWL vs donor OWL）都用同一個 prompt：自己的 prompt **刪掉 cue 行（Image classifier probabilities）和量測行（Image measurements：主動脈最大徑、脾長、脾體積、肝／脾 HU、主髂動脈鈣化）**；保留掃描行、病人行、任務行、影像 token 區塊。目標＝自己的參考報告（teacher forcing）。
  - diff mask D：difflib.SequenceMatcher（token id，autojunk=False）對齊自己與 donor 報告，自己報告中不在 matching block 內的 token。
  - L_rcon = mean_{t∈D} relu(0.5 − (log p_own − log p_donor))，每樣本平均，再對 micro-batch 內的 rc 樣本平均；權重 0.5。
  - 主報告樣本（gt cue、dropout 0.3、LM loss）、aux、學習率（LoRA 1e-4、tokenizer 5e-5、aux 5e-4）全部同 W1。
- R0（對照）：同上但沒有報告對比，同步數。
- 實作：每個 rc 樣本在主 backward 之後單獨做一次 B=2 前向＋backward（峰值維持 2 列），不增加記憶體峰值。

## 進度
- [x] code_R（由 code_W 複製；新增 tr_data_r.py、rgap_eval.py、rgap_table.py、R_train.sbatch、R_eval.sbatch、dry_r.py；改 train_tr.py（--rcon-*）、tr_data.py collate）
- [x] CPU dry check（dry_r.py，前 600 個報告樣本）：rc 比例 .497；diff token 佔報告 token 平均 54.4%（中位數 55.7%，P10–P90 33–75%）；報告平均 155 token、D 平均 89；對比序列平均 1,846、最長 2,156 token；prompt 無 cue／量測行
- [x] 504274 R1 benchmark（20 步，rcon p 0.5）：6.1–6.6 s/step（W1 benchmark 6.5 @ QA con p 1.0；W1 實跑 5.0），峰值 74.8 GB（nvidia-smi 78.3 GB），util 75%（含載入），0.041 GPU-h／1.0 NT。
  初始 rgap（D token 上 log p_own − log p_donor）0.14–0.16 nat，rviol 90%，全部報告 token 0.07–0.09 nat；loss 穩定，不需調參。
- 估價：R1 約 5.9 s/step × 1,166 ≈ 1.95 h＋續跑開銷 ≈ 2.2 GPU-h（54 NT）；R0 ≈ 1.7 GPU-h（42 NT，同 W1）；eval 2×約 11 NT＋rgap 約 2 NT；已花 1.0 → 合計約 121 NT ≤ 140 → R1＋R0 都跑。
- normal 佇列 108 個 pending（504281／504282 送出後未開始即取消，0 費用），改 dev：
- [x] 504285 R1 第 1 段：timeout 於第 1,086 步（rc 124），最後 ckpt 第 1,000 步，1.917 GPU-h／47.9 NT，util 97%
- [x] 504287 R1 續跑（第 1,000 → 1,166 步）：rc 0，0.307 GPU-h／7.7 NT，util 94%；val 報告 LM .4716（W1 .4652、R0 .4675）；runs/R1/{best,epoch1,final,ckpt}
  訓練末段 rgap（D token）1.7–2.4 nat，rviol 17–31%；全部報告 token gap 1.6–2.2 nat；diff token 佔比 52–56%
- [x] 504286 R0：1,166 步，rc 0，1.655 GPU-h／41.4 NT，util 97%，val 報告 LM .4675（W1 .4652），runs/R0/{best,epoch1,final,ckpt}
- R1 實跑 6.3–6.6 s/step（比估計慢），第 940 步：rgap（D token）1.5–1.8 nat（起始 0.15），rviol 約 30%，全部報告 token gap 1.4–1.7 nat；QA gap 約 5 nat
- [x] 504578 R1 eval（hgpn20）：QA heldout 4 模式／trained 2／presence 2＋val600 報告＋rgap R1，0.527 GPU-h／13.2 NT，util 93%
- [x] 504412 R0 eval（hgpn01）：rgap W1、R0＋全部 QA 完成；該節點每階段慢約 3 倍（heldout 34 分 vs 11、trained 16.5 vs 5、presence 約 12 vs 4；同 batch 32、max_new_tokens 48，答案長度只多約 20%，GPU util 99%）→ 判斷為節點／GPU 本身慢。
  presence 寫完後 14:47 scancel（val600 推論會超過 1:30 上限），cost.md 手動補一列：1.211 GPU-h／30.3 NT，util 94%
- [x] 504639 R0 val600 報告推論（只跑推論，QA 已存在跳過；--exclude hgpn01,hgpn05；hgpn06）：0.134 GPU-h／3.3 NT，util 88%
- [x] CPU 評分（login，run_score_r.sh）→ logs/R/R_qa_{heldout,trained_types,trained_pairs}.{md,json}、R_rgap.{md,json}
- **nano5b GPU 工作全部結束。合計 144.8 NT**（上限 140；R0 報告推論的小幅超支經 coordinator 同意）
- [x] Spark Qwen（merlin-qwen-fp8-w，docker start 14:57）val600 報告評估 R0、R1 → Spark results/compare_R_val600.md、extra_ci_R_val600.md（16:56 完成）；容器已 docker stop
- [x] 總結 R_results.md（nano5b logs/R、本機 token_route_eval/results/R）

## 下一步
全部完成（2026-11-27）。未通過：held-out 問答 R1 對 W1／R0 皆 0/5；報告 held-out 顯著贏 A+ 1/5；macro F1 .651（W1 −1.4 點）；側別 80.0%。rgap 顯示 R1 學到整體影像-報告不符偵測（共有 token gap 1.68 ≈ diff 1.98，逐病例相關 .96）。權重：runs/R1、runs/R0（best/epoch1/final＋ckpt）。

## 暫存檔
- nano5b `code_R/dry_r.py`（CPU dry check）
- nano5b `runs/R1_bench_504274/`（benchmark 權重）、`runs/R{0,1}/ckpt/`（可續跑狀態，含 optimizer）
- nano5b `logs/R/cost_md_backup_1127.md`（修改 504639 列說明前的 cost.md 備份）
- Spark docker 容器 `merlin-qwen-fp8-w`（W 時建立；這次 docker start，結束後 stop）
