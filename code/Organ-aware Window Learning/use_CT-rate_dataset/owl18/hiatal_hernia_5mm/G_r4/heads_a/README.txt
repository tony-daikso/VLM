G_r4 / heads_a：食道裂孔疝氣（hiatal_hernia）二元專用頭（權重變體），沿用肺結節 R4 的 RADAR rflat 頭
日期：2026-11-25｜CT-rate CPU（nice 10，2 lanes × 3 threads），未用 GPU、未用 nano5 或付費機器
test_locked／官方 valid：沒有開啟（每個檔案只用 train/dev 列）

== 輸出 ==
<head>.csv 欄位：case_id, split, fold, score, score_logit
  score       = sigmoid 後的機率（R4 原始輸出）
  score_logit = log(score/(1-score))，堆疊請用這欄
  train 21,484 例 = 5-fold OOF（fold 來自 A_baseline/baseline_scores.csv）；dev 2,384 例 = full-train refit（用 OOF 選出的 lam）的預測，fold 空白
models/<head>_full.pt  = full-train refit（w, b, 標準化統計量, spec, lam, kg_names）
models/<head>_folds.pt = 5 個 fold 模型（產生 OOF 的那 5 個，相同 lam）
runs/hh_<head>/ = R4 原始輸出（oof_scores.csv, dev_scores.csv, hp_grid.csv, meta.json, model_*.pt）
summary.csv = 下表；data/split_hh.csv = 本次用的 split；data/prep_checks.txt = 對齊檢查

== 做法（R4 實作本身：all5mm/heads/U5_opt6/src/opt6_u5.py `head --head rflat --solver lbfgs`，直接 import，未複製也未修改；md5 8c648252689e5b9716194d6d72cafe67）==
- 特徵：radar5.h5（5 mm）的 whole_emb ＋ train 列出現率 ≥50% 的器官 organ_emb 攤平 ＋ organ_present 旗標。
- 標準化：每個 fit 集合自己算 z-score（std=unit）；或依重建 kernel 群組（aux kgroup，10 群）各自算（std=kgroup，fit 列 <200 的群組用全體統計量）。
- 模型：加權 logistic regression，全批次 L-BFGS（150 iter），只對權重加 L2 lam；正負樣本總權重拉平（各 n/2）。
- lam：依 train 5-fold OOF AUROC（原始 v6 標籤）選；dev 只算、不用來選。
- 年齡配對 AUROC：R4 的 radar_probe.matched_auc（陽性對 |年齡差| ≤2 歲的陰性）。

== 每個頭 ==（OOF＝train 5-fold；dev 僅供參考，未參與任何選擇）
head    R4 對應                 做法                                           lam   OOF AUROC  OOF 年齡配對  dev AUROC  dev 年齡配對  秒
w0      nod_rflat2_w0           不調整，lam 範圍 0.03–3                         0.3   .8134      .7618        .8228      .7831        255
w0_lb   nod_rflat_lb_w0         不調整，lam 範圍 0.003–0.3（opt6 預設）          0.3   .8134      .7618        .8228      .7831        414
age     nod_rflat2_age          5 歲一層，各層陽陰質量拉平（clip 0.2–5）          0.3   .7753      .7561        .7883      .7773        396
lb_kg   nod_rflat_lb_kg         kernel 分組標準化，不加權                       0.3   .8116      .7593        .8216      .7786        620
kg_age  nod_rflat2_kg_age       kernel 分組標準化＋年齡拉平                     0.3   .7740      .7551        .7865      .7744        506
unm05   nod_rflat2_unm05        v6 狀態 unmentioned 的陰性權重 ×0.5              0.3   .8134      .7618        .8229      .7832        470
unm025  （新增，敏感度）         v6 狀態 unmentioned 的陰性權重 ×0.25             0.3   .8134      .7617        .8230      .7833        426
參考：A_baseline 現行 5 mm 分數（opt6 final 5 mm）OOF .8394／年齡配對 .7981；dev .8411／.8108（同一套函式計算）

== 注意：哪些頭實質上相同 ==
1. w0 與 w0_lb 相同，不是 bug：R4 的兩個 w0 變體設定完全一樣，只差 lam 搜尋範圍；兩者都選 lam=0.3，所以是同一個模型
   （logit 最大差 0.006，相關 0.9999997，差異來自 L-BFGS warm-start 路徑）。R4 肺結節原本也是這樣（兩者 OOF 都是 .6954）。
2. unm05／unm025 與 w0 幾乎相同（logit 相關 .99999／.99995）：本病 train 陰性 18,471 例中 18,462 例是 unmentioned，
   只有 9 例 absent（dev 陰性全是 unmentioned）。正負質量拉平後，把幾乎全部陰性 ×0.5 等於沒變，只是讓 9 例 absent 相對加重。
   本病沒有可以利用的「明確否認」陰性，unm 加權在這裡沒有作用。
3. 年齡拉平（age、kg_age）的 OOF 年齡配對比 w0 低（.756 vs .762），整體 AUROC 也低很多（.775 vs .813）；kernel 分組標準化（lb_kg）略低於 w0。
   lam 在 lb 網格都落在上界 0.3（和 R4 肺結節一樣），rflat2 網格內部最佳也是 0.3。

== 與 R4 的差異 ==
- task 換成 hiatal_hernia；新增 unm025。
- split／fold／age：用 A_baseline/baseline_scores.csv 建 data/split_hh.csv（列順序與 R4 的 U5_opt6/data5mm/split_used.csv 相同；
  已 assert train fold、年齡與 split_used.csv 完全一致，所以 fold 與 R4 相同）。
- RADAR：直接讀 all5mm/features/radar5.h5（5 mm）；R4 讀的是同一個檔案抽出的 train/dev 子集 data5mm/radar_traindev.h5。
- 標籤：U5_opt6/data5mm/labels_traindev.csv（已 assert 本病欄 == baseline_scores.csv 的 label）。
- v6 狀態與 kernel：U5_opt6/data5mm/opt6_aux_traindev.csv（R4 用的同一份；md5 與 owl18/opt6_aux_traindev.csv 相同；只含報告文字狀態與
  DICOM kernel 欄位，沒有影像特徵）。st_hiatal_hernia 已 assert 與 owl18/labels_disease18_status.csv（v6）完全一致。
- 裝置：CPU（R4 在 Spark GB10 GPU）。全批次 L-BFGS 是確定性的，只有浮點誤差。
- 沒有讀任何薄切資產（owl18/masks、ctrate_radar.h5、ft_cache、A6000 備份、舊 hiatal_hernia_analysis、舊 opt6 final v6 都沒碰）。

== 重現 ==
G_r4/src/g_a_run.sh 2 3   （prep → 7 個頭 → collect；log 在 G_r4/logs/g_a_*.log）
G_r4/src/g_a_heads.py prep | head <key> | export <key> | collect
