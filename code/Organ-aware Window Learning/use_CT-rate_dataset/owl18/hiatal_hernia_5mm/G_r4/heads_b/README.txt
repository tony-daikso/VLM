G_r4 heads_b — 食道裂孔疝氣（hiatal_hernia）：把肺結節 R4 的「大小／型別加權頭」和「三類頭」搬過來（2026-11-25）

資料：只用 5 mm。特徵是 all5mm/features/radar5.h5，只讀 train/dev 列。rows、split、fold 來自 A_baseline/baseline_scores.csv。
  v6 狀態來自 U5 data5mm/opt6_aux_traindev.csv（st_hiatal_hernia），大小／型別來自 A_baseline/work/strata_cols.csv。
  test_locked 沒有開啟。所有選擇（λ、small_up 的倍率）只看 train 5-fold OOF AUROC，用原始 v6 標籤。
  標籤本身沒有改，權重只改變訓練 loss。
程式：G_r4/src/g_b_common.py、g_b_label_dist.py、g_b_heads.py。log 在 G_r4/logs/g_b_heads.log，數字在 summary.json。
執行：CT-rate CPU，4 threads，nice 10，約 49 分鐘。

檔案格式：<head>.csv 欄位是 case_id, split, fold, score。
  score 是「機率」（sigmoid；soft 是 softmax 機率相加）。轉成 logit 再堆疊，和 R4 的作法相同。
  train 列是 5-fold OOF，fold 0–4。dev 列由 full-train refit 打分，fold 留空。
模型：models/<head>_full.pt（full-train refit，含 w、b、λ、標準化統計量、保留的器官）和 models/<head>_folds.pt（5 個 fold 的模型）。
_ref/w0.csv：不加權的對照，和 heads_a 的 w0 是同一種做法。堆疊時不要放，避免重複。
_alt/small_up_x3.csv：沒選上的倍率，也不要放進堆疊。

共同做法（與 R4 的 nod_rflat2_* 和 lin_r_* 相同）：
  特徵：RADAR flat＝whole_emb 256 維，加上 26 個器官（train 出現率 >= 50%）各 256 維與 presence，共 6,938 維。
    在 fitting rows 上做 z-score（std=unit），用 opt6_u5.RadarFeat 和 pooled。
  加權頭：opt6 run_head_lbfgs，也就是全批次加權 LR（LBFGS），陽性與陰性的有效權重總和平衡。
    λ 從 {0.03, 0.1, 0.3, 1, 3} 依 OOF AUROC 選，五個加權頭都選到 0.3。
  三類頭：u6_n3_emb run_lin 的複製，λ 從 {1e-3 … 1} 選。

各頭結果
  AUROC 是 OOF；「年齡配對」用 radar_probe.matched_auc；dev 只是參考。
  子群欄位都是「該子群陽性 對 全部陰性」的 OOF：
    小×滑＝小 × 滑動；小型＝小型／輕度；大型/食道旁＝大型或混合／食道旁（tier T1）。

head               做法                                                   OOF    年齡配對  dev    dev年齡  小×滑   小型    大型/食道旁
_ref/w0（對照）     不加權                                                 .8134  .7618    .8228  .7831   .7595  .7946  .9609
small_up           小型／輕度陽性 ×2（×2、×3 只依 OOF 選；×3 OOF .8087）   .8114  .7598    .8182  .7773   .7643  .7983  .9577
slide_up           滑動型陽性 ×2                                          .8122  .7606    .8226  .7819   .7586  .7928  .9578
large_dw           大型或混合／食道旁陽性（tier T1，134 例）×0.5           .8133  .7617    .8228  .7823   .7596  .7946  .9590
weak               報告完全沒提食道的陰性 ×0.3（train 2,937 例）           .8138  .7616    .8231  .7834   .7568  .7933  .9609
lin_r_cum_A        三類 cum 頭 A：任一陽性 vs 陰性（λ 0.3）                 .8134  .7618    .8229  .7831   .7595  .7946  .9609
lin_r_cum_B        三類 cum 頭 B：非小型陽性 vs（小型＋陰性）（λ 0.3）       .8066  .7512    .8227  .7808   .7360  .7730  .9626
lin_r_soft_ge1     三類 softmax（λ 1.0）：p1+p2                            .8077  .7542    .8104  .7692   .7663  .7968  .9618
lin_r_soft_ge2     三類 softmax（λ 1.0）：p2                               .7692  .7011    .7930  .7409   .6849  .7167  .9482
  cum_B 對自己的目標（第 2 類 vs 其他）：OOF .8085，dev .8413。soft_ge2 對自己的目標：OOF .7798，dev .8135。
  soft 的 OvR macro OOF 是 .7674，λ=1.0 落在 R4 網格的上緣（照 R4 網格，沒有往外延伸）。
  陽性內部「非小型 vs 小型」的 OOF AUROC：cum_A .563、cum_B .583、soft_ge1 .550、soft_ge2 .605。
    5 mm RADAR 幾乎分不出大小。
  參考：現行 5 mm 堆疊（A_baseline）的 OOF 是 .839，年齡配對 .798。

解讀
  * 單一 RADAR 線性頭的整體 OOF 都在 .807–.814，加權沒有帶來整體提升。
  * small_up 和 soft_ge1 把「小 × 滑動」從 .760 提高到 .764–.766，但整體掉 .002–.006。
    它們是否有用，要看堆疊的互補性。
  * large_dw 和 weak 與 w0 幾乎相同（差距 ≤ .0005），對堆疊的資訊量很可能很低。

多分類頭的定義（見 label_dist.txt）
  0＝陰性；1＝小型／輕度＋v6 probable（train 761、dev 93）；2＝其餘陽性（train 2,252、dev 260）。
  本病沒有 uncertain，沒有列被遮掉。

偏離 R4 的地方（coordinator 已同意保留）
  1. 三類定義：肺結節把「未寫大小」放進中間類。本病未寫大小佔陽性 74%，照做的話第 2 類只剩 22 例，
     所以改放第 2 類。probable 只有 2 例，不能單獨當中間類。
  2. large_dw 作用在「大型或混合／食道旁」134 例，而不只是 21 例大型。
  3. weak 頭：本病的陰性報告裡沒有類似 nodmass_weak 的模稜兩可措辭子群（含 hiat 字樣的陰性 train 只有 10 例）。
     所以改成「報告完全沒提食道的陰性 ×0.3」。依 A 的分析，這群比較像沒有評估，而不是真陰性。
  4. slide_up 和 large_dw 都只試指定的單一值。small_up 試了 ×2 和 ×3 兩個值。
  另外，lin_r_* 的 kg 只有一群（all），和 R4 的 lin_r 相同。
