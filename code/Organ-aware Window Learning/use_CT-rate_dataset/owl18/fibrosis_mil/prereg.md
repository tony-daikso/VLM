# 纖維化後遺症 attention-MIL 先導：預先登錄的評估準則

登錄時間：2026-11-17 13:20（CT-rate 檔案時間），在任何 MIL 訓練或 OOF 結果產生之前寫下。之後不修改；若有偏離，在 report.md 說明。

## 比較對象（「現行模型」）
- **主參照 R3**：fibrosis_3class 的三類 softmax 頭（stacker 28 維輸入，A，C＝.1），`fibrosis_3class/work/oof_probs.npz`、`dev_probs.npz`。這是主指標 M1 上目前最好的模型（OOF .819／dev .821）。
- **次參照 R2**：opt6 final v6 calibrated 二元模型（D0 OOF .715／dev .723），分數取自 `fibrosis_analysis/work/master.pkl` 的 `s`。
- 兩者都只取先導 cohort 內的同一批病例（配對比較）。

## 新模型
- (a) **MIL 單獨**：先導 cohort 內 5-fold（split.csv fold，病人分組）OOF 的三類機率。
- (b) **MIL＋現行 堆疊**：多項 logistic（StandardScaler，C＝1，class_weight balanced），輸入 = MIL 的 log(p明顯/p陰性)、log(p輕微/p陰性) ＋ R3 的同兩項 ＋ R2 的 logit。依 fold 巢狀擬合（fold k 的預測來自用其他 fold 先導病例擬合的 LR），遮罩病例不參與擬合。dev 用全部先導 OOF 擬合一次。

## 指標（分數定義同 fibrosis_3class）
- **主指標 M1**：明顯纖維化 對 陰性（去灰區），分數 log(p明顯/p陰性)。
- M2：輕微疤痕或條帶 對 陰性；M3：（明顯＋輕微）對 陰性；M4：舊 D0（v6 陽性 對 全部陰性含灰區），分數 log((1−p陰性)/p陰性)。
- 每個指標都報 AUROC、病人層級 bootstrap 95% CI（1,000 次）、年齡配對 AUROC（±2 歲，radar_probe.matched_auc）、5 歲層加權。
- Δ＝新 − R3（以及 新 − R2），同一組 bootstrap 樣本的配對差，AUROC 與年齡配對 AUROC 都給 CI。

## 成功準則（只用 train OOF 判定）
- **「MIL 帶來新訊號」**：(b) 堆疊 對 R3，M1 年齡配對 AUROC 的增益 ≥ +.02，且配對病人 bootstrap 95% CI 不含 0。
- **「MIL 單獨勝過凍結嵌入」（更強的結論）**：(a) 對 R3 同樣滿足 ≥ +.02 且 CI 不含 0。
- 兩者都不成立 → 判定局部 patch 在此解析度／標籤下沒有帶來足以擴大的訊號。
- dev 只在最後評估一次，用 OOF 選定的最終設定；dev 數字只用來確認方向，不改判定。

## 設定選擇規則
- 若跑多於一個 MIL 設定，只以 train OOF 的 M1 年齡配對 AUROC（MIL 單獨）挑選；報告會列出所有試過的設定。
- 每個 fold 的 epoch 以 fold 內 10% 病人的 inner-val 加權 CE 最低者決定；最終模型用全部先導 train 病例，epoch＝5 個 fold 最佳 epoch 的中位數。

## 不碰的資料
test_locked 與官方 valid 不讀、不列、不預覽。cohort 只取 labels_fib3_v1.csv 的 train／dev 列。
