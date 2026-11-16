# 年齡旁路去捷徑實驗：事先登錄的協定（2026-11-15，在任何新模型訓練與 dev 評估之前寫定）

## 資料與標籤
- 列＝split.csv 的 train（5-fold，依病人）與 dev；test_locked 不讀、不推論、不評估。
- 訓練與選擇只用 v6 標籤（`data/labels_disease18.csv`）。v6.1（`ctrate_owl18_v61/data/labels_disease18.csv`，md5 b3b1f15e…）只當作第二組評估標籤：模型不重訓，同一組分數對 v6.1 標籤再算一次。
- 年齡、性別來自 split.csv（CT-RATE metadata）。年齡缺 6 例：g 的輸入以 fitting 列中位數補值；年齡相關指標排除這 6 例（同 matched_auc）。性別缺 3 例：M、F 兩欄皆 0。

## 兩個層次
- **F（特徵層）**：OWL E2 多窗 concat、unit z-score，lr 1e-4、wd 1e-3 固定（= E2__mean/max__stdunit 在 v6 OOF 選出的設定）；epoch 檢查點 {8, 12, 20, 30, 40, 50, 60}。逐類 mean／MIL max 用基準 E2__sel__stdunit 的既有對應（不重選）。
- **S（堆疊層）**：stack_radar5_owl3 的 8 個基底（RADAR 5 個＋OWL E2/E3_late/E0 sel）的 OOF logit，逐類只用該類 8 個 logit（kind=same，同基準）。C ∈ {0.01, 0.1, 1}。
- **F→S**：用 F 層選出的去捷徑 E2 取代堆疊中的 E2__sel__stdunit，其餘 7 個基底不變，再用 S 層同一套方法與選擇規則重新堆疊。

## 方法（每個方法在 F、S 兩層都做）
1. 基準：不處理（F＝在本程式重訓的 E2 sel；S＝sklearn LR 重現 stack_radar5_owl3）。
2. 加法旁路（PoE/RUBi 加法版）：訓練 logit＝f(影像)＋g(年齡, 性別)，推論只用 f。g ∈ {小 MLP（[age_z, M, F]→32 tanh→18）, 樣條（B-spline 5 knots 三次＋M、F，線性→18）}；兩種訓練：joint（g 與 f 一起訓練）、frozen（g 先單獨訓練再凍結）。
3. RUBi 乘法遮罩：訓練 logit＝f·σ(g)，損失＝BCE(f·σ(g))＋BCE(g)；推論只用 f。g 同上兩種。
4. 對抗式 GRL：f 的 18 個 logit 經梯度反轉層（係數 λ）接年齡預測頭（輸入＝18 logit＋18 標籤＋18 標籤是否有效，等化機率式條件化；MLP 54→64→1，MSE 預測標準化年齡）。λ ∈ {0.1, 0.3, 1, 3}。（OWL 探針是線性頭，沒有共享的隱藏表示，因此「影像表示」取 f 的輸出 logit 向量。）
5. 特徵殘差化：每一維特徵對年齡樣條基底（不含性別）做最小平方回歸，取殘差再訓練；F 層逐單元、只用 fitting 列中該單元存在的列；S 層逐（基底, 類別）。統計量只用 fitting 列（每個 fold 重新擬合）。
6. 參照組（不是去捷徑）：方法 2 的 f＋g，推論時保留 g。

## 指標
- macro AUROC（整體）；年齡配對 AUROC（radar_probe.matched_auc，陽性只和 ±2 歲內陰性比）；5 歲層內平均 AUROC（年齡層＝floor(clip(age,18,92)/5)，每層陽性與陰性都 ≥10 才計，依陽性數加權平均）。
- 年輕族群（<40 歲）在固定特異度下的敏感度：門檻＝該評估集全部陰性分數的第 90 百分位（整體特異度 .90），報 <40 歲陽性的敏感度（另附 <40 歲陰性的特異度）；<40 歲陽性 <10 例的類別不計。
- 陰性例中分數與年齡的 Spearman。
- 逐類：重點 7 類＝動脈壁鈣化、冠狀動脈鈣化、纖維化後遺症、肺氣腫、肺塌陷、支氣管擴張、支氣管周圍增厚。

## 選擇規則（只用 train 5-fold OOF，v6 標籤）
- 每個方法家族內（2、3、4、5 各自；F、S、F→S 各自），在其候選設定（g 種類、joint/frozen、λ、C、epoch）中，選 **OOF macro 年齡配對 AUROC 最高** 者，條件是 **OOF macro AUROC ≥ 同層基準 OOF macro AUROC − .010**。沒有任何候選符合時，改選 OOF macro AUROC 最高者並標註「不符合限制」。
- 參照組 6 依 OOF macro AUROC 選（它的目的是看整體 AUROC）。
- 基準本身的設定沿用原本（F：ep 60；S：kind=same、C=0.1）。
- 「建議模型」＝所有家族選出者中，同一規則（年齡配對最高且整體下降 ≤ .010）的勝出者，F、S、F→S 各一個；不看 dev。
- 這份規則在看到任何 dev 結果前寫定，之後不改。

## dev
- 每個家族選出的那一個設定（加基準）在 dev 上只評一次：F＝全 train 重訓模型（在選定 epoch 的檢查點）；S＝全 train OOF 上擬合的堆疊器。
- 95% CI＝依病人 bootstrap 1000 次（radar_models.boot_weights，dev 種子 1、OOF 種子 0，同既有報告）；配對 Δ＝同一組 bootstrap 權重下與基準的差。年齡配對 AUROC 的 bootstrap 用同一組權重（加權版 matched AUROC，已驗證權重全 1 時與 matched_auc 完全相同）。
