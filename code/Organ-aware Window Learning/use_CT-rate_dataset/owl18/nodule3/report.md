# 肺結節三類（陰性／可能／確定）— 現況報告（2026-11-16，使用者要求停止時的版本）

計算位置：CT-rate（3080／CPU）與 Spark GPU；沒有使用 A6000。
- test_locked 未讀取、未列出、未統計。
- 所有選擇只依 train OOF；dev 每個模型只評一次。
- CI＝病人層級 bootstrap 1000 次。

**本版未完成**（使用者要求停止）：
- OWL E2 MIL max 中途停止，所以沒做逐頭 mean／max 選擇。
- RADAR 5 base 的新頭都已完成，但 radar_models 的 stack 步驟因沒有 test_locked 列而失敗。
- 「新頭 RADAR 5 base＋OWL E2」的堆疊（比照 stack_radar5_owl3）還沒做。

## 1. 標籤（src/n3_labels.py，照字面、以報告為準）

定義：
- **確定**：v6 present／probable，且最大徑 ≥5 mm。
- **可能**：陽性，且 <5 mm、有微小字眼，或沒寫大小。
- **陰性**：absent／unmentioned。
- **uncertain**：遮罩。

資料來源：
- 大小用 v6 `detail.largest_mm`（同 na_build.py）。
- 來源是 full_v6_merged.jsonl，涵蓋所有 train／dev 的 text_id，**找不到的 0 例**。compact 檔少了 46 個 text_id，這些是和官方 valid 共用的報告。

| 類別 | train 例數 | train 比例 | dev 例數 | dev 比例 |
|---|---|---|---|---|
| 陰性 | 10418 | .495 | 1117 | .478 |
| 可能有結節 | 7534 | .358 | 841 | .360 |
| 確定有結節 | 3078 | .146 | 379 | .162 |
| uncertain（遮罩） | 454 | – | 47 | – |

「可能」的組成（train／dev）：
- <5 mm：2165／223
- 沒寫大小、有微小字眼：3829／457
- 沒寫大小、其他：1540／161

邊界情況：
- 4 < 大小 < 5 mm 共 245 例（多半是 4.5 mm），歸到可能。
- 範圍取上限只改到 1 例。
- 13 例 largest_mm 是空的，但引句有寫大小（例如 larger than 5 mm），用引句補上，其中 8 例成為確定。逐例清單在 labels/size_changes_train_dev.csv。

**沒寫大小但寫 mass、腫瘤或轉移（維持「可能」，待使用者決定）**：
- 結節引句內、不是否定句：train 123、dev 7，**共 130 例**。例句在 labels/examples_nosize_mass_train_dev.csv。
- 整份報告：468 例。範圍偏寬，含腎上腺、骨轉移等肺外病灶。

## 2. 頭 A（任何 vs 陰性）、頭 B（確定 vs 其他）：train OOF AUROC

堆疊層用巢狀 OOF。

| 模型 | 頭 A | 頭 B | 3 類 OvR（累積推導） | 3 類 softmax OvR |
|---|---|---|---|---|
| F1 舊 8 二元 base（5 RADAR＋3 OWL） | .706 | .712 | .677 | .677 |
| F2 F1＋opt6 肺結節頭 | .707 | .739 | .691 | .691 |
| F3 F2＋其他 17 類交叉分數 | .706 | .740 | .692 | .692 |
| F4 F3＋本次 GPU embedding probe | .706 | .742 | .692 | .693 |
| R2 只有 RADAR（舊 base＋opt6 RADAR 頭） | .703 | .735 | .687 | .688 |
| R4 R2＋本次 RADAR probe | .703 | .741 | .690 | .690 |
| O2 只有 OWL（舊 base＋opt6 OWL 頭） | .664 | .663 | .647 | .647 |
| O4 O2＋本次 OWL probe | .664 | .664 | .647 | .648 |
| Re 只有本次 RADAR probe | .690 | .726 | – | – |
| Oe 只有本次 OWL probe | .658 | .660 | – | – |
| Me 只有本次 OWL＋RADAR probe | .695 | .731 | – | – |
| 現行二元最佳 opt6 final v6（同一分數當 A 和 B） | .707 | .711 | – | – |

特徵層單一模型（GPU）的 OOF A／B：
- lin_mr（OWL＋RADAR 線性）：.695／.725
- lin_r（只有 RADAR）：.690／.720
- lin_m（只有 OWL）：.658／.657
- mt MLP：.645／.647

沿用現有程式、針對新頭重訓的 base（OOF A／B）：
- RADAR lin_gate：.693／.727（dev .667／.714）
- RADAR mlp_gate：.694／.727
- RADAR shared_mlp：.685／.721
- RADAR organ_attn：.681／.727
- RADAR xgb：.683／.712
- OWL E2 mean（unit z-score）：.657／.657

**OWL 有沒有額外幫助**：幾乎沒有。只用 RADAR 的 R4 頭 B .741，加上 OWL 的 F4 頭 B .742；只用 OWL 時兩個頭都低約 .07–.08。

## 3. 最終模型（依 OOF 選 F4，累積雙頭；softmax 結果幾乎相同）

| 指標 | OOF F4 | OOF 現行二元 | dev F4 | dev 現行二元 |
|---|---|---|---|---|
| 頭 A 任何 vs 陰性 | .706 [.699,.713] | .707 | .689 [.669,.711] | .688 |
| 頭 B 確定 vs 其他 | .742 [.732,.753] | .711 | .727 [.694,.757] | .699 |
| 確定 vs 陰性（P_B） | .787 [.777,.797] | .773 | .761 [.730,.791] | .754 |
| 可能 vs 陰性（P_A） | .678 [.670,.686] | .680 | .657 [.635,.683] | .657 |
| 3 類 OvR macro | .692 [.686,.699] | – | .685 [.667,.703] | – |
| 頭 B 年齡配對（±2 歲） | .717 | .688 | .717 | .683 |

和現行二元的配對差值：
- 頭 B：OOF +.031 [.025,.038]、dev +.028 [.011,.045]，兩者都顯著。
- 頭 A：OOF −.001、dev +.002，都不顯著。

三類判讀用 OOF 選的 Youden 閾值（t_A＝.514，t_B＝.181）：

| | kappa | 陰性 敏感度／PPV | 可能 敏感度／PPV | 確定 敏感度／PPV |
|---|---|---|---|---|
| OOF | .348 [.335,.361] | .672／.636 | .279／.464 | .575／.323 |
| dev | .309 [.271,.345] | .626／.617 | .309／.447 | .515／.313 |

- 特異度 .90 版的 kappa：OOF .327、dev .291。
- 完整 3×3 混淆矩陣：report_v1/report_tables.md（本機 tables/report_tables_v1.md）。

## 4. 子集 AUROC

完整表涵蓋每個模型、OOF 與 dev，位置在 report/subset_auroc.md（本機 tables/subset_auroc.md）。下表格內為 OOF／dev。

| 子集 | F2 用 P_B | F2 用 P_A | 現行二元 |
|---|---|---|---|
| 確定 vs 陰性 | .787／.753 | .776／.756 | .773／.754 |
| 確定 vs absent | .803／.777 | .769／.759 | .768／.757 |
| 確定 vs unmentioned | .760／.713 | .787／.750 | .783／.750 |
| 可能 vs 陰性（P_A） | – | .679／.662 | .680／.657 |

解讀：
- 頭 B 對「確定 vs absent」最有幫助。
- 在 unmentioned 上，頭 B 反而不如 P_A 和二元模型。這和「unmentioned 陰性中藏有未提及的結節」一致。
- 「可能 vs 陰性」只有約 .66–.68。

## 5. 建議

- **形式**：用累積雙頭（A＋B）的 logistic 堆疊，即 F4，或精簡的 R4。3 類 softmax 沒有更好，累積雙頭較好解釋，閾值也較好調。
- **頭 A**：等同舊二元標籤，維持在 .706 左右。
- **頭 B**：比現行二元顯著提升。
- **OWL**：在 RADAR 之上幾乎不加分，可以考慮只用 RADAR。
- **「可能」的區分力低**，要從標籤和特徵下手：
  - 決定 130 例 mass／轉移是否改成確定。
  - 處理 unmentioned 陰性的不確定性。
  - 加入結節偵測特徵：`n3_stack.py --nodfeat` 介面已預留，萃取預計 11-19 完成。

## 檔案

CT-rate `/media/daikso/Tony/CT-rate/owl18/nodule3/`：
- labels/：三類標籤 csv 與統計。
- src/：全部程式。n3_labels 可以加 `--splits test_locked --allow-test-locked` 用在 test_locked，這次沒有執行。
- stack/<set>/：A、B 分數、三類機率（累積推導與 softmax）的 OOF 和 dev，以及 models.pkl。
- emb/runs/：GPU probe 的權重、OOF、dev。
- root/radar_probe、root/radar_models：新頭 RADAR 5 base 的權重、OOF、dev。
- report_v1/：最終模型的預測、閾值與表格。
- report/：子集 AUROC。

Spark `~/Desktop/Tony/VLM/ctrate_nodule3/`：OWL E2 mean 的結果，以及中途停止、不完整的 E2 max。
