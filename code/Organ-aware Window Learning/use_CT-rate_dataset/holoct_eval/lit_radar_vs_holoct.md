# RADAR 與 HoloCT 在 CT-RATE 上的比較：文獻與公平性整理（2026-11-23）

這份文件只做文獻和專案筆記的整理，沒有在 server 上跑任何計算。我們自己的 RADAR 數字由另外的 agent 計算，這裡不引用。

標記方式：
- 【原文】：直接引用網頁、論文或 repo 文件的文字或表格數字。
- 【推論】：我根據原文所做的判斷，沒有直接出處。

---

## 1. 我們專案裡的「RADAR」是什麼

### 1.1 checkpoint

- 檔名：`RADAR_ON_MERLIN/ckpt/radar_plus_merlin_image_only.pth`。
  - 來源是 Hugging Face `radar-generalist/RADAR` 上的 `checkpoint_radar_plus_finetuned_on_merlin.pth`（約 1.65 GB）。
  - 我們用 `scripts/slim_checkpoint.py` 只留下影像端，縮成 0.12 GB。
  - 出處：`code/RADAR_ON_MERLIN/README.md` 第 21–22、53–54 行，以及 `code/CT-rate/README.md` §4。
- HF 對這個檔案的說明【原文】："RADAR+ checkpoint pretrained on RAD-CT and finetuned on Merlin-CT-Train"。
- 同一個 HF 頁面上的其他權重【原文】：
  - `checkpoint_radar_plus.pth`："trained from scratch on Merlin-CT-Train"；
  - `checkpoint_radar_pretrain.pth`："RADAR pre-trained on RAD-CT"。
  - 這兩個我們都沒有用。
- 在 Merlin-CT-Test 上的表現【原文，`RADAR/CT/docs/TRAINING.md`】：RADAR+ Fine-tuned on Merlin-CT-Train，AUC (anatomy) 0.918，AUC (all) 0.876。

### 1.2 模型架構與我們的用法

- 架構：nnU-Net 風格的 3D UNet encoder（6 個 stage），加上 36 個器官 query 的 cross-attention head，再加一個 whole-image head（RADAR+）。
- 我們只用影像端：每個 volume 產生 36 個器官向量和 1 個整張影像向量，都是 256 維。
- 我們改了一個地方：器官 mask 改用 TotalSegmentator，不用 RADAR 自己的分割 head。encoder 的權重完全沒有改。
- 前處理：
  - 重新取樣到 spacing (1, 1, 5) mm，也就是 **z 方向 5 mm**；
  - HU clip 到 [-1000, 1000]；
  - 視窗大小 96×256×384。
  - 出處：`code/CT-rate/README.md` §2。

### 1.3 論文與來源

- 論文【原文，`RADAR/CT/README.md`】：Zhang Q. et al., "An expert-level generalist AI for abdominal CT diagnosis", *Science* 393(6817): eaec6129, 2026, doi:10.1126/science.aec6129。EurekAlert 新聞稿日期是 2026-09-17。
- 程式碼：github.com/alibaba-damo-academy/damo-radar；權重：huggingface.co/radar-generalist。
- 注意：專案資料夾裡的 `RADAR/CT/2501.14548v1.pdf`（`CT-rate/README.md` 也把它當成「RADAR 論文」引用）其實是 **fVLM**。
  - fVLM 的論文是 Shui et al., "Large-scale and Fine-grained Vision-language Pre-training for Enhanced CT Image Understanding"，ICLR 2025。
  - 它是同一個 DAMO／浙大團隊的前身工作，跟 Science 上的 RADAR 不是同一篇論文。
  - 建議把 README 的引用改成 Science 論文。
  - fVLM 的身分是【原文】，可以從 arXiv 2501.14548 的標題確認。「fVLM 是 RADAR 的前身」是【推論】，根據是作者群重疊、器官層級對比學習的設計相同，而且 RADAR repo 附上的正是這份 PDF。

### 1.4 預訓練資料

- RADAR 的預訓練資料是 RAD-CT【原文】：
  - EurekAlert："Trained on a dataset of 424,911 examinations"，對象是 contrast-enhanced abdominal CT。
  - HF："over 400,000 contrast-enhanced abdominal CT examinations … 15 million anatomy-aware image–text pairs"。
- 搜尋結果摘要說資料來自「single Chinese academic center」，這點我沒有從原文核實【推論／未核實】。
- 之後再用 Merlin-CT-Train（Stanford 的腹部 CT）做 finetune【原文，HF】。

### 1.5 這個 checkpoint 有沒有看過 CT-RATE

- **沒有證據顯示看過，幾乎可以確定沒有。**
- HF 和 Science 新聞稿都沒有提到 CT-RATE 或胸部 CT【原文：WebFetch 結果是 "doesn't mention either"】。
- 這個 checkpoint 的訓練資料只有 RAD-CT 和 Merlin-CT-Train【原文】。
- 但是 fVLM（arXiv 2501.14548）為了做 CT-RATE 實驗，**另外**在 CT-RATE train 上訓練過一個模型【原文："trains fVLM on the training set of CT-RATE"】。
  - 那是另一個 fVLM 模型，跟我們用的 RADAR+ Merlin checkpoint 不是同一組權重【推論】。

### 1.6 對 CT-RATE 胸部 CT 的意義【推論】

- RADAR 是在**腹部、顯影、z 方向 5 mm** 的資料上訓練的。CT-RATE 是**胸部、非顯影**，原始為薄切。
- 因此有 domain shift，但「5 mm」這一點反而跟 RADAR 的訓練分布一致。
- 專案筆記也寫過：RADAR 把整個肺 pool 成一個向量，所以對肺結節、纖維化後遺症比較弱。出處：memory `ctrate-owl18-overnight-1113.md`。

### 1.7 我們自己的 RADAR 數字的血統（提醒，不引用數字）

- 舊版的 RADAR 數字不能用：`owl18/radar_probe_reports/summary.md` 的 organ_gate dev .830，以及 11-14 的 RADAR stack .841／.839。
  - 這些用的是 `ctrate_radar/` 的 embedding，**mask 是在薄切上跑 TotalSegmentator 得到的**，影像則是從薄切 trilinear 重新取樣到 1×1×5。
  - 依照 11-23 的規則（`only-5mm-input`），這些結果作廢，不能報告。
- 可以用的只有 `owl18/all5mm` 這條血統：
  - `a5_prep`：boxcar 模擬出 5 mm 的 vol5；
  - `a5_gpu`：在 5 mm 上跑 TS fast mask，再抽 RADAR+ embedding。

---

## 2. 已發表的 CT-RATE 18 類結果

### 2.1 RADAR

- **找不到任何已發表的 RADAR（或 RADAR+ Merlin checkpoint）在 CT-RATE 18 類上的結果。**
  - Science 論文（就新聞稿和 HF 可見的範圍）、HF 頁面、HoloCT、ORACLE-CT（arXiv 2601.13385）、Pillar-0（arXiv 2511.17803）都沒有提到 RADAR 在 CT-RATE 上的表現【原文：上述頁面都查無 RADAR 的 CT-RATE 結果】。
- 最接近的是前身 fVLM（在 CT-RATE train 上重新訓練過）的零樣本結果。
  - 出處：arXiv 2501.14548 Table 2，內部驗證是 CT-RATE。fVLM 說它 "apply the same image pre-processing as CT-CLIP"【原文】。
  - 以下數字都是【原文】，單位 %：

| 方法 | AUC | ACC | Spec | Sens | F1 | Prec |
|---|---|---|---|---|---|---|
| CT-CLIP | 70.4 | 65.1 | – | – | 69.1 | 30.6 |
| BIUD | 71.3 | 68.1 | 68.6 | 67.3 | 71.6 | 33.8 |
| Merlin | 72.8 | 67.2 | 66.8 | 70.1 | 70.9 | 33.7 |
| fVLM | 77.8 | 71.8 | 71.7 | 72.8 | 75.1 | 37.9 |

- 外部驗證（Rad-ChestCT）的 AUC【原文】：CT-CLIP 63.2、BIUD 62.9、Merlin 64.4、fVLM 68.0。
- 有一篇再評估論文指出，fVLM 換成非標準的 prompt 後，CT-RATE AUC 掉到 67.7 ± 5.9【原文，搜尋摘要；原論文未逐字核對】。

### 2.2 HoloCT（arXiv 2611.06471）

- 基本資料【原文】：
  - 標題："A 3D foundation model unifying CT interpretation and segmentation"；
  - 作者 Xie Y. et al.；
  - 有 HoloCT-4B 和 HoloCT-8B 兩個版本。
- **論文沒有報告 CT-RATE 18 類多標籤分類，也沒有任何 AUROC。**
- CT-RATE 上唯一的數字是 closed-ended VQA 的 **accuracy**【原文】："HoloCT-8B achieved an accuracy of 93.4%"，95% CI 92.9–94.0%。同一設定下 HuluMed-32B 是 84.7%。細節在 Supplementary Table 11。
  - 這是 VQA 問答的正確率，不是 18 類 AUROC，也不是 F1。兩者不能直接換算【推論】。
- 其他相關數字【原文】：
  - RadGenome 報告生成 LCS 0.595；
  - finding-grounded reporting 的 finding-detection F1 是 0.278，對照的 HuluMed-32B + VoxTell 是 0.239。
- 訓練資料：HoloDATA【原文】，"195,921 CT scans … from 73 public datasets and six clinical cohorts"。其中 CT-RATE 衍生的資料如下（Supplementary Table 3–5，split 欄寫 "official"、"Internal"）：
  - CT-RATE-option：46,609 volumes／135,384 QA；
  - CT-RATE-long&short：50,175 volumes／2,472,480 QA；
  - CT-RATE-RG：50,175 份報告生成資料；
  - RadGenome-VQA、RadGenome 報告；
  - ReXGroundingCT：3,042 個 CT-RATE 對齊的病例。
- Table 6【原文】："All eligible training dialogues from the corresponding training splits"；方法章節【原文】："Test scans were excluded from training and checkpoint selection"、"Predefined splits were retained"。
- **論文沒有明說 CT-RATE 的評估用哪個 split。**【推論】最可能是官方 valid，因為 split 欄寫 "official"，而 CT-RATE 只有 train／valid 兩個官方 split。
  - 50,175 這個數字接近 CT-RATE 全部 50,188 個重建 volume。所以表上列的 volume 數應該是整個資料集，實際訓練只用官方 train【推論】。
- 輸入格式【原文】：
  - 細節分支用 isotropic 1.5 mm；
  - 全域輸入 resize 到 128×256×256。
  - 也就是在薄切上訓練。
- CT-RATE 的 VQA 本身是從放射報告用 LLM 產生的（給 CT-CHAT 用，"over 2.7 million question-answer pairs from CT-RATE"）。
  - QA 數量是【原文，HF 資料卡】。
  - 「由報告經 LLM 產生」是【推論／我的既有知識，這次沒有從原文核實】。
  - HoloCT 自己也寫 "GPT-4o was used to generate report-question templates"【原文】。

### 2.3 常被引用的 CT-RATE 基準

除非另外註明，這些都是官方 valid（1,304 位病人，約 1,564 個 scan／3,039 個 volume），而且都是薄切輸入（≈0.75×0.75×1.5 mm 或 1.5 mm 等向）。

| 模型 | 設定 | AUROC（官方 valid） | 來源與標記 |
|---|---|---|---|
| CT-CLIP | 零樣本 | 0.731（另有引用 0.734／0.733；fVLM 論文重現為 0.704） | 二手引用【原文，搜尋摘要】；CT-CLIP 原始論文的數字只在 Fig 4a 圖中，沒能逐字核對 |
| CT-CLIP VocabFine | 微調 | 0.756（外部 Rad-ChestCT 0.650） | 二手引用【原文，搜尋摘要】 |
| CT-CLIP ClassFine | linear probe 式微調 | 0.756 | 二手引用【原文，搜尋摘要】 |
| CT-Net | 監督式 | 比 CT-CLIP 零樣本低 0.102 AUROC | CT-CLIP 論文【原文：差值】 |
| fVLM | 零樣本，在 CT-RATE train 上預訓練 | 0.778（F1 0.751） | arXiv 2501.14548【原文】 |
| Merlin | 零樣本（fVLM 論文的重現） | 0.728 | arXiv 2501.14548【原文】 |
| CT-CLIP／CT-FM／Merlin／COLIPRI-C | 凍結 encoder 加監督 probe | 0.612／0.821／0.826／0.842（F1 .345／.556／.567／.580） | ORACLE-CT arXiv 2601.13385 Table 3【原文】 |
| 監督 3D backbone | 有監督訓練 | CT-Net .796、MedSigLIP .836、MedNeXt-3D .844、DINOv3 .845、Inflated ResNet-121 .857 | 同上【原文】 |
| fVLM／SegVL／Uniferum／ORACLE-CT | 各論文自報 | 0.78／0.81／0.83／0.86 | ORACLE-CT Table 4【原文】 |

ORACLE-CT 的 split 細節：
- 它寫 "official patient-disjoint splits"，train 43,738／val 3,409／test 3,040【原文】。
- test 的 3,040 ≈ 官方 valid 的 3,039 個 volume，所以它應該是把官方 valid 當 test，再從 train 切出 val【推論】。
- 它的輸入是 1.5 mm 等向【原文】。

Pillar-0 和 HoloCT 都沒有 CT-RATE 18 類的 AUROC【原文】。Pillar-0 的胸部結果是 UCSF 內部 92 個 finding，平均 AUROC 88.0。

---

## 3. 比較是否公平

### 3.1 前提

| 項目 | HoloCT-8B | 我們的 RADAR head |
|---|---|---|
| 有沒有在 CT-RATE train 上學過 | 有：CT-RATE-option、long&short（由報告衍生的 VQA）、CT-RATE-RG（報告本身） | 有：在 CT-RATE 官方 train 的 train fold 上，用 v6 標籤做監督（標籤也是從報告來的） |
| 有沒有看過我們的 dev | **有**：dev 是官方 train 裡 ~10% 的病人，HoloCT 訓練過這些病人的影像和報告衍生的 QA | **沒有**：dev 從未參與訓練，也沒有用來選模型 |
| 輸入厚度 | 訓練時是薄切 1.5 mm；我們給它模擬 5 mm，它會內插成自己的格式 | encoder 原本就是 z=5 mm 訓練的；head 在 5 mm 特徵上訓練 |
| 輸出形式 | 零樣本 yes/no 的 token 機率（`holoct_score.py`），不是它原本報告的指標 | 每一類一個機率 |
| 標籤 | 我們的 v6 標籤（`holoct_eval.py` 用 v6 二元標籤） | 同一套 v6 標籤 |

### 3.2 可以下的結論

1. 在**同一批 dev 病例、同一套 v6 標籤、同樣的模擬 5 mm 輸入**下，比較 HoloCT 零樣本 yes/no 分數和我們 head 的 AUROC，可以回答一個實務問題：「直接把 HoloCT 拿來用在我們的 5 mm 部署情境，排序能力如何？」`holoct_eval.py` 已經確保兩邊用完全相同的病例，並附上病人層級的 bootstrap CI 和年齡配對 AUROC。
2. **如果我們的 head ≥ HoloCT，這個結論很強。** HoloCT 在 dev 上有洩漏優勢（看過這些報告的 QA），我們還是贏過它，可以說「在 5 mm 輸入、這套標籤下，我們的 head 不輸 HoloCT」。這是一個保守的下界比較【推論】。
3. HoloCT 在 5 mm 輸入下比它自己的薄切表現差多少，量不到，因為我們不能跑薄切（規則 `only-5mm-input`）。所以只能把 5 mm 視為部署條件來描述，不能說 HoloCT 本身比較弱。

### 3.3 不能下的結論

1. **如果 HoloCT ≥ 我們，不能說 HoloCT 比較好。** 原因有兩個：
   - dev 對 HoloCT 是 contaminated：它在訓練時看過這些病人的報告衍生 QA，可能記得病例；
   - HoloCT 的數字是樂觀上界。
   乾淨的比較要用官方 valid（我們的 test_locked）。但 test_locked 是鎖住的，要不要開由使用者決定。即使用官方 valid，HoloCT 的訓練分布（CT-RATE train 的報告風格）仍然比我們的監督 head 更接近 CT-RATE。
2. **我們的 5 mm dev AUROC 不能直接放進文獻表**，跟 0.731／0.756／0.778／0.86 等數字並列排名。差異有四項：
   - 文獻用官方 valid，我們用 dev（官方 train 的子集）；
   - 文獻用官方的 18 類標籤，我們用自己的 v6 標籤；
   - 文獻是薄切（1.5 mm 或 0.75×0.75×1.5 mm），我們是模擬 5 mm；
   - 文獻大多是零樣本 CLIP，我們是監督 probe。
   比較接近的對照是 ORACLE-CT 表裡的「凍結 encoder 加監督 probe」（Merlin .826、CT-FM .821），但厚度、split、標籤三者仍然不同。最多只能說「量級相近」，不能說「勝過」【推論】。
3. **HoloCT 的 93.4% 是 VQA accuracy，不是 AUROC。** 我們用 yes/no token 機率算出的 AUROC 不是 HoloCT 作者報告的指標，任何「HoloCT 在 CT-RATE 是 X AUROC」的說法都應該標明是我們自己的零樣本換算。
4. **不能說 RADAR 在 CT-RATE 上有已發表的成績。** 文獻裡沒有。fVLM 的 0.778 是另一個在 CT-RATE train 上訓練的模型，不是我們用的 RADAR+ Merlin checkpoint。
5. **薄切血統的 RADAR 數字不能拿來比**，包括 .830 和 .841（見 §1.7）。只能用 all5mm 血統的數字。

### 3.4 HoloCT 的劣勢【推論】

- 它被迫吃 5 mm 輸入，偏離它的訓練分布。
- 它是零樣本，沒有用 v6 標籤校正。
- 問題措辭是我們從 CT-RATE VQA 的格式仿寫的，不一定和它訓練時的措辭一致。

這些都會壓低 HoloCT 的分數。它在 dev 上的洩漏優勢則會抬高分數。兩個方向的偏差都存在，淨效果無法事先判斷。所以只有「我們贏 HoloCT」這個方向的結論比較穩。即使如此，論文裡也要明寫「HoloCT 在 5 mm 輸入下」。

---

## 4. 來源

- 本地：
  - `code/CT-rate/README.md`
  - `code/RADAR_ON_MERLIN/README.md`
  - `code/RADAR/CT/README.md`
  - `code/RADAR/CT/docs/TRAINING.md`
  - `owl18/radar_probe_reports/summary.md`
  - `owl18/all5mm/src/a5_prep.py`、`a5_gpu.py`
  - `holoct_eval/holoct_eval.py`、`holoct_prompts.py`、`holoct_score.py`
  - memory：`ctrate-radar-run.md`、`ctrate-owl18-overnight-1113.md`、`only-5mm-input.md`
- RADAR：
  - https://huggingface.co/radar-generalist/RADAR
  - https://www.eurekalert.org/news-releases/1143748
  - https://www.science.org/doi/10.1126/science.aec6129（沒有直接讀全文）
  - https://github.com/alibaba-damo-academy/damo-radar
- fVLM：https://arxiv.org/html/2501.14548v1
- HoloCT：https://arxiv.org/html/2611.06471
- CT-CLIP／CT-RATE：
  - https://arxiv.org/html/2403.17834v5（表格數字在圖中，沒能逐字核對）
  - https://huggingface.co/datasets/ibrahimhamamci/CT-RATE
- ORACLE-CT：https://arxiv.org/html/2601.13385v1
- Pillar-0：https://arxiv.org/html/2511.17803v1
- CT-CLIP 0.731／0.756 的二手引用：
  - https://arxiv.org/pdf/2607.20993
  - https://arxiv.org/pdf/2510.02322
  - https://arxiv.org/pdf/2609.27511
