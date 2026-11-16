# probe_hygrade：腎水腫程度 probe（輕度 vs 中度／重度），給方法四 prompt 的分級行用

2026-11-12，agent I。產生程式：VLM repo `report_gen/method4/improve/hygrade_probe.py`（A6000 只用 CPU，radar env，約 3 分鐘）。
檔案含病例 id，只放 A6000，不進 git。test 沒有讀取（targets_test 從未開啟，id 全部來自 train／val 的 meta）。
同儕的 `improve/probe/`、`improve/probe_pillar/`、`pillar_optA/` 只有讀取，沒有改動。

## 檔案
- `probe_scores_hygrade.csv`：case_id, split, `hy_grade`（寫進 prompt 的病例分數）, `hy_grade_right`, `hy_grade_left`（每腎分數）,
  `hy_severe`（重度 vs 其他的第二個模型，只供參考）。20,361 列（train 15,306、val 5,055），順序同 `probe/meta.npz`。
- `unit_cue_hygrade.json`：`probe_pillar/unit_cue_pillar.json` 的內容原樣複製，再加一個 key `hy_grade`
  （labels_train、thresholds、pools、grades 說明），結構不變。
- `check.json`：資料統計、模型選擇、val 指標與 CI、決策紀錄（只有彙總數字）。`fit.log`／`run.log`：執行紀錄。

## 標籤
- 來源：評估用的結構化 targets（`m4/inputs/targets_v2`）的 hydronephrosis `attributes.grade`，只取報告陽性且有寫程度的病例。
- **每例只有一個程度**（報告抽取規則不分左右給程度），所以標籤是病例層級。1＝中度或重度，0＝輕度，null＝非陽性或沒寫程度。

| | 陽性 | 有寫程度 | 輕度／中度／重度 | 雙側（其中有寫程度） |
|---|---|---|---|---|
| train | 1,113 | 814 | 490／248／76 | 325（248） |
| val | 344 | 271 | 175／68／28 | 110（89） |

## 作法
- 模型以「一顆腎」為單位。訓練列＝有程度標籤病例的患側腎（右／左→該側；雙側→兩顆；側別沒寫→下述「預測患側」），標籤＝該例程度。
  train 1,065 列（444 中重度），val 360 列。
- **病例分數（寫進 prompt，不用任何報告資訊）＝預測患側腎的最大值**。預測患側＝每腎腎水腫分數（probe_pillar 的 kid_right／kid_left）
  ≥ .29 的腎；都沒過就取較高的那顆。
- 特徵（每腎）：OWL 腎單元 token（45×448 攤平，或三組平均 1,344 維）、Pillar vec64+vec16（768 維）、M4 腎量測 9 項。
  各自做標準化 LR（C 用巢狀 CV，沿用同儕 optA.nested），再以 LR（C=1）堆疊：
  `st_owl`＝OWL 病例機率＋OWL 每腎分數＋OWL probe；`st_owl_p`＝再加 Pillar probe（每腎分數改用堆疊版）；`st_owl_p_m4`＝再加 M4。
- fold：`unit_probe.folds()` 的腎水腫 fold。train＝5-fold OOF（每顆 train 腎都由沒看過它的那一折模型打分，不論有無標籤）；
  val＝全 train 重訓。模型選擇只看 train OOF：OWL 特徵選「攤平」，堆疊選 `st_owl_p_m4`（train OOF 病例 AUROC .829；
  st_owl .821、st_owl_p .827）。門檻與 pool 也只用 train OOF。

## 結果（val 271 例，96 例中重度；bootstrap 2,000 次，95% CI）
| 方法 | AUROC | 準確率（門檻取自 train OOF） |
|---|---|---|
| 多數類別（全猜輕度） | .500 | .646 |
| 腎水腫類別機率（OWL 病例機率，即 prompt 的疾病 cue） | .713 [.647, .773] | .679 [.624, .734] |
| 每腎腎水腫分數取最大（A+ 單元行已有的資訊） | .780 [.718, .837] | .749 [.697, .801] |
| **程度 probe（寫進 prompt 的分數）** | **.803 [.745, .854]** | **.756 [.705, .805]**（門檻 .56；敏感度 .635、特異度 .823） |
| 程度 probe，用報告側別選腎（僅供參考） | .816 [.760, .864] | .764 [.712, .812] |

- 配對差（AUROC）：probe − 類別機率 +.090 [+.044, +.138]；probe − 每腎分數最大值 +.022 [−.025, +.069]（不顯著）。
- 準確率 − 多數類別：+.111 [+.044, +.177]。
- train OOF（812 例）：probe .829 [.799, .857]；類別機率 .746；每腎分數最大值 .788（配對差 +.041 [+.013, +.066]）。
- 其他堆疊（val，僅列出）：st_owl（只用 OWL）.783 [.724, .839]；st_owl_p .808 [.752, .860]。

**判定**：對任務指定的兩個基準（多數類別、腎水腫類別機率），CI 下界都高於基準 → 通過，已排入 `T_unit_gt_pil_hy`。
**但對更嚴格的基準「每腎腎水腫分數取最大」沒有顯著差異**（這個資訊 A+ 的單元行已經給 LLM 了）。程式在讀 val 前寫的
規則是「兩種 presence 基準都要贏」，照那個規則是不通過；check.json 的 `decision` 兩種都有記。模型、門檻、數字在讀 val 後都沒有重選。

## 三分類（輕／中／重；只報告，未用於 prompt）
第二個模型＝重度 vs 輕中度（同一組特徵與堆疊）。兩個門檻（.xx 格點）以 train OOF 三分類準確率選。
- val 三分類準確率 .720 [.668, .771]，多數類別 .646，差的 CI [+.007, +.140]。Spearman（P(中重度)+P(重度) 對程度）.53。
- 重度 vs 其他 AUROC：重度模型 .821 [.731, .902]，P(中重度) .831 [.743, .906]，類別機率 .612。重度只有 train 76／val 28 例。
- val 混淆矩陣（列＝真實 輕／中／重，欄＝預測）：[144, 28, 3]／[27, 36, 5]／[8, 5, 15]。

## cue 檔（unit_cue_hygrade.json 的 hy_grade）
- `thresholds.hy_grade`＝.48（train OOF F1 門檻；該門檻下 precision .69、recall .73、F1 .71）。
- `pools.hy_grade`：pos 236（標籤 1 且 ≥ .48）、neg 381（標籤 0 且 < .48），2 位小數、已排序。
- 覆蓋率：train 15,295／15,306 有分數、val 5,050／5,055（沒分數＝兩顆腎都沒有 token）；有標籤且有分數 train 812／814、val 271／271。
- 使用規則和其他分級相同：只在腎水腫疾病 cue ≥ .33165（method-1 門檻）時顯示。訓練用 gt cue：標籤非 null 就從 pool 依標籤抽值；
  null（陽性但沒寫程度）用自己的 OOF 分數。推論用 probe 的實際分數。

## 使用它的 arm
`T_unit_gt_pil_hy`：資料 `improve/data_unit_pil_hy/`（train／val）＋`improve/data/val600_unit_pil_hy.jsonl`，
cue 檔 `data_unit_pil_hy/unit_cue_pil_hy.json`，檢查 `data_unit_pil_hy/pil_hy_checks.json`
（每一列拿掉腎水腫程度項目後與 A+ 資料完全相同：train 15,306、val 5,055、val600 600 列）。
