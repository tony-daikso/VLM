# probe_ascites3：腹水「大量」probe（大量 vs 微量／少量／中量），給方法四分級行的三級腹水量 cue 用

2026-11-12，agent N。產生程式：VLM repo `report_gen/method4/improve/ascites3_probe.py`（A6000 只用 CPU，radar env，約 1 分鐘）。
檔案含病例 id，只放 A6000，不進 git。test 沒有讀取（targets_test 從未開啟）。
同儕的 `improve/probe_pillar/`、`pillar_optA/` 只有讀取，沒有改動。

**結論：依事先訂的規則，這個 probe 沒有放進 prompt。** `T_unit_gt_pil_attr` 只加了屬性行，分級行和 A+ 完全相同。

## 檔案
- `probe_scores_ascites3.csv`：case_id, split, `asc_large`。20,361 列（train 15,306、val 5,055），順序同 `probe_pillar/probe_scores_pillar.csv`。
- `unit_cue_ascites3.json`：`probe_pillar/unit_cue_pillar.json` 原樣複製，再加一個 key `asc_large`（labels_train、thresholds、pools、grades 說明）。目前沒有任何 arm 使用。
- `check.json`：資料統計、val 指標與 CI、決策紀錄（只有彙總數字）。`fit.log`／`run.log`：執行紀錄。

## 標籤
來源：`m4/inputs/targets_v2` 的 ascites `attributes.amount`，只取報告陽性且有寫量的病例。1＝大量，0＝微量／少量／中量，null＝非陽性或沒寫量。
由同一欄位重建的「中量以上」二分標籤和同儕 `attrs.csv` 的 `asc_amount` 逐例相同（程式有 assert），所以有標籤的病例集合和同儕相同。

| | 腹水陽性 | 有寫量 | 微量／少量／中量／大量 |
|---|---|---|---|
| train | 3,017 | 2,295 | 26／1,409／578／282 |
| val | 949 | 727 | 3／430／189／105 |

## 作法（和同儕的 asc_amount 完全相同，只換標籤）
- 特徵：logit(OWL 腹水機率)＋Pillar 器官單元 probe（肝、脾、小腸、大腸、膀胱；標準化 LR，C 用巢狀 CV），兩者再用 LR（C=1）堆疊，取 sigmoid。
  直接 import 同儕的 `optA.nested`／`optA.stack_lr`／`optA.PF`。
- fold：正式 OWL 腹水堆疊的 fold（`cases.csv` 的 `fold_ascites`）。train＝OOF（有無標籤都由自己那一折的模型打分）；val＝全 train 重訓。
- 門檻（F1）與 pos／neg pool 只用 train OOF：門檻 .26，pool 206／1,861。val 沒有用來調任何東西。

## 結果（大量 vs 非大量；bootstrap 2,000 次，95% CI）
| 分數 | train OOF AUROC（2,295 例，282 大量） | val AUROC（727 例，105 大量） |
|---|---|---|
| OWL 腹水機率 | .871 [.848, .893] | .893 [.858, .922] |
| 既有的「中量以上」分數（asc_amount） | .906 [.886, .924] | .927 [.899, .949] |
| **「大量」probe** | **.917 [.898, .934]** | **.933 [.907, .956]** |

- 配對差（probe − 既有分數）：val **+.007 [−.010, +.023]**（CI 含 0）；train OOF +.011 [+.003, +.018]。
- 配對差（probe − OWL 機率）：val +.041 [+.017, +.064]。
- probe 在門檻 .26：val 敏感度 .80、特異度 .91、precision .61。

**判定規則（讀 val 前寫在程式裡）**：val 配對差的 CI 下界 > 0 才放進 prompt。結果 CI 含 0 → **不放**。

## 三級準確率（少量以下／中量／大量；只報告）
門檻都來自 train OOF（中量以上 .37；大量：probe .26，或既有分數 .80）。

| 規則 | train OOF | val |
|---|---|---|
| 兩級（既有分數 ≥ .37 → 中量，否則少量；A+ 現況的上限） | .696 | .680 [.645, .711] |
| 三級：既有分數＋「大量」probe | .729 | .730 [.697, .763] |
| 三級：只用既有分數，再加第二個門檻 .80 | .714 | .715 [.684, .750] |

- 三級（probe）− 兩級：val +.051 [+.022, +.083]。三級（probe）− 三級（只用既有分數）：val +.015 [.000, +.032]。
- val 混淆矩陣（列＝真實 少量以下／中量／大量，欄＝預測）：
  兩級 [360, 73, 0]／[55, 134, 0]／[6, 99, 0]；三級（probe）[360, 66, 7]／[55, 87, 47]／[6, 15, 84]；
  三級（只用既有分數）[360, 67, 6]／[55, 80, 54]／[6, 19, 80]。

## 給後續的說明
- 「大量」的資訊其實已經在既有分數裡（它分大量 vs 非大量的 val AUROC 是 .927）。A+ 寫不出「大量」，是因為訓練時分級行的值是
  **依二分標籤從 pool 抽的**：中量和大量的病例抽自同一個 pos pool，分數高低和「中量或大量」無關，LLM 學不到「分數很高＝大量」。
- 所以要讓 LLM 分出大量，需要的是「訓練時依大量標籤給值」的第二個項目，不一定需要新模型。這不在本次規則允許的範圍內，沒有做。
