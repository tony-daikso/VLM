# probe_pillar：Option A+ 分數表（OWL＋Pillar 堆疊），給方法四 prompt 用

產生程式：VLM repo `use_merlin_dataset/pillar/optionA/build_aplus.py`（A6000 只用 CPU 跑；輸入是 `~/Desktop/Tony/VLM/OWL/pillar_optA/`
的 option A 結果）。同儕的 `improve/probe/`、jobs.txt、evals.txt 都沒有動。檔案含病例 id，只放在 A6000，不進 git。test 沒有任何特徵，也沒有讀取。

## 檔案
- `probe_scores_pillar.csv`：欄位和同儕的 `probe/probe_scores.csv` 相同，另外在最後加 3 欄。可以直接當
  `build_unit_data.py --scores` 用，它只讀 kid_right..L5，多的欄位會被忽略。共 20,361 列（train 15,306、val 5,055），
  病例集合和順序與同儕的 meta.npz 相同。
- `unit_cue_pillar.json`：結構和同儕的 `probe/unit_cue.json` 相同。原有的 key（labels_train、thresholds、pools、levels、sides）
  都保留，另外加 3 個分級 key 和一個說明用的 `grades`。
- `check.json`：val 指標的重現檢查、覆蓋率、門檻、pool 大小。

## 欄位與分數定義（值都是 0–1 機率，空白＝沒有分數）
| 欄位 | 意義 | 模型（option A 名稱） |
|---|---|---|
| kid_right, kid_left | 該側腎臟有腎水腫的機率 | `st_owl_p`：單元層級 LR，輸入 logit(同儕 OWL 單元 probe)、logit(Pillar vec64+vec16 單元 probe)、側別 one-hot |
| T8 … L5 | 該節椎體骨折的機率 | `st_owl_p_m4`：同上，另加 M4 每節幾何量測（g15 高度損失、楔形、壓扁、體積比、HU 等，signed log1p，缺值補 median 並加缺值指標） |
| hs_grade | P(脂肪肝為中度或重度 ∣ 報告寫了脂肪肝) | logit(OWL 脂肪肝機率)、Pillar 肝＋脾單元 probe、−(肝 HU − 脾 HU) 三者的 LR |
| asc_amount | P(腹水為中量或大量 ∣ 報告寫了腹水)；微量和少量算 0 | logit(OWL 腹水機率)、Pillar 器官單元 probe（肝、脾、小腸、大腸、膀胱）的 LR |
| ath_grade | P(動脈粥狀硬化為中度或重度 ∣ 報告寫了動脈粥狀硬化) | logit(OWL 機率)、Pillar 主動脈＋髂動脈單元 probe 的 LR |

分級分數的訓練對象**只有**「報告該病為陽性、而且有寫分級或量」的病例：train 分別是 469、2,295、1,827 例。
其他病例雖然也有分數（見下方），但那個值沒有意義。**建議只在該病的疾病 cue 為陽性時才顯示分級分數，否則整項省略。**
- 推論和 val：OWL 該病機率 ≥ 你們該病的 cue 門檻時才顯示。
- 訓練時用 gt cue：該病的 gt 為陽性時才顯示。若該例的 `labels_train[...][hs_grade]` 不是 null，就從 `pools[hs_grade]` 依標籤抽值；
  若是 null（陽性但沒寫分級），就用它自己的 OOF 分數。

## Train／val 的產生方式（沒有洩漏）
- 單元分數（腎、椎體）：fold 和 `unit_probe.py` 的 `folds()` 相同。腎用 region_units/hydronephrosis 的 oof_train fold，
  椎體用 spine_ft labels.csv 的 sitewise fold，沒有官方 fold 的病例用 crc32 % 5。train＝5-fold OOF；val＝全 train 重訓後推論。
  堆疊的兩個輸入本身也都是同一組 fold 的 OOF 分數。
- 分級分數：用該病正式 OWL 堆疊的 fold（`pillar_optA/in/cases.csv` 的 fold_hepatic_steatosis、fold_ascites、fold_atherosclerosis）。
  train 有標籤的病例＝自己那一折的 OOF。train 沒標籤的病例也用「自己那一折」的模型打分，那個模型沒看過它們。
  val＝全 train 重訓，所有 val 病例都有分數。Pillar probe 的 C 是在 train 內做巢狀 CV 選的。

## unit_cue_pillar.json 的 key
- `labels_train`：{case_id: {"kid": [右, 左], "vert": [T8..L5], "hs_grade": 1/0/null, "asc_amount": …, "ath_grade": …}}，只含 train。
  kid、vert 和同儕的 unit_cue.json 完全相同（同一份 unit 標籤，病例陰性時全部為 0）。分級的 1 和 0 定義見上表；
  null 表示報告不是陽性，或沒寫分級。
- `thresholds`：train OOF 的 F1 門檻，計算方式和同儕相同（分數四捨五入到 2 位後掃描）。
  kidney .29、vertebra .24、hs_grade .32、asc_amount .37、ath_grade .45。
  注意：同儕 probe 的門檻是 kidney .65、vertebra .63，因為那邊有加 positive weighting；這裡的堆疊 LR 沒有加權，
  所以機率比較接近真實盛行率、數值偏低。如果你們的 prompt 或後處理有寫死門檻，請改用這裡的值。
- `pools`：{key: {"pos": [...], "neg": [...]}}，是 train OOF 分數（2 位小數、已排序）。pos＝標籤 1 且 ≥ 門檻，neg＝標籤 0 且 < 門檻。
  pool 大小：kidney 846／28,075、vertebra 808／125,669、hs_grade 73／345、asc_amount 664／1,192、ath_grade 708／781。
- `levels`、`sides`：和同儕相同。`grades`：三個分級 key 的文字說明。

## 覆蓋率（有分數的數量）
| | 病例 | 右腎 | 左腎 | 有任一椎體 | 椎體單元 | 分級（3 項，都有值） | 有分級標籤：hs / asc / ath |
|---|---|---|---|---|---|---|---|
| train | 15,306 | 15,183 | 15,109 | 15,303 | 144,127 | 15,306 | 469 / 2,295 / 1,827 |
| val | 5,055 | 5,013 | 5,004 | 5,054 | 47,380 | 5,055 | 159 / 727 / 565 |

單元分數空白，表示同儕 OWL 單元 token 不存在（和同儕的 probe_scores.csv 一樣）。

## 重現檢查（val，必須和 option A 完全一致，程式有 assert）
| 項目 | 本表 | option A |
|---|---|---|
| 每腎 AUROC | .9550 | .9550（同儕 OWL 單元 .939） |
| 病例側別完全正確（門檻 .29） | .7705 | .7705（同儕 .715） |
| 每節椎體 AUROC | .9337 | .9337（同儕 .929） |
| top-1 節段命中 | .7862 | .7862（同儕 .750） |
| 脂肪肝分級 AUROC | .9249 | .9249 |
| 腹水量 AUROC | .8889 | .8889 |
| 動脈粥狀硬化程度 AUROC | .9170 | .9170 |
