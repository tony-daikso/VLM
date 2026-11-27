# Check B：Z1 問答到底有沒有用影像 token？（2026-11-26）

nano5b 正本：`ROOT/logs/Z/qa_results_checkB.md`（ROOT＝`/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/`）
細表：`logs/Z/qa_results_checkB_main.md`（score_qa.py 原格式，7 組）、`logs/Z/qa_results_checkB_types.md`（題型拆解、翻轉率）；json 同名。
只用 val，test 鎖住未讀。原有 `qa_results.md`、`qa_results_preview.md`、`infer/qa/Z1/*` 舊檔都沒有覆寫。

## 1. 原本的 Z1-shuffle 換了什麼

只換了影像 token。cue 分數、量測值、掃描機／病人資訊都還是**原病例**的。單位名稱是固定 layout（每例都一樣），本來就不會換。

`code_Z/infer_qa.py`：

```python
95  ids = [tk(chatml_tr(build_qa_prompt(val[x["case_id"]]["prompt"], x["q"]), layout, bbn), ...)   # prompt = 原病例
103 ft = [feats(donor[x["case_id"]]) for x in b]                                                # 只有 OWL tok/mask 換成 donor
```
docstring 第 5 行也寫明：`(Z1-shuffle: every case gets the OWL features of another val case; prompt text kept)`。
`Z_train.sbatch` 第 56–59 行只加了 `--shuffle-seed 20261126`，沒有其他改動。

所以使用者的懷疑成立：原本的 shuffle 會保留原病例的 14 個 cue 分數。

## 2. 新對照組（同一份 Z1 權重 `runs/Z1/best`，同題目，同 decode：batch 32、左側 padding、greedy、max_new_tokens 48、`--no-cudnn-sdp`）

| 組 | 影像 token | cue 分數行 | 量測行 |
|---|---|---|---|
| Z1 | 原病例 | 原病例 | 原病例 |
| Z1-shuffle（原本） | donor | 原病例 | 原病例 |
| shufall | donor | donor | donor |
| noimg | 全部 mask=False → 每個位置都是學到的 raw-mode `missing` embedding（tok 也歸零） | 原病例 | 原病例 |
| nocue | 原病例 | 整行刪除（`replace_cue(p, {})`＝無分數格式；訓練時每個疾病有 30% 會被拿掉） | 原病例 |
| shufimg_nocue（追加） | donor | 刪除 | 原病例 |
| noimg_nocue（追加，純文字先驗） | missing | 刪除 | 原病例 |

- donor 用的是和原 shuffle 同一個 derangement（seed 20261126）。程式逐列比對原 `*_shuffle.jsonl` 的 `feat_case_id`，heldout 1,763 列、trained 1,799 列都是 0 不符。
- 重現檢查：用新腳本跑原始設定的前 128 題，兩份題目都和主跑答案逐字相同（128/128）。
- 追加兩組的原因：noimg 用的 missing embedding 可能不在訓練分佈內，所以另外用「別人的真影像＋無 cue」來衡量影像內容的貢獻。

## 3. 訓練過的屬性（val600，1,799 題；是非題 1,105 題）

| 組 | 完全一致 | token F1 | 是非題正確率 |
|---|---|---|---|
| Z1 | 61.8% | .722 | 92.9% |
| Z1-shuffle（原） | 60.8% | .709 | 92.4% |
| shufall | 57.0% | .671 | 86.2% |
| noimg | 59.5% | .695 | 89.8% |
| nocue | 62.0% | .724 | 93.7% |
| shufimg_nocue | 59.7% | .700 | 90.5% |
| noimg_nocue | 55.4% | .652 | 83.5% |
| 全答多數（yes） | — | — | 77.7% |

### 依題型拆解：是非題正確率（括號內＝第一個字 yes/no 跟 Z1 不同的比例）

| 題型 | n | Z1 | Z1-shuffle | shufall | noimg | nocue | shufimg_nocue | noimg_nocue | 全答多數 |
|---|---|---|---|---|---|---|---|---|---|
| 有無題－14 個 cue 疾病 | 209 | 78.5% | 79.4%（4.8%） | **54.5%（35.4%）** | 79.4%（9.6%） | 84.2%（16.3%） | 72.2%（28.2%） | 64.1%（26.8%） | 58.4% |
| 有無題－其他發現 | 704 | 97.7% | 96.9%（1.7%） | 95.3%（3.3%） | 92.8%（6.1%） | 97.6%（0.7%） | 96.6%（2.3%） | 88.1%（10.2%） | 87.5% |
| 細節題－14 個 cue 疾病 | 29 | 96.6% | 100% | 89.7% | 93.1% | 93.1% | 93.1% | 89.7% | 72.4% |
| 細節題－其他發現 | 163 | 90.2% | 88.3% | 87.1% | 89.6% | 89.0% | 87.1% | 87.7% | 69.3% |

完全一致（全部題目，含非是非題）：

| 題型 | n | Z1 | Z1-shuffle | shufall | noimg | nocue | shufimg_nocue | noimg_nocue |
|---|---|---|---|---|---|---|---|---|
| 有無題－14 個 cue 疾病 | 211 | 76.3% | 77.3% | 54.0% | 77.3% | 82.0% | 70.1% | 63.5% |
| 有無題－其他發現 | 705 | 95.9% | 95.0% | 93.6% | 91.1% | 95.9% | 94.9% | 86.8% |
| 細節題－14 個 cue 疾病 | 107 | 40.2% | 38.3% | 29.9% | 40.2% | 39.3% | 33.6% | 31.8% |
| 細節題－其他發現（大小、位置、性質…） | 776 | 29.9% | 28.4% | 28.2% | 28.7% | 28.9% | 28.5% | 28.0% |

題型定義：有無題＝attr 為 presence；細節題＝其他 attr。「14 個 cue 疾病」＝題目文字提到 cue 行 14 個疾病之一（關鍵字規則，見 `score_qa_checkB.py`）。

成對雙尾 exact McNemar（是非題，有無題－14 個 cue 疾病，n=209）：
- Z1 vs Z1-shuffle：p=.75（4:6）
- Z1 vs shufall：p=3e-9（62:12）
- nocue vs shufimg_nocue：p=2.5e-4（35:10）
- nocue vs noimg_nocue：p=6e-8（52:10）
- Z1 vs nocue：p=.058（11:23；拿掉 cue 反而略好）

有無題－其他發現（n=704）：Z1 vs Z1-shuffle p=.15；nocue vs shufimg_nocue p=.09。

各 cue 疾病的有無題（n ≥ 10）：shufall 下腹水從 74.0% 降到 49.0%、游離氣體從 80.8% 降到 46.2%、腎水腫從 90.9% 降到 54.5%。膽結石在有 cue 時只有 38.5%，拿掉 cue 後升到 92.3%，表示這幾題 cue 分數在誤導模型。

## 4. Held-out 屬性（val 全量，1,763 題）：正確率／balanced accuracy

| 屬性 | n | 多數類別 | Z1 | Z1-shuffle | shufall | noimg | nocue | shufimg_nocue | noimg_nocue |
|---|---|---|---|---|---|---|---|---|---|
| 腹水出血性 | 419 | 87.6% / .500 | 11.9% / .431 | 13.4% / .505 | 17.4% / .520 | 66.8% / .555 | 12.2% / .482 | 12.6% / .501 | 87.6% / .500 |
| 闌尾炎穿孔 | 104 | 71.2% / .500 | 36.5% / .554 | 28.8% / .500 | 29.8% / .507 | 36.5% / .505 | 29.8% / .507 | 28.8% / .500 | 28.8% / .500 |
| 膽管擴張部位 | 567 | 44.1% / .333 | 44.6% / .333 | 44.6% / .333 | 44.6% / .333 | 46.4% / .347 | 44.6% / .333 | 44.6% / .333 | 45.1% / .337 |
| 骨折部位－非椎體 | 296 | 44.3% / .050 | 23.6% / .028 | 24.0% / .037 | 25.3% / .030 | 41.2% / .047 | 14.9% / .025 | 12.8% / .025 | 39.9% / .048 |
| 腸阻塞類型 | 377 | 86.7% / .333 | 86.5% / .332 | 86.5% / .332 | 85.4% / .328 | 86.7% / .333 | 86.7% / .333 | 86.7% / .333 | 86.7% / .333 |

答案類別跟 Z1 不同的比例：

| 屬性 | Z1-shuffle | shufall | noimg | nocue | shufimg_nocue | noimg_nocue |
|---|---|---|---|---|---|---|
| 腹水出血性 | 4.3% | 8.8% | 65.9% | 2.6% | 3.6% | 96.7% |
| 闌尾炎穿孔 | 7.7% | 8.7% | 19.2% | 6.7% | 7.7% | 7.7% |
| 膽管擴張部位 | 0.0% | 0.0% | 2.5% | 0.0% | 0.0% | 0.9% |
| 骨折部位－非椎體 | 53.0% | 58.1% | 51.0% | 44.9% | 67.2% | 48.6% |
| 腸阻塞類型 | 0.5% | 1.6% | 0.3% | 0.3% | 0.3% | 0.3% |

骨折部位在 nocue 和 shufimg_nocue 下，無法對應到類別的比例是 43–45%，Z1 是 23%。

## 5. 結論

1. **原本的 shuffle 測不出影像依賴**，因為它保留了原病例的 cue 與量測值。
2. **有 cue 時，模型主要靠 cue，幾乎不看影像。** 在 14 個 cue 疾病的有無題上：
   - 只換影像（Z1-shuffle）或拿掉影像（noimg），答案都幾乎不變（翻轉 5–10%，正確率不降）。
   - cue 跟著一起換（shufall）後翻轉 35%，正確率從 78.5% 降到 54.5%，比全答 yes 還低（58.4%）。
3. **影像 token 確實帶有病例專屬資訊，但只有在沒有 cue 時才會被用上。** 拿掉 cue 後，同一批 209 題：
   - 原影像 84.2%
   - 別人的影像 72.2%
   - 沒有影像 64.1%

   原影像比別人影像高 12 點（p=2.5e-4）。而且 nocue（84.2%）≥ Z1（78.5%），代表 cue 在部分題目上（例如膽結石）反而蓋過了比較正確的影像訊號。
4. **其他發現的有無題（704 題）和所有細節題（大小／位置／性質…，776 題）基本上靠題目文字先驗。**
   - 有無題答案 87.5% 是 yes。換別人的影像和 cue 只翻轉 2–3%。
   - 細節題完全一致率在每一組都是 28–30%，連 noimg_nocue 也一樣。
   - noimg 的下降（97.7% → 92.8%）是因為 missing embedding 不在訓練分佈內，不是在讀影像：換成別人的真影像時並沒有下降（96.9%）。
5. **Held-out 屬性：影像和 cue 都沒有被使用。**
   - 換影像、換 cue、拿掉 cue，答案大致都不變（腹水出血性、闌尾炎穿孔、膽管擴張部位、腸阻塞類型的翻轉率都在 0–9%）。
   - Z1 在腹水出血性（11.9% vs 多數 87.6%）、闌尾炎穿孔上明顯比多數類別差，balanced accuracy 都在 .5／.333 附近。這些答案是題目文字先驗造成的固定偏向（傾向答「是」）。
   - 只有完全拿掉影像（noimg／noimg_nocue）會讓答案大量改變（腹水出血性翻轉 66–97%），但這是 missing embedding 不在分佈內的效應，正確率因此回到多數類別水準，不代表有在讀影像。
   - 骨折部位在任何擾動下都有一半答案改變，但正確率不升，屬於不穩定的雜訊。

**一句話：** Z1 答「14 個疾病的有無」時看的是 cue，不是影像；影像有可用的訊號，但被 cue 蓋過。其他題型（其他發現、細節、held-out 屬性）兩者都沒在用，答案主要來自文字先驗。

## 6. 花費

| job | 內容 | GPU-h | NT | util |
|---|---|---|---|---|
| 502288 | shufall／noimg／nocue × 2 題組 + 128 題重現 | 0.246 | 6.1 | 94% |
| 502340 | noimg_nocue × 2 題組 | 0.077 | 1.9 | 86% |
| 502357 | shufimg_nocue × 2 題組 | 0.082 | 2.0 | 84% |
| 合計 | dev H100 ×1 | **0.405** | **10.0** | — |

上限是 0.5 GPU-h，沒有超過。已寫入 `logs/cost.md`。

## 7. 檔案

程式（nano5b `ROOT/code_Z/`，本機鏡像 `report_gen/method4/token_route/code_Z/`）：
- `infer_qa_checkB.py`（新）
- `score_qa_checkB.py`（新）
- `Z_checkB.sbatch`、`Z_checkB2.sbatch`（新）

推論輸出（nano5b `ROOT/infer/qa/Z1/`，皆為新檔）：
- `{heldout_val,trained_val600}_{shufall,noimg,nocue,shufimg_nocue,noimg_nocue}.jsonl`
- `{heldout_val,trained_val600}_repro128.jsonl`
- `checkB.log`、`checkB2.log`、`checkB3.log`

結果（nano5b `ROOT/logs/Z/`）：
- `qa_results_checkB.md`（本文）
- `qa_results_checkB_main.{md,json}`
- `qa_results_checkB_types.{md,json}`
- `slurm_502288.out`、`slurm_502340.out`、`slurm_502357.out`
- `logs/gpu_{502288,502340,502357}.csv`

暫存：`*_repro128.jsonl` 只用於重現檢查，沒有刪除。
