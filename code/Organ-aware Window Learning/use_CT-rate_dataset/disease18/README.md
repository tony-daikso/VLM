# CT-RATE 胸部 CT 報告 → 18 種疾病標籤（草稿，待審閱定義）

用 Qwen 逐份讀 CT-RATE 的報告（Findings + Impressions，土耳其文機器翻譯成英文），為官方 18 類各輸出一個判定、引文、細項與理由。寫法沿用 Merlin disease14 的 prompt，執行腳本以 `run_cg10k.py` 為底。

prompt 有兩個版本，`run_disease18.py` 用 `--version` 切換，預設 v2：

| 版本 | prompt | 每類的輸出（依序） | 判定 |
|---|---|---|---|
| v1 | `prompt_CT-rate_v1.md`（原 `prompt.md`） | `quotes`（最多 2 句）→ `mentioned` → `category` → `detail` → `why` → `p` | 4 級 `category`：yes / probably_yes / probably_no / no |
| v2 | `prompt_CT-rate_v2.md` | `quotes`（最多 3 句）→ `why` → `status` → `detail` | 5 級 `status`：present / probable / uncertain / absent / unmentioned；沒有 `mentioned`、沒有 `p` |

本文件「4 級類別」以下的定義摘要與邊界判定寫的是 v1；v2 的定義以 `prompt_CT-rate_v2.md` 為準。

## 檔案

| 檔案 | 內容 |
|---|---|
| `prompt_CT-rate_v1.md` / `prompt_CT-rate_v2.md` | system prompt（英文），v1 與 v2 |
| `prompt_CT-rate_v2_schema.json` | v2 的 JSON schema，由 `run_disease18.py --write-schema` 產生，與程式送出的是同一份 |
| `make_reports_json.py` | 報告 csv → 去重後的 `reports_ctrate.json` 與 `text_id ↔ scan_id ↔ VolumeName` 對照 csv |
| `run_disease18.py` | 呼叫 OpenAI 相容的 vLLM 端點逐份標註，可續跑；含 quotes 子字串檢查 |
| `sample_pilot.py` | 依官方標籤分層抽出 pilot 的 text_id |
| `make_distribution.py` | 各類的判定分布與執行統計（v1、v2 皆可） |
| `compare_official.py` | 二元化後與官方標籤比對（v1、v2 皆可） |
| `compare_v1_v2.py` | 同一批報告的 v1 與 v2 結果互相比對，並各自與官方比對 |
| `official_labels.py` | 共用：中文病名、官方標籤讀取 |

所有腳本只用 Python 標準函式庫。`prompt_cgmh_v2.md` 是另一個資料集的 prompt，這裡的腳本不會用到。

## 用法

```bash
# 1. 報告 csv → 去重 json + 對照表
python make_reports_json.py --csv train=train_reports.csv --csv validation=validation_reports.csv \
    --out-json reports_ctrate.json --out-map text_id_map.csv

# 2. 看實際送出的 request（不會連線）
python run_disease18.py --version v2 --reports reports_ctrate.json --out labels_v2.jsonl --limit 1 --dry-run
python run_disease18.py --version v1 --reports reports_ctrate.json --out labels_v1.jsonl --limit 1 --dry-run

# 3. pilot：同一份 id 清單，兩個版本各跑一次，輸出檔要分開
python run_disease18.py --version v2 --reports reports_ctrate.json --out pilot_labels_v2.jsonl \
    --url http://127.0.0.1:8000/v1 --ids pilot/pilot_ids.txt
python run_disease18.py --version v1 --reports reports_ctrate.json --out pilot_labels_v1.jsonl \
    --url http://127.0.0.1:8000/v1 --ids pilot/pilot_ids.txt

# 4. 全量（中斷後同一行指令重跑即可續跑）
python run_disease18.py --version v2 --reports reports_ctrate.json --out labels_v2.jsonl \
    --url http://127.0.0.1:8000/v1 --jobs 32

# 5. 分布與執行統計（版本從檔案每列的 version 欄位判斷）
python make_distribution.py --labels pilot_labels_v2.jsonl --out-csv distribution_v2.csv
python make_distribution.py --labels pilot_labels_v1.jsonl --out-csv distribution_v1.csv

# 6. 與官方標籤比對
python compare_official.py --labels pilot_labels_v2.jsonl --reports reports_ctrate.json --map text_id_map.csv \
    --official train_predicted_labels.csv --official valid_predicted_labels.csv \
    --out-csv compare_official_v2.csv --out-disagree disagreements_v2.csv --out-review pilot_review_v2.csv
python compare_official.py --labels pilot_labels_v1.jsonl --reports reports_ctrate.json --map text_id_map.csv \
    --official train_predicted_labels.csv --official valid_predicted_labels.csv \
    --out-csv compare_official_v1.csv --out-disagree disagreements_v1.csv --out-review pilot_review_v1.csv

# 7. v1 與 v2 互相比對（輸出 v1_v2_crosstab.csv、v1_v2_metrics.csv、v1_v2_cases.csv、v1_v2_summary.md）
python compare_v1_v2.py --v1 pilot_labels_v1.jsonl --v2 pilot_labels_v2.jsonl --reports reports_ctrate.json \
    --map text_id_map.csv --official train_predicted_labels.csv --official valid_predicted_labels.csv \
    --out-dir compare_v1_v2

# 8. 重新產生 v2 的 schema 檔（改了 run_disease18.py 的 DETAIL_V2 之後要重跑）
python run_disease18.py --write-schema
```

`run_disease18.py` 的參數：

| 參數 | 說明 |
|---|---|
| `--version` | `v1` 或 `v2`，預設 `v2`。決定預設的 prompt 檔、JSON schema 與檢查規則 |
| `--out` | 輸出 jsonl。v1 與 v2 要用不同的檔；檔案裡已有另一個版本的列時，腳本會直接停止，不會寫入 |
| `--ids` | 一行一個 text_id 的檔案，或 `id1,id2` 逗號清單 |
| `--split` | 只跑 split 含此值的報告（`train` / `validation`） |
| `--limit` | 只跑前 N 份 |
| `--url` / `--model` / `--api-key` | 端點、served-model-name（預設 `qwen`）、金鑰（預設讀 `OPENAI_API_KEY`，可空） |
| `--prompt` | 預設同資料夾的 `prompt_CT-rate_<version>.md` |
| `--jobs` / `--max-tokens` / `--timeout` | 預設 32 / 6000 / 1800 秒 |
| `--dry-run` | 印出第一筆的 request body 後結束 |
| `--write-schema [PATH]` | 把 `--version` 的 JSON schema 寫成檔案後結束，預設路徑 `prompt_CT-rate_<version>_schema.json`；不需要 `--reports`、`--out` |

推論設定固定為 temperature 0、`enable_thinking=False`、`response_format=json_schema`。

續跑：`--out` 裡同版本且 `parse_ok` 為 true 的 text_id 會跳過。沒有 `version` 欄位的舊輸出視為 v1。

`make_distribution.py` 與 `compare_official.py` 會從每列的 `version` 欄位判斷版本；同一個檔案混了兩個版本時要加 `--version v1` 或 `--version v2` 指定。

## 二元化規則

| 版本 | 陽性（1） | 陰性（0） | 遮罩 |
|---|---|---|---|
| v1 | `yes`、`probably_yes` | `probably_no`、`no` | 無 |
| v2 | `present`、`probable` | `absent`、`unmentioned` | `uncertain` |

- v2 的 `uncertain` 不納入一致率、kappa、PPV、NPV、sensitivity、specificity，也不算進陽性數；各表另外有「遮罩」欄報格數。
- `compare_v1_v2.py` 的兩版一致率排除 v2 遮罩的格子。v2 與官方比對的分母因此比 v1 小，所以另外列出「v1（同子集）」：把 v1 限制在 v2 未遮罩的格子上再與官方比，這兩欄的分母相同。
- 官方標籤缺漏、或同一段報告的多筆掃描標籤互相矛盾的格子，只在與官方比對時排除。
- `compare_v1_v2.py` 的 `v1_v2_cases.csv` 收兩種格子：兩版二元結果不同（`reason=binary_differs`），以及 v2 為 uncertain（`reason=v2_uncertain`）。

## 輸入與輸出

**`make_reports_json.py`**
- 以 Findings + Impressions 文字去重：空白正規化後取 sha1 前 16 碼當 `text_id`。同一次掃描的各 reconstruction，以及文字完全相同的不同掃描，都只標註一次。
- 報告格式為 `FINDINGS:\n...\n\nIMPRESSION:\n...`；空的段落寫成 `(none)`。兩段都空的列會略過並計數。
- `split` 為 `train`、`validation`；同一段文字兩邊都有時為 `train,validation`。
- 對照 csv 欄位：`text_id, scan_id, VolumeName, split`，`scan_id` 是去掉 reconstruction 編號的名稱（`train_1_a_1.nii.gz` → `train_1_a`）。

**user prompt**：固定一行 `Exam: chest CT, non-contrast unless the report says otherwise.`，接著是報告全文。年齡、性別目前不放。

**`labels.jsonl` 每列**

| 欄位 | 意義 |
|---|---|
| `text_id`, `split` | 對應 `reports_ctrate.json` |
| `version` | `v1` 或 `v2`。沒有這個欄位的舊輸出視為 v1 |
| `answer` | 18 類。v1 每類有 `quotes`、`mentioned`、`category`、`detail`、`why`、`p`；v2 每類有 `quotes`、`why`、`status`、`detail` |
| `parse_ok` | JSON 可解析且 18 類齊全。續跑只認 `parse_ok` 為 true 的列，失敗的下次重跑 |
| `quotes_ok`, `quotes_bad` | 所有 quotes 是否都是報告原文的子字串（逐字比對）；`quotes_bad` 列出不合格的類別 |
| `rule_bad` | v1：違反「`mentioned=false` 時 quotes 必須為空且 category 為 `no`」的類別。v2：違反「`status` 為 `unmentioned` 時 quotes 必須為空，其他 status 時 quotes 不可為空」的類別 |
| `raw`, `usage`, `finish`, `sec` | 模型原始輸出、token 數、結束原因、秒數 |

`run_disease18.py` 裡的 `OFFICIAL` 是 key 與官方欄名的對照，順序與官方欄位相同。

## 4 級類別（v1）

| category | 意義 |
|---|---|
| `yes` | 明確寫出且符合定義 |
| `probably_yes` | 符合定義但有 hedge，或規則指定 |
| `probably_no` | 該結構有異常但低於定義門檻，或 unlikely / no definite |
| `no` | 明確否定、被 blanket normal 涵蓋，或報告完全沒提 |

- `mentioned`：報告有談到這個 finding（肯定、hedge、否定）、或有涵蓋它的 normal 句、或有推論線索時為 true。完全沒提時為 false，此時 category 一定是 `no`。用它區分「明確否定」與「沒提」。
- `p` 的參考範圍：`yes` 85–99、`probably_yes` 50–85、`probably_no` 10–45、`no` 且 mentioned 1–8、`no` 且沒提多數 2–20（依盛行率與報告脈絡）。

## 18 類定義摘要（v1）

| 中文病名 | key | 算陽性（`yes`） | `probably_no` 或不算 | detail |
|---|---|---|---|---|
| 醫療植入物／材料 | `medical_material` | 掃描範圍內任何人工材料：導管、port、節律器、胸骨鋼絲、支架、人工瓣膜、引流管、氣管內管、鼻胃管、手術夾、骨科內固定、骨水泥、乳房植入物 | 只寫手術未寫材料 → `probably_no`；體外物 → `no` | `types`（多選） |
| 動脈壁鈣化 | `arterial_wall_calcification` | 主動脈、弓部分支或其他非冠狀動脈的鈣化／鈣化斑塊 | 只有冠狀動脈鈣化 → `no`；明寫非鈣化斑塊 → `probably_no`；瓣膜、二尖瓣環鈣化 → `no` | `site`、`severity` |
| 心臟擴大 | `cardiomegaly` | 心臟增大、心胸比增加，含 mild / slightly | 正常上限、borderline → `probably_no`；單一腔室擴大 → `probably_yes` | `degree`、`extent` |
| 心包膜積液 | `pericardial_effusion` | 任何量的積液，含 minimal | 生理性液體、只有心包增厚 → `probably_no` | `amount`、`thickness_mm` |
| 冠狀動脈壁鈣化 | `coronary_artery_wall_calcification` | 冠狀動脈鈣化／鈣化斑塊 | 只有主動脈鈣化 → `no`；只有冠狀動脈支架或繞道 → `no` | `severity` |
| 食道裂孔疝氣 | `hiatal_hernia` | 任何大小與型態 | 食道擴張或壁增厚、其他橫膈疝氣 → `no` | `size`、`type` |
| 淋巴結腫大 | `lymphadenopathy` | 報告稱 lymphadenopathy／病理性／enlarged，或短徑 ≥ 10 mm | 可見但未達病理大小、< 10 mm、未腫大的鈣化淋巴結 → `probably_no` | `short_axis_mm`、`sites`（多選） |
| 肺氣腫 | `emphysema` | 任何型態與範圍的肺氣腫、emphysematous changes | 單獨的 bulla／bleb／air cyst → `probably_no`；皮下、縱膈氣腫 → `no` | `type`、`side` |
| 肺塌陷（肺不張） | `atelectasis` | 任何型態：線狀、板狀、亞段、壓迫性、肺葉塌陷 | 依賴性密度、通氣不良未稱 atelectasis → `probably_no` | `type`、`side` |
| 肺結節 | `lung_nodule` | 任何大小的結節，含 millimetric、毛玻璃結節、鈣化結節／肉芽腫、mass | nodular consolidation／infiltration → `probably_no`；小葉中心結節、tree-in-bud → `probably_yes` | `largest_mm`、`calcified`、`side` |
| 肺部陰影 | `lung_opacity` | 毛玻璃、infiltration、density increase、crazy paving、consolidation（實質化同時算陰影） | 結節／腫塊、肺塌陷、線狀或後遺症密度、馬賽克、單獨的中隔增厚不算；毛玻璃結節 → `probably_no` | `pattern`、`side` |
| 肺纖維化後遺症 | `pulmonary_fibrotic_sequela` | sequela changes、fibrotic band、pleuroparenchymal sequela、疤痕，以及間質纖維化、蜂窩肺 | 單獨的肋膜增厚或鈣化 → `no`；單獨的鈣化肉芽腫 → `probably_no` | `type`、`side` |
| 肋膜積液 | `pleural_effusion` | 任何量的積液，含 minimal、包裹性、膿胸、血胸 | 只有肋膜增厚或鈣化 → `probably_no` | `side`、`amount`、`thickness_mm` |
| 馬賽克衰減型態 | `mosaic_attenuation_pattern` | mosaic attenuation／perfusion | 只寫 air trapping → `probably_yes` | `side` |
| 支氣管周圍增厚 | `peribronchial_thickening` | peribronchial thickening／cuffing、支氣管壁增厚 | — | `side` |
| 肺實質化 | `consolidation` | 出現 consolidation 字眼，含 nodular consolidation | 只有毛玻璃、infiltration、density increase → `probably_no` | `side` |
| 支氣管擴張 | `bronchiectasis` | 任何型態，含 traction、bronchiolectasis | — | `type`、`side` |
| 小葉間隔增厚 | `interlobular_septal_thickening` | interlobular septal thickening、septal thickening、crazy paving | 只寫 interstitial thickening → `probably_yes`；只有 reticular densities → `probably_no` | `side` |

線狀與帶狀密度的固定判法：

| 報告寫法 | 肺塌陷 | 肺纖維化後遺症 |
|---|---|---|
| 稱 atelectasis（linear atelectasis） | `yes` | `no` |
| 稱 sequela／fibrotic／scar | `no` | `yes` |
| 兩者都稱（fibroatelectatic、sequela of atelectasis） | `yes` | `yes` |
| 沒有修飾詞（linear densities） | `probably_no` | `probably_yes` |

Atherosclerosis 的固定判法：

| 報告寫法 | 動脈壁鈣化 | 冠狀動脈壁鈣化 |
|---|---|---|
| 指名部位且有鈣化字眼 | 該部位 `yes` | 該部位 `yes` |
| 指名部位、只寫 atherosclerosis／atheroma plaques | 該部位 `probably_yes` | 該部位 `probably_yes` |
| 未寫部位、有鈣化字眼（vascular calcifications） | `yes` | `no`（mentioned=false） |
| 未寫部位、只寫 atherosclerotic changes | `probably_yes` | `no`（mentioned=false） |

## 待確認的邊界判定（v1）

官方標籤是分類器從報告推出的 0/1，沒有公開逐類的判定規則，以下都是我選的預設值。pilot 後可以用官方標籤逐類比對不一致的案例，再決定要不要改。

**整體規則**

1. hedge 對應：consistent / compatible with = `yes`；likely / suspicious / suggestive / probable 與 possible / cannot be excluded / questionable / versus / 句尾問號，都是 `probably_yes`；unlikely / no definite = `probably_no`。替代方案：possible 類降為 `probably_no`。
2. Findings 與 Impression 真正互相矛盾時判 `probably_yes`。替代方案：以 Impression 為準。
3. `mentioned` 的範圍：只有點名該 finding 或有涵蓋它的 blanket normal 才算 true。"Trachea and main bronchi are open"、"Mediastinal main vascular structures are of normal calibre"、"Thoracic oesophagus calibre is normal" 不算涵蓋支氣管擴張、血管鈣化、食道裂孔疝氣。替代方案：只要提到所在結構就算 true。
4. "No mass or infiltrative lesion in both lungs" 只涵蓋肺結節、肺部陰影、肺實質化。替代方案：不涵蓋肺結節（mass 不等於 nodule）。因為沒提也是 `no`，這條只影響 `mentioned`。
5. 固定的 exam 說明行寫「non-contrast unless the report says otherwise」。替代方案：把 `Technique_EN` 放進 user prompt。

**個別類別**

6. 肺部陰影與肺實質化：consolidation 同時算肺部陰影 `yes`，`pattern=consolidation_only` 可事後改判。替代方案：只有 consolidation 時肺部陰影判 `no`。
7. 只寫 infiltration／density increase 時，肺實質化判 `probably_no`。替代方案：pneumonic infiltration 判 `probably_yes`。
8. 毛玻璃結節只算肺結節，肺部陰影判 `probably_no`。替代方案：兩者都 `yes`。
9. 鈣化結節／鈣化肉芽腫算肺結節 `yes`（`calcified=yes` 可事後排除）。替代方案：判 `probably_no`。
10. mass 算肺結節 `yes`。替代方案：`probably_yes`，或加 detail 欄位區分。
11. 小葉中心結節、tree-in-bud：肺結節 `probably_yes`、肺部陰影 `yes`。替代方案：肺結節 `yes` 或 `probably_no`。
12. 淋巴結：短徑門檻 10 mm；只給一個徑時當短徑；未腫大的鈣化淋巴結 `probably_no`。替代方案：報告有列出淋巴結大小就算陽性。
13. 未寫部位的 atherosclerosis 只歸動脈壁鈣化，冠狀動脈維持 `no`。替代方案：兩類都 `probably_yes`。
14. 指名部位但沒有鈣化字眼（atheroma plaques in the aorta）判 `probably_yes`。替代方案：`yes`。
15. 瓣膜與二尖瓣環鈣化不算動脈壁鈣化。替代方案：算 `probably_no`。
16. 沒有修飾詞的 linear／band densities：肺纖維化後遺症 `probably_yes`、肺塌陷 `probably_no`。替代方案：反過來，或兩者都 `probably_yes`。
17. 間質纖維化、蜂窩肺、UIP 算肺纖維化後遺症 `yes`（`type=interstitial_fibrosis` 可事後排除）。替代方案：只算 sequela 字眼。
18. 稱為 sequela 的鈣化肉芽腫，肺纖維化後遺症判 `probably_no`。替代方案：`yes`。
19. 醫療材料：只寫手術未寫材料判 `probably_no`；但 sternotomy、CABG、換瓣、EVAR、節律器植入、脊椎固定、骨水泥這類必留材料的手術判 `probably_yes`。腹部範圍的材料（膽道支架、膽囊切除夾）也算。替代方案：只算胸部；或所有手術史都算。
20. 心臟擴大：mild／slightly increased 算 `yes`；borderline、正常上限 `probably_no`；單一腔室擴大 `probably_yes`。替代方案：單一腔室擴大算 `yes` 或 `probably_no`。
21. 心包膜積液、肋膜積液：minimal／trace 算 `yes`（與 Merlin 的 trace ascites 判 `probably_no` 不同，理由是貼近官方「有寫就算」）；生理性液體、只有增厚 `probably_no`。替代方案：minimal 判 `probably_no`，`amount` 欄位已保留可事後切。
22. 肺氣腫：單獨的 bulla／bleb／air cyst 判 `probably_no`。替代方案：`yes`。
23. 肺塌陷：依賴性密度、hypoventilation、ventilation difference 未稱 atelectasis 判 `probably_no`。替代方案：`probably_yes`。
24. 馬賽克：只寫 air trapping 判 `probably_yes`。替代方案：`yes` 或 `probably_no`。
25. 支氣管周圍增厚：bronchial wall thickening 算 `yes`。替代方案：只算 peribronchial 字眼。
26. 小葉間隔增厚：只寫 interstitial thickening 判 `probably_yes`；只有 reticular densities 判 `probably_no`。
27. 食道裂孔疝氣以外的橫膈疝氣（Bochdalek、Morgagni）判 `no`。

**尚未做的事**

- quotes 檢查是逐字比對，沒有容忍空白或大小寫差異；pilot 時看 `quotes_bad` 的比例再決定要不要放寬。
- prompt 約 3.3k tokens、輸出估計約 2k tokens，vLLM 的 `--max-model-len` 與 `--max-tokens` 要在 pilot 時確認，`finish` 不是 `stop` 表示被截斷。
