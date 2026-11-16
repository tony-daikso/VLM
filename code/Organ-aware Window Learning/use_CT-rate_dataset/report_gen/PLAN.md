# CT-RATE 胸部報告生成：Merlin report_gen 移植方案（RADAR 特徵先行）

更新：2026-11-13｜狀態：資料準備與方法一草稿完成；方法四程式已複製並初步修改，**沒有跑任何 GPU 訓練、沒有啟動 vLLM**｜test_locked 未讀

先用現成的 RADAR 特徵（`organ_emb [25692, 36, 256]` + `whole_emb`）把 Merlin 的整條流程接起來；OWL 特徵抽完後，只換 `pack_*.py` 與 `--in-dim`，其餘不變，直接比較。

## 0. 切分與鍵

| 項目 | 內容 |
|---|---|
| 病例鍵 | volume（例如 `train_1_a_1`），與 owl18 `split.csv`、`labels_disease18.csv`、RADAR probe 分數檔一致；報告鍵 text_id 只用來接 v6 標籤 |
| 切分 | owl18 `split.csv`：train 21,484 volume（5-fold，依病人）／dev 2,384（＝Merlin 的 val）／test_locked 1,552（官方 valid，鎖住）／exclude 272（丟掉） |
| 方法四 jsonl 的 split | dev 寫成 `"val"`，Merlin 的 train.py／infer.py 的 train-only／val-only 防呆可以原樣沿用 |
| 開發子集 | `dev600_ids.txt`：dev 每位病人取 1 例後隨機 600 例（seed 20261113），對應 Merlin 的 val600 |

## 1. OOF／校正分數

- Merlin：`oof/assemble_scores.py`（train 5-fold OOF＋val 全 train 模型）→ `calibrate.py`（只用 train OOF 做 Platt）→ `scores_trval_prob.csv`（study_id、split、14 欄）。
- CT-RATE 現在可用：CT-rate `/media/daikso/Tony/CT-rate/owl18/radar_probe/organ_gate/oof_scores.csv`（volume、fold、18 欄，train 21,484）與 `dev_scores.csv`（volume、18 欄，dev 2,384）。已複製到 Spark `src/radar_organ_gate_{oof,dev}_scores.csv`。這是線性 probe 的 sigmoid 輸出，沒有校正。
- **正式用的分數**：A6000 另一位 agent 正在做的更強 RADAR 分類器與 Platt 機率（`~/Desktop/Tony/VLM/ctrate_owl18/radar_models/`）。這裡不重做。`build_jsonl_ctrate.py --scores` 吃任何「volume＋18 欄」的 csv，只要 train 是 OOF、dev 是全 train 模型即可，直接換檔。
- 門檻（t_neg／t_pos／t_f1）只依名次決定，Platt 校正不改變決策；但 prompt 裡顯示的數字會變，所以方法四的 jsonl 與 cue 檔要在正式分數出來後重建。
- 鍵：分數檔 `volume` ＝ jsonl `case_id` ＝ RADAR 特徵 `<volume>.npz`。

## 2. 訓練目標（targets）

**Merlin 的作法**：報告依器官分段，先用規則抽句，抽不到的再用 Qwen 的 quotes 定位；清理比較用語、se/im、沒有測量依據的尺寸、錯字（v1–v3）。

**CT-RATE 實際資料（train 不重複報告 20,466 份，`results/prep/bank_stats.md`）**：
- 報告是土耳其文機器翻譯成英文；**沒有器官標題**，只是固定順序的流水句（氣道 → 縱膈與心臟 → 淋巴結 → 肺實質 → 上腹部 → 骨骼）。Findings 中位數 188 字、15 句；Impression 中位數 28 字（14 份空白）。官方 csv 只有英文版欄位（`Findings_EN`、`Impressions_EN`、`ClinicalInformation_EN`、`Technique_EN`）。
- v6 的 quotes 可以直接當每類句庫：quote 定位回報告句子的成功率很高（每類只有 0–4.6% 的陽性報告找不到對應句，合計 0.7%）。
- Findings 的句子中，被 18 類任一類引用的平均只有 44%；其餘是正常描述（氣管通暢、食道、腎上腺、骨骼等）。
- 陽性只出現在 Impression、Findings 沒寫的只有 2.3%（纖維化後遺症最高 5.7%）→ **目標只用 Findings**，Impression 不進生成目標。
- 陰性寫法：心臟肥大、心包膜積液、淋巴結腫大、肋膜積液、肺結節、肺浸潤、實質化的明寫陰性率是 0.60–0.96，而且高度範本化（陰性範本句比例 0.69–0.96）；其餘 11 類明寫陰性率 < 0.2（例如醫療器材 0.001、食道裂孔疝氣 0.001、肺氣腫 0.16），通常不寫。一句同時否定多類很常見，例如「Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion…」一句就否定 10 類。
- 陽性寫法很分散：top-10 句子只佔陽性引句的 1.5%（實質化）到 57%（食道裂孔疝氣）；陽性句中位數 7–26 字。
- 共用同一份報告文字的 train volume：1,188 / 21,484（範本報告；176 份文字被多位病人使用）。

**建議**：不重做 Merlin 的 targets v1–v3 清理。目標＝**整段 Findings 原句，依報告順序一行一句**，每行標出引用該句的類別（`[lung_nodule,lung_opacity] …`），沒被任何類引用的句子標 `[other]`（`--target-mode findings_full`，預設）。理由：v6 反抽本來就讀整份報告，只保留 18 類句子會讓「absent」變成「unmentioned」，評估定義也會跟著變；而且 BLEU／BERTScore 要和原 Findings 比。比較用語先保留（`--drop-comparison` 可選）；Merlin 的「拿掉比較用語」是因為模型看不到前次影像，CT-RATE 這類句子不多，先不處理。
**目標長度**：dev 平均 212 字（最長 675），train 最長 1,095 字；加上 tag 約 400 token，prompt 約 290 token（含 32 個影像 token）。建議 `--max-len 1280`（Merlin 用 1024），推論 `--max-new-tokens 640`。

## 3. 方法一（樣板句）

產出：`method1/m1_templates.py`（全部自動，只用 train 句子與 train OOF）。

| 元件 | Merlin | CT-RATE 作法 |
|---|---|---|
| 陽性句 | 每類最常見、無側別／分級的醫師句 | 同：只被該類以 present／probable 引用、沒有數字／比較用語／側別或肺葉字的最常見 Findings 句；使用 < 20 次就用通用句（淋巴結腫大、肺浸潤、肋膜積液、實質化、小葉間隔增厚 5 類目前是通用句） |
| 陰性句 | 依器官分組的聯合句 | 沒有器官分段，改成**貪婪覆蓋**：214 種只當陰性用的句子，各帶「否定哪些類」（≥20% 的引用）；組裝時挑整組否定類都是陰性、又覆蓋最多尚未處理的陰性類的句子 |
| 陰性不寫（silent） | 明寫陰性率 < 0.2 的類別 | 同規則，11 類 silent：醫療器材、動脈壁鈣化、冠狀動脈鈣化、食道裂孔疝氣、肺氣腫、肺塌陷、纖維化後遺症、馬賽克衰減、支氣管周圍增厚、支氣管擴張、小葉間隔增厚 |
| 句子順序 | 器官順序 | 每句在 train Findings 的平均相對位置 |
| 門檻 | 1A 雙門檻（敏感度／特異度 ≥ .95）、1B t_f1 | 同，暫定用 organ_gate OOF（`thresholds_provisional.csv`）；正式分數出來後重跑（只要幾秒） |
| 量測值 | AAA 直徑、脾長 | 暫無（RADAR 有 `organ_voxels`，例如心臟體積，之後可加進心臟肥大的陽性句或方法四的 prompt） |
| 填充句（可選） | — | 12 種 18 類都不引用的高頻正常句（氣管通暢、腎上腺正常、椎體高度保持…），`text_filler` 欄位；只影響文字相似度，不影響疾病指標 |

已產生（Spark `out/method1/`）：`oracle_dev.jsonl`（dev 2,384 例用 v6 真值套樣板，平均 63 字、7.1 句；原 Findings 196 字）、`m1B_dev_organgate.jsonl`（暫定 t_f1 的分類器決策）、`samples_dev.md`（8 例對照）。**沒有跑 Qwen 評估。**
分類器單獨（organ_gate、t_f1，不經 Qwen）dev macro F1 **0.561**，這是 1B 與方法四疾病有無的參考線（Merlin 的對應值是 0.663）。

## 4. 方法四

### 4.1 可原樣沿用與要改的地方（`method4/`，已複製；Merlin 原檔沒動）

| 檔案 | 狀態 | 改動 |
|---|---|---|
| `m4_common.py` | 已改 | 18 類 `DISEASES`／`ZH`／`NAME`（prompt 名稱）、`RENDER_ORDER`（報告平均位置）、胸部 `SYSTEM`、`OTHER_TAG`、`parse_output_text()`（輸出整段文字含 `[other]` 句）、`LR_PAIRS = []`（RADAR 左右合併成一個 token，左右翻轉不支援）、`RES_GROUPS` 改成 RADAR 器官分組（未測）、`MEAS_NAMES = []`。cue／gt_dropout／flip 函式原樣可用（已驗證 18 類 cue 行可解析重組）。逐單元／分級／屬性行（A+ 系列）標成 Merlin 專用 |
| `m4_model.py` | 原樣 | `ImageAdapter(in_dim=…)` 本來就有參數；Perceiver（32 latent、2 層）、type embedding、null token、缺失遮罩全部沿用 |
| `m4_data.py` | 原樣 | npz 讀取 `tok`／`mask` 相同；`chatml`、collate、cue 改寫都不用改 |
| `train.py` | 已改 | 新增 `--in-dim`（預設 256）、`--meta` 改為必填（影像組）；其餘相同 |
| `infer.py` | 已改 | `in_dim` 由 manifest 讀；輸出多 `text` 欄；`--max-new-tokens` 預設 640 |
| `build_cue_gt.py` | 已重寫 | 標籤改讀 `labels_disease18.csv`（train volume，uncertain＝null），門檻讀方法一的 `thresholds_provisional.csv`；暫定版已產生（Spark `out/m4_cue_organgate_provisional/`） |
| `pack_radar.py` | 新寫，未跑 | h5 → 每個 volume 一個 npz：token 0＝whole，之後是 train 出現率 ≥5% 的 26 個器官，共 **27 token × 256**；`mask`＝`organ_present`（並排除全 0 向量）；`token_meta.csv`（group radar_whole／radar_organ）；只打包 train＋dev。丟掉的 10 個器官出現率：pulmonary_artery、face、urinary_bladder 0%，brain、femur、gluteus、hip、iliac_artery、iliac_vena、sacrum 都 < 1.2% |
| `build_jsonl_ctrate.py` | 新寫，50 例乾跑通過 | 取代 Merlin `build_jsonl.py`：prompt＝「Chest CT.」＋年齡性別（split.csv）＋`<image>`＋18 類分類器行＋指令；目標見第 2 節 |
| Merlin `pack_features.py`、`build_unit_labels.py`、`fill14*.py`、`improve/`、`pillar_arm/` | 不搬 | 都綁 Merlin 的 OWL 單元或 14 類屬性 |

- **token 順序與缺失**：固定順序（whole、26 器官，依 h5 的 organ 順序），type embedding 用器官名稱，缺失器官 mask=False，Perceiver 的 null token 避免整列被遮掉（每例中位數 26 個器官存在，最少 1 個）。27 個 token 比 32 個 latent 還少，但為了之後直接換 OWL token（數量多很多）仍保留 Perceiver。
- **換 OWL 特徵時**：寫 `pack_owl_ctrate.py` 產生同格式的 npz＋token_meta，訓練加 `--in-dim <OWL 維度>`，其餘不變。

### 4.2 各組對應與時間估計（依 Merlin A6000 實測換算：每 micro-step 約 1.7 s／4 例；CT-RATE 例數 ×1.4、序列 ×1.1）

| 組 | 內容 | 訓練 | val 推論 |
|---|---|---|---|
| Stage 1（U 組共用） | 只訓 adapter，1 epoch | 約 2.8 h | — |
| **U-gt（建議基準）** | RADAR 32 token＋cue（gt＋dropout 0.3），LoRA 2 epoch | 約 7.4 h | dev600 約 15 min；全 dev 約 1 h |
| T-gt | 只用文字，同上 | 約 6.8 h | 同上 |
| U-oof／T-oof | cue 用 OOF | 各約 7.4／6.8 h | 同上 |
| U-nocue | 不給 cue | 約 7.4 h | 同上 |
| 錯誤提示測試、oracle、s80／s90 | 只改推論 | 0 | 各 15 min（dev600） |

- 記憶體：Merlin Stage 1 實測 24.7 GB（micro-batch 4）；序列變長後預估約 26–28 GB → A6000（48 GB）可以；24 GB 的 4090 要改 micro-batch 2 × accumulation 8。Spark 依 Merlin 的經驗不訓練（共享記憶體，曾 OOM），3080 太小。
- **建議先跑 U-gt＋其對照 T-gt**：Merlin 已經顯示 gt＋dropout 優於 OOF（macro F1 +0.08～0.11），OOF 組不必重測；這條線的目的是比較影像特徵，所以基準要有影像 token（U-gt），而 T-gt 是判斷 RADAR token 有沒有貢獻的必要對照（Merlin 上 U 與 T 沒有差別）。順序：pack_radar（數分鐘 CPU）→ Stage 1（2.8 h）→ U-gt（7.4 h）→ T-gt（6.8 h），合計約 17 h GPU；想先看方向可兩組先各跑 1 epoch（共約 9.9 h）。正式前可用 Qwen3-1.7B 跑 1/10 資料約 15 分鐘檢查流程。

## 5. 評估

- **反抽**：沿用 disease18 的 `run_disease18.py`（`--version v2` 的 schema＋`--prompt prompt_CT-rate_v6.md`，guided JSON、temperature 0、thinking 關閉、max_tokens 6000），user 訊息＝`EXAM_LINE` ＋ `# Report` ＋ `FINDINGS:\n<生成文字>\n\nIMPRESSION:\n(none)`。參考標籤＝`full_v6_merged.jsonl`（整份報告，Findings＋Impression）。
- **要寫的腳本**：`eval/evaluate_ctrate.py`，以 Merlin `eval/evaluate.py` 為底，改：① import `run_disease18`（取代 `run_disease14`）並帶 v6 prompt；② 二元化：present／probable＝1，absent／unmentioned＝0，uncertain 排除（主要定義）；另報「只算 absent 為陰性」的 B 定義；③ 關鍵錯誤率＝參考陽性 → 生成 absent；漏寫＝參考陽性 → 生成 unmentioned；④ 屬性改成 v6 detail：側別、肺葉集合、結節最大徑（±2 mm）、積液量級、肺氣腫／支氣管擴張類型、淋巴結部位與短徑、醫療器材類型；⑤ 文字指標的參考改成原 Findings；⑥ 快取 key 加入 prompt md5（v6）；⑦ test_locked 照舊需要 `--allow-test`。錯誤提示測試（`--cue-log`）與 BLEU／ROUGE-L／BERTScore（roberta-large 第 17 層，A6000 CPU）照搬。
- **先做的 sanity**：dev 原 Findings（Impression 設成 none）反抽 → 與參考標籤比對，量出「只寫 Findings」的上限（預估約 97–98%，因為只有 2.3% 的陽性只在 Impression）；再加上 oracle 樣板與 1B 樣板，三者都不用 GPU。
- **時間**：dev600 每個系統 A6000 約 54 分鐘／Spark 約 1.8 小時（以 5.4／11 秒每份估）；全 dev 2,384 例 3.6 h／7.3 h。樣板類文字重複多，快取可省很多。BERTScore 2,384 對 CPU 約 1 小時。
- Merlin 其他指標：關鍵錯誤率、漏寫率、屬性正確率、BLEU／ROUGE-L／BERTScore、錯誤提示測試都照做；官方 CT-RATE RadBERT 標註器的 F1 可另外補一欄，方便和文獻比（可選）。

## 6. 產出位置

| 位置 | 內容 |
|---|---|
| 本機 `report_gen/`（程式） | `prep/{rg_common,build_targets,extra_stats}.py`、`method1/m1_templates.py`、`method4/*.py`、本文件 |
| 本機 `report_gen/results/`（小檔） | `prep/bank_stats.{md,json}`、`bank_top_sentences.csv`、`impression_only_stats.txt`、`dev600_ids.txt`；`method1/m1_bank.{md,json}`、`thresholds_provisional.csv`、`samples_dev.md` |
| Spark `~/Desktop/Tony/VLM/ctrate_report_gen/` | `src/`（v6 合併檔、split、標籤、organ_gate 分數；報告 json 為 symlink）、`code/`、`out/targets_{train,dev}.jsonl`（136 MB／16 MB）、`out/LOCKED_targets_test_locked.jsonl`（鎖住，只是存檔，任何統計都沒讀）、`out/sent_index_train.jsonl`、`out/method1/`、`out/m4_cue_organgate_provisional/`、`out/m4_dryrun_limit50/` |

## 7. 需要使用者決定的事（附建議預設）

1. **訓練用哪台 GPU、何時開始**：建議等 A6000 上 RADAR 分類器的 agent 結束後，在 A6000 依序跑（約 17 h）；若想早點開始，可租 4090（micro-batch 2）。
2. **cue 分數來源**：建議等 A6000 agent 的正式 Platt 機率出來再建 jsonl 與 cue 檔（organ_gate 版只用於乾跑）。
3. **目標範圍**：建議整段 Findings（含 `[other]` 句）；另一個選擇是只保留 18 類句子（Merlin 式，較短、訓練快約 40%，但評估定義會偏）。
4. **評估子集**：建議開發用 dev600、最終用全 dev。
