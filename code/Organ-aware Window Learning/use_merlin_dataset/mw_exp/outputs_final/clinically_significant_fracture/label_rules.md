# 臨床顯著骨折（clinically significant fracture）標籤規則

- 性質：骨折的**次要指標**（LABEL_DECISIONS_PENDING.md #10 建議並列），**不改骨折主標籤**。使用者已授權照建議執行（2026-12-03）。
- 來源規則：`outputs_fracture/analysis_old/analyze.py` 第 285 行附近的 `d["cs"]`（report.md §7 的「臨床顯著」列）。本檔忠實保留，不自行改規則內容。
- 程式：`scripts/cs_fracture_labels.py`（sha256 見文末）。
- 輸入只有 Qwen 骨折標籤（`labels_disease14` jsonl 的 `answer.fracture`：category、quotes、detail.acute、detail.sites、detail.vertebral_compression）。**不讀報告全文**（規則用不到）、不讀任何模型分數、`fracture_features_*.csv`、`mask_fov_stats`、影像衍生欄位。
- split 安全：每行先以 regex 取 study_id 與 split，不在 `--splits` 就不 json 解碼；`test` 需 `--allow-test`，否則程式拒絕（已驗證）。本次只產生 train／val。

## 規則

1. 原標籤 P = yes／probably_yes（原骨折陽性）；N = no／probably_no／not_mentioned；其餘（unclear）→ NaN。
2. `grp`：N → neg；P 依 `detail.acute`：yes／mixed → acute；no → old；not_stated／其他 → not_stated。
3. `q` = quotes 以 " || " 串接後轉小寫。
4. `ms_kw` = q 含子字串 `moderate|severe|marked|significant|burst|retropuls|plana|>\s?(40|50)`（不加單字邊界，與舊程式相同）。
5. `comp_yes` = `detail.vertebral_compression == "yes"`；`site_hip_femur` = `"hip_femur"` 在 `detail.sites`。
6. `q_hardware` = q 含 `fixation|\borif\b|screws?\b|\brods?\b|\bplate\b|hardware|(?<!ef)fusion|arthroplast|prosthe|intramedullary|\bnail|instrumentation|laminectomy`（舊程式 SUB["hardware"] 之 quotes 版）。
7. **陽性 y_cs = 1** ＝ (grp == acute) ∪ (P ∧ comp_yes ∧ ms_kw) ∪ (P ∧ site_hip_femur ∧ ¬q_hardware)。
8. **陰性 y_cs = 0** ＝ 原標籤 N。
9. **排除（NaN）**：原標籤 P 但不符合任何一條（陳舊／未註明且非中重度壓迫、非髖股骨），以及 unclear。對應舊分析 defs「臨床顯著 vs 陰性」(`T[(y==0)|cs]`)。

## 歧義與處理

- 舊分析表先以 `s_bone_ens` 與 `Age` 非空過濾（約 2 例差異：本版 train 陽性 510，舊報告 508）。這是模型分數／metadata 相依的過濾，本腳本不得使用，故不重現；改保留所有 category 屬 P／N 的病例。
- `ms_kw` 套在**整串 quotes**，不限於椎體句，且用子字串比對（"significant" 會命中 "no significant…"、"insignificant"）。保留不改，這是已知的過寬。
- `q_hardware` 舊程式有兩種：quotes 版（`q_hardware`，d["cs"] 實際使用）與報告全文版（`r_hardware`）；沿用 quotes 版，因此不需報告文字。
- `detail.acute` 在原陰性病例也有值（多為 no），一律以 neg 優先，不影響陽性。
- 陰性包含「原陰性但報告寫了陳舊骨折／壓迫變形」的疑漏標病例（舊分析 neg_frx_mention），保持陰性（與其他拆分標籤一致，未清）。

## 數量（train／val）

見回報與 `check_cs_fracture.csv`。腳本輸出：train 15,309 例：陽性 510（acute 346、中重度壓迫 164、髖股骨非術後 53，三者有重疊）、陰性 13,382、排除 1,165 + unclear 252；val 5,055 例：陽性 157（113／43／30）、陰性 4,405、排除 399 + unclear 94。

## 鎖定

- 腳本 sha256：`4a9a598ff73857aba5755b42e18bb8b3b728d50d779121cfd246123ec84e1b89`
- 規則在任何 test 使用前鎖定。

## 5 mm S5 AUROC（CPU；oof5 同一組 5 折、C=0.01、balanced LR、fracture 母 head；95% CI 分層 bootstrap 2000 次 seed 0）

| | 陽性／已標註 | 臨床顯著 head | 合併版 head（同一批新標籤） | 合併版骨折（原標籤，參考） |
|---|---|---|---|---|
| train OOF | 510／13,892 | .840 (.820–.858) | .802 (.781–.823) | .766 (.753–.779)，1,675／15,057 |
| val | 157／4,562 | .782 (.740–.825) | .771 (.727–.816) | .728 (.704–.751)，556／4,961 |

輸出（taipei1 `$M5/oof5_split/`）：`labels/labels_cs_fracture_trval.csv`、`check_cs_fracture.csv`、`scores_cs_fracture_trval.csv`、`code/s5b_cs.py`。
