# 肺塌陷新標籤 v7_atel（只改肺塌陷一類）

日期：2026-11-18｜規則由使用者核准。只用報告文字欄位，可以原封套到 test。test_locked 與官方 valid 的檔案都沒有開啟（標籤檔只讀 train/dev 列，其他列用 skiprows 跳過、不解析）。

## 規則

適用條件：v6 肺塌陷標籤＝0，且 status＝unmentioned，且肋膜積液標籤＝1。

| 積液量（v6 LLM 從報告抽出的 pleural_effusion detail.amount） | 新肺塌陷標籤 | 新 status |
|---|---|---|
| moderate、large | 1（陽性） | `present_pe_rule` |
| minimal、small、not_stated | NaN（uncertain：訓練遮掉、評分排除） | `uncertain_pe_rule` |

- status＝absent 的病例（明確否認或整體正常句）維持 0，不動。
- 其他 17 類標籤、status 完全不動（程式內有 assert 檢查）。
- 積液量來源：`atelectasis_analysis/work/master.pkl` 的 `pe_amount`（解析自 `disease18/full_v6/full_v6_merged.jsonl`），和 `opt6_aux_traindev.csv` 的 `pe_amount` 在 1,031 個候選例上 0 筆不一致。

## 變動例數

| | train | dev |
|---|---|---|
| 候選（陰性＋unmentioned＋有積液） | 915 | 116 |
| → 改陽性（中量 97＋大量 57；dev 中量 11＋大量 3） | **154** | **14** |
| → 改 uncertain（未寫量 306＋極少量 269＋少量 186；dev 42＋28＋32） | **761** | **102** |
| absent＋有積液，維持陰性 | 20 | 1 |
| 肺塌陷 陽性／陰性／NaN：v6 | 6,013／15,256／215 | 663／1,694／27 |
| 肺塌陷 陽性／陰性／NaN：v7 | 6,167／14,341／976 | 677／1,578／129 |

## 檔案

- `labels_disease18_v7_atel.csv`：18 類二元標籤（train/dev 列，欄位和 `labels_disease18.csv` 相同，只有 atelectasis 欄改變）。
- `labels_disease18_status_v7_atel.csv`：status（atelectasis 欄多兩個值 `present_pe_rule`、`uncertain_pe_rule`）。
- `changes_v7_atel.csv`：1,031 個候選例逐例的 v6／v7 標籤、status、積液量。
- `counts_v7_atel.json`：上表數字。
- 產生程式：`../src/build_labels.py`。
