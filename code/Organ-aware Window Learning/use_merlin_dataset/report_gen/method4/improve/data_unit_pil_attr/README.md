# data_unit_pil_attr：arm `T_unit_gt_pil_attr`＝A+（T_unit_gt_pil）＋「要寫的屬性」行

2026-11-12，agent N。產生程式：VLM repo `report_gen/method4/improve/build_attr_data.py`（建置與 `--check`），
共用函式在 `method4/m4_common.py`（ATTR_*）、訓練時重抽在 `method4/m4_data.py`（UnitCueGT.attr_line）。
檔案含病例 id 與報告句，只放 A6000，不進 git。test 沒有讀取；val 的 targets 從未開啟。

- `train.jsonl`：A+ 的列，加 `attr_state`（13 個開關：目標句陽性的疾病 1／0＝目標句有寫／沒寫；其他疾病 null）與一行屬性行（固定 seed 抽一次）。
- `val.jsonl`、`../data/val600_unit_pil_attr.jsonl`：A+ 的列，加 13 項全開的屬性行。
- `unit_cue_pil_attr.json`：A+ 的 cue 檔＋`attr_patterns`（每個疾病在 train 陽性病例中的開關聯合分布）。訓練時每次讀取都重抽非陽性疾病的開關。
- `attr_checks.json`：檢查結果（只有彙總數字）。`build_stats_attr.json`：每個開關在 train 陽性病例的開啟率。
- 去掉屬性行與 `attr_state` 後，每一列和 A+ 的列逐位元組相同（train 15,306、val 5,055、val600 600）。
