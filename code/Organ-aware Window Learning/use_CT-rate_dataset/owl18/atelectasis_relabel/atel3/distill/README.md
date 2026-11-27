# 蒸餾實驗（已中止，2026-11-19）

**薄切，不符合 5 mm 要求，僅供參考。** 使用者要求所有實驗都在模擬 5 mm 輸入上進行；肺塌陷先前的 v6、R3、肺葉特徵、3D CNN 都是薄切或 3 mm，所以本資料夾的實驗在中途停止，結果沒有完成評估。

- 實驗 A（head 蒸餾，CPU）：跑到 A1 外層 fold 0–2 的參數網格（`work/grid_A1_f*.csv`）時停止，沒有任何最終指標。
- 實驗 B（3D CNN 蒸餾，GPU）：沒有開始訓練。複製到 Spark 的 b3d 部分檔案已刪除。
- 實驗 C（纖維化 MIL 分數加進堆疊，CPU）：模型已擬合（`models/fibmil_C.pkl`、`work/scores_C.csv`），bootstrap 評估算到 OOF 的 S1b／肺葉性時停止，沒有輸出指標表。
  - `tables/C_checks.json` 的檢查仍有效：纖維化 MIL `runs/full_c1` 是 OOF，fold 和 split.csv 完全一致，dev 用全量模型；train 21,166／21,484、dev 2,357／2,384 有分數。
- 程式：`src/distill_A.py`、`src/distill_C.py`。
