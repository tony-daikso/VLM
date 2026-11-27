# U4 OWL probe heads（E0 / E2 / E3_late，__sel__stdunit，18 類）— 2026-11-19

## 程式
- src/owl_probe.py：原 owl_probe.py（A6000 備份 = CT-rate owl18/owl_probe/owl_probe.py，cmp 相同）只改路徑參數：
  --matrix / --emb-dir / --out-dir / --split / --labels / --root / --config-dir / --fixed-hp-from。邏輯、fold、grid、seed、OOF→refit→dev 全不變。原檔留存 src/owl_probe_orig.py。
- src/run_u4.sh：每 mode 跑 E0/E2/E3_late × {mean,max} std=unit，再 select-agg --std unit，再 verify（重載權重重算）。
  mode v6 = 原 lr×wd×epoch grid、v6 標籤；v61 = v6.1 標籤、HP 固定為原 v6 選擇（= opt6/v6/retrain_v61.py）；v61own = v6.1 標籤、HP 用同次 v6 結果。
- src/pipeline5mm.sh：Mac relay 執行；CT-rate 組 matrix → 串流到 Spark → run_u4.sh → 結果拷回 out5mm/。
- src/compare_u4.py：與原輸出逐列比對。

## 輸出格式（同原版，下游 opt6 / fib3 / stack 讀 oof_scores.csv + dev_scores.csv）
<out>/<mode>/runs/<exp>__{mean,max,sel}__stdunit/
- oof_scores.csv：volume, fold, 18 類機率（%.6f），train 21,484 列
- dev_scores.csv：volume, 18 類，dev 2,384 列
- meta.json、hp_grid.csv、model_full.pt、model_folds.pt（sel run 只有 scores+meta，權重＝各類所選 run）

## 重現（Spark GB10，原 emb_matrix，md5 相同；CT-rate 由 emb/ 重組 matrix 與原檔 E/P/vol/units 完全相同）
見 repro/compare_v6.csv、repro/compare_v61.csv。HP 選擇與 sel 逐類選擇全部相同。
E0、E2（mean/max/sel）與 E3_late mean：分數差 ≤1e-6（CSV 四捨五入）。
E3_late max：macro 相同到 4 位，逐類 AUROC 差 ≤7.9e-4（v6 OOF）／≤2.3e-4（v61 OOF）；原因＝跨 GPU（A6000 torch2.7 vs GB10 torch2.9）浮點核心差異，Spark 上重跑兩次完全一致（detcheck/）。
