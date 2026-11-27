# U6 中層堆疊（R4／R3／R2）— all5mm

日期：2026-11-19｜主機：CT-rate CPU（radar env，nice 10）。
- 只讀 oof_scores.csv／dev_scores.csv，從未開啟 test_locked 或官方 valid。
- 原有資料夾都沒有改動，所有輸出都在 `U6_stacks/` 底下。

## 程式（src/）

| 檔案 | 來源 | 改動 |
|---|---|---|
| u6_cfg.py | 新增 | 路徑 preset：orig（原 base）或 5mm（U3／U4／U5 out5mm），每個路徑都能用參數覆寫 |
| n3_common.py | nodule3/src，原樣 | 無 |
| u6_n3_emb.py | nodule3/src/n3_emb.py | `--radar-h5`、`--emb-runs`、`--device`；只跑 lin_r 時不讀 OWL |
| u6_n3_stack.py | nodule3/src/n3_stack.py | 輸入根目錄可設定；R4 只讀 RADAR base；檢查 opt6 雷達頭必須正好是原本 9 個 |
| u6_fib_r2.py | opt6.py run_final／stack_one（纖維化一欄） | 原樣搬出 |
| u6_fib3.py | fibrosis_3class/src/fib3.py | 輸入根目錄、R2 參照可設定；新增 `predict` stage（只出 dev 預測，不算 dev 指標）；儲存模型 |
| u6_compare.py | 新增 | 驗證：重跑結果對原檔 |
| u6_ready.py／u6_watch.sh／u6_summary.py／run_u6.sh | 新增 | 5 mm 輸入就緒檢查、自動執行、摘要 |

## 輸出（out5mm/；1 mm 驗證版在 out_repro/）

- **R4**：`R4/{oof_scores.csv, dev_scores.csv, meta.json, models.pkl}`
  - 欄位：volume、[fold]、A、B、cum_p0..2、soft_p0..2。
  - s7_cls 用 A 當 R4A、B 當 R4B。
- **R2**：`R2/{oof_scores.csv, dev_scores.csv}`
  - 欄位：volume、[fold]、pulmonary_fibrotic_sequela。
  - 值是 Platt 校準後的機率，等同 master.pkl 的 `s`。
  - 校準前的分數在 `uncalibrated/`。模型存在 stacker.pkl，設定在 meta.json。
- **R3**：`R3/{oof_probs.npz, dev_probs.npz}`
  - 內容：vol、P（n×3：陰性／輕微／明顯）。
  - 另有 selection.json、models.pkl、meta.json、tables/candidates_oof.csv。
- **n3_emb**：`nodule3_emb/runs/lin_r_{cum,soft}`

## 驗證（原 base 重跑，對照原檔）

| 模型 | 指標 | 原 | 重跑 |
|---|---|---|---|
| R4（原 n3_emb） | OOF A／B | .7033／.7405 | .7033／.7405（逐列 Δ=0） |
| R4（CPU 重建 n3_emb） | OOF A／B | .7033／.7405 | .7033／.7405（逐列 max\|Δ\| .003，Spearman ≥ .99999） |
| R4 | dev A／B | .6847／.7252 | .6847／.7252 |
| R4 | 選到的 C（A／B／soft） | .01／1.0／.1 | 相同 |
| n3_emb lin_r_cum | OOF A／B | .68947／.71965 | .68949／.71965 |
| n3_emb lin_r_soft | OOF | .67048 | .67047 |
| R3 | OOF M1（年齡配對） | .8194（.7572） | .8194（.7572） |
| R3 | dev M1 | .8208 | .8208 |
| R3 | arm／C | A／0.1 | 相同；P 的 max\|Δ\| < 3e-8 |
| R2 | OOF M1 | .8087 | .8087 |
| R2 | dev M1 | .8117 | .8117 |
| R2 | OOF D0 | .714617 | .714617 |
| R2 | C、Platt a／b | 0.1、相同 | 相同；校準機率 max\|Δ\| 1e-6 |

- n3_emb 的微小差異來自原版在 GPU 跑、這次在 CPU 跑（float 誤差），選到的 λ 相同。
- 重建 n3_emb 在高負載的 CPU 上約花 78 分鐘。

## 5 mm 執行

**watcher**（`src/u6_watch.sh`，pid 在 `logs/u6_watch.pid`）：
- 每 20 分鐘檢查一次。輸入要存在，且超過 10 分鐘沒有變動。
- 自動依序跑：emb → R4 → R2 → R3（oof＋predict）。
- 跑完寫出 `out5mm/U6_DONE.json`。log 在 `logs/u6_watch.log`。

**手動指令**：`bash /media/daikso/Tony/CT-rate/owl18/all5mm/heads/U6_stacks/src/run_u6.sh 5mm`

**依賴**：
- emb：`all5mm/features/radar5/ctrate_radar5.h5`。
- R4：emb＋U3 的 5 個 RADAR base＋U5 的 9 個 nod_rflat* 頭。
- R2／R3：U3 的 5 個 base＋U4 的 E0／E2／E3_late `__sel__stdunit`＋U5 的 ens8_mt_age、mt6_rules、fs_meanr2_w0。
- U5 的 run 若沒有自己的 meta.json，就沿用原 opt6 run 的 meta（只用到其中的 tasks／head）。
- R3 在 5 mm 只跑 arm A，因為 arm B 需要 5 mm 的 OWL PCA，不在範圍內。原本也是選 A。
