# Merlin 5 mm 基線（2026-12-07）

只用 5 mm 輸入；僅 train/val，test 未讀、維持鎖定。

## 1. 14 類主指標 val AUC（提升前基線，S5 統一頭）

| 疾病 | 主指標 | val AUC |
|---|---|---|
| 膽囊已切除 | 膽囊切除術後 | .979 |
| 脾腫大 | | .977 |
| 腹主動脈瘤 | | .969 |
| 影像骨質疏鬆 | L1 trabecular HU ≤ 110 | .982 |
| 腸阻塞 | | .929 |
| 闌尾炎 | 確定 | .904 |
| 脂肪肝 | 瀰漫 | .891 |
| 腎水腫 | | .884 |
| 腹水 | | .870 |
| 動脈粥狀硬化 | | .867 |
| 游離氣體 | | .831 |
| 膽管擴張 | | .815 |
| 膽結石 | | .786 |
| 臨床顯著骨折 | | .782 |

## 2. 提升後

- **膽泥**（不在 14 類，只做分類 AUC）：C=1e-5 強 L2，val .881 [.838, .918]；排除膽囊已切除者 .868 [.820, .910]（現行 C=0.01：.782／.775）。train OOF .857。
- **臨床顯著骨折**：
  - **主方案：RADAR 單獨**（凍結 RADAR+ 編碼器的骨骼 10 器官 + 整張影像 embedding，balanced L2 LR，C=3e-4）val AUC .881 [.853, .909]（現行 .782）。
  - 融合 B_unit + S5 + RADAR val .883 [.855, .910]；與 RADAR 單獨的配對差 -.002 [-.017, +.012]，無顯著差異。train OOF 融合 .910 vs RADAR .889 的差距在 val 消失。
  - per-unit 集成 B_unit（40 個 unit 的 LR 取 z-score 平均）val .821 [.784, .857]；S5 .782 [.738, .823]。RADAR 單獨相對 B_unit 配對差 +.060 [+.027, +.092]。
  - 來源：improve_1207/fracture/r4/radar_alone_val.csv；洩漏審查見 improve_1207/fracture/r4/audit.md。

### RADAR 權重說明與疑慮

- 權重（作者明說）：官方 HF `radar-generalist/RADAR` 的 `checkpoint_radar_plus_finetuned_on_merlin.pth`；論文 Science 2026 "An expert-level generalist AI for abdominal CT diagnosis"（DAMO Academy）。https://huggingface.co/radar-generalist/RADAR 、https://github.com/alibaba-damo-academy/damo-radar
- 預訓練（作者明說）：RAD-CT 424,911 例腹部 CT 與報告，無人工標註。
- 架構（作者明說）：3D nnU-Net 風格 U-Net + 每器官可學習 query 的 masked cross-attention，輸出 36 器官 x 256 維。損失 = 器官級對比學習 + Dice 分割（TotalSegmentator V1 遮罩）；RADAR+ 多一條全影像對比分支。
- Merlin 微調（作者明說）：使用 Merlin 報告文字；文件未提標籤，也未說明 val split、early stopping、選模（未說明不等於未做）。
- 我們的用法：沒有重訓，只凍結抽特徵（5 mm 模擬輸入，TS 遮罩 nearest 重採樣）。
- 疑慮（推論）：
  - train 端 OOF 可能偏樂觀，不可當證據。
  - val 獨立性只依模型卡推定，無法以 id 核對。
  - 作者自己在 Merlin 的 zero-shot 骨折是最弱項（AUC .683），與我們 probe + 臨床顯著骨折標籤的 .881 設定不同，不可直接比。
  - 論文全文未能讀取，消融與論文內骨折結果不明。

## 3. 報告端 val600（Qwen3.8-27B-FP8 評分，temperature 0，同一份 evaluate.py）

macro F1（owl，strict）：M2 .571／M2dec .571／Y1 .569／W1 .572（四者差異皆在 CI 內，視為持平）。

| 疾病 | M2 | M2dec | Y1 | W1 |
|---|---|---|---|---|
| 脂肪肝 | .476 | .476 | .476 | .476 |
| 膽囊切除術後 | .905 | .894 | .905 | .895 |
| 脾腫大 | .737 | .737 | .737 | .732 |
| 腎水腫 | .619 | .619 | .619 | .614 |
| 腹主動脈瘤 | .512 | .512 | .512 | .522 |
| 動脈粥狀硬化 | .740 | .740 | .729 | .733 |
| 骨質減少 | .403 | .417 | .403 | .420 |
| 腸阻塞 | .638 | .634 | .628 | .662 |
| 闌尾炎 | .436 | .436 | .436 | .429 |
| 腹水 | .690 | .699 | .688 | .697 |
| 腹腔游離氣體 | .432 | .440 | .432 | .449 |
| 膽結石 | .553 | .553 | .553 | .542 |
| 膽管擴張 | .459 | .447 | .459 | .459 |
| 骨折 | .389 | .387 | .391 | .381 |

完整表（含關鍵錯誤率、屬性正確率、成對差）：taipei1 `$M5/eval_5mm/results/compare5_val600.md`。

## 4. 沒用的嘗試

- 臨床顯著骨折：嚴格次要標籤 y_cs_strict val .771（未取代主指標）；TS 定量骨骼特徵；MIL；亞型專屬頭；端到端 TS finetune（fold 0 .910 與 B_unit .919 持平，不做 5 折）。
- 膽泥：HU 統計特徵、HistGB、排除已切除者再訓練（皆未優於強 L2 token 頭）。

## 5. 路徑

- taipei1 `$M5` = `/mnt/home/tony.tu/Tony/merlin_m4`，子目錄：`sludge_improve`、`fracture_improve`、`oof5`、`oof5_split`、`eval_5mm`。
- 本 repo 已備份小型程式與彙總表：`improve_1207/{sludge,fracture}/`（不含逐例分數、特徵、labels、權重）。
- 警告：taipei1 資料將於 **2027-01-06 20:00 清除**，大檔（逐例分數、特徵、權重、labels）**尚未備份**。
