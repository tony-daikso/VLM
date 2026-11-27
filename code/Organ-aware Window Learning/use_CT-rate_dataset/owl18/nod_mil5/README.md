# nod_mil5：肺結節 影像 patch MIL（已暫停）

狀態：**已暫停**（使用者決定，2026-11-26）。最後一個 run（V4）在 2026-11-25 18:53 結束，之後沒有排隊中的工作，也沒有搬到 nano5 執行。

## 1. 實驗目的

想知道只用 **5 mm 影像**（CT-RATE 模擬 5 mm vol5，加上在 5 mm 影像上跑出的 TotalSegmentator 肺葉 mask，不用任何薄切資料），並且只拿**病例層級的報告標籤**（陰性／可能有結節／確定有結節）當監督時，能不能用 attention-MIL 在肺部 patch 上學會判斷「有沒有肺結節」，同時讓 attention 自己找到結節所在的位置。

- 模型：ImageNet ResNet18 編碼器（sha256 f37072fd…，從 fib5/weights 讀入，本目錄 weights/ 是空的）→ 512 維 → gated attention → 3 類。
- Patch：64 px，每 px 0.7 mm（44.8 mm 見方），3 個通道為相鄰的 5 mm 切片 s-1、s、s+1，HU 窗 [-1000, 400]，格點 stride 32 px，只保留肺佔比 ≥ 0.2 的 patch。
- 訓練時每個病例每個 epoch 隨機抽 n_train 個 patch 組成一個 bag；推論時用全部格點 patch。
- 資料：pilot 隊列 2,000 例（labels_nodule_v3 的 train 部分），依病人分組。fold 0 共 400 例當作 pilot 驗證集（陰性 180 例，其中「明確否認」68 例；可能 130 例；確定 90 例），fold 1–4 共 1,600 例用來訓練。**沒有使用 dev、test_locked，也沒有使用官方驗證集。**
- 主要指標：**「確定 vs 明確否認」AUROC**，也就是 90 例確定對 68 例報告明確寫「無結節」的病例，分數 = log p(確定) − log p(陰性)。95% CI 用 2,000 次病例層級 bootstrap 估計。

## 2. 各 run 設定與結果

下表的 AUROC 取**最後一個 epoch**（與 tables/vseries_summary.csv 相同）；括號內是 veval json 裡 best checkpoint 的值，供參考。

| run | 設定（一句話） | 確定 vs 明確否認 AUROC [95% CI] | best ckpt（epoch） | 訓練時間 |
|---|---|---|---|---|
| pilot_f0 | 基準：每個 bag 256 patch，bs 8，12 epoch | **0.711** [0.628, 0.794] | 0.713（ep10） | 1,148 s |
| pilot_f0_n1024 | 基準，但每個 bag 1,024 patch，bs 4 | **0.726** [0.646, 0.806] | 0.735（ep10） | 1,675 s |
| V1_up2 | 基準 + 輸入在 GPU 上雙線性放大 2 倍（up=2） | **0.751** [0.673, 0.830] | 0.751（ep12，與 last 相同） | 1,826 s |
| V2_suspd_n512 | bag 只用 HU 規則挑出的「可疑 patch」（susp_d），每個 bag 512 patch | **0.714** [0.629, 0.791] | 0.692（ep6） | 1,078 s |
| V3_e36 | 基準，但訓練 36 epoch | **0.703** [0.618, 0.784] | 0.698（ep18） | 1,728 s |
| V4_up2_suspd_n512_e30 | V1 + V2 合併（up=2 + susp_d + 512 patch），訓練 30 epoch | **0.675** [0.589, 0.758] | 0.674（ep18） | 3,939 s |

Attention 有沒有落在結節上（以驗證集 85 例「確定」且 det5v2 候選 pmax ≥ .5 的最大候選當參考，只做分析用）：

| run | top-1 命中 vs 隨機 | top-10 命中 vs 隨機 | 候選處 attention 質量比中位數：確定 / 明確否認 |
|---|---|---|---|
| pilot_f0 | 0.035 vs 0.016 | 0.235 vs 0.144 | 1.25 / 1.33 |
| pilot_f0_n1024 | 0.024 vs 0.016 | 0.165 vs 0.144 | 1.33 / 1.52 |
| V1_up2 | 0.035 vs 0.016 | 0.200 vs 0.144 | 1.26 / 1.48 |
| V2_suspd_n512 | 0.024 vs 0.026 | 0.256 vs 0.220 | 0.91 / 1.46 |
| V3_e36 | 0.047 vs 0.016 | 0.224 vs 0.144 | 1.16 / 1.26 |
| V4_up2_suspd_n512_e30 | 0.024 vs 0.026 | 0.244 vs 0.220 | 1.08 / 1.59 |

（「質量比」的明確否認欄，是把同一套候選位置的算法套到明確否認病例上得到的值，當作對照。）

數字來源：tables/vseries_summary.csv（last 欄位）、tables/veval_<run>.json（best、best_epoch、attn_last_def、attn_last_deny_mass_ratio_median），以及 logs/train_done.txt（訓練秒數）。

## 3. 結論

- 最好的是 **V1_up2，確定 vs 明確否認 AUROC 0.751 [0.673, 0.830]**，**沒有達到 0.80**，CI 上限也只到 0.83。
- 其他改法都沒有比 V1 好，包括加大 bag、只用 HU 可疑 patch、訓練更久，以及 V1 + V2 合併：V4 反而最差，只有 0.675。
- **Attention 沒有落在結節上**：top-1 命中率在 0.024–0.047 之間，隨機水準是 0.016–0.026；明確否認病例在相同候選位置的 attention 質量比（1.26–1.59），全部高於確定病例（0.91–1.33）。這代表模型靠的是全肺的整體訊號，不是真的找到了結節。
- 依使用者決定**暫停**，沒有搬到 nano5 做全量訓練。

## 4. 檔案位置（/media/daikso/Tony/CT-rate/owl18/nod_mil5/）

| 路徑 | 內容 | 大小 |
|---|---|---|
| src/ | nm_common（路徑、5 mm 檔案守衛）、nm_select（pilot 隊列）、nm_extract（crop 抽取）、nm_cover / nm_qc（覆蓋率與 QC）、nm_susp（HU 可疑 patch 規則）、nm_train / nm_train2（訓練）、nm_eval2（評估）、run_train.sh、run_after.sh | 100K |
| runs/<run>/ | 6 個 run，每個都有 best.pt、last.pt（各 45 MB）、val_pred_best/last.csv、val_att_best/last.npz、hist.json、log.txt、args.json、done | 544M |
| tables/ | vseries_summary.csv、veval_*.json、cover_*、susp_*_eval/hit.csv、extract_stats.csv、qc_cases.csv、train_*_curve.csv | 2.2M |
| logs/ | train_*.log、gpu_*.csv（GPU 使用率）、train_done.txt、susp_*.log、extract_* | 188K |
| figs/ | overview_extract.png 與 QC 圖 | 4.4M |
| work/ | crops/（26G）、meta/（1.7G）、susp_a–d/、cohort_pilot.csv、ids_*.txt | **28G** |
| weights/ | 空目錄（初始權重放在 fib5/weights/resnet18-f37072fd.pth） | 4K |

## 5. 可能的後續選項（未執行）

1. **V1 學習曲線**：用 V1_up2 的設定，改變訓練病例數，看 AUROC 會不會隨資料量上升。在 3080 上大約需要 1.5 小時。如果曲線還在往上爬，再考慮在 nano5 用全量資料訓練。
2. **加入結節層級的監督**：attention 沒有自己找到結節，表示只靠病例層級的標籤可能不夠。需要結節位置的資訊，例如 det5v2 候選當作偽標籤、patch 層級的輔助 loss，或在候選位置附近取樣，才可能讓模型真的看結節。

## 6. 備註

- **work/ 約 28 GB（crops 26G + meta 1.7G）目前保留，待使用者決定是否刪除。**
- 全程只用 5 mm 資料：nm_common 的 audit hook 會擋下任何薄切、test_locked 或官方驗證集路徑的讀取。
- 沒有修改 fib5、nod5、all5mm。
