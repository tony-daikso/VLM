# pbt_wall/compare：支氣管周圍增厚三條路線的配對比較與閘門判定

位置：CT-rate `/media/daikso/Tony/CT-rate/owl18/pbt_wall/compare/`（本地 `owl18/pbt_wall/compare/` 是同步副本）。
只用 CPU（nice 10、OMP 2），不寫入 `measure/`、`s0_eval/`、`a1_pilot/`。test_locked 不讀；dev 只在 `final` 模式評估，而且只看方向，不改判定。

## 一鍵執行

```bash
cd /media/daikso/Tony/CT-rate/owl18/pbt_wall/compare
./run_compare.sh              # 3,567 共同病例（ids_pilot.txt），routes.tsv＋自動發現，含上限參考，只用 train OOF
./run_compare.sh measure303   # 量測 pilot 名單（pilot_cases.txt）
./run_compare.sh final        # 最終判定：同上＋dev（只看方向）
./run_compare.sh validate     # 驗證（H·B 自己對自己、train3 的 A／L0 變體、noise 特徵洩漏檢查）
./run_compare.sh <tag> <名單檔|all_train> [compare.py 參數]
```

輸出 `tables/<tag>/`：`summary.md`（中文總表＋判定）、`metrics.csv`、`delta_vs_HB.csv`、`pairwise.csv`（G2、D1）、`coverage.csv`、`gates.json`；log 在 `logs/<tag>.log`。

## 比較什麼

- 基準：H·B（`pbt3/train3/final_config.json`，分數 `H_B_p`，train OOF＋dev）。支擴基準是 master.pkl 的 `s_bronchiectasis`，標籤用原 18 類 `y_bronchiectasis`。
- 標籤：pbt3 v3 `y3_L1`，確定 vs 陰性；「可能」不計分，堆疊訓練時也遮掉。
- 指標（定義與 `pbt3/eval_existing/src/pbt3_eval.py` 完全一致，直接 exec 它的 metric-helper 區塊，和 `train3/src/as_paired.py` 一樣）：
  AUROC、年齡配對（±2 歲）、kernel 層內、肺病數配對、年齡＋肺病數配對、proxy 十分位層內、單純確定 spec .80 敏感度、支擴 AUROC、支擴年齡配對。
  - proxy 十分位：與 as_paired.py 相同，在**全 train** 的 L1 確定／陰性上做 P3（其他 17 類模型分數＋年齡，split.csv 5-fold LR），每例的十分位固定，所以在任何病例集上定義都一樣。
  - spec .80 門檻：該病例集 train 陰性的第 80 百分位（子集只能這樣）。
- Δ：每條路線在「自己有分數的病例 ∩ 病例集」上和 H·B 配對，病人層級 bootstrap（預設 1,000 次）。路線之間（G2、D1）在交集上配對。

## 路線輸入格式

1. **分數 CSV（標準格式）**：欄位 `volume, split, fold, score_pbt, score_bronchiectasis, variant`。
   - train 列必須是 split.csv fold 的 OOF 分數；fold 和 split.csv 不一致會直接拒絕（避免堆疊洩漏）。
   - split 不是 train/dev 的列（或 volume 以 test 開頭）載入後立刻丟掉。
   - `fused=1`：分數已經含 H·B，原樣比較。`fused=0`：compare.py 用 LR([logit H·B, t(score)]) 在同一 fold 上做 OOF 堆疊（C=1，跟 final_config 一樣），名稱加 `+HB`；原始分數也以「（單獨）」列出。空白時依 variant 名稱是否含 hb/fused/stack/融合 判斷。
   - `score_bronchiectasis` 可以空白；空白就不判 G3。
2. **特徵表**（量測路線）：CSV／parquet（要有 `volume` 欄），或 per-case JSON 資料夾（`{"volume","status":"ok","feat":{...}}`，即 `measure/work/feat/`）。
   - compare.py 做 LR([logit H·B, 特徵])：中位數補值、標準化、C 由內層 GroupKFold（病人分組）在外層訓練 fold 裡選，候選還包含「只用 H·B」（特徵沒用時退回 H·B，不讓雜訊拉低分數），外層測試 fold 完全沒參與。每個外層 fold 選到什麼記在 log 與 coverage.csv。支擴同樣做一次（[logit H·B 支擴, 特徵]）。
   - 只用缺值 < 50%、非常數的欄（不看標籤）。`feat_regex` 可以事先限定欄位。

3. **寬表（kind=wide，相容 S0 現有輸出）**：一欄一個模型的 OOF 表（例如 `s0_eval/work/oof_scores_thickening.csv`）。`path` 寫 `增厚檔[;支擴檔]`，`variant` 寫 `增厚欄名[;支擴欄名]`；fold 一樣要和 split.csv 一致。`--final` 時會自動找同目錄的 `dev_scores_*`。只讀，不寫入 s0_eval。
   - 目前 `routes.tsv` 已登錄 S0 主設定（H·B＋嵌入・LR），已確認其「H·B（基準）」欄與 train3 H_B_p、支擴基準與 master `s_bronchiectasis` 完全相同（差 0）。

## 驗證（`./run_compare.sh validate`、`src/null_check.py`）

- 全 train：H·B .8324／proxy 十分位 .6499、H_A_p2 .8185／.6171、H_L0_p .8281／.6389，與 train3 `anti_shortcut_paired_oof.csv` 完全一致；17 類 proxy .885（t5 為 .886）。
- H·B 自己對自己：所有 Δ = 0，CI [0, 0]。
- noise 特徵洩漏檢查：30 次新雜訊，單獨 OOF AUROC 平均 .4985（SD .018）；H·B＋雜訊（C=1）Δ 一律為負（−.013±.003）；正式的內層 CV 會退回只用 H·B（Δ −.0008）。
- 注意：bootstrap CI 只反映病例抽樣，不含模型擬合的隨機性（雜訊模型單獨 AUROC 的 SD 約 .018），所以小增益請保守解讀。

## 已知限制

- 量測 pilot 名單（303 例）只有 143 例在 3,567 共同集內（確定 78／陰性 25），量測與 A1 的同批配對（D1）會很小。303 例是配對設計（乾淨陰性），在這個集合上 17 類 proxy 就有 .94，防捷徑指標比全量更重要。
- 量測或 A1 在病例集內確定或陰性 < 30 例時只列在覆蓋表，不比較、不判定。

## 怎麼加新路線

在 `routes.tsv` 加一行（TAB 分隔）：

```
name	role	kind	path	variant	fused	primary	feat_regex
A1主設定	a1	score	/media/daikso/Tony/CT-rate/owl18/pbt_wall/a1_pilot/oof_scores.csv	A1_top25	0	1
量測FWHM	measure	feature	/media/daikso/Tony/CT-rate/owl18/pbt_wall/measure/tables/case_feats.csv			1	^(WT|WAp|Pi10)
S0凍結嵌入	s0	score	/media/daikso/Tony/CT-rate/owl18/pbt_wall/s0_eval/scores.csv	HB+emb	1	1
```

- `role` 決定它參與哪個閘門：`measure`（量測，用 G1 門檻）、`a1`（G1、G2、G3、停損）、`s0`（G2 的對手，也檢查「A1 先驗下修」）、`other`（只列表）。
- 同一角色有多條時，用 `primary=1` 指定主設定；沒指定就以 OOF Δproxy 最高者為主（會註明「樂觀」）。
- 沒寫進 `routes.tsv` 的話，`--discover` 會自動掃 `s0_eval/`、`a1_pilot/`、`measure/` 底下符合標準欄位的 CSV，以及 `measure/tables/*feat*` 或 `measure/work/feat/`。確定或陰性不到 30 例的路線只列在覆蓋表，不比較。
- 量測和 A1 都有輸出時，會自動做「A1＋量測＋H·B」堆疊（交集病例），給 D1 用。

## 閘門（PLAN.md §5，只看 train OOF；門檻寫死在 compare.py 的 GATE）

| 閘門 | 條件 |
|---|---|
| G1 增厚 | 路線＋H·B 對 H·B：ΔAUROC ≥ +.010 且 CI>0，且 Δproxy 十分位層內 ≥ +.015 且 CI>0（量測路線也用這個門檻判斷「過閘」） |
| G2 贏凍結 | A1 堆疊 − S0（H·B＋凍結嵌入），Δproxy 十分位層內 ≥ +.005 |
| G3 支擴 | ΔAUROC ≥ +.02 且 CI>0，且 Δ年齡配對 > 0 |
| 停損 | （ΔAUROC < +.005 或 Δproxy CI 跨 0）且 G3 沒過 |
| D1 | 量測過／A1 過時，再看「A1＋量測 − 量測」Δproxy ≥ +.01 且 CI>0 → 全量 A1＋C1；否則只做量測 |
| S0 先驗 | S0 的 Δproxy ≤ +.005 → A1 先驗下修，pilot 只跑主設定 |

A1 過閘 = G1 且 G2（沒有 S0 時 G2 = 未判定）。決策表照 PLAN §4 D1；A1 支擴頭過 G3 時另外註明「全量 A1 仍值得做」。

## 上限參考（`--upper`）

在同一病例集上以 LR（同一 fold、OOF）做：17 類真實標籤 proxy（不看影像）、H·B＋17 類 proxy、H·B＋17 類 proxy＋年齡。這些用到其他類的**報告衍生真實標籤**，只代表標籤天花板，不是可部署模型。

## 檔案

- `src/compare.py`：主程式
- `src/make_validation_inputs.py`：驗證用的輸入（train3 變體轉成標準 CSV、noise50 特徵、驗證用 registry），寫到 `work/validation_inputs/`
- `run_compare.sh`、`routes.tsv`
