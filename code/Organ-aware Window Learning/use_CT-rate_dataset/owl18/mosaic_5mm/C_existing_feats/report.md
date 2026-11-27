# 馬賽克衰減 × 既有 5 mm 特徵：融合增益盤點（C 組，2026-11-25）

範圍：只看「已經存在的 5 mm 特徵」對馬賽克衰減現行 5 mm 最佳分數的加分。標籤、年齡、肺容積分析與分數血統屬 A 組，小葉尺度新特徵屬 B 組，本組沒有做。
資料：train 21,484 例（5-fold OOF，split.csv fold，主分析；陽 1,647／陰 19,791，v6 uncertain 52 例不評估）；dev 2,384 例（陽 171／陰 2,207，只看方向）。
test_locked 與官方 valid 沒有開。只用 CT-rate CPU（nice 10、OMP 2），沒讀任何影像，沒用 GPU。

## 一句話結論

既有 5 mm 特徵能讓馬賽克衰減從 .866 提高到 .875–.876（OOF，+.009～+.010，CI 不含 0），加分幾乎都來自肺密度定量和由它算出的離散度。這個加分在年齡配對、肺容積配對、兩者同時配對下都還在（+.013～+.023）。但離 .90 還很遠。OWL／RADAR／D117 嵌入、其他疾病分數、MIL 分數幾乎沒有額外資訊。

## 1. 血統表（逐一讀了產生程式和 README）

| 特徵集 | 影像來源 | mask／裁切來源 | 模型 | 判定 |
|---|---|---|---|---|
| **肺密度定量**（emphysema_5mm/B_quant，`eq5_extract.py`） | all5mm vol5（a5_prep 5 mm boxcar） | all5mm `features/masks`（TS total fast 跑在 vol5 上），Spark 用 md5 相同的副本 `nod5/masks5` | 無（直方圖、百分位、LAA 叢集） | **合格**。程式逐例 assert z＝5.0，並用 audit hook 擋薄切路徑。本組在 c_build 逐列重新核對每列的血統欄位：23,868／23,868 列，影像 z＝5.0、mask z＝5.0，路徑都在 all5mm masks 或 nod5/masks5 |
| **肺葉定量**（redo5mm/atelectasis，`lobe5_feats.py`） | vol5 | all5mm 5 mm mask | 無 | **合格**（逐例 assert）。注意：redo5mm 頂層 README（11-19）說「肺葉 mask 沿用薄切」，指的是已作廢、移到 `deprecated/` 的舊版。現行 `work/lobe5_*.jsonl` 是 11-23 的純 5 mm 版 |
| **肺葉間／區域間離散度**（本組衍生） | 由上面兩項＋OWL 逐肺葉算出 | 同上 | 無 | **合格**（只用合格的輸入） |
| **5 mm 微調 D117 氣道＋密度定量**（d117_5mm_full `quant5_raw.pkl`） | vol5 | 裁切框、肺葉、肺表面距離都來自 5 mm TS mask（程式 assert） | Dataset117 在 5 mm 輸入上微調 | **合格**，屬規則的唯一例外：訓練答案是薄切 Dataset117 產生的偽標籤。推論輸入、裁切框、mask 都是 5 mm |
| **D117 5 mm 嵌入 emb5**（`work/emb5_matrix.pkl`，由 f_eval 從 `out/emb5` 組成） | 同上 | 同上 | 同上 | **合格**（每檔 `input_mode=5mm`）。3 例缺嵌入，以 0 補值 |
| **D117 5 mm 嵌入 emb5x**（`out/emb5x`：中央／周邊、左右、肺葉 pooling） | 同上 | 同上 | 同上 | **合格**。本組讀檔時逐檔確認 23,868／23,868 都是 `input_mode=5mm` |
| **OWL 5 mm 逐肺葉 embedding**（emphysema_5mm/C_owl `owl5_Z.npy`，來自 all5mm U4 `emb_matrix.npz` 的肺葉 unit） | vol5 | 5 mm TS mask（a5_gpu，`thin=False`） | 凍結的 TS297 encoder；PCA128 只在 train 列上擬合，無監督 | **合格** |
| **RADAR 5 mm**（all5mm `radar5.h5`：肺、氣管、全身） | vol5 | 5 mm TS mask | 凍結的 RADAR+ | **合格**。RADAR 只有整個「肺」一個器官，沒有逐肺葉版本。肺動脈在 5 mm 上全部缺失，所以實際只用到肺、氣管、全身 |
| **其他 17 類 5 mm 分數**（opt6 final 5 mm 同一檔的其他欄） | 5 mm base 堆疊 | — | atel5_pure | **合格**（依 redo5mm/atelectasis README 的血統表；分數血統由 A 組另行驗證） |
| **5 mm MIL 分數**（bronchiectasis_mil5 `full_c2`；fib5 `full_c1_5mm`） | vol5 | patch 位置只取自 5 mm mask | ResNet18，ImageNet 初始化（fib5 檢查 sha256） | **合格**。OOF fold 和 split.csv 100% 一致 |
| airway_emb_5mm（seg5／emb5／quant5mm） | 薄切上即時做 boxcar | **薄切 TS 肺 mask 決定裁切框** | — | **不合格**，排除（它自己的 README 和 airway_5mm_restack 都已判定無效） |
| airway_5mm_restack `q5p_*` | — | 沿用薄切裁切框 | — | **作廢**，排除 |
| pbt_wall5（baseline 用 nodule_enc／s3；seg／measure） | 1.5 mm ft_cache 肺部裁切 | **薄切 TS 裁切** | — | **不合格／血統不清**，排除 |
| det5mm、nod5（結節偵測） | det5mm 在 1.5 mm ft_cache 上做 slab | 裁切框來自薄切 | — | 血統不清，而且是結節專用，排除 |
| d117_5mm_ft 的 pilot 輸出（3,567 例） | 5 mm | 5 mm | — | 血統合格，但已被 d117_5mm_full 全量版取代，所以沒用 |
| hiatal_hernia_5mm | 5 mm | 5 mm | — | 食道、胃特徵，與肺無關，沒有評估 |
| emphysema_5mm/final emph5 分數 | 5 mm | 5 mm | 肺氣腫 stacker | 和「肺密度定量」重複，沒有另外評估 |
| 舊 mosaic_attenuation_analysis（11-18）、nodule_feats、opt6 v6、owl_probe/full、all5mm 的 `*thin*`／`out_thin`、redo5mm `deprecated/` | **薄切** | 薄切 | — | **不可用**，完全沒讀（程式裡的 audit hook 會擋這些路徑） |

## 2. 方法（固定、預先指定，沒有在 OOF 上挑模型）

- **基準**：s5＝`redo5mm/atelectasis/opt6_5mm/final` 的馬賽克衰減欄（OOF .866，dev .848）。
- **特徵單獨分數 f**：
  - 表格特徵用 HistGBM（300 iter、lr .05、15 leaves、min leaf 50、l2 1）。
  - 嵌入用「標準化 →（PCA64）→ LR」：OWL 用 C＝.05、不做 PCA；RADAR／D117 用 PCA64、C＝.1。
  - 其他 17 類分數用 LR（C＝1）。
  - 每 fold 只在其餘 4 個 fold 上訓練。dev 用全部 train 重新訓練。
- **融合 A（主分析）**：2 個特徵 [logit s5, f] 的 logistic 迴歸，在同樣的 fold 上 cross-fit。
- **融合 B（輔助）**：同一個特徵模型，把 logit s5 當成一個額外輸入。
- **全部一起**：
  - ALL：固定的 LR 堆疊，輸入是 s5＋10 個集合的 f，不做任何挑選。
  - NEST：巢狀前向挑選。外層每個 fold 只在其餘 4 個 fold 的內層 CV 上貪婪加入集合（增益 ≥ .001，最多 4 個）。
  - 已知限制：f 是 OOF，但堆疊層還是有標準 stacking 的二階洩漏。
- **評估**：
  - 病人層級 bootstrap 1,000 次，用同一組樣本算配對 Δ。
  - 年齡配對 ±2 歲：和 `radar_probe.matched_auc` 一致（s5 OOF .825414，兩者相同）。
  - 肺容積配對：陰性和陽性的肺容積差 ≤150 mL。肺容積取自 **A 組 `shared/lung5mm_table.csv` 的 `lung_ml_5mm`**。
  - 另外照 A 組定義補了最嚴格的兩種（`tables/strict_matched.csv`）：年齡＋肺容積同時配對，以及 A 組 1:1 年齡＋性別＋肺容積配對子集。

## 3. 各特徵集的增益（OOF；Δ 是相對 s5，[95% CI]）

| 特徵集 | 單獨 AUROC | ＋s5 融合 A | Δ AUROC | Δ 年齡配對 | Δ 肺容積配對 | dev Δ（方向） |
|---|---|---|---|---|---|---|
| s5（基準） | .866 [.857, .876] | — | — | （.825） | （.813） | （.848） |
| **肺密度定量** | .858 | **.875** | **+.009 [+.006, +.012]** | **+.014 [+.010, +.018]** | **+.014 [+.009, +.018]** | +.014 [+.005, +.023] |
| **肺葉間／區域間離散度** | .844 | .873 | +.007 [+.004, +.009] | +.010 [+.006, +.014] | +.012 [+.007, +.016] | +.011 [+.004, +.020] |
| D117 氣道＋密度定量 | .853 | .872 | +.006 [+.003, +.008] | +.008 [+.004, +.011] | +.010 [+.007, +.014] | +.012 [+.005, +.021] |
| 肺葉定量 | .848 | .869 | +.003 [+.001, +.005] | +.004 [+.001, +.007] | +.005 [+.003, +.008] | +.009 [+.003, +.015] |
| D117 嵌入 emb5x（中央／周邊） | .843 | .868 | +.002 [+.001, +.004] | +.004 [+.001, +.006] | +.004 [+.002, +.007] | +.005 [+.000, +.010] |
| D117 嵌入 emb5 | .838 | .867 | +.001 [−.000, +.002] | +.001 | +.001 | +.003 |
| OWL 逐肺葉 embedding | .832 | .866 | +.000 [−.001, +.001] | +.001 | +.001 | +.002 |
| RADAR 肺／氣管 | .823 | .866 | −.000 | −.001 | −.001 | −.001 |
| 其他 17 類 5 mm 分數 | .836 | .866 | −.000 | −.001 | −.001 | +.000 |
| MIL（支擴＋纖維化） | .737 | .866 | +.000 | +.000 | −.000 | +.001 |

- 融合 B（s5 當輸入）在每個集合都不比融合 A 好。例如 OWL、MIL 的融合 B 反而掉了 −.03／−.01，因為高維 GBM／LR 把 s5 稀釋了。完整數字見 `tables/tables.md`。
- 最嚴格配對（`tables/strict_matched.csv`；train OOF）：

| 分數 | 年齡＋肺容積同時配對 | Δ | A 組 1:1 年齡＋性別＋肺容積配對子集（3,144 例） | Δ |
|---|---|---|---|---|
| s5 | .778 | — | .693 | — |
| 肺密度定量 融合 A | .796 | +.018 [+.012, +.024] | .706 | +.013 [+.008, +.018] |
| 離散度 融合 A | .794 | +.016 [+.010, +.022] | .705 | +.011 [+.007, +.017] |
| D117 定量 融合 A | .791 | +.014 [+.008, +.019] | .701 | +.007 [+.002, +.012] |
| **ALL** | **.801** | **+.023 [+.017, +.029]** | **.708** | **+.015 [+.008, +.020]** |
| NEST | .796 | +.019 [+.012, +.025] | .706 | +.012 [+.007, +.018] |

  dev 在 1:1 子集（312 例）上方向一致：ALL +.025 [+.006, +.045]。

**單一特徵（`tables/univariate_tabular.csv`）**
- 最強的是「肺中位 HU 偏高」：core_p50／LUL_p50 單獨 .78。氣管周圍環的 HU（a_ring1_hu、a_wall_hu）也是 .78。
- 但這些特徵在肺容積配對後都掉到 .65–.67，表示它們大多反映吸氣程度（肺小、密度高）。
- LAA（−950／−910）、LAA 叢集的 D 指數、管壁厚度，單獨都只有 .50–.70。
- 不過融合增益在肺容積配對後沒有消失，反而略大。也就是說，s5 已經吃到吸氣程度的資訊，密度定量補上的是「同樣肺容積下，HU 分佈的形狀」。

## 4. 全部合格特徵一起

| | OOF AUROC | Δ AUROC | Δ 年齡配對 | Δ 肺容積配對 | dev AUROC | dev Δ |
|---|---|---|---|---|---|---|
| s5 | .866 | — | — | — | .848 | — |
| **ALL（固定 LR，10 個集合＋s5）** | **.876 [.867, .885]** | **+.010 [+.007, +.013]** | **+.015 [+.010, +.019]** | **+.017 [+.012, +.022]** | .865 | +.017 [+.008, +.028] |
| NEST（巢狀挑選） | .875 [.866, .884] | +.009 [+.006, +.012] | +.013 [+.009, +.018] | +.014 [+.009, +.019] | .862 | +.014 [+.005, +.023] |

- **NEST 選到什麼**：5 個外層 fold 有 4 個只選「肺密度定量」，1 個選「肺密度定量＋離散度」。在全部 train 上挑選時也只選「肺密度定量」。
- **ALL 的 dev 擬合係數**（標準化）：s5 .77、密度 .49、離散度 .33、emb5x .26、D117 定量 .19，其餘都 ≤ |.14|。
- **建議**：簡單穩健的版本是「s5＋肺密度定量」的 2 特徵 LR，可以拿到大部分增益（.875）。ALL 只再多 +.001。

## 5. 注意

- **增益量級**：最多大約 +.01 AUROC，不可能靠既有特徵達到 .90。要再往上，得靠新的小葉尺度特徵（B 組）或標籤面（A 組）。
- **dev**：dev 方向一致，但只有 171 個陽性，CI 很寬。
- **密度特徵的混雜**：密度特徵本來就會受 kernel、劑量、吸氣程度影響。肺容積配對已經處理了吸氣程度，kernel 和廠牌混雜沒有在本組分析。
- **MIL 的 fib5**：有 344 例沒有分數。HGB 直接處理缺值，對結論沒有影響（這個集合本來就沒有增益）。

## 6. 檔案（CT-rate `/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/C_existing_feats/`）

- `src/`
  - `c_common.py`：列集合、標籤、評估函式、薄切路徑 audit hook。
  - `c_build.py`、`c_build_x.py`：特徵對齊。
  - `c_fit.py`：各集合的 f 和融合。
  - `c_combo.py`：ALL／NEST。
  - `c_eval.py`：bootstrap 評估。
  - `c_univar.py`、`c_strict.py`、`c_tables.py`、`run_chain.sh`。
- `tables/`
  - `metrics_all.csv`、`tables.md`：完整 OOF／dev 表（含融合 B）。
  - `gain_summary.csv`、`strict_matched.csv`、`univariate_tabular.csv`、`eval_meta.json`。
- `work/`
  - 對齊後的特徵（`F_*.pkl`、`E_*.npy`，約 4 GB，只放在 CT-rate）。
  - `pred_*.pkl`（各集合的 OOF／dev 分數）、`pred_combo.pkl`。
  - `combo_log.json`、`build_summary.json`、`build_x_summary.json`。
- `logs/`
