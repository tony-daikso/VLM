# Live inference pipeline：上傳一例腹部 CT → 真推論 → cases/<id>/

更新：2026-11-27（唯讀調查，沒有跑任何重工作）。主機盤點另見 `notes/live_inference_hosts.md`。

**使用者決定（11-27）**
- 分類一律用 **production 各疾病最佳模型**，也就是 `report_gen/oof/assemble_scores.py` 的 SRC，加上 `calib.json` 和 method-1 thresholds。E3_late 只用來畫注意力圖（CAM）。
- 報告採 **method 4 A+（`T_unit_gt_pil`）**。
- 報告 LLM 在 **nano5b** 上執行：每個 request 送一個 Slurm sbatch（dev partition、`envs/m4tr`、bf16），經由 Spark 的 ControlMaster 連線。主機要可設定，demo 前會換主機。
- 視覺段的主機是 **CT-rate 3080**。
- 輸入可以是 NIfTI，也可以是 DICOM 資料夾或 zip。

路徑縮寫（全部在 CT-rate）：
- `BK = /media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL`：A6000 的完整備份，A6000 已歸還。
- `OF = $BK/mw_exp/outputs_final`
- `CGB = $BK/cg10k_best`
- `M4 = $BK/report_gen/m4`
- `AC = $OF/integrated_best/scripts/analysis_code`
- `CGI = ~/OWL/cg10k_infer`

---

## 0. 網站實際讀的檔案（輸出契約）

網站讀取的位置是 `app/js/app.js`：`<dataset>/index.json`，以及 `<dataset>/<id>/{case.json, ct.nii.gz, units_label.nii.gz, labels.json, att_<key>.nii.gz}`。

**case.json**（範例 `cases/AC421364e`；示範版的組裝程式是 scratchpad 的 `build.py`）
- `findings[14]`：每項含 key、name_zh、`prob`（Platt 校正後的 production 分數）、t_neg、t_pos、t_f1（取自 `method1/thresholds.csv`）、`status`、spec95_flag、`attention{file, hotspot_ras, units[{id, name_zh, contrib}]}`、`sentence`、`sentence_zh`、`sentences_all`。
- status 規則：prob ≥ t_f1 為 positive；t_neg ≤ prob < t_f1 為 suspicious；其餘為 negative。
- `report{generated_findings, generated_findings_zh, generated_text(_en), impression(_en)}`
- `measurements{aorta_max_diameter_cm, …, _notes}`
- `pred_positive_keys`
- 推論時沒有 GT。`gt_*` 欄位要留空或拿掉，前端需要確認能處理缺值。

**影像檔**
- 現有 demo 的 `ct.nii.gz` 是 nibabel `resample_to_output` 做出的 3 mm 網格（scratchpad `ct.py`），units 和 att 再用 `export_to_cases.py` 以 nearest 重採樣到這個網格。
- **live 版建議直接用 TS prep 網格**（3 mm canonical RAS）當 `ct.nii.gz`。`cam_merlin.py` 本來就把 ct、units、att 都寫在這個網格上，這樣可以省掉 export 這一步和次體素位移。`hotspot_ras` 是世界座標，不受網格影響。

---

## 1. 輸入 → 3 mm

| 項目 | 內容 |
|---|---|
| DICOM 資料夾或 zip | 重用 `VLM/code/CG/10000_data/select_convert.py`：`read_headers` → `classify` / `pick`（選 portal 或 C+ 軸切 series，排除 delay/arterial/scout/lung，並標記 QC flags）→ `load_volume` → `resample` → `save_nifti`，輸出 1.5×1.5×3 mm int16 HU RAS NIfTI。DICOM header 同時提供 phase、manufacturer、model、age、sex，這些要給 A+ prompt。 |
| NIfTI | 直接使用。沒有 metadata 時，prompt 裡的 phase、scanner、age、sex 寫 unknown（訓練時這些欄位缺值就略過，覆蓋率約 99.7%）。 |
| 3 mm canonical | `cg10k_run.py` 內的 `patches.resample_ct`，等同 TS 的 `as_closest_canonical` + `change_spacing` 3 mm。 |
| 主機與時間 | CPU。zip 解壓 + header 掃描 + 轉檔估計 10–30 s；`cg10k_run` 的 read+resample 中位數 0.6 s。 |
| 缺口 | ① 上傳端點，解壓到隔離目錄。② 把 `select_convert.process()` 從「CG 路徑 + report_meta」改成接受任意資料夾。③ 多 series 或不合格時要回報 QC 給前端，例如 chest_series：這種 series 的 AAA 機率會接近 1.0（CG 的教訓）。 |

## 2. TS-fast 分割 → OWL units 與 embedding（所有疾病共用的底層）

| 項目 | 內容 |
|---|---|
| 程式 | `CGI/src/cg10k_run.py`，單一 process 內依序呼叫原始函式：`resample_ct` → `worker.seg_nnunet`（TS `--fast` Dataset297，nnU-Net predictor 載入一次）→ `masks/<id>.nii.gz` → `patches.finalize`（`prep/<id>.npz` + `patches/<id>.json`，12 個主 unit，`organ_map_preB`）→ `extract.embed_case`（5 個 window，寫到 `emb/<wkey>/<id>.npz`）→ `extract_bones.embed_bones`（17 個骨 unit × 3 個 window）。 |
| 設定 | `CGI/config_cg10k.yaml`、`organ_map*.yaml`、`windows.yaml`；env 是 `~/miniconda3/envs/radar`。 |
| 權重 | `~/.totalsegmentator/nnunet/results/Dataset297_…_3mm`（frozen encoder 也用這份）。 |
| 時間 | `CGI/state/timing.csv`（3080，n=11,543，熱模型）：**中位數 6.0 s，p90 12.5 s**（seg 0.8、extract 2.4、bones 1.5）。RSS 中位數 2.4 GB，p90 8.6 GB。GPU 峰值約 5.9 GB/case。CPU-only 要 135 s/case。 |
| 缺口 | 加一個 `--one <nifti> --out <dir>` 模式，不走 claims/watch。也可以做成常駐 worker，讓 encoder 保持熱載入。 |

## 3. 分類：production 各疾病最佳模型（重點）

### 3.1 結論

**目前沒有任何一個疾病能「直接」對單一新例打分。**

原因是只有 stacker 有存檔，餵給 stacker 的大部分 head（各疾病自己的 E3_late probe、E3 變體、region-unit probe）**只存了 OOF/val 分數**。相關腳本把 `bst` state_dict 留在記憶體裡，從來沒有 `torch.save`（違反 `save-model-weights` 規則的歷史遺留）。

CG10k 的做法是 transductive：把新例 append 成 `cg` 或 `val` 列，再重跑原始訓練腳本。結果正確，但每個 unit 要 3–4 分鐘 GPU，一例合計數十分鐘，**不能用在 live**。

**唯一完整存檔的是骨折**（a6x10w2_tv7）。

**對策**：做一次「refit-on-full-train + 存權重」（`refit_save.py`）。訓練輸入都還在 BK 上，包括 `OF/results/emb_matrix_…bones_emb_notest.npz`（2.6 GB）、各 analysis 的 emb 與 labels，以及各 crop 的 emb（20,364 例）。CG 已經驗證過 refit 可以重現（val max|d| 約 1e-6，見 `CGB/heads_check.txt`、`CGB/valcheck/summary.csv`）。

驗收門檻：Merlin val 要重現 `report_gen/oof/out/scores_trval.csv` 的 val 欄（|d| < 1e-4）。test 不讀。

### 3.2 各疾病明細

「存」表示有權重；「分數」表示只有 OOF/val CSV，需要 refit 後存檔。

| 疾病（val） | 最終模型 | 成員與 head | 額外前處理與特徵腳本 | 權重狀態 | 可否單例 |
|---|---|---|---|---|---|
| 脂肪肝 .832 | GBM stack `OF/integrated_best/models/hepatic_steatosis.joblib` + `_features.json`，用 `scripts/ib_apply.py` 套用 | E3_late（`steatosis/hs_oof.py`）、E3_late_concat_diff（`hs_oof_spleen.py concat_diff`，肝‖(肝−脾)） | `AC/steatosis/hs_hu.py` | stack 存；head 分數 | refit 2 個 head 後可 |
| 膽囊切除 .984 | GBM `…/surgically_absent_gallbladder.joblib` | E3_late（`absent_gb/ag_oof.py`） | `AC/absent_gb/ag_feat.py`，參數 `x 0.336,0.700,0.661`（見 CG `run_feat.sh`） | stack 存；head 分數 | refit 後可 |
| 脾腫大 .981 | GBM `…/splenomegaly.joblib` | E3_late（`splenomegaly/sp_oof.py`） | `AC/splenomegaly/sp_geom.py` | 同上 | 可 |
| 腹主動脈瘤 .990 | GBM `…/abdominal_aortic_aneurysm.joblib` | E3_late（`aaa/aaa_oof_local.py`） | `AC/aaa/aaa_geom.py`（直徑幾何、金屬） | 同上 | 可 |
| 腸阻塞 .956 | GBM `…/bowel_obstruction.joblib` | E3_late + E3_late_st，兩者都用合併版 `sbo_oof.py` job（單獨跑 st 會偏，max\|d\| 2.9） | `AC/bowel_obstruction/sbo_feat.py` | 同上 | 可 |
| 膽管擴張 .911（BD5） | GBM，**stacker 沒存**（`biliary_improve/scripts/bd_stack.py` 只寫 CSV） | E0、E3_late、cat4（`biliary/bd_oof.py`）；P5_porta、P5_cat4_porta（`bd5_probe.py`，要跑完整 OOF，因為 refit 的 permutation 跟著 fold 走） | 肝門 crop `bd5_crop.py` → `bd5_extract.py`；`bd3_feat.py`（HU、tube、porta） | 全部要 refit，`bd_stack` 要 patch 加 `joblib.dump` | refit 後可 |
| 膽結石 .881（Exp N `N_U`） | GBM `OF/region_units/gallstones/stack/stack_N_U.joblib`（存） | gs_oof E3_late、chole_logit（= ag_oof E3）、g3b_livfb（`gs3b_oof.py`）、gbx（`gs5_crop` → `gs5_extract` → `gs5_probe`）、gbn_U（`nu_crop.py gs` → `nu_extract --extra stone:60:250 calc:300:800` → `nu_probe`） | `gs_hu.py`、`ag_feat.py`、`gs1_feat.py`。GB < 100 vox 時先跑 **GS6**：`gs6_boxes` → `gs6_rawcrop`（從原始 NIfTI 切 1.5 mm）→ `gs6_seg_cg.py`（Dataset291，GPU 2.9 s，CG 約 19% 的例子需要）。特徵函式要從 `region_units/scripts/nu_gs_stack.py` 抽出（參考 `cg_gs.py`） | stack 存；5 個 head 分數 | refit 後可 |
| 闌尾炎 .920 | LR stack `CGB/bprobe/rlq/stack_appendicitis.joblib`（dict：model、cols、median，val 完全重現）。**不要用** `integrated_best/models/appendicitis.joblib`（舊 tier-A） | y_ap__E3_late、E3cs、U_rlq_cs（`appendicitis_rlq_unit/scripts/rlq_probe.py`） | RLQ crop `rlq_crop.py` → `rlq_extract.py`；`AC/appendicitis/ap_hu.py` | stack 存；head 分數 | refit 後可 |
| 腎水腫 .957 | GBM `CGB/bstack/hydronephrosis/stack.joblib`（存，由 `bstack_apply.py` 套用，val diff 1e-15） | REF = `integrated_best/models/hydronephrosis.joblib`（E3_late、E3_late_max + `hn_hu.py`）；unit head U_mil、U_mean、U_org_mil（`ru_probe.py`） | `ru_crop.py hn`（兩腎、以腎竇為中心的 48³ crop）→ `ru_extract.py` | stacker 存；所有 head 分數 | refit 後可 |
| 動脈硬化 .921 | GBM `CGB/bstack/atherosclerosis/stack.joblib` | REF（E3_late + `ath_hu.py`）+ 4 個 unit head（`nu_probe.py`） | `nu_crop.py ath`（腎下主動脈、分叉、左右 CIA）→ `nu_extract --extra calc:300:800`；`nu_hufeat.py`（12 欄，n300 取 log1p） | 同上 | refit 後可 |
| 腹水 .916 | LR `CGB/bstack/ascites/stack.joblib` | REF（E3_late、E3_late_all12 + `asc_hu.py`）+ U_org | `ru_crop.py asc`（Morison 袋、脾周、骨盆陷凹） | 同上 | refit 後可 |
| 游離氣體 .912 | LR `CGB/bstack/free_air/stack.joblib` | REF（E3_late + `fa_air.py`）+ U、U_org | `ru_crop.py fa`，`ru_extract --extra air:-700:1000` | 同上 | refit 後可 |
| 骨質減少 .890（`5win+v15`） | LR C=0.1（`OF/osteopenia_v15/scripts/ov_run.py`、`selection.json`）。`integrated_best/models/osteopenia.joblib` 是舊版 .884，不能用 | lumbar_spine unit 的 6 個 window head（`analysis_osteopenia/scripts/op_oof.py`；E0/E3 用 seed 42、43，E1 用 42）+ v15_LR_levelcat（L1–L4 1.5 mm emb，LR C=1e-4 balanced） | 1.5 mm 椎體：Dataset292 `CGI/src_v15/vert15_full.py`（frozen），切片方式照 `cg_osteo_v15.py build_cg` | **全部沒存** | refit 後可（CPU 數分鐘） |
| 骨折 .897（a6x10w2_tv7 S3n·max） | `OF/models/fracture_a6x10w2_tv7/integ/stacker.pkl` + `stacker.json`：3 個 site LR（vert、rib、pel）取 max | 約 23 個成員：expI×5、J_add、L、LJ、U_frp、U_frpp、FT_sp、FT_sp15、P15FT、PE/PE2、RVRS、FT_rib…，約 103 個 probe（`probes/*/models/seed*.pt`） | TS297 3 mm + 17 骨 unit；Dataset292 v15；Dataset295 ribs15（`rib15_full.py`）；骨盆 crop（`no_crop.py frp/frpp`）；CPU crop 鏈 `fracture_newbest/scripts_cg/cpu_chain.sh`（`pe15_crop`、`spine15_crop`、`pv15_crop`、`crop_prep`、`rib_prep` → `rs_tile` 拉直肋骨）；GPU 特徵 `pe_feat`、`rib_feat3`、`rs_feat`、`rs_feat2`；3 個 FT encoder（`frac_ft_full`、`frac15_ft --score`、`pv15_ft --score`） | **全部存**（1.7 GB；`manifest.json` 有 `scoring_order`；val 重現 .8981，見 `integ/val_reproduction.json`） | 可，但要寫單例 driver |

### 3.3 校正、門檻與風險
- **校正**：`report_gen/oof/calibrate.py` 只在 train OOF 上 fit Platt，輸出 `calib.json`（Mac `VLM/data/CT/merlin/report_gen/oof/out/calib.json`）。live 版：stack 輸出的 logit 或分數 → 該疾病的 Platt (a, b) → prob。**分數尺度要和 assemble 時一致**：tier-A 用 `stack`；region 用 stack 欄；骨折用 `selected`；闌尾炎用 LR `decision_function`。
- **門檻**：`report_gen/method1/thresholds.csv` 的 t_neg、t_pos、t_f1。
- **骨折的 1.5 mm 成員**：在 3 mm 輸入上是從 3 mm 上採樣得來的，有分布偏移。CG 上 P15FT 比 Merlin 高 +2.7 SD，58% 的例子由骨盆 head 決定，結果整體 .800，比舊 C3 的 .817 還低（見 `fracture_newbest_cg.md`）。新上傳的 3–5 mm CT 同樣會受影響。**是否改用 per-site 校正或改用 C3，要請使用者決定。** v15（骨質減少）也有同類風險，但還沒量化。
- **缺值**：沒有骨盆 ROI 時 P15FT 會缺，肋骨拉直失敗時 RVRS/FT_rib 會缺，這些都補 train median（照 `stacker.json`）。GB 沒切到時，膽結石要走 GS6。

### 3.4 要寫的程式
1. **`refit_save.py`（一次性，CT-rate 3080）**
   - 沿用 `cg_heads.py`、`cg_bprobe.py`、`cg_gs.py`、`cg_biliary.py`、`cg_brlq.py`、`cg_osteo_v15.py` 的 patch 手法：在每支 head 腳本 full-train refit 的 `load_state_dict(bst)` 之後補上 `torch.save(state_dict + mu/sd + view 定義)`。
   - 範圍：
     - tier-A/BD/GS/AP 的 13 個 head：hs、hs_cd、ag、sp、aaa、sbo、bd、bd5、gs_oof、g3b、gbx、gbn、rlq
     - 4 個 region 疾病的 REF E3 head 和 unit head
     - 骨質減少的 6 個 window head、v15 LR、stacker
     - BD5 stacker
   - 估計 2–4 GPU-h。依據：CG transductive 每個 unit 3–4 分鐘，共約 35 個 head。
   - 每個疾病都要通過 val 重現門檻。
2. **`score_one.py`**
   - 每個疾病的特徵腳本都改成「ids 檔只放 1 例」的呼叫方式，或抽成函式。
   - crop + emb 共 rlq、bd5、gs5、gs unit、hn、ath、asc、fa 8 種，必要時加 GS6。
   - 依序：載入 head 權重 → `ib_apply` / `bstack_apply` / 各 joblib → Platt → status。
   - 骨折：照 `manifest.json` 的 `scoring_order` 寫單例 driver，用 `s2/scripts/prep_s2.py` / `cg_frac_rows.py` 的邏輯組出單列的 `v15`、`l`、`bone`、`rib` matrix。`frac15_ft` / `pv15_ft --score` 是 sandbox 寫法，要小修成只算新 id，不要連同約 4.9k 筆 Merlin val 一起算。
3. **常駐 worker（建議）**：3–4 個 nnU-Net（297、292、295、291）和 FT encoder 不要每例冷啟動。單例跑時，主要成本會是 10 多個 process 的冷啟動，每次 10–30 s。

### 3.5 分類時間估計（3080）
- 共用 TS297 + emb + bones：6 s。v15：3–5 s。ribs15：5–8 s。8 種 crop：CPU 數秒，emb 每種 < 1 s。GS6（約 1/5 的例子）：3 s。
- 骨折 CPU crop 鏈：10–30 s。FT 與 PE 特徵：約 1–5 s。手工特徵：CPU 合計約 5–10 s。head 和 stack：< 2 s。
- **熱 worker 約 40–70 s；全部冷啟動約 2–4 分鐘。**

## 4. 注意力圖（E3_late voxel CAM）

| 項目 | 內容 |
|---|---|
| 程式 | `use_merlin_dataset/demo_attention/cam_merlin.py`（CT-rate）→（舊網格才需要）`export_to_cases.py` → Mac `fill_case_json.py`（只填 `attention` 欄位） |
| head | `CGI/model/E3_late.pt`（expB，3 seeds；`infer_head.py`），encoder 是 TS297 |
| 輸入 | 第 2 段的 `prep/<id>.npz`、`patches/<id>.json`、`masks/<id>.nii.gz`，以及 cached `emb/`、`emb_bones/`。cached emb 只用來做 cos check 和 level shift 的 s_cache；這份 cached emb 必須是第 2 段剛產生的那一份。 |
| 輸出 | ct、units_label、att_<14>、labels.json、attention_meta.json、cam_checks.json |
| 時間 | 約 5 s/case（3080），encoder 已載入 |
| 缺口 | ① `DATA_ROOTS`、`EMB`、`BEMB` 寫死在 A6000 備份路徑，要改成參數，指向第 2 段的單例輸出。② 直接輸出到 `cases/<id>/`，不做 export 重採樣。③ 把 `fill_case_json` 的邏輯併進 case 組裝；器官缺席時 attention 設為 null。④ 注意 `attention.units[].contrib` 是 E3 logit，而 `prob` 來自 production。兩者可能不一致（例如 AC421364e 的脂肪肝：E3 prob .207，production .031）。UI 文案要說明「熱圖 = E3 模型的注意力」。 |

## 5. 報告：method 4 A+（`T_unit_gt_pil`）

### 5.1 prompt 欄位（text-only，不用 image token；由 `report_gen/method4/build_jsonl.py` 組成）
1. 檢查描述：phase、scanner manufacturer/model
2. `Patient:` age、sex
3. `Image classifier probabilities (0-1):` 14 項。用第 3 段的 Platt 校正 prob，推論時直接寫入。
4. `Image measurements:`
   - aorta max diameter (cm)：`AC/aaa/aaa_extra.py` 的 `abd_eq_rmax`，用 `method1/measure_calibration.json` 的 `aaa_cm` 做線性校正
   - spleen CC length (cm)：`AC/splenomegaly/sp_geom.py` 的 `sp_cc_main_cm`，用 `spleen_cm` 校正
   - spleen volume (mL)：同一支腳本的 `sp_ml`
   - liver HU、spleen HU：`AC/biliary/bd_hu.py`，即 `hu_all_final.csv`
   - aortoiliac wall calcification（max HU、≥300 HU 的 voxel 數）：`nu_hufeat` 的 4 個 crop，取 max 與 n300 總和（見 `build_jsonl.load_hu`）
   - 這些量測大多已經是分類特徵腳本的副產品，可以直接共用。
5. `Unit-level probe scores (0-1):` right/left kidney hydronephrosis；vertebral fracture T8–L5 逐節
6. `Grade probe scores (0-1):` 脂肪肝、腹水、動脈硬化的「moderate or worse」。只有該病 prob ≥ 門檻時才列出。門檻在 `M4/improve/probe_pillar/unit_cue_pillar.json`：kid .29、vert .24、hs .32、asc .37、ath .45。
7. 任務指令

**L1 HU 不在 A+ 的 prompt 裡**。網站 measurements 若要顯示 L1 HU，另外由 `cg_l1hu.py` 或 `osteoporosis_hu_work` 的方法計算。

### 5.2 per-unit / grade cue 建構
- **OWL unit probe（有存）**：`M4/improve/probe/kidney_logistic_trainfull.pt`、`vertebra_mlp_trainfull.pt`、`meta.npz`（`improve/unit_probe.py`）。kidney 的輸入是 organ3 + hn crop token；vertebra 的輸入是 vert15 + bone3 token。
- **Pillar 堆疊（沒存）**：`pillar/optionA/optA.py` + `build_aplus.py`。
  - kidney：LR(OWL unit logit, Pillar unit logit, 側別)
  - vertebra：同上，再加每節幾何量測（geom15 / vert15）
  - grade：LR(OWL prob + Pillar organ probe [+ 肝−脾 HU])
  - 目前只有 `probe_scores_pillar.csv`，要在 train 上重 fit 並存檔。CPU 幾分鐘，納入 `refit_save.py`。
- **Pillar-0**
  - 權重：CT-rate `/media/daikso/Tony/models/Pillar0-AbdomenCT`（356 MB，用 `PILLAR_WEIGHTS` 本地載入）
  - 程式：`use_merlin_dataset/pillar/extract.py` + `pillar_common.py`，需要 TS total mask，可以直接用第 2 段的 mask
  - 時間：約 1–2 s/case（GPU 0.95 s），**峰值 6.75 GB → 3080 可以跑**，但要和 TS / encoder 依序執行，不能同時常駐

### 5.3 LLM
- **base**：Lingshu-7B（Qwen2 LLM 部分，`qwen2_from_vlm`），bf16。nano5b 上已有 `/work/u3254574/Tony/models/Lingshu-7B`。
- **LoRA**：`M4/runs/T_unit_gt_pil/best/lora`（155 MB，r16/α32，text_only）。**nano5b 上還沒有，要複製過去。** `runs/T_gt/best` 可以當備援。
- **程式**：`report_gen/method4/infer.py --llm … --run …/best --data <one>.jsonl --out gen.jsonl`。輸出 `{findings{disease: sentence}, raw}`，raw 是 `[keys] sentence` 行，網站的 `sentences_all` 就是從這裡解析出來的。
- **時間**：A6000 batch 8 時約 1.2 s/case。單例估計：載入約 1 分鐘，生成 10–20 s。另外加上 sbatch 排隊時間（dev partition，未量測）和 Spark 跳板約 1–2 s。
- **缺口**
  1. `build_one_prompt.py`：從 `build_jsonl.py` 抽出 prompt 組裝；輸入是第 3 段的 prob、量測、cue。
  2. 遠端 runner：`rsync` prompt.jsonl → `ssh <host> sbatch --wait run_m4.sh` → 取回 gen.jsonl。主機、partition、env 都寫在設定檔，方便之後換主機。
  3. **中文翻譯**：demo 用的是手寫的 `TR` 對照表（`build.py`）。新句子沒有對照，需要另外處理。可選方案：用 method-1 sentence bank 的中譯；或請 Spark 上的 Qwen（:8003）翻譯；或先只顯示英文。**要請使用者決定。**
  4. impression：照 `build.py` 的規則，用 positive 類別對應的生成句組成。

## 6. case.json 組裝
新寫 `assemble_case.py`，以 scratchpad 的 `build.py` 為範本，去掉 GT 和 Merlin metadata 的部分：
- findings：prob、門檻、status
- report：生成句、中譯、impression
- measurements：加上 `_notes`
- attention：取自 `attention_meta`
- 另外追加一列到 `index.json`

---

## 7. 建議的 v1 最小 pipeline 與延遲

**前置（一次性，demo 前完成）**
- `refit_save.py`：把 production 全部的 head 和 stacker 存檔，並逐疾病通過 Merlin val 重現門檻。約 2–4 GPU-h，在 3080 上跑。
- 把 LoRA 和 `unit_cue_pillar.json` 複製到 LLM 主機。
- 寫好 `score_one.py`、骨折單例 driver、`build_one_prompt.py`、`assemble_case.py`。

**每例流程**（CT-rate 常駐 worker；3–4 個 nnU-Net 和 FT encoder 依序載入）

| # | 步驟 | 主機 | 時間（熱 / 冷） |
|---|---|---|---|
| 1 | 上傳；DICOM 選 series 並轉 NIfTI；寫 QC | CT-rate CPU | 10–30 s |
| 2 | TS297 + 5-window emb + 17 骨 unit | 3080 | 6–12 s / +30 s |
| 3 | 1.5 mm 子 pipeline（v15、ribs15、骨盆、GS6）+ 8 種 crop emb + 骨折 CPU crop 鏈 + 手工特徵與量測 | 3080 + CPU | 40–70 s / 2–4 min |
| 4 | head → stack → Platt → status（14 項） | CPU | < 2 s |
| 5 | E3 CAM（14 張 att） | 3080 | 約 5 s |
| 6 | Pillar-0 + per-unit / grade cue | 3080 + CPU | 2–3 s |
| 7 | A+ prompt → sbatch Lingshu-7B + LoRA | nano5b（可換） | 排隊時間 + 約 1 分鐘載入 + 10–20 s |
| 8 | 中譯 + 組裝 `case.json` / `index.json` | Mac 或 CT-rate | 數秒（若用 LLM 翻譯，約 10–20 s） |

**預估總延遲**
- 熱 worker：視覺段（1–6）**約 1–1.5 分鐘**，報告段（7–8）**約 1.5–3 分鐘**（主要取決於 Slurm 排隊），合計約 **3–5 分鐘/例**。
- 全冷啟動：約 **5–8 分鐘/例**。
- 建議 UI 分階段顯示：分類、熱圖、量測先出來，報告草稿之後再補上。

**風險與需要使用者決定的事項**
1. 骨折和骨質減少的 1.5 mm 成員在 3 mm 輸入上有分布偏移（CG 上骨折 .800，舊 C3 .817）：要做 per-site 校正，還是改用 C3？
2. 新生成句的中譯方案。
3. NIfTI 上傳沒有 metadata 時，phase、age 等欄位寫 unknown。
4. 熱圖（E3）和 prob（production）來源不同，UI 要標示。
5. CT-rate 上目前有其他 CPU 工作（`fx_thin_extract`、`j2_extract`），進入 GPU 階段時會搶 3080，要排程協調。
