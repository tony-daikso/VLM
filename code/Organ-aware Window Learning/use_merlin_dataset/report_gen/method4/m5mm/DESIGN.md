# Merlin 5 mm 重做：M2 / W1 特徵管線設計文件

日期：2026-11-30｜性質：唯讀調查與設計（沒有改任何既有程式、沒有連 taipei1、沒有提交 job、沒有處理資料）

## 0. 摘要

已定決策（使用者 11-30）：Merlin 全面改用模擬 5 mm 輸入（boxcar slab，同 CT-RATE）；拿掉 vert15、rib15；第一輪只做 M2 與 W1 實際用到的部分；LLM 整條 S1 → Y2 → Z1 → W1 重訓，M2 = Y1 + 混合 list 前綴；test 全程鎖定。

| 項目 | 結論 |
|---|---|
| 新 token layout | 每例 **914 × 448**（= 1082 − vert15 60 − rib15 108）：organ3 60 + bone3 102 + rib3 108 + region-unit 644。unit 數仍是 60、影像 token（n_img）仍是 140、q=3 的 unit 仍是 20 個，所以 LLM 端 prompt 長度完全不變 |
| 下游必改程式 | `pack_features.py`、`tr_units.py`（UNITS 的 members 與 docstring）、`build_unit_labels.py`、`m4_common.py`（LR_PAIRS / RES_GROUPS 的殘留項）；`build_tr_data.py` 只需改路徑常數，邏輯不用動（layout 由 token_meta 推導） |
| 不受影響 | prompt 範本文字、cue_gt 生成邏輯、Y1 的 list 格式、`tr_model`（T、n_img 由 layout 推）、`mix_list`、`calib_list`、W 組 QA 資料（文字來源）、targets_v2、labels_disease14 |
| 最大的隱藏工作 | prompt 的 **14 類分類器分數**（`scores_trval_prob.csv`）來自一整套 OWL head stack，其中骨折、骨質減少、膽結石的正式最佳版本依賴 1.5 mm 重分割／微調 encoder。必須在 5 mm 特徵上整套重建（train 5-fold OOF + val 全 train refit + Platt + threshold + pools）。這比抽特徵本身更重，見 §2.3 與決定點 D2 |
| RADAR / Pillar 依賴 | 追到 oof、method1、m4ext、build_jsonl、build_cue_gt、build_tr_data、Y1/W/T 的資料流為止，**沒有任何一條路徑依賴 RADAR 或 Pillar**。檔案裡的 `radar` 只是 A6000 的 conda env 名稱。Pillar 只出現在 pillar_arm、P_gt、A+ grade cue、unit probe 的 Pillar 版本，都不在 M2/W1 範圍 |
| 平行化 | 以 split.csv 的 train+val（20,364 例）排序後 `ids[i::N]` 分片，Slurm array；階段 S0 vol5（CPU）→ S1 TS + prep + organ3/bone3/rib3 抽取（GPU）→ S2 region-unit crop（CPU）+ 抽取（GPU）→ S3 量測（CPU）→ S4 打包。估計總 GPU 約 55 GPU-h、CPU 約 400 CPU-h（估計值，需 1-GPU benchmark 驗證） |
| 需使用者決定 | D1 原始 CT 怎麼到 taipei1；D2 14 類分數重建的範圍；D3 5 mm 遮罩品質對照（是否允許與舊薄切遮罩比）；D4 骨折分數替代方案；D5 vert/rib token 變少是否補償（q 值）；D6 taipei1 環境與資料政策。詳見 §6 |

---

## 1. Token layout

### 1.1 目前（thin）每例 1082 × 448 的精確組成

來源：`report_gen/method4/pack_features.py`（docstring 與程式內容交叉核對）；`PLAN.md` §1.1。每個向量 = TS Dataset297 encoder stage 1–3 各自 L2 normalize 後串接（64+128+256 = 448）。

| # | 群組 | 組成 | token 數 | tok 範圍（舊） | 來源檔（A6000 `mw_exp/` 之下） |
|---|---|---|---|---|---|
| 1 | organ3 | 12 器官 × 5 window（mean）。器官順序 = `organ_map.yaml`：liver, spleen, pancreas, kidney_left, kidney_right, gallbladder, stomach, adrenal, aorta, small_bowel, colon, lumbar_spine；window = baseline, soft_tissue_L40_W400, liver_L60_W150, narrow_abd_L40_W250, bone_L400_W1800 | 60 | 0–59 | `outputs_final/emb/<window>/<id>.npz`（`emb[12,448]`、`organ_present`） |
| 2 | bone3 | 17 骨骼單元 × 3 window（baseline, soft_tissue, bone）× {mean, max}。單元順序 = `organ_map_bones.yaml`：T8…L5（10）、ribs_left、ribs_right、sacrum、hip_left、hip_right、femur_left、femur_right（pack 時依 `organ_names`） | 102 | 60–161 | `outputs/emb_bones/<window>/<id>.npz`（`emb`、`emb_max` [17,448]） |
| 3 | rib3 | 18 肋骨單元（rib_{left,right}_{1_4,5…12}）× 3 window × {mean, max} | 108 | 162–269 | `outputs/emb_ribs/<window>/<id>.npz` |
| 4 | **vert15**（移除） | T8–L5 1.5 mm × 3 window × {mean, max} | 60 | 270–329 | `outputs_vert15/merged_final/emb15/<id>.npz`（`emb[10,3,448]`、`emb_max`、`present`） |
| 5 | **rib15**（移除） | 18 肋骨 1.5 mm × 3 window × {mean, max} | 108 | 330–437 | `outputs_ribs15/emb15/<id>.npz` |
| 6 | region-unit（ru_*） | 9 組 crop，每組 [K, R, W] × {mean, max}，見下表 | 644 | 438–1081 | `outputs_final/region_units/<u>/emb/<id>.npz`（`emb[K,R,W,896]`，896 = mean‖max） |

region-unit 9 組（pack 的 `RU` 字典順序即 token 順序；`present` 只有 K 維，沒有 emb 的檔當整組缺）：

| 群組名 | K×R×W | token | 舊 tok 起點 | 新 tok 起點 | 意義（K 維） | 來源目錄 |
|---|---|---|---|---|---|---|
| ru_hydronephrosis | 2×4×5 | 80 | 438 | 270 | k0 右腎竇、k1 左腎竇 | `region_units/hydronephrosis/emb` |
| ru_ascites | 3×4×5 | 120 | 518 | 350 | k0 Morison、k1 脾周、k2 骨盆陷凹 | `region_units/ascites/emb` |
| ru_atherosclerosis | 4×2×6 | 96 | 638 | 470 | k0 腎下主動脈、k1 分叉、k2 右總髂、k3 左總髂 | `region_units/atherosclerosis/emb` |
| ru_free_air | 2×4×6 | 96 | 734 | 566 | k0 橫膈下、k1 前腹 | `region_units/free_air/emb` |
| ru_gallstones | 1×3×7 | 42 | 830 | 662 | k0 膽囊 | `region_units/gallstones/emb` |
| ru_bile_duct | 1×3×5 | 30 | 872 | 704 | k0 肝門 | `region_units/bile_duct_r2/emb` |
| ru_bowel | 2×3×5 | 60 | 902 | 734 | k0 胃竇、k1 十二指腸 | `region_units/bowel_obstruction_r2/emb` |
| ru_pelvis_fx | 4×2×5 | 80 | 962 | 794 | k0 右髖臼、k1 左髖臼、k2 恥骨、k3 薦椎 | `region_units/fracture_pelvis_r2/emb` |
| ru_rlq | 1×4×5 | 40 | 1042 | 874 | k0 右下腹 | `appendicitis_rlq_unit/emb_rlq` |
| 小計 | | 644 | | | | |

token 內部順序：organ3 = 器官 × window；bone3/rib3 = 單元 × window × pool；ru = k × r × w × pool（pool 最內層）。算式核對：60 + 102 + 108 + 60 + 108 + 644 = 1082 ✓。

### 1.2 新 layout（無 vert15 / rib15）

| 群組 | token 數 | 新 tok 範圍 |
|---|---|---|
| organ3 | 60 | 0–59 |
| bone3 | 102 | 60–161 |
| rib3 | 108 | 162–269 |
| region-unit（9 組） | 644 | 270–913 |
| **合計** | **914** | 每例 fp16 約 0.82 MB；20,364 例約 16.7 GB（打包一份、unit 順序再一份，共約 33 GB） |

我用現有 `tr_units.build_layout` 做了乾跑（只算 token 數，不讀任何資料）：舊 1082 與新 914 都得到 **60 units、n_img = 140、20 個 q=3 的 unit**。vert_* 的 token 由 12 變 6、rib_* 由 12 變 6，仍低於 `large_from=20`，所以 q 仍為 2。結論：LLM 端 prompt 結構、序列長度、aux head 形狀（[N, 2 層, 60, 14]）都不變，舊的 Y1/W 訓練腳本可直接沿用。

### 1.3 unit_layout.json 與 token_meta_unit.csv 結構

`build_tr_data.py` 由 `features/token_meta.csv`（pack 產生）呼叫 `tr_units.build_layout` 產出：

- `data/unit_layout.json`：`{order: [原 tok 索引，依 unit 順序], units: [{key, label, members: ["group/unit"…], start, end, n_tok, q, aux: {disease: "unit"|"case"|"case_bone"}}], n_img, n_units, q_small=2, q_large=3, large_from=20, token_meta_md5}`。
- `data/token_meta_unit.csv`：欄位 `tok, orig_tok, unit_key, group, unit, region, window, pool`，列順序 = unit 順序（`tok` 為新索引）。
- `features/<id>.npz`：`tok[order]`、`mask[order]`（重排，`tok` fp16 [914,448]、`mask` bool [914]）。
- 新 layout 下 `members` 的變化：`vert_<L>` 由 `["bone3/<L>", "vert15/<L>"]` 變 `["bone3/<L>"]`；`rib_<side>_<n>` 由 `["rib3/…", "rib15/…"]` 變 `["rib3/…"]`。其他 unit 完全不變。`token_meta_md5` 會變，所以 W/Y/T 的 manifest 檢查（layout_md5）會要求整條重訓，與決策一致。

unit 清單（60 個，順序不變）：24 個器官／區域 unit → vert_T8…vert_L5（10）→ sacrum、hip_right、hip_left、pubic、femur_right、femur_left（6）→ ribs_right、rib_right_{1_4,5…12}、ribs_left、rib_left_{…}（共 20）。

### 1.4 拿掉 vert15 / rib15 後的下游修改清單

路徑皆相對 `use_merlin_dataset/report_gen/method4/`。

| 檔案 | 位置 | 修改 |
|---|---|---|
| `pack_features.py` | docstring、`meta +=` 的 vert15 / rib15 兩段、迴圈內的 `for path, nu, nw in (("outputs_vert15…"), ("outputs_ribs15…"))` 區塊 | 整段刪除；`MW` 與 `SPLIT`、`OUT` 路徑換成新目錄（§4）；assert `T == 914` |
| `token_route/tr_units.py`（共 5 份拷貝：`token_route/`、`code_Y1/`、`code_Y2/`、`code_Z/`、`code_W/`；Y1 與主檔 diff 為空，其餘需逐一確認） | `UNITS` 裡 vert_* 的 `[("bone3", lv), ("vert15", lv)]` 與 rib_* 的 `[("rib3", …), ("rib15", …)]`；模組 docstring「1,082」 | 去掉 vert15 / rib15 成員；5 份保持同一份（建議新建單一正本，其餘 symlink 或複製後比對 md5） |
| `build_unit_labels.py` | `ORGAN["osteopenia"]` 的 `vert15/*`、`FX_ALL` 的 `vert15/*` 與 `rib15`、`case_units()` 中 fracture 的 `keys += [f"vert15/{lv}", …]`、`rib3/…, rib15/…` | 刪 vert15 / rib15 鍵。標籤由報告文字推導，不依賴影像，數字（unit_label_stats）不變；現行程式遇到不在 token_meta 的鍵會自動丟棄，所以不改也不會壞，但建議明確刪除並重跑一次 |
| `m4_common.py`（及 `code_*/m4lib/m4_common.py` 拷貝） | `LR_PAIRS += … ("rib3","rib15")`、`RES_GROUPS` 的 `("vert15","*")`、`("rib15","*")` | 刪除殘留。LR_PAIRS 只在 `--lr-flip-prob`、RES_GROUPS 只在 `--resampler-groups` 使用，token route 不用，但留著會在改用時查無此 token |
| `token_route/build_tr_data.py` | 常數 `M4`（寫死 nano5b 備份路徑）、docstring「1082」、`write_feature` 的 shape assert（已用 `len(order)`，不必改） | 只改 `--m4` 預設路徑與 docstring；`aux_triplets` 的「members disagree」檢查在單成員 unit 下自動通過 |
| `token_route/code_Y1/tr_model.py`、`code_Y2/tr_model.py` | docstring「[B, 1082, 448]」 | 只改文字；T 由 layout 推導 |
| `improve/unit_probe.py`（第 7、48、122 行附近） | `vert = by[("vert15", lv)] + by[("bone3", lv)]` | 第一輪不用（它產生 unit probe line，M2/W1 的 prompt 沒有這行）；若日後要用，改為只用 bone3 |
| `smoke_test.py`、`code/` 舊版、`probe_attr/bone/*`、`probe_tokens/adapter_U_gt/extract_adapter.py`、`pillar_arm/pillar_units.py` | 含 vert15/rib15 字樣 | 舊 arm，第一輪不動；在 m5mm 資料夾不要引用 |

### 1.5 因此刪除或改以 bone3/rib3 為基礎的項目

| 項目 | 處理 |
|---|---|
| 逐椎 token（vert15）、逐肋 token（rib15） | 刪除；逐椎／逐肋 unit 改只由 bone3 / rib3 的 6 個 token（3 window × mean/max）供應 |
| Y1 / M2 list 中的逐椎（T8–L5）與逐肋骨折標記 | **保留格式**（unit 鍵與 label 不變），訊號來源降為 5 mm 的 bone3 / rib3；預期準確度下降，舊的 level 35% 等數字不可比較（本來也已作廢） |
| aux 標籤（X2 / Y 系列的 per-unit abnormal） | 標籤不變（來自 targets_v2 文字）；vert unit 的 `fracture: "unit"`、rib unit 的 `fracture: "case_bone"` 照舊 |
| unit probe line（"Unit-level probe scores"：逐腎水腫、逐椎骨折機率） | 第一輪不做；其逐椎部分依賴 vert15，日後要做需以 bone3 重訓 probe |
| Grade probe line（A+，Pillar-0 stack） | 第一輪不做（Pillar 範圍外） |
| m4ext 的 `bmd_*`、`v_g15_*`（1.5 mm 椎體幾何、L1 梯形骨小梁 ROI HU） | 作廢；M2/W1 的 prompt 沒有用到 m4ext（只有 `improve/build_v3_data.py` 與 fill-14 實驗用）。其餘 m4ext 單元量測（體積、HU、z 範圍）可在 3 mm prep 上重算，但第一輪不需要 |
| 骨質疏鬆 HU 標籤（`osteoporosis_hu`，1.5 mm L1 ROI） | 作廢，prompt 沒有用到 |
| 評估：椎體節段 exact-set（`vert_set_exact`）、肋骨側別／第幾根、held-out「骨折部位」 | 評估程式不用改（以報告文字為準），只是基準數字要重跑；骨折相關 held-out 屬性的預期較差，先記下來 |

---

## 2. prompt 內的量測值與 14 類分類器分數

### 2.1 prompt 組成（`build_jsonl.make_prompt`，prompt v1）

固定文字 + 以下欄位。**題目不含切片厚度，prompt 範本文字不需改**。

| 欄位 | 內容 | 來源 | 是否受 5 mm 影響 |
|---|---|---|---|
| 期相、機型 | `phase`、`manufacturer`、`manufacturermodelname` | `disease14/metadata.csv`（DICOM 中繼資料） | 否 |
| 年齡、性別（`--demographics`） | metadata | 同上 | 否 |
| `<image>` | 展開為 unit 區塊（Y 系列）：60 個 unit 各接 q 個 `<|image_pad|>` | OWL token（§1） | 是（token 重抽） |
| 14 類分類器機率 | `Image classifier probabilities (0-1): …`（train = 5-fold OOF、val = 全 train 模型，Platt 校正；cue_gt_dropout 於訓練時用報告標籤重建） | §2.3 | 是（需整套重建） |
| 量測 1：腹主動脈最大徑 | `abdominal aortic max diameter X cm` | `analysis_aaa/scripts/aaa_geom.py`（欄 `abd_eq_rmax`，3 mm prep + 3 mm TS 遮罩）→ `measure_trval.csv` → `method1/measure_calibration.json`（train 上對報告 cm 的線性校正） | 是（遮罩與 prep 都改） |
| 量測 2、3：脾臟頭尾長與體積 | `spleen craniocaudal length`（`sp_cc_main_cm`，線性校正）、`spleen volume`（`sp_ml`） | `analysis_splenomegaly/scripts/sp_geom.py` → 同上 | 是 |
| 量測 4、5：肝 HU、脾 HU | `liver N HU`、`spleen N HU` | `analysis_biliary/scripts/bd_hu.py` → `hu_all_final.csv`（欄 `liver_hu`、`spleen_hu`；「EDT 版」同值補齊檔） | 是 |
| 量測 6：主動脈到髂動脈管壁鈣化 | `max N HU, M voxels >=300 HU` | `region_units/scripts/nu_crop.py ath` 的 `hu_feats` → `nu_hufeat.py` → `hu_feats.csv`（欄 `nh_<seg>_max`、`nh_<seg>_n300`，取四段 max 與 n300 加總） | 是 |
| 任務句 | 「Write the report sentences about these 14 findings …」 | 固定 | 否 |

`measure_trval.csv` 欄位：study_id, split, abd_eq_rmax, abd_major_rmax, abd_minor_rmax, infra_eq_rmax, infra_minor_rmax, all_eq_rmax, a_top_at_fov, a_bot_at_fov（aaa_geom），sp_ml, sp_cc_cm, sp_cc_main_cm, sp_touch_lo, sp_touch_hi（sp_geom）。此檔的合併腳本在 repo 中找不到；內容就是兩支腳本輸出的 study_id 對齊合併，需補一支 `merge_measure.py`（見 §3）。

校正：`m1_assemble.calib_measure` 用 train 的報告文字量測（`abdominal_aortic_aneurysm__detail.diameter_cm`、`splenomegaly__detail.length_cm`）對 `abd_eq_rmax/10`、`sp_cc_main_cm` 做一次 `np.polyfit`。報告文字不是影像，所以這個線性校正在 5 mm 下要用 5 mm 量測重擬合（a、b 會變），不可沿用舊 json。

### 2.2 TS mask → HU／幾何量測在 5 mm 下如何重算

四支量測腳本都以 `(prep_dir, mask_dir)` 為輸入，吃的是 **3 mm 網格**的 `prep/<id>.npz`（hu, units, affine）與 `masks/<id>.nii.gz`（TS total，同一網格）。它們不碰原始 CT。因此只要 prep 與 mask 由 5 mm 輸入產生（§3 S1），**量測腳本本身不用改**，指令也不用改。需注意：

- `sp_geom.py` 的 `VX = 0.027`（3 mm 等方體素 mL）仍成立，因為 prep 仍重採樣到 3 mm 網格。
- 5 mm 輸入經 TS `change_spacing` 上採樣到 3 mm（z 方向線性內插），3 mm 網格上的 z 解析度其實是 5 mm；脾臟長度、主動脈徑這類 z 方向量測的雜訊特性會變，所以線性校正必須重擬合（見上）。
- 遮罩必須與 prep 同網格（crop 腳本檢查 `m.shape != hu.shape` 會直接跳過該例，見 §3 S1 的陷阱）。

### 2.3 14 類分類器分數：來源與 5 mm 重建

現行來源鏈：`mw_exp/outputs_final/...` 各疾病正式最佳模型的 train OOF + val 分數 → `oof/assemble_scores.py`（→ `scores_trval.csv`）→ `oof/calibrate.py`（train OOF 上 Platt；→ `scores_trval_prob.csv`、`calib.json`）→ `method1/m1_thresholds.py`（train OOF 的 F1 最佳門檻 `t_f1`，→ `thresholds.csv`）→ `build_cue_gt.py`（`cue_gt.json`：train 標籤、`pools`、`thresholds`）。`oof/complete_*.py` 是補齊缺列（unclear 的研究）的工作。

各疾病在現行 `assemble_scores.py` 的正式分數與 5 mm 可行性：

| 疾病 | 現行正式分數 | 1.5 mm / thin 依賴 | 5 mm 重建方式（建議） |
|---|---|---|---|
| 脂肪肝 | integrated_best stack（E3_late + 肝‖(肝−脾) head + 肝脾 HU，GBM） | 無 | 重跑：E3_late 用 organ3 5 mm token；HU 用 `hs_hu.py`／`bd_hu.py` 的 5 mm 重算 |
| 膽囊切除術後 | integrated_best stack（E3_late、膽囊體積、膽囊窩、手術夾） | 無 | 同上，特徵腳本在 `integrated_best/scripts/analysis_code/` |
| 脾腫大 | integrated_best stack（E3_late + `sp_geom`） | 無 | 同上 |
| 腹主動脈瘤 | integrated_best stack（E3_late + `aaa_geom`） | 無 | 同上；val 陽性只有 32 例 |
| 腸阻塞 | integrated_best stack（E3_late、胃 head、`sbo_feat`） | 無 | 同上 |
| 腎水腫 | region_units/hydronephrosis「REF＋全部單元頭」 | 無（3 mm crop） | 重跑 `ru_stack.py` |
| 腹水 | region_units/ascites「REF＋U_org」 | 無 | 同上 |
| 游離氣體 | region_units/free_air「REF＋全部單元頭」 | 無 | 同上 |
| 動脈粥狀硬化 | region_units/atherosclerosis「REF＋全部單元頭＋HU」 | 無 | 重跑 `nu_stack.py`（HU 用 §2.1 的 `hu_feats.csv`） |
| 闌尾炎 | appendicitis_rlq_unit「REF＋U_rlq_cs」（LR 堆疊，`assemble_scores.appendicitis()` 重算） | 無 | 重跑 `rlq_probe.py`／`rlq_eval.py` |
| 膽管擴張 | integrated_best BD5 stack | `bd15`（1.5 mm 肝門 crop）已暫停、未採用，BD5 為 3 mm | 重跑 BD5（crop 由 3 mm prep 產生） |
| 膽結石 | region_units/gallstones「Exp N N_U」（保守值 .881） | **GS6：1.5 mm 膽囊重分割**；gs15_ft（1.5 mm crop + 微調 encoder）未被採用 | 重跑 N_U，**但 `nu_crop.py` 不得設 `GS6_SEG`**（那是 1.5 mm 重分割）；膽囊太小時走「預期膽囊窩」fallback |
| 骨質減少 | osteopenia_v15「5win + v15」 | **v15 = 1.5 mm L1–L4 逐節 head** | 改為 5win only（organ3 `lumbar_spine` 5 window logit）；v15 部分刪除 |
| 骨折 | `outputs_fracture/push90b/a6x10w2_tv7`（.897） | **重度依賴 1.5 mm**：1.5 mm 椎體微調、拉直肋骨 tile、後方附件 PE 頭、pelvis15_ft | 無法重現。需新建 5 mm 版（bone3 / rib3 / ru_pelvis_fx token 的 MIL head，沿用 expB `E3_late_max` 配方），詳見決定點 D4 |

**RADAR / Pillar 依賴確認**：在 `report_gen/oof`、`report_gen/method1`、`report_gen/m4ext`、`mw_exp/outputs_final/integrated_best`、`region_units`、`mw_exp/src` 全部以 grep 追查 `pillar`、`radar`：只有 shell 腳本裡 A6000 的 `~/miniconda3/envs/radar/bin/python`（conda env 名稱）與 integrated_best/report.md 的 sklearn 版本註記；`method1` 的輸入只有 OOF 機率、報告標籤、`measure_trval.csv`；`m4ext` 輸入只有 3 mm prep 與 TS 遮罩。**結論：14 類分數、量測值、threshold、pools 都不依賴 RADAR 或 Pillar。** Pillar 只在 `method4/pillar_arm`、`probe_tokens/P_gt`、`token_route_eval/probe/builders/p_gt.py`、`improve/pil_cue.py`、`improve/build_unit_data.py`、`m4_common` 的 UNIT/GRADE 區段（A+ grade probe、Pillar-0 stack），而 `build_tr_data.py` 在遇到 UNIT/GRADE/ATTR 行時會直接 `SystemExit`，等於把這些排除在 token route 之外。

**建議的 14 類分數重建分層**（對應決定點 D2）：

| 層級 | 內容 | 工時估計 | 風險 |
|---|---|---|---|
| T1（最小，建議第一輪先做） | 對 914 個 token 做統一配方：每病一個 OWL head（organ3 + 相關 unit 的 E3_late／區域 head），LR 或 HistGB，train 5-fold OOF → val 全 train refit → Platt → `t_f1` → pools。不做病別手工 stack | 數小時 CPU（特徵已備妥後） | 分數品質低於舊 stack（舊 14 病 val 平均約 .92），但 M2/W1 模型本來就「照抄 cue」（Check B），分數品質直接影響結果，需在報告中說明 |
| T2（完整） | 依上表逐病重跑 integrated_best / region_units / rlq / BD5 stack，骨質減少 5win-only，骨折新建 | 數天（腳本多半寫死 A6000 路徑與目錄結構，需逐支改路徑） | 工量大；但只用 3 mm prep 與 5 mm 特徵，不涉及 thin |

OOF 折（fold）必須沿用同一組：現有 stack 用 E3_late OOF 的 fold 欄位（`ib_core` 說明「the finding's own folds」）。5 mm 版要先固定一份 `folds.csv`（以 train 的 patient-wise 隨機 5 折），所有 head 共用，並存檔。

---

## 3. 每階段在 5 mm 輸入下的改動

統一輸入：`vol5/<id>.npz`（`a5_prep.py` 的格式：`hu` blosc2 int16 (X,Y,Z)、`affine`、`shape`、`native_zooms`、`sim`）。z = 5.0 mm、canonical RAS、面內原生（< 0.6 mm 才 2×2 binning，Merlin 面內約 0.7–0.9 mm 通常不 bin）。

### 3.0 共用規則

- 所有階段的 id 清單 = `split.csv`（Merlin 官方 patient-wise；`study_id, split`）過濾 `split in (train, val)` 後排序，共 20,364 例（train 15,309 + val 5,055）。清單檔 `lists/ids_trval.txt`；任何程式只認這個清單，test id 從頭到尾不出現在任何清單、任何檔名。
- 分片慣例沿用 `mw_exp/src/common.shard`：`ids[i::N]`（`--shard i/N`）。
- 每個輸出皆 atomic 寫入（`.tmp` → rename）、可續跑（檔案存在即跳過）、失敗記入 `logs/failed_<stage>.jsonl`。

### 3.1 階段總表

| 階段 | 腳本入口（新／沿用） | 輸入 | 輸出 | 需要改的地方 |
|---|---|---|---|---|
| S0 vol5 模擬 | **新** `m5mm/src/m5_prep.py`，import `use_CT-rate_dataset/owl18/all5mm/src/a5_prep.py` 的 `simulate`、`slab_matrix`、`slab_affine`、`bin_inplane`、`pack`、`load_vol5` | Merlin 原始 `merlin_data/<id>.nii.gz`（LAS，thin，median 1.25 mm） | `vol5/<id>.npz` + `logs/prep5_log.csv` | `a5_prep.py` 的 `ct_rel()` / `_read()` / split 檢查（`volume`、`train/dev`）是 CT-RATE 專用。新腳本以 `merlin_data/<id>.nii.gz` 路徑、`split in (train,val)` 檢查取代，其餘（`_prep` 內 as_closest_canonical → `simulate` → `slab_affine` → `bin_inplane` → `pack` → `np.savez`）原樣沿用。建議不要複製貼上而是 `import a5_prep as P` 後覆寫 `P._read`、`P.A` |
| S1a TS --fast + prep + patches | **新** `m5mm/src/worker5.py` = `mw_exp/src/worker.py` 的 `--engine nnunet` 路徑，輸入改為 vol5 | `vol5/<id>.npz` | `ts5/masks/<id>.nii.gz`（uint8、**3 mm 網格**）、`ts5/prep/<id>.npz`、`ts5/patches/<id>.json`（done marker） | `worker.py` 第 117 行 `raw = nib.load(str(src))` 與其後的 `img = nib.Nifti1Image(np.asanyarray(raw.dataobj)…)`、`set_slope_inter` 改為 `img = a5_prep.load_vol5(path)`；`claim()` 的 inbox 協定改為讀 id 清單分片。`resample_ct`、`seg_nnunet`、`finalize`、`units_from_labels` 全部不改。加 assert：`img.header.get_zooms()[2] ≈ 5.0` |
| S1b organ3 抽取 | 沿用 `mw_exp/src/extract.py`（`embed_case`；或 `a5_gpu.py` 的 `process` + `embed_case` 寫法） | `ts5/prep`、`ts5/patches`、`config_5mm_merlin.yaml` | `owl5/emb/<window_key>/<id>.npz`（5 window，`emb[12,448]`、`organ_present`、`organ_names`） | 新 config：`output_dir`、`ct_dir`、`split_file` 換路徑；`organ_map_file: organ_map.yaml`、`windows.yaml`、`ts_model_dir` 指到 taipei1 的 Dataset297；其餘參數不動（`min_organ_voxels: 100` 在 3 mm 網格上，仍成立） |
| S1c bone3 / rib3 抽取 | 沿用 `extract_bones.py`（`--organ-map organ_map_bones.yaml --emb-subdir emb_bones`；`--organ-map organ_map_ribs.yaml --emb-subdir emb_ribs`） | `ts5/{masks,prep,patches}` | `owl5/emb_bones/<window>/<id>.npz`（`emb`、`emb_max` [17,448]）、`owl5/emb_ribs/…`（[18,448]） | 只改 config 路徑。`load_units()` 已處理遮罩與 prep 網格不一致（regrid），S1a 產生的 3 mm 遮罩不需要 |
| S2a region-unit crop（CPU） | 沿用 `ru_crop.py hn|fa|asc`、`nu_crop.py gs|ath`、`no_crop.py bd|go|frp`、`rlq_crop.py` | `ts5/prep`、`ts5/masks`（`prep:mask` 目錄對） | `units5/<group>/crops/<id>.npz`（`hu[K,S,S,S]`、`regions` packbits、`present`、`hu_feats`） | 程式不改，只改呼叫參數（目錄對）。**例外**：`nu_crop.py gs` 不得設環境變數 `GS6_SEG`（1.5 mm 膽囊重分割）。mask/prep 形狀不同時會回報 `shape` 並跳過，需在驗收檢查 `shape` 數量為 0 |
| S2b region-unit 抽取（GPU） | 沿用 `ru_extract.py`（hn、fa、asc、bd、go、frp）、`nu_extract.py`（gs、ath）、`rlq_extract.py` | `units5/<group>/crops` | `units5/<group>/emb/<id>.npz`（`emb[K,R,W,896]`、`present`、`region_vox`） | 以 `--consume` 或批次跑。window 數：W 為 5 的組用 `windows.yaml` 五個；free_air W=6（`--extra air:-700:1000`）；atherosclerosis W=6、gallstones W=7 需要的 `--extra` 字串在本機 repo 查不到（記錄於當時 4090 的呼叫參數，未入 repo）。**待辦：由 `emb` 現有檔的 W 維與 `windows.yaml` 反推，或詢問使用者**，見 §6 U3 |
| S3 量測（CPU） | 沿用 `aaa_geom.py`、`sp_geom.py`、`bd_hu.py`（輸出 `liver_hu`、`spleen_hu`）、`nu_hufeat.py` | `ts5/prep`、`ts5/masks`；`units5/atherosclerosis/crops` | `feat5/aaa_geom.csv`、`feat5/sp_geom.csv`、`feat5/bd_hu.csv`、`feat5/hu_feats.csv`；**新** `merge_measure.py` → `feat5/measure_trval.csv` | 程式不改。`bd_hu.py` 現行是舊 ball dilation（~14 s/例）；`analysis_biliary/hu_all_final.csv` 是「EDT 版」的同值檔，兩者數值相同，EDT 版腳本位置需確認（`biliary_improve/` 底下），5 mm 重算時優先用較快的 EDT 版。**注意 `nu_hufeat.py` 讀的是 crop 檔（含 `hu_feats`），所以 ath crop 在 S3 前不可刪** |
| S4 打包 | **新** `m5mm/src/pack_features5.py` = `pack_features.py` 去掉 vert15 / rib15 | `owl5/emb*`、`units5/*/emb` | `feat5/main/<id>.npz`（`tok` fp16 [914,448]、`mask` bool [914]）、`feat5/token_meta.csv`、`feat5/manifest.csv` | 見 §1.4。`MW` 前綴改為新根目錄；RU 字典的 `path` 換成 `units5/<g>/emb` 與 `owl5/...`；`WIN5`、`WIN3`、`POOL`、token 順序不變 |
| S5 14 類分數、threshold、cue_gt | **新**（T1）或沿用+改路徑（T2）：`assemble_scores.py` / `calibrate.py` / `m1_thresholds.py` / `build_cue_gt.py` | S4 token、`labels14_trval.csv`（由 `labels_disease14.jsonl` + split）、`folds.csv` | `oof5/scores_trval_prob.csv`、`calib.json`、`method1_5/thresholds.csv`、`measure_calibration.json`、`cue/cue_gt.json` | `build_cue_gt.py` 的 `--scores`、`--thresholds` 參數指新檔；`m1_common.ROOT` / `OUT` 指新資料夾（用 `MERLIN_DATA` 環境變數）；`m1_assemble.calib_measure` 的 `M` 指 `feat5/measure_trval.csv` |
| S6 jsonl 與 token route 資料 | 沿用 `build_unit_labels.py`（改 §1.4）→ `build_jsonl.py` → `build_tr_data.py` | targets_v2（文字）、S5 輸出、S4 token | `m4_5mm/data/{train,val}.jsonl`、`token_route/data/{unit_layout.json,token_meta_unit.csv,cue_gt.json,…}`、`token_route/features/<id>.npz` | `build_jsonl.py`：`FEAT_ROOT`（寫死 A6000 路徑）改用 `--feat-root`；`--hu-liver-spleen feat5/bd_hu.csv --hu-wall feat5/hu_feats.csv --demographics --manifest feat5/manifest.csv`。`build_tr_data.py`：`M4` 常數改指新根。targets、unit_labels 是文字衍生，可沿用既有 targets_v2 檔（見 §5） |

### 3.2 S1 的陷阱：遮罩網格

`mw_exp` 的 region crop 腳本讀 `masks/<id>.nii.gz` 時，要求「遮罩陣列轉置後 shape == prep hu 的 shape」，否則回傳 `shape` 並跳過（`ru_crop.py`、`nu_crop.py`、`no_crop.py`、`rlq_crop.py` 的 `one()`）。

- `worker.py --engine nnunet` 把遮罩存在 3 mm 網格（`img_r.affine`），與 prep 同網格 → 沒問題。
- CT-RATE 的 `a5_gpu.py` 用 TS python API（`fast=True`，不存 lowres），遮罩在**輸入網格**（5 mm z），再由 `patches.process` 以最近鄰重採樣；這條路徑的遮罩與 prep 網格不同，crop 腳本會全數 `shape` 跳過。

因此 Merlin 第一輪應沿用 `worker.py` 的 nnunet engine（也與舊 Merlin 管線一致：遮罩只做一次 3 mm 重採樣，且報告為與 TS 一致 99.98%），不要直接搬 `a5_gpu.py` 的 TS API 路徑。`ts_lean.py` 只在改用 TS API 時有意義，這裡不需要。

### 3.3 S1 同時處理多階段的建議

單一 Python 程序、單一 encoder 載入內依序做 S1a → S1b → S1c（類似 `a5_gpu.py` 的 per-case 迴圈），避免 prep/mask 的 I/O 往返與 encoder 重複載入；prep、mask、patches **不要刪除**（`a5_gpu.py` 預設會刪 `prep`，這裡要保留給 S2a、S3）。

---

## 4. taipei1 平行化設計

### 4.1 根目錄與結構（`/mnt/home/tony.tu/Tony/merlin_m4/`，使用者 11-30 核准；不放舊的 thin 特徵）

```
merlin_m4/
  code/            # 本次需要的程式快照（m5mm/src + mw_exp/src + region_units/scripts + analysis scripts），各自記 git commit / md5
  envs/            # python 環境（見 §6 U1）
  ts_home/         # TOTALSEG_HOME_DIR，含 Dataset297 3 mm fast 權重（自己一份，不碰 CT-RATE 的）
  lists/           # ids_trval.txt、ids_shard_{i}of{N}.txt（可選）、split_trval.csv（只含 train/val 列）、folds.csv
  src_ct/          # （僅 D1 選 B 時）Merlin 原始 CT；選 A 則沒有
  vol5/            # <id>.npz（S0）
  ts5/{masks,prep,patches}/     # S1a
  owl5/{emb,emb_bones,emb_ribs}/<window_key>/   # S1b/S1c
  units5/<group>/{crops,emb}/  # S2；crops 驗收後刪除（ath 的 crops 待 S3 的 nu_hufeat 完成後才刪）
  feat5/{aaa_geom.csv,sp_geom.csv,bd_hu.csv,hu_feats.csv,measure_trval.csv,main/<id>.npz,token_meta.csv,manifest.csv}
  oof5/            # 14 類分數、calib.json、folds
  m4_5mm/          # build_jsonl 輸出、targets（文字衍生，見 §5）、unit_labels、cue
  token_route/{data,features,runs,logs}/    # build_tr_data 輸出與後續 LLM 訓練
  logs/            # slurm_%x_%A_%a.out、gpu_<tag>_<jobid>.csv、cost.md、failed_*.jsonl、DONE_*.json
```

與 CT-RATE 的 `/mnt/shared/p01/Tony/ctrate_*` 完全分開，符合「各自用，不衝突」。env.sh 沿用 `owl18/../taipei1/env.sh` 的 `gpu_log_start/gpu_log_end`（每 30 s 記 nvidia-smi，結尾寫 GPU×h 與平均使用率到 `logs/cost.md`）。

### 4.2 分片與 job array

- `N` = 分片數；Slurm `--array=0-(N-1)%M`，其中 M 為同時任務上限。建議 GPU 階段 `N = 40`（每片約 510 例）、`%16`（最多同時 16 張 H100）。p01 與 4 位同事共用 120 張，**不佔滿**。
- 每個 task 處理 `ids[i::N]`（`SLURM_ARRAY_TASK_ID` → `--shard i/N`）。交錯分片使每片的 CT 大小與難度近似，不會有尾端片過慢。
- 失敗重跑：以輸出檔存在為準；補跑用 `sbatch --array=<失敗片>`。

| 階段 | 資源（每 task） | 每片內的並行 | 每例時間（估計） | 全部 20,364 例 |
|---|---|---|---|---|
| S0 vol5 | CPU only（若 p01 允許無 GPU 的 job；否則見 U5），`-c 12`、`--mem 48G` | 8 個 worker 程序 | 約 10–15 CPU-s（讀 gz、decode、5 mm 模擬、儲存） | 約 70 CPU-h |
| S1 TS + prep + organ3/bone3/rib3 | 1 GPU、`-c 12`、`--mem 96G` | K = 4–8 個程序共用一張 GPU（`a5_main.sbatch` 同法；使用率目標 ≥ 70%，不到就減少 GPU） | A6000 實測：TS nnunet engine 約 8 s、organ3 抽取約 2 s；bones+ribs 未實測，估 3–4 s。H100 估計合計 6–9 s／例／GPU | 約 35–50 GPU-h |
| S2a crop（CPU） | CPU only 或附在 S2b 的 GPU task 內以 4 個 crop 程序餵 consumer | 4 | 約 20–40 CPU-s（9 組 crop 加總，估計） | 約 110–230 CPU-h |
| S2b 區域抽取（GPU） | 1 GPU | consumer `--consume`，`--vram-gb 10` 可同卡多個 | 約 2–3 s（K 總計 20 個 crop × 5–7 window，估計） | 約 8–17 GPU-h |
| S3 量測 | CPU only，`-c 12` | 8–12 | 約 30 CPU-s（aaa_geom + sp_geom + bd_hu + nu_hufeat，估計） | 約 170 CPU-h |
| S4 打包 | CPU only，`-c 4` | 1 程序／片 | 約 1 s | 約 6 CPU-h |

所有「估計」都需第一步 1-GPU benchmark 驗證（使用者的 GPU 使用率原則）：提交一個 task 跑 ~100 例，記錄各階段每例秒數與 nvidia-smi 使用率，再決定 K、N、M。若 S1 的 GPU 使用率 < 70%，增加每卡程序數而非增加卡數。

預期牆鐘：資料就位後，S1 以 16 張 GPU 約 3–4 小時；S2b 約 1 小時；CPU 階段視可用核數，約 1–2 小時。總 GPU 約 55 GPU-h。

### 4.3 階段相依與提交順序

```
S0 (array, CPU) ──▶ S1 (array, GPU) ──▶ S2a+S2b (array) ──▶ S3 (array, CPU) ──▶ S4 pack (array) ──▶ S5 scores (單機) ──▶ S6 build_*（單機）
                          └───────────────▶ S3 的 aaa/sp/bd_hu 其實只需要 S1a，可與 S2 同時跑
```

用 `sbatch --dependency=afterok:<jobid>` 串接；每階段結尾的驗收腳本不通過就不 `exit 0`，讓後續自動不啟動。

### 4.4 打包成 `features/<id>.npz`

1. `pack_features5.py --shard i/N` 對每例讀 `owl5/emb/<5 window>/<id>.npz`、`owl5/emb_bones/<3 window>/<id>.npz`、`owl5/emb_ribs/…`、`units5/<9 group>/emb/<id>.npz`，依 §1.2 順序填 `tok[914,448] fp16`，`mask = present & (|tok|.sum>0)`，寫 `feat5/main/<id>.npz`（`tok`、`mask`）。
2. `token_meta.csv` 由第一例推導一次，其他片 `--meta-md5` 比對，不一致就報錯。
3. 全部片完成後單機彙整 `manifest.csv`（study_id, split, path, n_valid）。
4. `build_tr_data.py --m4 <m4_5mm> --out token_route`：依 `order` 重排寫 `token_route/features/<id>.npz`（`tok[914,448]` + `mask[914]`）。

### 4.5 每階段驗收檢查

通用：檔名集合 ⊆ `ids_trval.txt`（白名單法，不需要也不應讀 test id 清單）；筆數、shape、dtype、無 NaN／Inf；無 0 位元組檔；`failed_*.jsonl` 行數與缺檔數核對。

| 階段 | 數量 | shape / 內容檢查 | 其他 |
|---|---|---|---|
| S0 vol5 | = 20,364（容許列出的失敗例，不可超過例如 0.2%） | `affine` z 軸長度 = 5.0 ± 1e-3；方向 RAS；`hu.shape[2]` ≈ ceil(extent / 5)；`sim.T_mm == 5.0`；`hu` 有限、範圍在 [−1100, 4000] 的典型值 | 抽 3 例以 `a5_selftest.py` 的方法對照 `thick_slab`（max abs diff ≤ 1） |
| S1a | masks/prep/patches 各 = vol5 數 | mask 與 prep 同 shape；`patches/<id>.json` 的 `spacing == [3,3,3]`；各 unit 的 present 率報表（`patches.write_stats` 的 `mask_stats.csv`） | 12 個器官的 present 率與預期不得突降（對照見 §6 D3 的限制） |
| S1b | 每個 `emb/<window>/` = 20,364（5 個 window） | `emb[12,448]` fp16、`organ_present[12]`、finite | 抽查向量範數：每 stage L2 = 1，串接後 √3 |
| S1c | `emb_bones` 與 `emb_ribs` 各 3 window × 20,364 | `emb`、`emb_max` [17,448] / [18,448]；`organ_present` 與 S1a 的 patches present 一致 | |
| S2a | 各組 crop = 20,364（`present=False` 的例也有檔，不可缺） | `hu[K,S,S,S]` int16；`rshape`；`shape` 跳過數 = 0；`method` 欄各類比例報表 | gs 組確認沒有 `gs6_*` method |
| S2b | 各組 emb = 20,364 | `emb[K,R,W,896]`（W：5/5/6/6/7/5/5/5/5，ru_rlq 為 [R,W,896]）；`present[K]` | W 維與 §1.1 表一致 |
| S3 | 各 csv = 20,364 列（`err` 欄為空） | `abd_eq_rmax`、`sp_ml`、`liver_hu`、`nh_*_max` 缺值率報表；數值範圍合理（脾體積 20–2000 mL、肝 HU −50–150） | |
| S4 | `feat5/main` = 20,364（= manifest 列數；train 15,309／val 5,055 減失敗） | `tok` 為 fp16 [914,448]、`mask` bool [914]；`np.isfinite(tok).all()`；`n_valid` 分佈（中位數預期接近舊值 1034/1082 的比例，約 870 以上；少於 400 的例報表） | `token_meta.csv` 恰 914 列且 md5 固定 |
| S5 | `scores_trval_prob.csv` 20,364 列、14 欄機率 | train OOF 與 val AUROC 表（`check.csv`）；每病 threshold 與 pools 非空（`build_cue_gt.py` 已 assert） | split 欄只出現 train／val |
| S6 | `data/train.jsonl`、`val.jsonl` 列數 = 15,306、5,055 的量級（排除空白目標例） | 每列 prompt 恰一個 `<image>`；無 unit／grade／attr 行（`build_tr_data` 已拒絕）；`unit_layout.json` 的 `n_img == 140`、`n_units == 60`、`order` 為 914 的排列 | `row["split"]` 無 test（程式已 `SystemExit`） |

---

## 5. 與 CT-RATE 5 mm 線的可重用之處

| 可重用物 | 位置 | 用法 |
|---|---|---|
| 5 mm 模擬（核心） | `use_CT-rate_dataset/owl18/all5mm/src/a5_prep.py`：`slab_matrix`、`simulate`、`slab_affine`、`bin_inplane`、`pack`、`load_vol5`、`SIM` | 直接 import；只覆寫來源路徑與 split 檢查。已有 `a5_selftest.py` 證明與 det5mm `thick_slab` 等價（逐值差 ≤ 1），不必重驗，只需對 Merlin 抽 3 例照跑 |
| owl18 的 OWL 程式碼 | `owl18/src/{common,encoder,patches,extract,windowing}.py` | 與 `mw_exp/src` 同名檔 `diff` 為空（byte-identical），所以 Merlin 不需要複製或改寫；只需新 config（abdomen 的 `organ_map.yaml`、`windows.yaml`，而非 chest 的 `organ_map_chest.yaml`、`windows_chest.yaml`） |
| 單 GPU 多程序 + 串流迴圈 | `all5mm/src/a5_gpu.py`（shard、`done()`、失敗記錄、`gpu_<tag>.csv` 每例計時、`SHARD_DONE`）、`a5_main.sbatch`（K 程序、nvidia-smi 紀錄、cost.md） | 作為 S1 `worker5.py` 與 sbatch 的骨架（但遮罩路徑照 §3.2 用 nnunet engine，且保留 prep） |
| taipei1 慣例 | `owl18/taipei1/env.sh`、`a1_job.sbatch.tmpl`、`submit_a1.sh` | `gpu_log_start/end`、`module load slurm/slurm/26.05`、`#SBATCH -p p01 --gres=gpu:1`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| in-process TS | `all5mm/src/ts_lean.py` | 本案不用（走 nnunet engine） |
| 洩漏 / id 防線 | `a5_prep.main` 的 split 白名單 assert（`bad = [i for i in ids if so.get(i) not in (...)]`） | Merlin 版改為 `train/val` 白名單 |
| 文字衍生資料（不需重做） | `targets_v2`（B 的 targets）、`labels_disease14.jsonl`、`metadata.csv`、unit_labels（改鍵後重跑一次即可，純文字）、`data_Z` / `data_W` 的 QA 資料（Qwen 從報告文字抽取） | 直接複製到 `m4_5mm/`；W 組的 held-out 規則與 plan 建構程式不用改 |
| 無法重用 | CT-RATE 的 RADAR 抽取（`radar_extract`、`a5_gpu` 的 RADAR 段）、chest 的 `organ_map_chest`、d117 / airway 系列 | Merlin 第一輪不做 RADAR |

---

## 6. 風險、未解問題、需要使用者決定的點

### 6.1 需使用者決定

| # | 決定點 | 選項與建議 |
|---|---|---|
| D1 | **原始 CT 怎麼到 taipei1** | A：在 CT-rate 主機（`/media/daikso/CTDATA/Merlin/merlinabdominalctdataset/merlin_data`，HDD 約 116 MB/s）上做 S0，只把 vol5（5 mm，估計每例 10–15 MB，合計約 0.2–0.3 TB）串流送到 taipei1；薄切原檔永遠不離開來源，符合 5 mm 精神、也減少 DUA 資料外移量；缺點是 CT-rate 的 HDD 與 CPU 成為瓶頸（20,364 例讀取量約 1 TB 以上，粗估讀盤就要數小時）。B：把 20,364 例原始 CT 搬上 taipei1，用 array job 在叢集上做 S0（最快）；缺點是搬 TB 級資料與 DUA。**我的建議是 A**；但原檔大小與 CT-rate → taipei1 的頻寬我沒有量過，請先 `du`/測速。**不可經 Mac 落地**（no-large-files-on-mac），只能 `ssh src cat \| ssh taipei1 'cat >…'` 串流 |
| D2 | **14 類分數重建範圍** | T1（統一 head，快）或 T2（逐病重跑 stack，慢）。建議第一輪 T1，並在結果中標示「cue 為 5 mm 統一 head，非舊 stack」；T2 另開。兩者都需先決定骨折（D4） |
| D3 | **5 mm 遮罩品質要不要與舊薄切遮罩比對** | CT-RATE 線有過「僅供分割退化檢查、不是模型結果」的 QC 作法。Merlin 若要做，需明確允許「只讀舊薄切遮罩算一致率，不進任何模型、不報告為結果」。若不允許，驗收只能看 5 mm 自身的 present 率、voxel 數分佈與目視抽查 |
| D4 | **骨折分數替代方案** | 舊 .897 依賴 1.5 mm，不可重現。建議以 bone3（T8–L5、sacrum、hip、femur、ribs）+ rib3 + ru_pelvis_fx token 做 MIL head（沿用 expB `E3_late_max` 配方與 `finding_organ_map.yaml` 的 fracture → T8..L5 / rib / pelvis 對應）。預期 AUROC 明顯低於 .897（舊 expB 時期約 .80–.85 量級，僅憑記憶，未驗證）。是否接受、或是否為骨折另做 5 mm 微調 encoder，由你決定 |
| D5 | **vert / rib unit 只剩 6 個 token 是否補償** | 目前 q=2（小 unit）。可考慮把 vert_* 與 rib_* 提到 q=3（n_img 由 140 增為 140 + 10 + 18 = 168；序列約 +28 token，prompt 與訓練時間幾乎不變）。但這會偏離「layout 與舊版相同」的簡單性，需要使用者同意；預設不補償 |
| D6 | **taipei1 資料政策** | 記憶中 taipei1 的使用規則寫「test/dev only, no proprietary/sensitive data — check before uploading patient CT」。使用者 11-30 已核准 Merlin 放在 home，但請再確認「原始 Merlin 影像與報告文字」是否都在核准範圍（報告文字另有 nano5b 的 DUA 例外記錄，taipei1 沒有）。另：資料於 2027-01-06 20:00 清除，所有重要產物（features、模型）需在此前回備到 CT-rate Tony 資料夾 |

### 6.2 未解問題（我沒能從 repo 查到的事實）

| # | 內容 | 如何補 |
|---|---|---|
| U1 | taipei1 的 Python 環境：CT-RATE 線的 `/mnt/shared/p01/Tony/envs/ctft`（TotalSegmentator 2.18、nnunetv2 2.8.1、blosc2）可否唯讀共用；Merlin 的 `mw_exp` 另需 `yaml`、`scipy`、`pandas`、`sklearn`（14 類 head 用）。TS 權重（Dataset297）要放到 `merlin_m4/ts_home` | 登入後 `pip list` 比對；缺的在 `merlin_m4/envs` 另建 |
| U2 | 原始 Merlin NIfTI 的實際大小與數量（驗證 D1 估算）；`merlin_data/<id>.nii.gz` 的檔名是否與 split.csv 的 `study_id` 一致 | `ssh CT-rate du`／`ls | wc` |
| U3 | atherosclerosis（W=6）與 gallstones（W=7）抽取時的 `--extra` 視窗字串沒入 repo（free_air 是 `air:-700:1000`）。5 mm 重抽必須用相同視窗，否則 token 語意改變 | 由舊 `emb` 檔的 W 維與 `nu_feed.sh` 呼叫紀錄反推；本機 `data/CT/merlin/expN_stage/` 或 Notion 紀錄可能有；或與使用者確認 |
| U4 | `measure_trval.csv` 的合併腳本、EDT 版 `bd_hu` 的腳本位置 | 在 A6000 備份（`CT-rate:/media/daikso/Tony/A6000/`）搜尋；找不到就重寫（兩者都是欄位合併／等價改寫） |
| U5 | taipei1 的 p01 分區是否允許不要求 GPU 的純 CPU job（影響 S0、S2a、S3 的資源申請）；若不允許，CPU 階段改為附在 GPU job 內，或用 login node（只有 8 GB／連線，不可行） | `sbatch --test-only` 或問支援信箱（Taipei-1-SA-support@nvidia.com） |
| U6 | S1 的 bones/ribs 每例秒數沒有實測；H100 上的 TS／抽取速度也是估計 | 1-GPU benchmark（100 例） |
| U7 | `nano5b` 上舊的 `code_*` 拷貝與本機 `token_route/` 的 `tr_units.py` 是否各有微小差異（我只確認 Y1 與主檔相同） | 重訓前做 5 份 `md5sum` |

### 6.3 風險

| 風險 | 說明 | 緩解 |
|---|---|---|
| 小結構遮罩在 5 mm 退化 | 肋骨 5/12、腎上腺、膽囊、胰、闌尾區的 TS --fast 遮罩可能變碎或消失，`min_organ_voxels=100`（3 mm 網格）下 present 率下降；rib3 的 mask 會大量為 False | S1a 先出 present 率報表；與 CT-RATE 的退化經驗對照；必要時（需使用者同意）調低門檻，但要在所有階段一致 |
| z 方向量測雜訊上升 | 脾臟頭尾長、主動脈徑、體積在 5 mm 下偏差變大，`measure_calibration` 的斜率可能改變 | 重擬合並報告 MAE；保留 `unknown` 的處理 |
| cue 品質下降連動 M2/W1 | 既有 Check B：模型照抄 prompt 的 14 類 cue。cue 的 AUROC 降低，報告 macro F1 也會降；跨舊版比較無意義（舊版作廢） | 在結果中明列 cue 的 5 mm AUROC 表；D2/D4 的選擇要記入實驗紀錄 |
| 骨折與逐椎／逐肋訊號變弱 | 1.5 mm token 移除，且 bone3/rib3 只有 6 token | D5；評估時分開報告 |
| 腳本寫死 A6000 路徑 | `build_jsonl.py` 的 `FEAT_ROOT`、`build_tr_data.py` 的 `M4`、`assemble_scores.py` 的 `MW` / `OF`、`calibrate.py` 的相對路徑 `out/…`、各 `*_chain*.sh` 的 `~/miniconda3/envs/radar`、4090 的 `ssh -p 25966` | 一律改為參數或環境變數；新腳本放 `m5mm/src/`，不改舊檔 |
| 與 CT-RATE session 爭用 | 同一叢集、同一 p01 分區、4 位同事共用 | `--array … %16` 上限；資料夾完全分離；不碰 `ctrate_*`、`det5mm`、`lung_opacity_5mm` |
| 資料清除 | 2027-01-06 20:00 全部清空 | 打包完成立即回備 CT-rate；LLM 權重也要備份（save-model-weights 規則） |
| test 洩漏 | 任何以「排除 test」為邏輯的程式都會讀到 test id | 全程採白名單（ids_trval.txt），`split.csv` 只過濾出 train/val 後存成 `split_trval.csv`，test 列不落地；驗收用 ⊆ 白名單而不是 ∩ test = ∅ |
| 估計不準 | §4.2 的每例時間大多是從 A6000／3080 的舊紀錄與直覺換算 | 先 benchmark 再放大，使用率 < 70% 就不放大 |

### 6.4 建議的第一步（不需使用者額外決定的部分）

1. 在本機寫好 `m5mm/src/{m5_prep.py, worker5.py, pack_features5.py}` 與修改過的 `tr_units.py`／`build_unit_labels.py`／`m4_common.py` 副本（新檔，不動舊檔），並在 CPU 上以 3–5 例合成或單例 smoke test（不碰 test、不上 taipei1）。
2. 等 D1、D6 決定後，才把原始 CT 或 vol5 送上 taipei1。
3. taipei1 上先做 1-GPU benchmark（100 例，S0→S4 全程），驗收通過再放大 array。
4. 並行進行 D2/D4 的設計（14 類分數重建），因為它與抽特徵互不阻塞，但阻塞 S6。
