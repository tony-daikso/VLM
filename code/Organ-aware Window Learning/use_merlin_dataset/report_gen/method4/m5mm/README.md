# Merlin 5 mm 重做：程式與執行順序

設計依據 `DESIGN.md`。本資料夾只有程式（沒有資料、沒有憑證）；舊 thin 流程、CT-RATE 的原檔一律未動，改動都在複製品上。
taipei1 根目錄 `M5=/mnt/home/tony.tu/Tony/merlin_m4`；Slurm：`-p p01 --gres=gpu:h100:1 -x cnode2-001`、無 `-A`；分片 `ids[i::40]`、`%16`；
venv 用環境變數 `VENV_ACTIVATE`（沒設就直接 exit 90，見 `sbatch/env5.sh`）。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `a5_prep_merlin.py`, `selftest_merlin.py` | S0 的 5 mm 模擬（既有） |
| `src/worker5.py` | S1a：vol5 → TS --fast（nnunet engine）→ prep → patches |
| `src/make_lists.py`, `src/shard_ids.py` | 白名單 `ids_trval.txt` / `split_trval.csv`（test 列在記憶體內就丟掉）；`ids[i::N]` 分片 |
| `src/pack_features5.py` | S4：914 token 打包（`--meta-only` / `--shard i/N` / `--manifest`） |
| `src/gen_unit_layout.py` | 由 `feat5/token_meta.csv` 重新產生 `unit_layout.json`、`token_meta_unit.csv`，並檢查 914／60／140／20 |
| `src/merge_measure.py` | S3：合併分片 csv，產生 `measure_trval.csv` |
| `src/validate_stage.py` | 每階段驗收（數量、shape、dtype、finite、白名單、tmp 殘留） |
| `src/tr_units.py` | 單一正本（Y2/Z/W 的超集，vert15/rib15 已移除） |
| `src/m4lib/m4_common.py` | 移除 LR_PAIRS／RES_GROUPS 的 vert15/rib15 殘留 |
| `src/build_unit_labels.py`, `src/build_jsonl.py`, `src/build_tr_data.py` | 舊檔複製品，只改鍵／路徑預設（env `M5_ROOT`、`M5_M4`） |
| `src/install_overrides.sh` | 把 `tr_units.py`／`m4_common.py` 覆蓋到 taipei1 上所有 `code_*/`（舊檔備份為 `*.bak_thin`，並 md5 核對） |
| `config/config_5mm_merlin.yaml.tmpl` | `config_final.yaml` 的 5 mm 版（`00_setup.sh` 轉成實際 config） |
| `sbatch/` | `env5.sh`、`00_setup.sh`、`s0`–`s4.sbatch`、`crops.inc.sh`、`windows.inc.sh`、`submit_chain.sh`、`finalize_s4.sh`、`validate_global.sh`、`clean_crops.sh`、`s1_sub.sh` |
| `tests/test_m5mm.py` | 合成資料測試（本機可跑：`~/miniconda3/bin/python tests/test_m5mm.py`） |

## 與舊版的關鍵差異（容易踩的地方）

1. **organ3 必須用 `organ_map_preB.yaml`（12 單元）**。現在的 `organ_map.yaml` 有 29 單元（11-05 加了骨骼），直接用會抽出 `emb[29,448]`。config 與 `pack_features5` 都已指向 preB。
2. S1a 沿用 `worker.py` 的 nnunet engine（直接 import 它的 `seg_nnunet`、`with_oom_retry` 與 `patches.py`，沒有複製），影像改讀 `a5_prep.load_vol5`；遮罩與 prep 同在 3 mm 網格，prep／masks／patches 保留。不走 CT-RATE `a5_gpu.py` 的 TS API 路徑。
3. `owl5/{masks,prep,patches}` 是指向 `ts5/…` 的 symlink（`00_setup.sh` 先建，因為 `load_cfg` 會 mkdir 這三個子目錄）。
4. 區域單元抽取一律用 `nu_extract.py`：`ru_extract.py` 在「整例都 absent」時把區域數寫死成 4，對 R=3／2 的組（bd、go、frp、gs、ath）會產生錯 shape。
5. crop 輸出分片目錄 `units5/<group>/crops_s<i>/`，避免 40 個 task 同時 append 同一份 `crops_info.jsonl`；S2b 讀同一分片的目錄。
6. `GS6_SEG` 在 `env5.sh` 內 `unset`，`crops.inc.sh` 又檢查一次；驗收會檢查 gallstones crop 的 `method` 不含 `gs6`。
7. `token_meta.csv` 不再從「第一例」推導：單元名稱來自 yaml、每組 K,R,W 寫死並逐檔斷言；每個分片重新推導並比對 md5。
8. `pack_features5` 對 mask=False 的 token 一律清零（舊檔靠抽取程式本來就寫零）。
9. 每個 array task 結尾跑自己的分片驗收，失敗就 exit 非 0；用 `--dependency=aftercorr` 串接，壞分片只擋自己的後續階段。

## 執行順序（taipei1；不會自動提交，需有人執行）

0. 把 `m5mm/` 整份放到 `$M5/code/m5mm/`；`mw_exp`（`src/*.py`、`*.yaml`、`outputs_final/{region_units,analysis_aaa,analysis_splenomegaly,analysis_biliary,appendicitis_rlq_unit}/scripts`）放到 `$M5/code/mw_exp/`；`a5_prep.py` 放到 `$M5/code/all5mm_src/`；TS Dataset297 權重放到 `$M5/ts_home/…`；原始 CT 放到 `$M5/raw/`（下載步驟不在此資料夾，憑證只能留在 taipei1）。
1. `SPLIT_CSV=… VENV_ACTIVATE="source …" bash sbatch/00_setup.sh`（建目錄與 symlink、轉 config、產生白名單與 token_meta、安裝覆蓋檔）。
2. **1-GPU benchmark**：`BENCH=1 bash sbatch/submit_chain.sh s1`（只跑分片 0，約 510 例；記 `logs/gpu_s1_*.csv` 使用率，< 70% 就調 `S1_K`，不要加卡）。
3. S0：`sbatch sbatch/s0.sbatch`（CPU）。全部完成後 `bash sbatch/validate_global.sh s0 --allow-missing 40`。
4. `bash sbatch/submit_chain.sh s1 s2a s2b s3 s4`（各階段 `aftercorr`）。
5. 每階段結束：`bash sbatch/validate_global.sh s1a|s1b|s1c|s2a|s2b`；S3 先 `python src/merge_measure.py --root $M5` 再 `validate_global.sh s3`。
6. `bash sbatch/clean_crops.sh`（刪除除 ath 外的 crops；S3 merge 完再加 `--ath`）。
7. `bash sbatch/finalize_s4.sh`（manifest、s4 全域驗收、`unit_layout.json` 產生與檢查）。
8. S5（14 類分數、threshold、cue_gt、量測校正）：**尚未實作**（決定 D2：T1 統一 head，另案）。
9. S6：`build_unit_labels.py`（`--targets … --meta feat5/token_meta.csv --out m4_5mm/unit_labels`）→ `build_jsonl.py`（`--manifest feat5/manifest.csv --hu-liver-spleen feat5/bd_hu.csv --hu-wall feat5/hu_feats.csv --demographics`，路徑預設已指向 5 mm 版）→ `build_tr_data.py --out $M5/m4_5mm/tr`（不要寫進 `$M5/token_route`：那裡有舊 thin 與 C10 的資料；`build_tr_data.py` 在 `<out>/data/train.jsonl` 已存在時拒絕，除非 `--overwrite`）。`build_jsonl.py` 缺 `--scores/--calib/--meta/--measure` 任一檔會直接報錯（先前缺 calib 會靜默少掉主動脈／脾臟 cm 量測）。`m4_5mm/inputs/` 需先放 `targets_v2/targets_{train,val}.jsonl` 與 `metadata.csv`（目前 taipei1 上沒有）。20 例乾跑：`tests/make_synth_s6.py` 產生合成輸入。

## TODO／待人確認

- **`--extra` 視窗字串**：已於 2026-11-30 驗證放行（使用者確認）：free_air `air:-700:1000`、atherosclerosis `calc:300:800`、gallstones `stone:60:250 calc:300:800`；證據為 live_features.py 118–123 行、a6_gs.sh 第 25 行、b_extract.sh 第 18/20 行及各 report.md。`WINDOWS_VERIFIED` 預設 1（`windows.inc.sh`）。
- U5：p01 是否接受純 CPU job 未驗證（`s0/s2a/s3/s4` 都沒要 GPU）；被拒就在 sbatch 命令列加 `--gres=gpu:h100:1`。
- U4：`bd_hu.py` 是舊的慢速版本（~14 s／例）；EDT 快版（產生 `hu_all_final.csv`）不在 repo。
- `extract_tiles_per_batch=1`、`cudnn_benchmark=false` 維持舊值（只影響速度），benchmark 後再決定。
- `S5` 與 14 類分數、`measure_calibration.json` 重擬合尚未寫。
