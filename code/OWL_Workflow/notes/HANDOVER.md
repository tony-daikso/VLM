# OWL_Workflow 交接文件（2026-11-27 晚）

給下一個對話接手用。上一個對話太長，用量消耗過快，所以換新對話。

## 1. 目標
把 `~/Desktop/OWL_Workflow` 的示範網站改成**真的能對新上傳 CT 做推論**：輸入 → 分割 → 14 病判讀 → 注意力圖 → 報告。

## 2. 使用者已做的決定（不要再問）
| 項目 | 決定 |
|---|---|
| 分類模型 | **正式版 per-disease stack**（RESULTS_BEST.md / report_gen/oof/out/sources.json），不是 E3_late |
| 膽結石 | 用 **gs15_ft（.936）**，全量 train 版本要補跑完（原本 CNN_full_FAILED） |
| 注意力圖 | E3_late 輔助模型（cam_live.py），UI 要標明來自輔助模型 |
| 報告 | method 4 **A+（T_unit_gt_pil）**，Lingshu-7B + LoRA |
| 報告執行 | 平常：每次上傳在 **nano5b** 送 sbatch（經 Spark 上的 ControlMaster）；展示前使用者會自己換到其他 server（設定檔可換） |
| 報告語言 | **中英並列**：英文先出，中文用 Spark Qwen 非同步翻譯後補；同時預先翻 val 常見句存快取 |
| 骨折 | 正式版 a6x10w2_tv7 ＋ **依來源校正**（外部來源 Platt 只用 CG phase-1 dev 擬合）＋ **外部來源另定門檻**（t_neg 敏感度 ≥.95、t_f1 F1 最佳，只用 CG dev） |
| 3 個 stack 差異 | 膽囊切除/AAA/腸阻塞：保留原版 stack，標 pass_with_note；要記錄它期望的特徵版本，live 要算同一版 |
| 輸入格式 | NIfTI 與 DICOM 資料夾/zip |
| 介面 | 參考 `use_merlin_dataset/AbdoCT_Assist_系統介紹.pdf`（P0+P1 已完成），名稱保留「OWL 腹部 CT AI 判讀工作站」 |
| 模型存檔 | **所有訓練出來的模型都要存檔**，且要從硬碟重載驗證 val 分數 |
| CT-rate 上的 fx_thin_extract.py | 使用者自己叫別的 session 跑的，**不用管、不要提** |

## 3. 目前狀態
### 網站與後端（Mac：`~/Desktop/OWL_Workflow`）
- 啟動：雙擊 `開啟工作站_即時.command`（後端 FastAPI，port 8840–8870；有單一實例鎖，已在跑會直接開既有的）。
- 模擬模式（舊示範）：`開啟工作站.command`，不受影響。
- 後端程式：`server/owl_live/`（main.py、jobs.py、pipeline.py、vision_io.py、report_io.py…）；設定 `server/runner_config.json`。
- 各階段現況（runner_config.json）：

| 階段 | 狀態 |
|---|---|
| preprocess | 真的（本機） |
| segmentation / features / classification / attention | **真的**（遠端 CT-rate 3080，`code/bin/vision.sh`） |
| report | **mock**（真的版本已寫好在 `_remote_examples.report_live_nano5b`，等 report_inputs.json 的 per-unit cue 齊了再換上） |

- 還沒有存好模型的疾病回傳 `status: pending`，UI 顯示灰色「模型待上線」，不算陰性。
- 模擬結果有醒目標示（依階段）。
- 實測（AC421364e，val）：影像段約 1.4 分鐘；加骨折後每例多 2.5–4 分鐘（CT-rate 負載高時）。
- 測試後端時一定要設 `OWL_JOBS_DIR`（暫存資料夾）**和** `OWL_RUNNER_CONFIG`（全 mock 設定），否則會搶使用者的 jobs 或真的跑遠端。

### CT-rate（`/media/daikso/Tony/owl_live/`）
- `code/`：單例推論程式（stage_cli、frac_one.py、cam_live.py、assemble_case.py、calib.py、report/、refit/、gallstones_full/）。本機原始碼在 `VLM/code/Organ-aware Window Learning/use_merlin_dataset/live_inference/`。
- `models/<disease>/`：補訓練存檔＋manifest.json；`models/live_loader.py` 是載入 API；`_shared/`（calib、thresholds、fracture_source_calib）；`T_unit_gt_pil/`（A+ LoRA）；`report_prompt/`、`report_cues/`。
- `jobs/`：即時推論工作資料夾。

### 補訓練進度（截至 11-27 晚）
- 已過：脂肪肝、脾腫大、骨折（原本就有）、13 支 unit-matrix head、腎/椎體/脂肪肝分級 cue。
- pass_with_note：膽囊切除、AAA、腸阻塞（待補：記錄特徵版本）。
- 進行中：腎水腫、腹水、游離氣體、動脈硬化、闌尾炎、膽管擴張（BD5）、膽結石 N_U。
- 待 Spark（ARM）重擬合：asc_amount、ath_grade cue、骨質減少 v15 LR（ARM vs x86 收斂差異）。
- 膽結石 gs15_ft 全量：失敗原因已查明（4090 上一次把 2 萬例載進 RAM、打包從未產出）；改 memmap 打包＋3080 梯度累積，正在打包；**跑長訓練前要先回報 GPU 小時估計；>8 h 要問使用者是否改用 nano5（約 25 NT/GPU-h）**。

### 報告段（已完成、驗證）
- `live_inference/report/`：build_one_prompt.py（val 5,054/5,055 逐字重現）、report.sh、report_runner.py、translate.py、precache_translations.py。
- nano5b：LoRA 在 `/work/u3254574/Tony/owl_live/models/T_unit_gt_pil/`；每例約 36 秒、約 0.1 NT。
- 翻譯預先快取：Spark `~/Desktop/Tony/owl_live/precache/`（pid 548530，Qwen 負載 ≤8 才送）。

## 4. 下一步（依序）
1. 補訓練剩下的疾病存檔＋重載驗證 → 逐一接到 classification（單例推論程式依 manifest 載入）。
2. 骨折外部來源門檻存檔（thresholds_external.json）。
3. measure.py 與 `work/report_inputs.json`（probs、meta、量測、HU、per-kidney/per-vertebra cue、grade cue）補齊 → 把 report 階段換成真的（nano5b）。
4. 膽結石全量版：估 GPU 時數 → 長訓練 → 存檔 → 接上。
5. 全流程在瀏覽器實測一次（Merlin val 病例）；之後更新 `demo_video/record.py` 選擇器（介面已改版）再重錄。
6. 程式碼尚未 commit（VLM repo 直接推 main，只 stage 明確路徑）。

## 5. 怎麼查進度（新對話不能直接跟舊的背景 agent 對話）
```
# CT-rate 上的程序與模型
ssh CT-rate 'ls /media/daikso/Tony/owl_live/models; nvidia-smi; ps aux | grep -E "refit|gs15|frac_one|stage_cli" | grep -v grep'
# 各疾病 manifest（是否通過 val 重現）
ssh CT-rate 'cat /media/daikso/Tony/owl_live/models/*/manifest.json | grep -E "disease|pass|max_abs"'
# 翻譯快取進度
ssh sparks 'cd ~/Desktop/Tony/owl_live/precache && python3 ../code/report/precache_translations.py --list sentences.json --cache tr_cache.json --status'
# 後端設定
cat ~/Desktop/OWL_Workflow/server/runner_config.json
```

## 6. 相關筆記
- `notes/live_inference_pipeline.md`（各階段程式、權重、缺口）
- `notes/live_inference_hosts.md`（CT-rate / nano5b / Spark 能力與風險）
- `notes/abdoct_ui_spec.md`、`notes/redesign_shots/`（介面）
- `demo_video/`（11-26 示範影片，含 BreezyVoice 配音版；錄影腳本需依新介面更新）
- 規則：test 永不讀；所有伺服器檔案放 Tony 資料夾；Mac 不放大檔；不要閒置付費 GPU。

## 7. 膽結石 gs15_ft 全量版（11-27 23:54 更新）
- FT 長跑在 CT-rate 3080（11-27 23:40 啟動），預計 11-28 04:00–04:30 完成；log：`/media/daikso/Tony/owl_live/work/gallstones_full/logs/ft_full.log`，完成標記 `GS15_FT_DONE`。
- 中斷可續跑：`cd /media/daikso/Tony/owl_live/work/gallstones_full && nohup ~/miniconda3/envs/radar/bin/python /media/daikso/Tony/owl_live/code/gallstones_full/gs15_ft_full.py labels_full.csv pack ft_full --train-from 2 --epochs 12 --seeds 2 --bs 16 --micro 8 --ram`
- full h15 probe 已存（U val .902），在 work/gallstones_full/out/models/。
- FT 完成後：ft_full→cnn_full（欄名 ft→cnn）→ `gs15_stack.py D WORK full` → `gs15_l2_final.py D WORK models/gallstones/l2` → 複製 ft/、h15_probe/、l2/ 到 models/gallstones/ → `score_case.py verify` → 寫 manifest.json。D=A6000 backup mw_exp/outputs_final，OMP_NUM_THREADS=6。需要 N_U stack（region_units/gallstones/stack/stack_N_U.joblib）。

## 8. 單例推論 driver 完工（11-28 凌晨）
- 10/14 病即時出分（脂肪肝、膽囊切除、脾腫大、腎水腫、AAA、動脈硬化、腸阻塞、闌尾炎、膽管擴張、骨折）；腹水、游離氣體、骨質減少、膽結石等 manifest 自動接上。
- 後端 e2e（AC4215006）通過；features 在 CT-rate 高負載時 12 分鐘（冷啟動）→ 待做：常駐 warm worker。
- 待做：report unit_scores（左右腎、T8–L5，需 m4 unit token 上的 OWL unit probe）；asc_amount 等腹水 prob；UI 顯示「注意力圖來自輔助模型」文字（app/js 尚未有此字串）；之後把 report 換成 nano5b 真推論。
- 使用者 8840 後端要重啟才會讀新 runner_config.json。

## 9. 補訓練完工（11-28 凌晨）
- 13 項存檔＋重載驗證完成（規格見 CT-rate models/MANIFEST.md）。通過 8；pass_with_note 4（膽囊切除、AAA、腸阻塞、膽結石 N_U：GBM 切點 1-ulp tie，x86 vs aarch64）；骨質減少 v15 LR 已知偏差（AUROC .8900→.8899，存 ARM 版）。
- report cue asc_amount / ath_grade：lbfgs 未完全收斂，差 4e-4，暫列已知偏差（主檔 x86 版）。
- 膽結石 FT：23:50、00:49 兩次被 kernel OOM kill（CT-rate 其他程序吃 RAM）；00:57 改 pack 放 NVMe `/home/daikso/Tony/owl_live_cache/gs15_pack`、memmap（不加 --ram）重跑，96 s/epoch，預計 05:30 完成。續跑指令把 pack 路徑換成上面那個、去掉 --ram。
- Spark 殘留：~/Desktop/Tony/owl_live_refit/{osteo,pillar_cues}（約 0.7 GB）。

## 10. 腹水／游離氣體／骨質減少接上、report unit cue、報告換 nano5b（11-28 01:40）
- **骨質減少**：完全即時（v15 已在 job 內）。AC421364e .6190（demo .6189）、AC4215006 .0112（demo .0112）。
- **腹水、游離氣體**：CPU 部分（crop、手工特徵）已即時跑；crop 與訓練時存的 crop 比對：HU 完全相同，region mask 差約 1e-4 體素。**crop embedding（ru_extract）要 GPU、CPU 版是 fp32 非等價 → 延到膽結石 FT 結束後**。暫時用訓練時存的 region emb 算出（interim）：腹水 .0354/.9065（demo .0355/.9066）、游離氣體 .0057/.0430（demo .0057/.0430）。T_ 測試 job 的 scores 內標 `interim: true`。
- CT-rate 上已掛 waiter：`work/verify_1128/after_ft.sh`（等 ft_full.log 出現 GS15_FT_DONE → GPU 閒置 <1.5 GB 連 3 分鐘、RAM ≥10 GB → 跑 asc/fa embedding、AC4215006 的 Pillar-0、classification、prompt diff）。結果：`after_ft.log`、`after_ft_scores.json`、`prompt_diff_after_ft.txt`。FT 若失敗它會一直等，記得 kill。
- **report unit_scores（左右腎、T8–L5）**：新 `live_inference/unit_cues.py`（已接進 cues.py）。照 pack_features.py 的 token 排法從 job 檔案重組 m4 unit token → 同儕存好的 OWL unit probe（未重訓，md5 相同，複製到 `models/report_cues/owl_unit_probe/` + manifest）→ report_cues 的 kidney/vertebra stack（Pillar + geom15/m4ext 幾何）。
  - 從硬碟重載、全 val 重現：kidney 10,017 單元 max|d| 6.5e-6、vertebra 47,380 單元 5.1e-6（csv 只存 5 位小數），NaN 一致。
  - 即時 vs 存檔（AC421364e）：token cos ≥ .99996、mask 相同；最終 cue max|d| 2.6e-4，四捨五入到 2 位全部相同。AC4215006 沒有 Pillar 特徵（要 GPU）→ 等 waiter。
  - asc_amount 已填（AC421364e .0340 vs 存檔 .0340）。
- **prompt diff（AC421364e vs data_unit_pil/val.jsonl）**：unit 行、grade 行、量測行逐字相同。差異只有：NIfTI 上傳無 metadata（少 phase/scanner/Patient 行）、膽結石 pending、骨折 .74 vs .78（live 骨折 driver 原本就有的差，不是這次造成）。
- **報告階段已換成真的 nano5b**（`server/runner_config.json` stages.report = report_live_nano5b；mock 版留在 `_remote_examples.report_mock`，備份 `runner_config.json.bak_mock_report_20261128`）。隔離測試後端（port 8891、scratch jobs）跑 1 次 e2e：Slurm 505736，排隊 6 s、載入 12 s、生成 2.4 s、wall 16 s、約 0.11 NT，中英並列（9 句全命中快取）。使用者 8840 後端要重啟才吃新設定。
- 剩下：膽結石 gs15_ft 接上後 prompt 才有 gallstones；AC4215006 的 unit cue 等 waiter。

## 11. 膽結石 gs15_ft 全量版完工、接上即時推論（11-28 05:50）
- **正式模型**＝gs15_ft 全量 L2_h15cnn（LR C=0.1，輸入：Exp N N_U 分數＋3 個 1.5 mm 單元頭＋FT encoder logit），存於 CT-rate `models/gallstones/`（ft/ 12 個 .pt、h15_probe/、l2/、N_U/、calib.json、thresholds.json、score_case.py、manifest.json）。
- **val（4,989 例、陽性 465；test 未讀）**：AUROC **.941 [.927, .954]**，年齡配對 .936 [.921, .951]；對 Exp N（.881）Δ **+.060 [+.045, +.075]**（年齡配對 +.069）；對 tier0 版（.936）Δ +.005 [−.001, +.012]（p≤0 = .047，不顯著）。train OOF .932。敏感度@90% 特異度 85.6%。
- **從硬碟重載**：4,987/4,989 列 ≤5.4e-7；2 列差一個 bf16 ulp（FT logit，cuDNN 非決定性）→ 最終 max|d| .0061（機率尺度 4.7e-5），AUROC 完全相同 → pass_with_note（manifest 內有說明）。
- **校正換新**：`models/gallstones/calib.json`（Platt a 1.009 / b −2.337，train OOF）＋`thresholds.json`（method-1：t_neg .0154、t_pos .1444、t_f1 .3086）；calib.py / live_loader 會優先用病別資料夾內的檔（共用 calib.json 內 gallstones 仍是 N_U 版，沒改）。
- **即時推論**：live_features 新增 gallstones 特徵（gs_hu＋ag_ 前綴 ag_feat＋gs1_feat）、gs crop 加 GS6_SEG、gs5（single_crop）、gs15_unit（gs15_extract＋`score_case.py ft` GPU）；live_loader 新增 `gallstones` scorer。T_AC421364e：.0123 negative（存檔 L2 −2.0270 → live −2.0268；demo 舊 N_U .0739 suspicious）；T_AC4215006：.9962 positive（存檔 7.831 → live 7.835；demo .8975 positive）。N_U 分量與 demo 完全相同，FT logit 與存檔完全相同。其他 13 病分數未變。prompt 已重建（gallstones 0.01 / 1.00）。
- 注意：A+ 報告模型是用 N_U 校正機率訓練的，膽結石機率分布現在更兩極（val mean p .071 vs 舊 .087），報告句子可能略受影響，需要時再評估。使用者 8840 後端未動。
- NVMe 重複 pack 已刪（逐檔 cmp 相同）；FT 若要重跑，pack 路徑改用 `work/gallstones_full/pack`（ft_full/summary.json 內的 args.pack 指向已刪的 NVMe 路徑）。
- 程式：Mac `live_inference/{live_features.py, calib.py, refit/live_loader.py, gallstones_full/{score_case.py, gs15_calib.py, gs15_manifest.py}}` ↔ CT-rate `code/` 已同步（md5 相同）；改前備份在 `work/gallstones_full/code_bak_1128/`。

## 12. 視覺段移植到 Spark（11-29 中午）
- Spark（GB10）現在可以跑全部 4 個視覺 stage，與 CT-rate 用同一份程式碼；主機差異放 `~/Desktop/Tony/owl_live/host.env`。盤點、目錄、改了哪些程式：`notes/live_inference_hosts.md` §6。CT-rate 的 code/ 我**沒有動**（Mac `live_inference/` 已改；部署到 CT-rate 時 `stage_cli.py` 與 `common_live.py` 要一起上）。
- 後端還沒接（另一個 agent 在改 pipeline.py / UI）。要用 Spark 時加 host `vision_sparks`、stage 改 host_ref，指令：`bash /home/daikso_spark/Desktop/Tony/owl_live/code/bin/vision.sh <stage> {remote_job_dir} {dataset}`，remote_dir `/home/daikso_spark/Desktop/Tony/owl_live/jobs`。
- **驗證（Merlin val AC421364e、AC4215006；test 未讀）**：Spark job `S_<id>`（上傳檔＝原始 Merlin NIfTI，從 CT-rate 直接 rsync；ct.nii.gz＝cases/<id>/ct.nii.gz，dataset=merlin）對 CT-rate `T_<id>`：
  - 14 病 prob max|d| ≤ 3.0e-4（骨折 3.0e-4、骨質減少 2.5e-4、腹水 2.0e-4、游離氣體 1.9e-4；8 病完全相同），28/28 status 相同。
  - TS297 mask 差 94 / 131 體素（< 0.006%），29 unit embedding cos ≥ 0.999995；量測（measurements.json）全部相同；report cue max|d| 1.2e-3（asc_amount）、脾體積 234.25 vs 234.28 mL。
  - CAM：hotspot 位置全部相同，unit contrib max|d| ≤ 0.024，att 圖 corr ≥ 0.9957；最大體素差只出現在 mask 邊界那幾個體素。
  - GBM tie 的 4 個 stack（膽囊切除/AAA/腸阻塞/膽結石 N_U）這兩例都沒碰到 tie（差 0）。原本 stack 是 A6000（aarch64）上學的，Spark 也是 aarch64，理論上 tie 行為更接近原訓練環境。
  - 對 demo case.json：除了膽結石（demo 是舊 N_U 模型，.0739/.8975 → live gs15_ft .0123/.9962）與 AC421364e 骨折（.7844 vs live .737，live 骨折 driver 原本就有的差）之外 ≤ 6.2e-4。
  - 另跑 `S3_<id>`（照字面把 cases/<id>/ct.nii.gz 3 mm 當上傳檔）：可以跑完，但 1.5 mm 子流程吃到 3 mm 資料，prob 差最多 .055（AC421364e 骨質減少），4 個 status 改變 → 只當參考；後端實際推的是原始上傳檔。
- **時間（冷啟動，每 stage 一個新 process）**：Spark AC4215006：segmentation 15 s、features 181 s（骨折 70 s、骨質減少含 v15 31 s、膽結石 24 s、Pillar 8 s、measure 8 s）、classification 2 s、attention 9 s，**合計約 3.5 分鐘**。CT-rate 同例（11-28 00:07 後端 e2e）51 + 724 + 62 + 62 s ≈ 15 分鐘；CT-rate 最近一例（11-29 外部 DICOM）39 + 669 + 13 + 25 s ≈ 12.5 分鐘（CT-rate CPU 負載 ~11、Pillar 模型載入 51–290 s）。
- 沒移植/限制：Spark 上 Qwen vLLM（:8003）11-29 檢查時沒在跑（我沒動它）；Spark 與 knee 專案共用，跑之前看一下 RAM。CT-rate 缺 Dataset291（GS6），Spark 有。
- 依賴更新：CT-rate 上的 models/ 或腳本改了 → 在 Spark 跑 `bash ~/Desktop/Tony/owl_live/deps/sync_deps.sh`（不會覆蓋 code/）。程式碼從 Mac rsync（見 hosts §6.1）。

## 13. 視覺段雙主機自動分派：CT-rate／Spark（11-29 下午）
- **設定**（`server/runner_config.json`，舊版備份 `runner_config.json.bak_single_host_20261129`）：4 個視覺 stage 由 `host_ref` 改成 `"host_pool": ["vision_ctrate", "vision_sparks"]`，指令改成 `bash {code_dir}/bin/vision.sh <stage> {remote_job_dir} {dataset}`（`{code_dir}` 來自 `hosts.<ref>.vars`）。新增 `hosts.vision_sparks`、`host_pool_opts`。`host_ref` 仍可用（向下相容）。**使用者 8840 後端要重啟才會吃新設定**。
- **程式**：新 `server/owl_live/hostpool.py`（探測、評分、保留）；`pipeline.py` 新增 `PooledRemoteStage`；`jobs.py` 加主機保留、同步 worker 數＝池內主機數（2）；`main.py`（/live/index.json 與 job 多 `vision_host_zh`、`host_wait`；ETA 用同一主機的歷史時間）；`vision_io.py`（分割說明顯示實際 GPU）；UI `app/js/app.js`、`app/css/app.css`（工作清單多主機標籤；分析面板標題「AI 分析中（即時推論・影像主機 Spark）」；等主機時顯示原因）。
- **選主機**：每例在 segmentation 開始時選一次，記在 `job.vision_host`（之後 4 個 stage 都留在同一台；重啟續跑一律沿用記錄的主機，不重選；停止/刪除也用記錄的主機）。每台主機一次只跑本後端的 1 例；兩台都空就兩例並行。探測：每台 1 次 ssh（ConnectTimeout 5 s）讀 load/nproc、nvidia-smi 記憶體與使用率（GB10 記憶體 N/A → 用 MemAvailable 當 GPU 可用量）、GPU process 數、RAM、主機上的 OWL stage_cli 數。分數＝cpu＋gpu 使用率＋gpu 記憶體佔比＋0.5×RAM 佔比＋0.25×GPU process 數＋OWL job 數＋`score_bias`；連不上或 GPU 可用 < 6 GB 就跳過；差距 ≤ 0.15 視為平手 → Spark 優先；都不能用就每 30 s 重試並在 UI 顯示原因。探測數字與理由寫在 `work/pipeline.log`（`vision host probe:` / `vision host chosen:`）。
- **CT-rate 部署**：common_live、stage_cli、bin/vision.sh 與 Spark 版去寫死的 8 支程式已部署（md5 與 Mac 相同），原檔備份 `/media/daikso/Tony/owl_live/code_bak/20261129_hostpool/`（含 MD5SUMS）。驗證：所有 .py 可編譯/匯入；T_AC4215006 重跑 classification（CPU，17 s）→ 14 病 prob 與 29 個 work 特徵 JSON 完全相同（備份在 `work/verify_1129_hostpool/`）。Spark code/ 原本就是最新（只差每台自動重產的 patched/*_score1.py，沒覆蓋）。
- **實測（AC4215006 原始 Merlin NIfTI，同時送 2 例，隔離後端 8895，report=mock）**：一例自動到 Spark、一例到 CT-rate，並行執行。Spark：分割 20 s＋特徵 187 s＋判讀 7 s＋注意力 13 s ≈ **3.8 分**；CT-rate（負載 ~11）：62＋789＋18＋34 s ≈ **15 分**。兩台 14 病 prob 差 ≤ 1e-4、status 全同。對既有 T_AC4215006：13 病差 ≤ 2e-4；**骨折 .8591 → .6007/.6006**，原因不是主機：source_calib.py 現在把 dataset=cases（網頁上傳預設值）當成沒有標記 → NIfTI 判為 external → 用外部 Platt；T_AC4215006 是舊規則（cases→merlin）時算的。原始 logit 相同（2.048），用 Merlin Platt 換算是 .8592。刪除測試 job 時兩台的遠端資料夾都已清掉。
- 單元測試（假探測，33 項）：`<scratchpad>/pooltest/test_pool.py`（scratchpad 會被清，需要時再寫）。

## 14. 闌尾炎「pending」修正（11-29 13:30）
- 症狀：外部骨盆 DICOM（C.G.M.H. Keelung GE，LIVE-20261129-121337-3126，掃描範圍從腎下半到骨盆，**沒有肝、脾**）闌尾炎顯示 pending。
- 根因：不是右下腹沒掃到（腸道 + 髖骨都在，scan_coverage 判 covered）。`ap_hu.py` 和 `rlq_crop.py` 都用**肝臟質心**決定左右方向 → 沒有肝就無法定向：ap_hu 只輸出 colon_vox/sb_vox/ok=0，rlq crop 為 `noorient`（present=False）。訓練時這是有定義的缺值路徑（trval 20,364 例中 ap_hu ok=0 有 22 例、rlq crop 缺 23 例 → 欄位 NaN → stack 的 train median 填補，見 models/MANIFEST.md）。bug 在 `live_loader.appendicitis()` 用 `feat[[cols]]` 取欄位，欄位不存在就 KeyError；而 `models_api.raw_score` 把所有 KeyError 都當成「model_pending」，所以顯示成「模型待上線」而不是錯誤。
- 修正：`refit/live_loader.py` appendicitis() 改用 `reindex`（缺欄 → NaN → train median，與訓練相同）；`models_api.py` 只有 `KeyError(disease)`（沒有註冊 scorer）才算 pending，其他 KeyError 一律記成 score_error（寫 error.txt）。權重、門檻未動。
- 部署：Mac `live_inference/{models_api.py, refit/live_loader.py}` ↔ CT-rate `code/models_api.py`、`code/refit/live_loader.py`、`models/live_loader.py` ↔ Spark 同三檔，md5 相同（c6e33480… / 8e77a1cb…）。備份 `code_bak/20261129_appx/`（兩台，含 MD5SUMS）。
- 驗證：原 job 已被使用者刪除並重傳成 LIVE-20261129-132014-6a1c（Spark 跑，部署後才進 classification）→ 闌尾炎 **.0044 negative**（raw −2.0901），肝/脾/膽相關 5 病 not_covered。CT-rate 副本（重算 ap_hu + rlq crop）結果相同（.0044497）；舊 loader 在同一份特徵上重現 KeyError。Merlin val T_AC421364e / T_AC4215006 副本重跑 classification：闌尾炎 .004262 / .004815 與存檔完全相同，其他 13 病 prob 差 0、status 全同。副本（APX_*）已刪。
- 注意：這類無肝掃描的闌尾炎分數只靠 colon/small-bowel unit head（HU 特徵與 RLQ crop 都是 median 填補），解讀要保守。gallstones_N_U 的 `gs_feats.feats` 也是直接取欄位（同類風險），目前因無肝 → not_covered 沒碰到。
