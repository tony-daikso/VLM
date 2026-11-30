# Live inference 主機盤點（2026-11-27 15:50 檢查，唯讀）

目標：上傳一例腹部 CT 後即時執行 TS-fast → OWL frozen encoder 特徵 → linear heads → voxel CAM（3080 約 5 s），再接 Lingshu-7B + LoRA（Qwen2.5-VL base）產生報告。目前報告在 Mac CPU 以 fp32 執行，12 個 prompt 約 18 分鐘。

**使用者決定（11-27）**：報告 LLM 先放 nano5b，之後再換主機。視覺段先評估 CT-rate 3080。

---

## 1. CT-rate（`ssh CT-rate`，daikso@192.168.0.189，區網）

| 項目 | 狀態 |
|---|---|
| GPU | RTX 3080 10 GB，driver 550.163.01 / CUDA 12.4（沒有 nvcc） |
| 目前 GPU | 7 MiB、0%，沒有 GPU process |
| CPU 負載 | i7-10700K 16 threads，load 約 4.9。daikso 帳號下的 `radar` env 正在跑約 8 個 `fx_thin_extract.py extract lists/ids_train_thin.txt` 和 3 個 `j2_extract.py work/ids_ct.txt`（CPU，nice）。這些工作進入 GPU 階段時會搶 3080 |
| RAM | 62 GB，available 55 GB（大多是 cache），swap 已用 5/7 GB |
| 磁碟 `/media/daikso/Tony` | 9.1 TB 中剩 717 GB（92%） |
| Python env | `~/miniconda3/envs/radar`：torch 2.7.1+cu126（cuda OK）、TotalSegmentator 2.18.0、nnunetv2 2.8.1。TS 權重有 Dataset297 total_3mm（即 `--fast`）、291/292/295 等 |
| 其他 env | `gptsovits`：torch 2.11+cu126、transformers 4.57.6、peft 0.17.1、fastapi，但沒有 bitsandbytes。`/media/daikso/Tony/tts/env`：torch 2.3.1、transformers 4.40.2 |
| vLLM / bitsandbytes | 都沒裝 |
| OWL 程式 | `/media/daikso/Tony/OWL`（`/home/daikso/OWL`），含 cg10k_best、integrated_best_work、merlin_demo_attention 等 |
| Lingshu 權重 | 不在這台 |
| Ports | 22，另有 7070、5938（TeamViewer）、2049/111（NFS）。沒有 sudo，所以看不到 ufw；Mac 到這台的 ssh 正常，可以用 `ssh -L` tunnel |
| nano5b ControlMaster | 沒有（socket 不存在） |

## 2. Spark（`ssh sparks`，192.168.0.95，區網）

| 項目 | 狀態 |
|---|---|
| GPU | NVIDIA GB10，driver 580.159.03 / CUDA 13.0，aarch64，記憶體與 CPU 共用 |
| 目前 GPU | 使用率 96%。`VLLM::EngineCore` 由 root 執行，佔 71.7 GB，是 docker `merlin-qwen-fp8-w`：Qwen3.8-27B-FP8，gpu-mem 0.62，`127.0.0.1:8003`。另有 `radar_env i2_train.py --cfg fV1s3 --mode cv --hosts spark,ct`（1.8 GB，CPU 113%）、`feeder_hf.py`，以及一個 holoct_thin 的 tar |
| RAM（unified） | 119 GB，used 79 GB，**available 約 40 GB**，swap 已用 8/15 GB |
| 磁碟 | `/` 剩 913 GB（75%） |
| Python env | `~/Desktop/Tony/radar_env`：torch 2.9.1+cu130、TS 2.18、nnunetv2 2.6.2。`venv_ts`：TS 加 nnunetv2 2.8.1。`holoct_thin/env`：torch 2.9.1、transformers 4.57。docker 映像有 `vllm/vllm-openai:latest`、`nvcr.io/nvidia/vllm:25.11-py3` |
| Lingshu 權重 | `~/Desktop/Tony/models/Lingshu-7B`（16 GB，bf16） |
| Ports | 22，`127.0.0.1:8003`（vLLM），`127.0.0.1:11000` |
| 共用狀況 | 20 個 login session，和 knee 專案共用。記憶中記錄過 vLLM 與訓練共存時曾發生 OOM kill |
| nano5b ControlMaster | **有，是活的**（pid 27508，11-27 11:44 建立）→ 目前唯一能不經互動登入就連到 nano5b 的路徑 |

## 3. nano5b（NCHC nano5，帳號 u3254574；只透過 Spark 上活著的 master 做唯讀查詢）

| 項目 | 狀態 |
|---|---|
| 登入 | 密碼加 email OTP（或 IDExpert PUSH），每次重新登入都要使用者自己操作。登入失敗 3 次鎖 15 分鐘 |
| 連線方式 | Mac、Spark、CT-rate 的 `~/.ssh/config` 都有 `Host nano5b`，設定為 ControlMaster auto + `ControlPersist yes`（不會因閒置過期）。**目前只有 Spark 的 master 活著**；Mac 和 CT-rate 都沒有 socket。master 會在網路中斷、Spark 重開機或伺服器端踢除時失效，失效後要使用者從 Mac 執行 `ssh -t sparks ssh nano5b` 重新登入 |
| 非互動用法 | Mac → `ssh sparks 'ssh nano5b "<cmd>"'`，或由 Spark 上的 backend 直接 `ssh nano5b`。sshd 的 `AllowTcpForwarding` 設定讀不到；透過 login node 轉發到 compute node 的 `ssh -L` 是否可行還沒驗證 |
| 作業系統 / 排程 | RHEL 8.9 + Slurm。**login node（cbi-lgn01）禁止計算**，模型推論一定要跑在 Slurm job 裡。Partition：dev（H100，2 h）、normal（H100，48 h）、normal2（H200，48 h）、4nodes（12 h）。**每位使用者最多 2 個 running job**。檢查當下 sinfo 顯示所有節點都已分配（A/I = 11/0、10/0、7/0），dev 可能需要排隊 |
| 目前 job | 沒有 running job（最近的 R0/R1 已完成） |
| 帳務 | Slurm account mst113181，和 james128333 共用同一個 wallet（`wallet` 指令在 login node 報錯）。H100 每 GPU-h 25 NT，H200 30 NT，**按分配到的 GPU 時數計費，與使用率無關** |
| 磁碟 | `/work` 1.5 TB 中剩 340 GB；`/home` 剩 92 GB |
| Lingshu 權重 | `/work/u3254574/Tony/models/Lingshu-7B`（16 GB） |
| LoRA / adapter | `/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/runs/<arm>/final/`，包含 `lora/`、`unit_tokenizer.pt`（68 MB）、`aux_heads.pt`、`manifest.json`。最新的 arm 有 W1、W2、R0、R1；runs 合計 23 GB |
| env | `/work/u3254574/Tony/envs/m4tr`：torch 2.9.1+cu126、transformers 5.19、peft 0.21.2，是 token-route 訓練和推論用的 env。`envs/vllm`：vllm 0.10.1.1、torch 2.7.1 |
| Docker | 沒有，只有 Singularity 3.7.1，也沒有 sudo |
| 資料政策 | 使用者 11-24 核准 Merlin 報告文字可以上 nano5b |

### nano5b 的重點限制
1. **常駐服務等於持續計費**。開一個 normal job 掛著 LLM server，1×H100 跑 48 h 約 1,200 NT，閒置時錢就浪費掉了，違反「不要付閒置 GPU 錢」的原則。
2. **compute node 不能從外部直接連**。若要做常駐服務，得在 job 內開 port，再從 Spark 透過 login node 做 ssh 轉發；轉發是否被允許還沒驗證，也可能違反 NCHC 使用規範。
3. **OTP 讓連線很脆弱**。整條鏈只依賴 Spark 上一個 ControlMaster，斷了就要使用者本人重新登入。
4. **模型不是純文字 LoRA**。token-route 模型要把 OWL unit embedding 經過 `unit_tokenizer.pt` 轉成 `inputs_embeds`，所以 vLLM 不能直接套用。要嘛用 m4tr env 的 HF generate，要嘛改用 vLLM 的 prompt-embeds 介面，後者需要另外開發。

**nano5b 的建議用法**：採按需批次。demo 前或收到上傳後，backend 從 Spark 送一個 `sbatch -p dev --gres=gpu:1`，用 m4tr env 載入 Lingshu-7B bf16 + LoRA，跑完 12 個 prompt 後輸出 JSON，job 立即結束。H100 上 bf16 7B 載入約 0.5–1 分鐘，12 個 prompt 做 batch generate 約 0.5–1 分鐘，每例約 0.05 GPU-h ≈ 1–2 NT。主要的延遲是 **dev 排隊時間**，目前節點全滿，可能要數分鐘到數十分鐘。如果 demo 需要現場互動，就在 demo 時段開一個 dev job（上限 2 h，約 50 NT），在 job 內執行 worker 輪詢共享目錄 `/work/u3254574/Tony/live_queue/` 的輸入，這樣不需要開 port，時段結束就 `scancel`。

---

## 4. Lingshu-7B + LoRA 能力估算

Lingshu-7B 以 Qwen2.5-VL-7B 為基礎，含 vision tower 約 8.3B 參數。本案的影像資訊走 OWL unit tokens（inputs_embeds），所以推論時可以不載入 vision tower。

| 方案 | 記憶體 | 估計速度（單一 stream decode） | 12 個 prompt（約 300–500 tok） | 備註 |
|---|---|---|---|---|
| Mac CPU fp32（現況） | 約 33 GB | — | 約 18 分鐘 | 太慢 |
| 3080 bnb NF4（4-bit）+ peft LoRA | 權重約 5.5 GB，加 KV 和 activation 共 7–8 GB | 約 15–25 tok/s；batch 12 時總吞吐較高 | **約 1–3 分鐘** | 要在 radar 或 gptsovits env 裝 bitsandbytes。輸出相對 bf16 會有些偏移，**需要用 val 幾例比對 NF4 和 bf16 報告的一致性**。也必須和 TS/OWL 依序執行，因為 10 GB 塞不下兩者同時跑 |
| 3080 bnb int8 | 約 9 GB | 約 4–8 tok/s（bnb int8 kernel 慢） | 約 5–10 分鐘 | 很勉強，不建議 |
| 3080 AWQ 4-bit | 約 5.5 GB | 約 40–60 tok/s（若用 vLLM / autoawq） | 不到 1 分鐘 | 要先把 LoRA merge 進權重再做 AWQ 量化。unit-token 的 inputs_embeds 路徑在 vLLM 需要另外開發，工程量最大 |
| Spark bf16（和現有 vLLM 共存） | 約 17 GB 權重，加 KV 共約 20 GB；目前 available 約 40 GB | GB10 頻寬約 273 GB/s，獨佔時約 12–15 tok/s；GPU 正被 vLLM 和訓練佔用 96%，實際會更慢 | 約 2–5 分鐘 | 記憶體勉強夠，但 swap 已用 8 GB，且曾發生 OOM kill，**會拖累別的 job，也可能被 OOM 砍掉**。若停掉 Qwen27B vLLM 就很寬裕，但那是 Merlin 實驗在用的服務 |
| nano5b H100 bf16（使用者選定） | 約 20 GB / 80 GB | 單一 stream 約 40–60 tok/s，batch 更快 | 約 0.5–1 分鐘，**不含排隊** | 看上一節的限制 |

---

## 5. 結論與建議

- **視覺段（TS-fast + OWL encoder + heads + CAM）→ CT-rate 3080**。radar env 已具備 torch、TS、nnunetv2，TS fast 權重和 OWL 程式也都在，Mac 透過區網 ssh tunnel 就能連到 backend port。目前 GPU 空閒。
- **報告 LLM → nano5b**（依使用者決定），採「按需 sbatch」或「demo 時段的 dev job + 檔案佇列」，不做常駐。中長期可改在 3080 上跑 NF4 + LoRA，每例約 1–3 分鐘，視覺段跑完後再依序執行，不必付雲端費用，但要先驗證 NF4 和 bf16 輸出一致。
- **主要風險**
  1. CT-rate 正在跑大量 `radar` CPU extract（8 個 fx_thin + 3 個 j2），進入 GPU 階段時會搶 3080，CPU 也已經接近滿載。demo 時要協調暫停，或限制 worker 數與 VRAM，才不會讓 TS 變慢或 OOM。另外，`fx_thin_extract` 的 thin-slice 工作與 CT-RATE 只能用 5 mm 的規則可能有關，請確認是哪個 session 在跑。
  2. Spark 和 knee 專案、Merlin Qwen vLLM 共用，記憶體只剩約 40 GB 且已經在用 swap，不適合再塞一個 LLM。
  3. nano5b 依賴 Spark 上單一的 ControlMaster，斷線就需要使用者輸入 OTP。dev 節點目前全滿，排隊時間不確定。每位使用者最多 2 個 running job，會和 token-route 實驗搶名額。常駐服務會付閒置費用。
  4. CT-rate 的 Tony 磁碟使用率 92%（剩 717 GB），上傳的 CT 與中間檔要定期清理。
  5. LoRA 搭配 unit tokenizer 走 inputs_embeds，不能直接用 vLLM 的 LoRA serving。

---

## 6. Spark（視覺段第二主機，2026-11-29 移植完成）

視覺段 4 個 stage（segmentation / features / classification / attention）現在 **Spark 與 CT-rate 都能跑**，同一份程式碼；主機差異全部放在 `<owl_live 根目錄>/host.env`。CT-rate 沒有 host.env → 程式內建預設值就是 CT-rate 路徑（已驗證逐項相同），CT-rate 行為不變。

### 6.1 Spark 目錄（全部在 `~/Desktop/Tony/owl_live/`）
| 路徑 | 內容 |
|---|---|
| `host.env` | 本機設定（OWL_PY、OWL_PILLAR_PY、OWL_BK、OWL_HOME_OWL、OWL_MERLIN、OWL_CGW、PILLAR_WEIGHTS、OWL_TS_RESULTS、OWL_HOST_LABEL）；`code/bin/vision.sh` source 它，`common_live.py` 也會讀 |
| `code/` | = Mac `live_inference/`（不含 report/，report/ 是翻譯快取程序在用的舊副本，沒動）；`patched/*_score1.py` 會在本機自動以本機路徑重新產生（內容除第 1 行外與 CT-rate 相同） |
| `models/` | CT-rate `owl_live/models/` 完整複製（953 MB，未改任何檔） |
| `deps/BK/` | A6000 備份子集：`mw_exp/src`、`mw_exp/*.yaml`、`outputs_final/{integrated_best,region_units,gallstones_improve,appendicitis_rlq_unit,biliary_improve,gallstones15}/scripts`、`outputs_final/models/fracture_a6x10w2_tv7`（1.7 GB） |
| `deps/OWL/` | CT-rate `~/OWL` 子集：`cg10k_infer/{src,src_v15,model,*.yaml}`、`cg10k_best/{ribs_code,bsrc,*.py,*.yaml}`、`mw_exp/src`、`m4ext/scripts` |
| `deps/merlin/` | CT-rate Merlin script tree 子集（rib_ft、rib_straight、push90、frac15_raw、pelvis15、pelvis15_ft、gs15_stage 的 scripts ＋ `pelvis15/pel_side.csv`、`pelvis15_ft/pool_ids.txt`） |
| `deps/owl_frac_v3/` | CG 骨折 scripts（spine_ft_scripts、scripts） |
| `deps/Pillar0-AbdomenCT/` | Pillar-0 權重（356 MB） |
| `envs/radar`、`envs/pillar` | venv（python 3.12.3）；見 6.3 |
| `jobs/` | 即時推論 job；`S_<id>`/`S3_<id>` 是 11-29 驗證用 |
| `compare/` | 驗證比對（CT-rate T_ job 小檔副本、demo case.json、cmp_*.json） |
| `deps/sync_deps.sh`、`deps/localize.sh` | 從 CT-rate 拉依賴（**在 Spark 上跑**：Spark→CT-rate ssh 可通，反向不行）；localize 只改 Spark 鏡像中 1 支寫死 CT-rate 路徑的腳本（pe15_crop.py 的 SCR，原檔留 `.ctrate`） |
| `logs/` | env 建置、同步、跑 job 的 log |

程式碼部署：Mac `live_inference/` → `rsync -a --exclude __pycache__ --exclude /report/ ./ sparks:Desktop/Tony/owl_live/code/`。**不要**從 CT-rate 拉 code（CT-rate 版本較舊，沒有 host.env 支援）。部署腳本副本在 `live_inference/bin/spark/`。

### 6.2 執行期依賴盤點（4 個 stage）
| 類別 | 項目 | CT-rate 位置 | Spark |
|---|---|---|---|
| env | radar（torch、TS 2.18.0、nnunetv2 2.8.1、sklearn 1.9.1、pandas 3.1.0、numpy 2.5.4、SimpleITK、cc3d、pydicom、joblib…） | `~/miniconda3/envs/radar` | `envs/radar` |
| env | pillar（torch、transformers 4.53.2、timm 1.0.19、safetensors、einops、SimpleITK、nibabel） | `/media/daikso/Tony/envs/pillar` | `envs/pillar` |
| nnU-Net 權重 | TS Dataset297（3 mm total，seg + 所有 frozen encoder）、292（v15 椎體 1.5 mm）、295（ribs15）、291（GS6 膽囊，GB<100 vox 才用） | `~/.totalsegmentator/nnunet/results` | `~/.totalsegmentator/nnunet/results`（原本就有；297/292/295 md5 與 CT-rate 相同）。**CT-rate 沒有 Dataset291** → CT-rate 上遇到 GS6 例子會失敗（本次兩例 GS6 n=0，沒觸發） |
| 模型 | 13 病 refit 存檔＋live_loader、_shared calib/thresholds/fracture_source_calib、gallstones gs15_ft、report_cues、report_prompt/measure_calibration.json | `owl_live/models` | `models/` |
| 模型 | 骨折 a6x10w2_tv7（s2 members、probes、FT、integ/stacker.pkl） | BK `outputs_final/models/fracture_a6x10w2_tv7` | `deps/BK/...` |
| 模型 | E3_late.pt（CAM ＋ val_reproduce.csv） | `~/OWL/cg10k_infer/model` | `deps/OWL/cg10k_infer/model` |
| 模型 | Pillar-0 AbdomenCT | `/media/daikso/Tony/models/Pillar0-AbdomenCT` | `deps/Pillar0-AbdomenCT` |
| 腳本 | base：cg10k_run/encoder/extract/extract_bones/patches（CGI/src）＋ config_cg10k.yaml、organ_map*.yaml、windows.yaml | `~/OWL/cg10k_infer` | `deps/OWL/cg10k_infer`（config 改為 job 內副本，output_dir/ts_model_dir 換成本機） |
| 腳本 | 手工特徵 hs_hu、sp_geom、ag_feat、aaa_geom、sbo_feat、hn_hu、ath_hu、fa_air、asc_hu、ap_hu、op_hu、bd3_feat、bd_hu、gs_hu、gs1_feat、gs6_seg | BK `integrated_best/scripts/analysis_code` | `deps/BK` |
| 腳本 | crop/emb：ru_crop、ru_extract、nu_crop、nu_extract、nu_hufeat、no_crop；rlq_crop/extract；bd5_crop/extract；gs5_crop/extract；gs15_extract＋gs15_windows.yaml；config_final.yaml、windows.yaml（cwd=mw_exp） | BK outputs_final/*/scripts | `deps/BK` |
| 腳本 | gs15_crop.py | Merlin `gs15_stage/scripts` | `deps/merlin` |
| 腳本 | GS6：gs6_boxes、gs6_rawcrop；L1 HU：cg_l1hu；ribs3：ribs_code/src/extract_bones.py＋config_expG_main.yaml | `~/OWL/cg10k_best` | `deps/OWL/cg10k_best` |
| 腳本 | 骨折：vert15_full（src_v15）、rib15_full、rib_prep、rs_tile、pe15_crop、spine15_crop、pv15_crop、crop_prep、pe_feat、rib_feat3、rs_feat、rs_feat2、frac_ft_full、frac15_ft、pv15_ft、s2/scripts、scripts_4090、U_frp/no_probe_full | CGI/src_v15、cg10k_best/ribs_code、Merlin tree、owl_frac_v3、骨折模型目錄 | 同結構在 `deps/` |
| 腳本 | FT/encoder 程式 `--src`（mw_exp/src） | `~/OWL/mw_exp/src` | `deps/OWL/mw_exp/src` |
| 腳本 | report cue：m4ext_units.py；geom15.py | `~/OWL/m4ext/scripts`；BK `mw_exp/src` | `deps/OWL`、`deps/BK` |
| 資料 | `pelvis15/pel_side.csv`、`pelvis15_ft/pool_ids.txt`（P15FT 參數用的 id 清單） | Merlin tree | `deps/merlin` |
| 其他 | `gpu.lock`（owl_live 內部 flock） | `owl_live/gpu.lock` | `owl_live/gpu.lock` |

用不到、沒複製：split.csv（cam_live 定義了但沒用）、各 refit/訓練資料、Merlin CT 原檔（job 的上傳檔本身就是輸入）。

### 6.3 Env 差異
- torch：CT-rate 2.7.1+cu126；Spark **2.9.1+cu130**（GB10 = aarch64 + CUDA 13，沒有 2.7.1 的對應 build）。
- radar 其他套件全部照 CT-rate 版本釘選（`deps/env_reqs/req_radar_arm.txt`），只拿掉 vtk 9.3.1 / fury 0.12（沒有 aarch64 wheel，只是 TS 預覽圖用）。pillar 完全照 CT-rate 釘選。
- 不共用 `~/Desktop/Tony/radar_env`（別的實驗在用，版本也不同：nnunetv2 2.6.2、pandas 3.0.6）。

### 6.4 為了可移植而改的程式（Mac `live_inference/`，CT-rate 預設值不變）
- `common_live.py`：讀 `host.env`；新增 `PILLAR_PY`、`HOST_LABEL`、`HOME_OWL`、`CGB_HOME`、`OWL_SRC`、`M4EXT_DIR`、`CGW`、`TS_RESULTS`，全部有 CT-rate 預設。
- `bin/vision.sh`：根目錄由腳本位置推得；有 host.env 就 source；python 用 `OWL_PY`。
- `base.py`：job 內 config 副本（load_cfg 會 mkdir output_dir，Spark 上原路徑不存在）。
- `stage_cli.py`（2 行：PILLAR_PY、host 標籤改從 common_live 取）、`live_features.py`、`frac_one.py`（expG yaml 也改 ts_model_dir；patched 腳本路徑不符時自動重產）、`cam_live.py`、`measure.py`、`cues.py`、`pillar_one.py`（gpu.lock 路徑）、`gallstones_full/score_case.py`（FT checkpoint 內存的是 CT-rate TS 路徑 → 找不到時改用 OWL_TS_RESULTS 下同名資料夾）。
- **注意**：`stage_cli.py` 與 `common_live.py` 要一起部署到 CT-rate（新 stage_cli import 了新 common_live 的名稱）。CT-rate 目前仍是舊版 common_live，我沒有部署到 CT-rate。

### 6.5 驗證結果、時間 → 見 HANDOVER.md §12
