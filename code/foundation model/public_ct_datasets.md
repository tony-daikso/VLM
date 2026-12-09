# 公開 3D CT 資料集總表（整合 4 份調查）

查詢日：2026-12-07（同日於 taipei1 做了第二輪「切片厚度實測」，已併入各列，見文末「六、實測彙整」）。本檔由四份調查報告（分類／報告／VQA、腹部分割、胸／骨／頭頸／血管心臟、預訓練與基礎模型）合併而成，未新增任何輸入檔以外的事實；【2026-12-09 更新】12-07 至 12-09 新取得／檢查的結果（CancerVerse、Merlin Plus、ReXGroundingCT、DeepTumorVQA 2.0、INSPECT、BIMCV-R、FLARE、RAOS 與下載狀態）已補入各列（標「【12-09 更正／補充】」）與新增的「6.3／6.4」，出處為 taipei1 各資料夾 README_download.md 的結論，舊敘述有矛盾者已更正並保留〔原：…〕；「未明載」＝所查官方頁／論文沒寫，「未驗證」＝沒查到可靠來源，皆不代表資料集沒有該資訊。

## 讀表說明

- **欄位**：名稱 | 任務 | 部位 | CT 數量 | 標註類型與來源 | 切片厚度（出處等級）| 授權 | 取得方式 | 大小 | 5 mm 分類 | 來源 URL。
- **出處等級**：（實測(抽樣 n 例)）＝2026-12-07 於 taipei1 讀 header 實測，優先於下列等級；（原頁）＝直接讀到該資料集官方頁或原論文全文；（二手）＝由他篇論文或他資料集的表格引述（例如 AMOS 論文 Table 8、CT-RATE 論文引述 RAD-ChestCT）；（搜尋）＝僅取自搜尋結果摘要，未打開原頁，需複核。胸／骨／頭頸／血管心臟報告原本即使用此分級；其餘三份報告未分級，本表依其註記對應（引自官方頁／原論文＝原頁，引自他篇＝二手，註明搜尋摘要＝搜尋）。
- **5 mm 分類規則（原版，已被本輪實測規則補充，見下方「本輪實測更新規則」）**：A＝原生厚層，或官方明載中位／主要為 5 mm；B＝明載為薄切或中薄（<=3 mm）；C＝厚度未明載或來源互相矛盾，需下載後抽樣 DICOM header 自行量測。另標「已擁有」（CT-RATE、Merlin、CG10k）。「—」＝非 CT 影像或純文字，不適用。
- **數字互相矛盾處**一律並列並標註，未自行擇一。
- CG10k（PolypXfer 10k CT）已擁有，但四份調查報告均未涵蓋其規格，故無表列，不計入下方分類統計。
- **分類統計（2026-12-07 實測後，僅計表列資料集列，不含 4.2 模型表）**：A 7、B 51、C 70、— 3，共 131 列（舊：A 6、B 30、C 92、— 3）。
- **本專案（foundation model）不受「只用 5 mm」規則限制**，薄切資料與薄切產生的 mask 皆可使用（使用者 2026-12-07 更正）；A／B／C 分類只作「切片厚度資訊參考」，不再是准入門檻。多數模型的「厚度」是重採樣後的預處理值，不等於原始掃描厚度。〔原：與使用者規則相關：只用 5 mm。〕
- **已擁有資料（使用者決定）**：CT-RATE（159G）、Merlin（248G）已在 taipei1 的 /mnt/shared/p01/Tony/ 下（另有 ctrate_5mm_retest、ctrate_ft5、ctrate_xres、CG_10000）。因此 RadGenome-ChestCT、3D-RAD、ReXGroundingCT、CT-SpatialVQA 的影像來源已擁有，這 4 列改標「影像已擁有，只缺標註；厚度隨 CT-RATE，歸 B（未自行實測）」，取代原先「需 CT-RATE 權限」的說法。RadGenome 的 mask 是在 CT-RATE 原始薄切上產生，薄切產生的 mask 在本專案可用。
- **本輪實測更新規則**：厚度欄以「【實測(抽樣 n 例)】」標示並保留舊值於〔原：…〕；5 mm 分類改為 A＝中位約 5 mm、B＝中位 <=3 mm、C＝異質（跨群）、樣本不足（n<5）或無法判斷；分類改變者在分類欄註明「由 X 改為 Y」；n<10 標「僅供參考」。實測為等距抽樣（非隨機），只讀 header，不代表全體。實測與文獻不符者並列（如 LIDC 文獻 0.5–5 mm 但抽樣未見 5 mm、CHAOS 與 AMOS 論文不符）。

---

## 一、報告 / VQA / 分類

| 名稱 | 任務 | 部位 | CT 數量 | 標註類型與來源 | 切片厚度（出處等級） | 授權 | 取得方式 | 大小 | 5 mm 分類 | 來源 URL |
|---|---|---|---|---|---|---|---|---|---|---|
| CT-RATE（含 CT-CLIP、CT-CHAT） | 影像-報告配對、18 類異常分類、檢索、VQA（CT-CHAT，逾 2.7M QA）、報告生成 | 胸部（非顯影） | 25,692 CT（重建後 50,188）、21,304 病人；train 20,000／val 1,304 病人 | 異常標籤＝人工標 1,000 份報告（800/200）微調 RadBERT 後標其餘 24,692 份（模型偽標籤）；報告為土耳其文經 Google Translate 譯英並由醫學生校對；CT-CHAT QA 由報告衍生（生成模型未載，專屬頁 401 無法讀） | 原始 0.035–6 mm，平均 1.231 mm；axial 平均 0.605 mm；官方預處理重採樣 0.75×0.75×1.5 mm（原頁：CT-CLIP 論文；HF 頁未給厚度） | CC-BY-NC-SA 4.0（商用需另洽） | Gated，HF 同意條款 | 21.3 TB | B（平均 1.231 mm）；已擁有；已擁有於 taipei1：/mnt/shared/p01/Tony/（CT-RATE 159G；另有 ctrate_5mm_retest、ctrate_ft5、ctrate_xres、CG_10000）；本輪未自行實測 | https://huggingface.co/datasets/ibrahimhamamci/CT-RATE ；https://arxiv.org/abs/2403.17834 |
| Merlin（Stanford AIMI 腹部 CT；含 Merlin Plus） | 影像-報告配對、零樣本分類、表型、報告生成、分割、5 年疾病預測 | 腹部／骨盆（2012–2018 急診；顯影為主，未於頁面核實） | 公開版 25,494 CT、18,317 病人；論文訓練用 25,528 CT（兩數字並列，split 15,331/5,060/5,137） | 臨床原始報告（人工審查去 PHI）＋診斷碼 EHR；TotalSegmentator 遮罩為模型產生（23,496 例）；Merlin Plus 另有 1,193 放射科醫師腫瘤 mask（9 器官）、44 器官 AI mask、縱向 metadata（3,830 人 >=2 次）；【12-09 更正／補充：實際腫瘤 mask 為 1,199 個（README 寫 1,193）、886 例，9 器官不含肝、腎、胰、大腸；詳 6.3，出處 MerlinPlus 資料夾 README_download.md】 | 官方頁與論文均未載原始厚度；論文僅述重採樣為 1.5×1.5×3 mm（取每檢查切片數最多的 series）（原頁：論文）。使用者內部稽核 median 1.25 mm（非官方來源） | 無具名授權；僅個人非商業研究，須遵守 Stanford DUA；Merlin Plus 標 other、禁商用 | 填 DUA 表單，核准後取得 Azure Blob URL，AzCopy 下載；Merlin Plus mask 走 HF | NIfTI 未明載；embeddings 1.45 GiB；分割 11.7 GB | C（官方未載原始厚度）；已擁有；已擁有於 taipei1：/mnt/shared/p01/Tony/（Merlin 248G）；本輪未自行實測 | https://stanfordaimi.azurewebsites.net/datasets/60b9c7ff-877b-48ce-96c3-0194c8205c40 ；https://github.com/StanfordMIMI/Merlin ；https://huggingface.co/datasets/AbdomenAtlas/MerlinPlus |
| RadGenome-ChestCT | grounded 報告、grounded VQA、區域分割 | 胸部 | 基於 CT-RATE 25,692 CT；197 類器官／區域遮罩；約 665K grounded 報告句；1.3M grounded VQA | 「universal segmentation + LLM」自動產生（未指名模型）；僅驗證集 grounded 報告與 VQA 經人工驗證 | 未明載（頁面無；沿用 CT-RATE） | CC-BY-4.0，但 CT-RATE 本體為 NC-SA，使用時需併守 | HF 託管；頁面寫「will release」，釋出狀況需另確認；CT 需自 CT-RATE 取得（推論）；【更新】影像已擁有（taipei1 CT-RATE），只缺標註，取代原「需 CT-RATE 權限」說法 | 1.32 TB | B（影像已擁有，只缺標註；厚度隨 CT-RATE，歸 B（未自行實測）；取代原「需 CT-RATE 權限」說法；mask 在 CT-RATE 原始薄切上產生，薄切產生的 mask 在本專案可用）；由 C 改為 B。〔原：C（本身未明載；影像為 CT-RATE，若沿用應為 B，未驗證）〕 | https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT |
| 3D-RAD | 3D Med-VQA（異常偵測、影像觀察、醫學計算、存在偵測、靜態／縱向診斷，6 項） | 胸部 | CT 數量未明載；QA 170,105（約 136k train／33.9k test）；來源 CT-RATE | 由報告衍生 QA，細節需看論文（未明載） | 未明載 | QA 為 Apache-2.0，源 CT 為 CC-BY-NC-SA（兩者並存矛盾，保守以非商業對待） | QA 在 HF／GitHub 公開；含 .npy 體積的完整版在另一 HF 資料集 3D-RAD_Dataset；【更新】影像已擁有（taipei1 CT-RATE），只缺標註，取代原「需 CT-RATE 權限」說法 | QA 部分 20.7 GB | B（影像已擁有，只缺標註；厚度隨 CT-RATE，歸 B（未自行實測）；取代原「需 CT-RATE 權限」說法）；由 C 改為 B。〔原：C（未明載）〕 | https://huggingface.co/datasets/Tang-xiaoxiao/3D-RAD ；https://arxiv.org/html/2506.11147v1 |
| INSPECT（Stanford AIMI；含 RadFusion 對照） | 肺栓塞診斷與預後、影像+報告+EHR | 胸部 CTPA（顯影） | 官網首版 20,078 CT、19,438 病人；論文與 foundation 報告 23,248 CTPA、19,402 病人（約 5.16M 切片）；【12-09 更正：實際取得之 Stanford AIMI SAS 容器 full/CTPA 為 23,240 個 nii.gz（約 2 TB），非 23,248；另有 8 張影像只有 .gstmp（不存在）；出處：INSPECT 資料夾 README_download.md，詳 6.3】AIMI 首次釋出另記 21,266 impression；RadFusion 1,837 研究（分階段釋出，數字不同） | PE 標籤＝4,351 份人工標註報告微調 Clinical Longformer 標 impression（模型偽標籤，F1 0.97）；肺高壓用 ICD 結構化 EHR 演算法；impression＋EHR | 論文：1.00–3.00 mm（1.00 mm 16,911 序列、1.25 mm 7,834、3.00 mm 8,600）（原頁：論文）；官網頁未載；foundation 報告記「未明載」（兩份報告不一致，以讀到論文者並列） | 非商業 DUA，禁轉散布與衍生；CLIMB 論文標 CC BY-NC-SA 4.0（兩者衝突，未驗證） | 註冊並同意條款；Stanford AIMI／Redivis；EHR 另在 Redivis | 未明載 | B（論文厚度全 <=3 mm）；【12-09 補充】實檔幾乎全為薄層（NIfTI z 間距 <=1.5 mm 者 23,046 檔），厚度以 NIfTI z 間距為準，勿用 SliceThickness tag（一致率約 67%）；已下載（SAS 至 2027-01-06），僅個人非商業研究、禁止散布與衍生（DUA），EHR 不在容器 | https://aimi.stanford.edu/datasets/inspect-Multimodal-Dataset-for-Pulmonary-Embolism-Diagnosis-and-Prognosis ；https://arxiv.org/html/2311.10798 |
| AMOS-MM（MICCAI 2024） | 報告生成＋封閉式 VQA（8 個技能面向） | 腹部（含胸腹骨盆） | 2,300 例；參賽論文引述 2,088 影像（數字不一） | 頁面未載報告／VQA 標註方式；中英文報告 | 未明載（Zenodo 頁與 AMOS 論文摘要均未載；延伸自 AMOS22，其 AMOS-CT 中位 5.0 mm 見分割章，未驗證是否適用） | CC BY 4.0（Zenodo 頁） | Zenodo 頁僅為挑戰說明，影像取得需看 amos22.grand-challenge.org | 未明載（頁面 128.7 kB 為說明 PDF） | C（未明載）；本輪未取得實測（需 grand-challenge 註冊） | https://zenodo.org/records/10992155 |
| DeepTumorVQA | 腫瘤中心 3D VQA（辨識、測量、視覺推理、醫學推理） | 腹部 | 9,262 CT（17 個公開資料集、88 中心）；QA 395K（355,962 train／39,650 test）；後續版本 476K（428K/48K） | 遮罩：23 位（另處寫 20+）放射科醫師手工標 7,629 病灶；問題由規則式模組產生（非 LLM） | 【間接實測(0 例影像；metadata 9,262 例)】z 0.3/2.5/8 mm（經 AbdomenAtlas 3.0 ID 對應之 metadata，已校正軸序）；完整 CT 需寄信 zzhou82@jh.edu，未取得影像。〔原：未明載（論文僅列模型重採樣：Merlin 1.5×1.5×3 mm、CT-CHAT 1.5 mm 等向）（原頁：論文）〕 | 註解／問題 CC-BY-4.0；程式 Apache-2.0；CT 受原資料集授權約束 | HF 公開，指令下載，無需申請；【12-09 更正：HF tumor-vqa/DeepTumorVQA_2.0 不 gated；原「完整 CT 需寄信 zzhou82@jh.edu」「HF 只有 QA」已過時，v2.0 repo 另含 benchmark 991 CT（74.6 GB），其餘影像依 AbdomenAtlas 3.0 Mini 取得，詳 6.3】 | 完整 CT 約 30 GB；2D 約 672 MB | B（間接實測，影像未取得）；由 C 改為 B。〔原：C（未明載）〕 | https://github.com/Schuture/DeepTumorVQA ；https://arxiv.org/html/2505.18915 |
| AbdomenAtlas 3.0 Mini（含 RadGPT 報告） | 影像-遮罩-報告三元組：報告生成、腫瘤偵測 | 腹部（肝、腎、胰腫瘤） | 9,262 組 CT+遮罩+報告（3,955 例有腫瘤；17 公開來源、138 機構）；HF 列 18,524 列（train 13k／test 5.49k） | 12 位放射科醫師修訂腫瘤遮罩，RadGPT 把遮罩轉為結構化／敘述報告；AI 預標＋人工 | 【實測(實檔 9 例＋metadata 9,262 例)】實檔 z 0.8/3/5 mm；metadata（已校正 489 例軸序）0.3/2.5/8 mm；NIfTI；各例原生間距。82% <=3 mm、16% >=4.5 mm；依來源：AMOS 中位 5、MSD 3.75、KiTS 3、TotalSegmentator 1.5、Trauma 2.5。〔原：未明載（metadata 含 slice thickness 與 in-plane spacing，論文未給分佈）；AA1.1 論文稱訓練集平均約 3 mm（兩版是否同源未驗證）〕 | CC-BY-NC-SA 4.0 | 公開，無 gating；HF CLI 或 download_atlas_3.sh | 586 GB | B（中位 2.5 mm；來源異質，逐例使用須依來源分流）；由 C 改為 B。〔原：C（未明載）〕 | https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas3.0Mini ；https://github.com/MrGiovanni/RadGPT |
| BIMCV COVID-19+ | COVID-19 影像／報告標註（CX/DX/CT） | 胸部 | 首版 163 CT（論文表 2 另列 2,239 CT 影像，內部矛盾）；IEEE DataPort 彙整各版本 6,687 CT 研究 | 診斷／位置標籤由神經網路自報告擷取（非看影像）；僅 10 張影像由放射科醫師手標 ROI | 未明載 | 「freely available for research」，須接受 EULA；特定條件可商用；OSF 欄位 Other | 向 BIMCV 申請，或 OSF／EUDAT；IEEE DataPort 需登入 | 未明載 | C（未明載）；本輪未取得實測（需向 BIMCV 申請） | https://github.com/BIMCV-CSUSP/BIMCV-COVID-19 ；https://osf.io/nh7g8 ；https://arxiv.org/html/2006.01174 |
| BIMCV-R（MICCAI 2024） | 3D CT 文字-影像檢索 | 胸部 | 8,069 CT（>2M 切片）、96 種疾病；病人數未載 | 報告由西班牙文以 GPT-4 翻英並人工驗證；20+ 醫療人員診斷 1,475 例 | 未明載 | 矛盾：YAML 寫 MIT，內文限學術且須申請核准 → 以限制條款為準 | HF 需申請核准（auto gated，fenofista 已通過，【12-09 已下載】） | >700 GB（實際 659 GiB，40 個 CT zip） | C→B（【12-09 實測】z spacing 有效 7,092 例，第 5/50/95 百分位 0.7/1.25/5.0 mm；948 例無效；異質，逐例判斷）；〔原：C（未明載）；本輪未取得實測（HF 需申請核准）〕；詳 6.3 | https://huggingface.co/datasets/cyd0806/BIMCV-R ；https://arxiv.org/html/2403.15992 |
| CT-3DRRG／BIMCV-RG | 3D 報告生成基準（Argus） | 多為胸部 | CT-3DRRG 49,849（BIMCV-R+CT-RATE+INSPECT 組合，僅搜尋摘要）；BIMCV-RG 5,328 | 報告（BIMCV 為西班牙文） | 未明載 | 未驗證 | 未驗證 | 未明載 | C（未明載）；本輪未取得實測（需申請） | https://arxiv.org/html/2406.07146v3 |
| M3D（M3D-Cap／VQA／Seg） | 影像-文字配對、VQA（多選）、分割、定位 | 以 CT 為主、多部位（Radiopaedia） | M3D-Cap 120,092 影像／42,496 文字；M3D-VQA 96,170 影像／509,755 QA；M3D-Seg 5,772 影像；RefSeg 210；共 662K 指令-回應對 | 報告來自 Radiopaedia（編輯審閱）；VQA 由 Qwen72B 從報告生成並規則去噪，測試集經 LLM＋專家檢查（通過率 99.4%） | 未明載（GitHub、HF 頁、論文均未載；輸入 1×32×256×256，未規定 spacing） | HF 標 Apache-2.0，但頁面稱未經許可禁止商用；Radiopaedia 核准「支持機器學習非商業使用」；程式 MIT | **M3D-Cap HF 已被 DMCA 停用（Access disabled）**；M3D-VQA 僅 CSV 無影像，影像需自 M3D-Cap | M3D-Cap 約 978 GB（頁首 1.07 TB）；M3D-VQA 365 MB | C（未明載；影像取得受阻）；本輪未取得實測（HF M3D-Cap 因 DMCA Access disabled） | https://github.com/BAAI-DCAI/M3D ；https://huggingface.co/datasets/GoodBaiBai88/M3D-Cap ；https://arxiv.org/abs/2404.00578 |
| MedMD／RadMD（RadFM；RP3D） | Caption、VQA、Modality、Rationale | 多部位（Radiopaedia 3D） | MedMD 16M 影像，含約 500k 3D（arXiv 某版說 180k 3D；Nature Comm 版稱 615K 3D，版本間不一致）；RP3D-Caption 73K（濾後 51K）、VQA 205K（142K）、Modality 264K（236K）、Rationale 73K（43K）；RadMD 約 3M 影像文字對 | RP3D 由 Radiopaedia 編輯委員會審閱；RadBench 由 8 人驗證 | 未明載（論文僅述深度縮放為 4 的倍數、上限 64） | 資料本身未載授權；CSV 在 HF 為 Apache-2.0；程式 MIT；論文 CC BY 4.0 | Rad3D（Radiopaedia）需寄信核准；CSV 公開；權重論文稱將公開（未驗證實際釋出） | 未明載（CSV 約 668 MB、2.38M 列，不含影像） | C（未明載；3D 影像需寄信）；本輪未取得實測（Rad3D 需寄信核准） | https://github.com/chaoyi-wu/RadFM ；https://huggingface.co/datasets/chaoyi-wu/RadFM_data_csv ；https://arxiv.org/html/2308.02463 |
| ReXGroundingCT | 由自由文字發現做 3D 分割（grounding） | 胸部（肺與胸膜發現） | 3,142 CT、8,028 發現（14 類）、16,301 實體；train 2,992／val 50／私有 test 100；v2 另加 1,134 train（1,895 發現）；另有 MICCAI 2026 切分（val 200／test 300） | GPT-4 抽出陽性發現 → 專家手工分割；train 經放射科醫師 QA，val／test 全由放射科醫師標；v2 放射科醫師 88.5%、住院醫師 11.5% | 未明載（僅 volume shape；CT 來自 CT-RATE，厚度見 CT-RATE） | CC BY-NC-SA 4.0，並受 CT-RATE 條款約束 | Gated（HF 同意）；CT 不再散布，須自 CT-RATE 取得；【更新】影像已擁有（taipei1 CT-RATE），只缺標註，取代原「需 CT-RATE 權限」說法 | 4.64 GB（僅遮罩／標註；【12-09 已下載】4,451 檔，mask 為多標籤 (F,H,W,D)、affine 為單位矩陣，詳 6.3） | B（影像已擁有，只缺標註；厚度隨 CT-RATE，歸 B（未自行實測）；取代原「需 CT-RATE 權限」說法）；由 C 改為 B。〔原：C（本身未明載；影像為 CT-RATE，若沿用應為 B，未驗證）〕 | https://huggingface.co/datasets/rajpurkarlab/ReXGroundingCT ；https://arxiv.org/html/2507.22030v2 |
| CTRG（Brain-263K／Chest-548K） | CT 報告生成 | 腦、胸 | Brain 263,670 CT；Chest 548,696 CT（GitHub 描述；「548K」疑為切片／影像計數，無法確認）；論文使用端多用 1,804 組子集（各論文切分不同） | 未明載（chest 頁僅稱 authoritative diagnosis reports）；語言、來源醫院未說明；原始論文未找到 | 未明載 | 未明載 | Baidu Pan（連結在 GitHub），repo 有範例 examples.rar | 未明載 | C（未明載）；本輪未取得實測（Baidu Pan） | https://github.com/tangyuhao2016/CTRG |
| CancerVerse（MICCAI 2026） | 多癌種縱向篩檢（腫瘤分割＋報告＋病理＋臨床變數） | 骨盆／腹部／胸部 | HF：24,422 CT、14,599 病人、22,344 檢查、13 癌種、12,529 腫瘤標註；論文摘要 24,168 CT／13,863 病人；審稿引 23,742（數字不一） | 28 位專家手工畫遮罩、無 AI 遮罩（作者回覆）；報告覆蓋 9,316 病人 | 【實測(抽樣 22 例：批一 12＋批二 10，等距抽樣僅讀 header)】批一 S/I 軸 0.41/1/2 mm（取層間方向 1/1/2.5）；批二 1.0/1.25/2.5 mm；NIfTI；各例原生。無一例 5 mm；CV_00002221、CV_00022202 為冠狀向取像、CV_00005427 為軸向置換，須先檢查軸向。〔原：未明載〕【12-09 補充：標註並非來自 HF，而來自 JHU 主機；至少約 618 例為軸向置換（z 不在 axis 2，例 CV_00005427、CV_00007587），z 軸須由 axcodes 判斷；詳 6.3】 | CC BY-NC-ND 4.0 | HF 公開下載，登入可選（【12-09 更正：影像 HF，標註 JHU 主機；影像 24,422 個、約 2.8 TiB 已下載完成】） | 約 3.04 TB（CT 約 3 TB＋標註約 40 GB） | B（【12-09 已更正】原「中位約 1–1.25 mm」僅為 22 例抽樣，全量未測，不可當全集厚度；批一／批二異質）；由 C 改為 B。〔原：C（未明載）〕 | https://huggingface.co/datasets/BodyMaps/CancerVerse ；https://papers.miccai.org/miccai-2026/0148-Paper0562.html |
| RAD-ChestCT | 多異常分類（84 異常×52 位置） | 胸部 | Zenodo 首批 3,630 CT（約 10%）；完整 35,747 CT／19,661 病人 | SARLE 規則式框架由報告擷取（自動） | 0.125–5 mm，平均 0.706 mm（二手：CT-RATE 論文引述） | Restricted（細節未載） | Zenodo 受限存取，需寄信說明單位與用途 | 未明載（npz 壓縮） | B（平均 0.706 mm，二手出處） | https://zenodo.org/records/6406114 ；https://cvit.duke.edu/resource/rad-chestct-dataset/ |
| CT-SpatialVQA（2026） | 空間語意 VQA | 胸部 | 9,077 QA、1,601 份報告（CT-RATE test） | GPT-4o 生成、Gemini 2.5 Flash 驗證；人工抽查 12%，一致 95% | 未明載 | 資料授權未明載（頁面 CC BY 4.0 僅為論文）；CT 受 CT-RATE 條款約束 | GitHub；僅 QA，影像需自 CT-RATE；【更新】影像已擁有（taipei1 CT-RATE），只缺標註，取代原「需 CT-RATE 權限」說法 | 未明載 | B（影像已擁有，只缺標註；厚度隨 CT-RATE，歸 B（未自行實測）；取代原「需 CT-RATE 權限」說法）；由 C 改為 B。〔原：C（未明載）〕 | https://github.com/BioMedIA-MBZUAI/CT-SpatialVQA ；https://arxiv.org/html/2605.08787 |
| CT-GroundBench（2026） | 純文字 LLM 基準：發現 → 臨床表型／HU 區間 grounding | 胸部 | Task1 500 對（50 表型）；Task2 3,020 句／3,517 實例 | Task1 臨床醫師初標＋專家修正；Task2 由 ReXGroundingCT 分割 HU 1–99 百分位自動計算 | 未明載（非影像資料集） | CC BY-NC-SA 4.0 | 公開但須登入並同意條款 | 36.6 MB | —（純文字） | https://huggingface.co/datasets/haifan-gong/CTGroundBench |
| MedVista3D 衍生 LLM 改寫 CT-RATE 報告 | 疾病偵測、報告 | 胸部 | 未載改寫報告數 | GPT-4o／Qwen2.5 改寫成逐項有無敘述，未載人工驗證 | 未明載 | 未明載 | 論文稱接受後釋出（是否已釋出未證實） | 未明載 | —（衍生文字，釋出未證實） | https://arxiv.org/html/2509.03800 |
| VietPET-RoI（ACL 2026） | 區域級報告生成 | 全身 PET/CT | 200 研究 → 600 區域樣本、1,960 RoI | 8 位核醫科醫師標 RoI，資深醫師驗證 | 未明載 | 僅稱限非商業研究、簽使用協議；正式授權未明載 | 論文接受後釋出（GitHub） | 未明載 | C（未明載；PET/CT 非純 CT）；本輪未取得實測（無可直接下載來源） | https://github.com/Etdihatthoc/VietPET-RoI_ACL2026 ；https://arxiv.org/abs/2604.18145 |
| ViMed-PET（NeurIPS 2025 D&B） | PET/CT 報告生成、VQA、研究比較 | 全身 PET/CT | 2,757 研究、約 1.57M 配對切片；8,271 VQA 對話、5,571 報告生成樣本 | 原始越南文臨床報告；GPT-4o few-shot 擷取＋兩位醫師驗證 | 未明載（僅述每例 250–500 切片） | 資料授權未明載（頁面 CC BY-NC-SA 僅為論文） | 頁面未提供連結 | 未明載 | C（未明載；PET/CT 非純 CT） | https://arxiv.org/html/2509.24739 |
| CT-Bench（2026） | 病灶描述、7 項 MCQ VQA | 全身（DeepLesion 來源） | 20,335 病灶／7,795 CT 研究／3,793 病人；MCQ 2,850 對 | PACS 報告擷取＋GPT-4 初標＋人工精修＋專家驗證 | 未明載（釋出為軟組織窗 PNG 切片，2D 為主，非完整 3D） | CC BY-NC-SA 4.0 | Kaggle 公開 | 未明載 | C（未明載；2D 切片）；不適用：2D PNG 切片，無 3D 厚度可量 | https://arxiv.org/html/2602.14879 |
| RadImageNet-VQA（MIDL 2026） | CT／MRI VQA | 多部位 | 750K 影像、7.5M QA（僅搜尋摘要，未逐頁核實） | 未核實 | 未明載（影像為 2D） | 未核實 | HF 公開（依摘要） | 未核實 | C（未明載；2D）；不適用：2D 影像，無 3D 厚度可量 | https://arxiv.org/abs/2512.17396 |
| RSNA-PE（RSPECT） | 肺栓塞偵測（影像級／檢查級標籤） | 胸部 CTPA | >12,000 CTPA（Kaggle 子集較小：陰性抽掉 30%） | 逐切片＋檢查級標籤；訓練 1 位讀者、測試 3 位盲讀；無 mask／box | 【實測(抽樣 8 個完整 series，test 分割)】z 1.25/1.25/3.0 mm（1.25×5、2.0×2、3.0×1）；DICOM 原始；tag 與實際間距一致；n<10 僅供參考。〔原：未明載（資料論文 doi 10.1148/ryai.2021200254 未讀到）（搜尋）〕 | RSNA MIRA 研究使用協議，非商用；AWS 清單另述需引用 | AWS Open Data／RSNA MIRA／Kaggle | 未明載 | B（CTPA 皆 <=3 mm，僅供參考）；由 C 改為 B。〔原：C（未明載）〕 | https://registry.opendata.aws/rsna-pulmonary-embolism-detection/ |
| STOIC2021 | COVID 診斷＋嚴重度（插管／死亡） | 胸部 | 10,735 位；公開訓練集 2,000 | 影像級（PCR、嚴重度）；無 mask | 【實測(抽樣 10 例，1,000 例訓練集等距抽樣)】z 0.5/0.71/1.5 mm；mha 檔頭 ElementSpacing；全為薄切、無 5 mm。〔原：未明載（挑戰論文僅提 1.6 mm 重採樣，為預處理）（原頁／搜尋）〕 | CC BY-NC 4.0（公開 2,000 例） | AWS CLI `--no-sign-request` | 未明載 | B（全為薄切）；由 C 改為 B。〔原：C（未明載）〕 | https://stoic2021.grand-challenge.org/stoic-db/ ；https://registry.opendata.aws/stoic2021-training/ |
| COVID-CT-MD | COVID／CAP／正常分類 | 胸部 | 305 CT（169 COVID、60 CAP、76 正常） | 病人級、切片級（79 例）、肺葉級標籤；3 位放射科醫師 | 2 mm（Table 2，三組皆是）（原頁） | 論文 CC BY 4.0；影像授權未於頁面明載 | figshare | 未明載 | B（2 mm） | https://figshare.com/collections/COVID-CT-MD_COVID-19_Computed_Tomography_CT_Scan_Dataset_Applicable_in_Machine_Learning_and_Deep_Learning/5129081 |
| MosMedData（COVID19_1110） | COVID 嚴重度分級；少量分割 | 胸部 | 1,110 CT；其中 50 筆有二值 mask | 影像級嚴重度（CT-0~4）；50 筆專家 mask（MedSeg） | 採集 1.0 mm，但存檔僅保留每 10 張取 1 張（儲存間距 8 mm），兩者矛盾（搜尋） | CC BY-NC-ND 3.0 | 官網下載 | 未明載 | C（採集 1 mm 與存檔 8 mm 矛盾）；本輪未取得實測（從 taipei1 連 mosmed.ai 逾時） | https://mosmed.ai/en/datasets/covid19_1110/ ；https://arxiv.org/pdf/2005.06465 |
| RSNA-ICH（2019） | ICH 偵測＋亞型（切片級） | 腦 | >25,000 檢查／874,035 張 | 切片級 5 亞型標籤（>60 位志工放射科醫師）；無 mask（MBH-Seg 以其為基礎） | 【本輪嘗試實測，無法量測】發佈版 DICOM 已移除 SliceThickness tag（隨機抽 10 張皆空），單張亂序無法重組位置間距。〔原：未明載（資料論文 doi 10.1148/ryai.2020190211 未讀到）（搜尋）〕 | RSNA MIRA 研究協議；非商用，須標示 Copyright RSNA 2019 | AWS／Kaggle／MIRA | 未明載 | C（未明載）；實測無法判斷，維持 C | https://registry.opendata.aws/rsna-intracranial-hemorrhage-detection/ |
| CQ500 | 頭部 CT 關鍵發現（掃描級分類） | 腦 | 491 CT（B1 214＋B2 277；約 19.3 萬切片） | 3 位放射科醫師多數決，掃描級標籤；無 mask | 未明載（論文全文未解析到）（搜尋） | 未明載 | qure.ai 官網 | 未明載 | C（未明載）；本輪未取得原始 CQ500（qure.ai 連線逾時；torrent 未做）；同源 Seg-CQ500 已實測，見 2.4 | https://headctstudy.qure.ai/dataset ；https://arxiv.org/pdf/1803.05854 |

**本章重點**

1. 官方明載厚度者極少：CT-RATE（0.035–6 mm，平均 1.231 mm）、INSPECT（1.0–3.0 mm）、RAD-ChestCT（0.125–5 mm，平均 0.706 mm，二手），三者皆為 B，無任何 A 類；其餘多數為 C。
2. 與 CT-RATE 衍生者（RadGenome、3D-RAD、ReXGroundingCT、CT-SpatialVQA、CT-CHAT）影像皆來自 CT-RATE，厚度本身未另載；【2026-12-07 更新】CT-RATE 已在 taipei1 擁有，影像已擁有、只缺標註，厚度隨 CT-RATE 歸 B（未自行實測）。〔原：需自 CT-RATE 取得影像。〕
3. 取得受阻或受限：M3D-Cap（DMCA）、MedMD Rad3D（寄信）、BIMCV-R（申請）、RAD-ChestCT（受限）、INSPECT／Merlin／CT-RATE（同意條款或 DUA）。【12-09 更正：BIMCV-R 為 auto gated，fenofista 已通過並下載完成；INSPECT 已取得 SAS 並下載；RAOS 需向作者索取密碼】
4. 可直接下載且影像為主：AbdomenAtlas 3.0 Mini（586 GB）、DeepTumorVQA（約 30 GB）、CancerVerse（約 3 TB），三者厚度皆未明載（C）。【12-09 更正：三者後續實測已判 B（見各列與六章），CancerVerse 與 AbdomenAtlas 3.0 Mini 已下載完成；DeepTumorVQA 2.0 影像依 AbdomenAtlas 3.0 Mini，原「約 30 GB」已過時】
5. 【2026-12-07 實測更新】CancerVerse、STOIC2021、RSNA-PE、AbdomenAtlas 3.0 Mini（及其間接對應的 DeepTumorVQA）實測皆為 B（無 A）；RSNA-ICH 無法量測；詳見文末「六、實測彙整」。
6. 標註屬模型或 LLM 偽標籤：CT-RATE（RadBERT）、INSPECT（Longformer）、RadGenome、M3D-VQA（Qwen72B）、CT-SpatialVQA（GPT-4o）；以人工為主：ReXGroundingCT、DeepTumorVQA 遮罩、CancerVerse。

---

## 二、分割

### 2.1 腹部／全身（器官、腫瘤、病灶）

| 名稱 | 任務 | 部位 | CT 數量 | 標註類型與來源 | 切片厚度（出處等級） | 授權 | 取得方式 | 大小 | 5 mm 分類 | 來源 URL |
|---|---|---|---|---|---|---|---|---|---|---|
| TotalSegmentator（v1／v2／MR） | 全身多結構分割 | 全身 | v1：1,204 CT（104 結構）；v2：CT 1,228（117 結構）、MR 616（50 類）；lung_nodules subtask 1,353 人（含 LIDC-IDRI） | 模型預標＋人工修正的迭代流程（依論文已知流程，未逐字核對，次級可信） | 【實測(抽樣 24 例：v1 12＋v2 12)】z 1.5/1.5/1.5 mm；NIfTI；發佈版已全數重採樣為 1.5 mm 等向，原始厚度不可還原。〔原：未明載（v1 論文：各例各異，訓練重採樣 1.5 mm 等向，另有 3 mm 模型；v2 沿用與否未核實）（原頁：論文）〕 | CC BY 4.0（分割報告）；胸／骨報告記 Zenodo 頁未寫、Academic Torrents 標 CC BY 4.0；foundation 報告記未驗證（三者並列） | Zenodo 直接下載；有 102 例子集 | v1 28.4 GB；v2 23.6 GB（v2.0.1） | B（發佈版已重採樣；原始厚度不可還原）；由 C 改為 B。〔原：C（未明載）〕 | https://zenodo.org/records/6802614 ；https://zenodo.org/records/10047292 ；https://zenodo.org/records/14710732 |
| AMOS22（AMOS-CT） | 腹部多器官 | 腹部 | 500 CT＋100 MRI（Table 1 總計 600）；8 台不同廠牌掃描儀 | 模型預標＋人工修正（junior 修正、senior 確認） | AMOS 全體 min/max/median＝0.82/6.0/5.0 mm；AMOS-CT＝1.25/5.0/5.0 mm（論文 Table 8）；重建厚度 2.5–5 mm（部分機構）（原頁：論文） | 未逐字確認（社群通用 CC BY 4.0，未核實） | Grand Challenge／Zenodo | 未明載 | A（AMOS-CT 中位 5.0 mm；MRI 不適用）；本輪未直接實測，間接佐證：AbdomenAtlas 3.0 metadata 的 AMOS 來源中位 5（80% >=4.5） | https://arxiv.org/abs/2206.08023 ；https://amos22.grand-challenge.org |
| BTCV（Synapse） | 腹部多器官 | 腹部 | 50 CT（30 train＋20 test） | 人工（Vanderbilt） | 2.5–5.0 mm，中位 3.0 mm（二手：AMOS Table 8；Synapse 頁需登入／JS 未取得） | Synapse 註冊同意（CC BY 類，頁面未核實） | Synapse 註冊下載 | 未明載 | B（中位 3.0 mm，二手） | https://www.synapse.org/Synapse:syn3193805/wiki/217752 |
| WORD | 腹部器官（含 scribble 弱標註） | 腹部（放療前 CT、未增強） | 150 | 人工（20 年以上經驗放療腫瘤醫師） | 2.5–3.0 mm（論文：159–330 slices／例，in-plane 0.976 mm）（原頁：論文） | 頁面未明載 | GitHub 連結 | 未明載 | B（2.5–3.0 mm） | https://github.com/HiLab-git/WORD ；https://arxiv.org/abs/2111.02403 |
| RAOS | 放療腹部器官；含器官切除／殘缺情境 | 腹部 | 413（另有 413×9 合成 MR） | 人工（資深腫瘤醫師）；含部分 WORD 病例（16→19 類擴充）；317 診斷／放療、22 部分切除、74 全切 | 未明載（GitHub 與論文全文 grep 均無數值） | repo GPL-3.0；資料僅限學術研究（申請信範本） | Google Drive＋寄信向作者索取解壓密碼（【12-09 補充】Drive 共 3 個檔；RAOS-Real.zip 7.03 GB 已下載但 zip 加密（848/877 項），需向作者索取密碼，無授權檔；SyntheticMRI、RealCT-Crop 未下載；詳 6.3） | 未明載 | C（未明載）；本輪未取得實測（zip 加密，需寄信索取解壓密碼） | https://github.com/Luoxd1996/RAOS ；https://arxiv.org/abs/2406.13674 |
| FLARE22 | 腹部 13 器官半監督 | 腹部 | 2,300 CT（50+ 中心；少量標註＋大量未標註） | 人工＋偽標籤（半監督設定） | 未明載（官方頁未寫） | 官方頁未明載；授權逐子集；【12-09 補充：HF FLARE-MedFM 的 FLARE22 50 例標註（Zenodo 7860267，CC BY 4.0，1.5 GB）已下載】 | Grand Challenge | 未明載 | C（未明載）；本輪未取得實測（Grand Challenge 需登入）；間接：AA metadata 內 FLARE 來源 100 例中位 3（0.9–5；27% >=4.5），無法確認對應 FLARE22 或 23，僅供參考 | https://flare22.grand-challenge.org/ ；https://github.com/JunMa11/FLARE |
| FLARE23 | 腹部器官＋泛癌 | 腹部（13 器官＋腫瘤） | 4,000（2,200 部分標註＋1,800 未標註）；100 完整標註驗證；400 完整標註測試 | 部分人工＋未標註；測試為人工；由授權允許之公開資料集整理，轉 NIfTI 保留 HU | 未明載（論文僅說各公開資料來源） | 由授權允許之公開資料集整理；【12-09：不建議使用 FLARE23／Task3／FLARE21，改用 HF FLARE-MedFM 之 Task4／PancancerCTSeg／Task2，見 6.3】 | CodaLab／官方 | 未明載 | C（未明載）；本輪未取得實測（CodaLab／Codabench 註冊，HF FLARE-MedFM gated） | https://arxiv.org/abs/2408.12534 ；https://codalab.lisn.upsaclay.fr/competitions/12239 |
| FLARE24／25 | 泛癌分割、筆電端器官分割、MRI 域適應 | 腹部 | FLARE25：二手稱 10,000+ CT；訓練 2,200 部分標註＋1,800 未標註（未找到官方 FLARE25 頁面證實，數字可信度低，可能沿用 2023） | 同 FLARE23 | 未明載 | 未明載 | Codabench；FLARE25 見 Zenodo 19847954 | 未明載 | C（未明載）；本輪未取得實測（同 FLARE23；FLARE25 的 Zenodo 19847954 只有論文 PDF） | https://github.com/JunMa11/FLARE ；https://zenodo.org/records/19847954 |
| AbdomenCT-1K | 腹部 4 器官（肝、腎、脾、胰） | 腹部 | 1,112 | 半自動（多模型預標＋人工修正） | 彙整自 LiTS（0.45–6.0 mm）、KiTS、MSD、NIH Pancreas（1.5–2.5 mm）、NJU（1.25–5 mm）；整體 min/max 在 Supplementary Table 1（未取）（原頁：論文） | 子集授權混合（CC BY／CC BY-SA 4.0／CC BY-NC-SA 4.0） | GitHub 連結（僅標註＋引導取得原始影像的情形需確認） | 未明載 | C（子集混合 0.45–6 mm）；本輪未量測（間接：AA metadata 內 AbdomenCT 來源 411 例中位 2.5，範圍 0.45–7） | https://github.com/JunMa11/AbdomenCT-1K ；https://arxiv.org/abs/2010.14808 |
| AbdomenAtlas 1.0 Mini（前身 AbdomenAtlas-8K） | 腹部 9 類器官 | 腹部 | 5,195（前身 8,448 CT） | AI 預標＋人工審查（active learning） | 未明載；AbdomenAtlas 論文：訓練集平均約 3 mm（僅平均值，分布未明載）（原頁：論文） | CC BY-NC-SA 4.0 | HF，需登入同意條款 | 未明載（頁面需登入） | B（平均約 3 mm，分布未明載） | https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas1.0Mini ；https://arxiv.org/pdf/2305.09666 |
| AbdomenAtlas 1.1 | 腹部 25 結構＋腫瘤偽標註 | 腹部（部分全身） | 論文 9,262（88 院）；foundation 報告：共 20,460 volumes（AA1.1 公開 9,262；FullBodyAtlas-1K 1,761；AA-9K 9,437 留作外部驗證）；SuPreM repo 權重表寫 2,100 CT（不一致，原因未說明） | AI＋人工審查；約 673K 器官 mask、約 51.8K 腫瘤偽標註（六類，未驗證） | 論文：訓練集平均約 3 mm；私有測試集 0.5 mm；保持原解析度（原頁：論文） | 頁面未能取得（HF 401）；SuPreM 資料頁標 CC BY-NC-SA 4.0（搜尋結果，需再核） | HF，同意聯絡資訊後下載 | 原解析度 1.8 TB | B（訓練平均約 3 mm）；本輪未取得實測（HF gated），沿用 AA 3.0 結論 B（推論） | https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas1.1Mini ；https://arxiv.org/html/2407.16697v2 |
| CT-ORG | 多器官 | 全身／腹部／低劑量混合（6 類：肝、肺、膀胱、腎、骨、腦） | 140（119 train／21 test） | 肺／骨：形態學演算法；其餘人工（ITK-SNAP） | 未明載（論文提及 LiTS 子集軸向解析度 0.56–1.0 mm；整體需讀 NIfTI header）（搜尋；TCIA 逾時） | CC BY 3.0（TCIA 慣例，未核實） | TCIA（NIfTI） | 16.9 GB | C（未明載）；本輪未取得實測（TCIA NBIA 公開 API 查無此 collection 名稱）；間接：AA metadata 內 CT-ORG 來源 64 例中位 1（0.7–5；86% <=3），僅供參考 | https://www.cancerimagingarchive.net/collection/ct-org/ |
| CHAOS（CT 部分） | 肝（CT）；肝腎脾（MRI） | 腹部 | CT 40（20 train／20 test）；MRI 40 | 人工；測試標註不公開 | 【實測(抽樣 20 例，訓練集 CT 全部)】實際相鄰間距 z 1.0/1.6/2.0 mm（SliceThickness tag 2.0–3.2）；DICOM 原始。tag 與實際不一致（tag 3.2 的 11 例實際 1.6 或 2.0；tag 2.0 的 7 例實際 1.0，疑 50% 重疊重建）。與 AMOS 論文 Table 8 所稱 5.5–9.0 mm 不符，並列。〔原：Zenodo 頁未載；AMOS Table 8：5.5–9.0 mm，中位 9.0（二手）〕 | CC BY-NC-SA 4.0 | Zenodo | 約 2.0 GB | B（實測與 AMOS 論文（二手）不符，以實測為準）；由 C 改為 B。〔原：C（僅二手數值，偏厚；建議量測）〕 | https://zenodo.org/records/3431873 |
| MSD Task03 Liver | 肝＋腫瘤 | 肝 | 131 train＋70 test | 放射科醫師人工 | 0.45–6.0 mm；in-plane 0.5–1.0 mm（原頁：論文）；AMOS Table 8：min 0.7／max 5.0／中位 1.0（二手） | CC BY-SA 4.0 | Google Drive | 未明載 | B（中位 1.0 mm；與 LiTS 重疊） | http://medicaldecathlon.com/ ；https://arxiv.org/pdf/1902.09063 |
| MSD Task07 Pancreas | 胰＋腫瘤 | 胰（MSKCC） | 420 | 放射科醫師人工 | MSD 論文未單獨給；AMOS Table 8（二手）：min 0.70／max 7.5／中位 2.5 mm | CC BY-SA 4.0 | Google Drive | 未明載 | B（中位 2.5 mm，二手） | http://medicaldecathlon.com/ |
| MSD Task08 Hepatic Vessel | 肝血管＋腫瘤 | 肝 | 443 | semi-automatic（level-set）＋放射科醫師修正 | 2.5–5 mm（原頁：論文；中位未載） | CC BY-SA 4.0 | Google Drive | 未明載 | C（範圍橫跨 2.5–5 mm，中位未載）；本輪未取得實測（9.3 GB tar 的 header 走訪逾 15 分鐘無回應，已終止）；間接：AA metadata 的 MSD 來源 742 例（含各 Task）中位 3.75、48% >=4.5 | http://medicaldecathlon.com/ |
| MSD Task09 Spleen | 脾 | 脾（MSKCC） | 61 | semi-automatic＋專家修正 | 論文稱與 Task08 相近（2.5–5 mm）（原頁）；AMOS Table 8：1.5–8.0，中位 5.0（二手） | CC BY-SA 4.0 | Google Drive | 未明載 | A（二手中位 5.0 mm；建議抽樣驗證） | http://medicaldecathlon.com/ |
| MSD Task10 Colon | 結腸腫瘤 | 結腸（非增強） | 190 | 放射科醫師人工（ITK-SNAP） | 【實測(抽樣 12 例，imagesTr 126 例；AWS msd-for-monai)】z 3/5/5 mm（5 mm×8、4、3×3）；NIfTI；文獻 1–7.5 mm，本次未抽到 <3 mm。〔原：1–7.5 mm（原頁：論文）〕 | CC BY-SA 4.0 | Google Drive | 未明載 | A（約 2/3 為 5 mm）；由 C 改為 A。〔原：C（範圍 1–7.5 mm）〕 | http://medicaldecathlon.com/ |
| KiTS19 | 腎＋腎腫瘤 | 腎（corticomedullary 期） | 300（210 train／90 test） | 人工（醫學生，臨床主任督導） | 【實測(抽樣 10 例：case 0–209，HF neheller/KiTS-Challenge-Imaging)】z 0.5/4/5 mm；NIfTI（z 在第 0 軸，axcodes=IPL）；與 KiTS21（同 300 例）、KiTS23 合併 20 例：5 mm×10、3×2、2.5/2/1.5/1 各 1、0.5×4，雙峰。〔原：未明載（論文 Fig.3 僅有分佈圖）〕 | CC BY-NC-SA 4.0（AbdomenCT-1K 論文所述） | GitHub 下載 | 未明載 | C（雙峰，無單一中位；需逐例篩選（可取 5 mm 子集））；實測後分類不變。〔原：C（未明載）〕 | https://kits19.grand-challenge.org/ ；https://arxiv.org/abs/1912.01054 |
| KiTS21 | 腎、腫瘤、囊腫 | 腎 | 300 train＋100 test（訓練集＝KiTS19 的 300 例） | 人工（多標註者） | 【實測(抽樣 10 例，同 KiTS19 的 case 0–209)】z 0.5/4/5 mm；雙峰，見 KiTS19 列。〔原：未明載（論文文字無原始厚度；模型重採 1.99/0.78 mm）〕 | 未明載 | 官方 | 未明載 | C（雙峰；需逐例篩選）；實測後分類不變。〔原：C（未明載）〕 | https://kits21.kits-challenge.org/ ；https://arxiv.org/abs/2307.01984 |
| KiTS23 | 腎、腫瘤、囊腫 | 腎（含 nephrogenic 等多期相） | 489 train＋110 test | 人工 | 【實測(抽樣 10 例：case 300–588)】z 0.5/3.75/5 mm；NIfTI；雙峰。〔原：未明載（搜尋無數值，Zenodo 頁逾時）〕 | CC BY-NC-SA 4.0 | GitHub／Zenodo | 未明載 | C（雙峰；需逐例篩選）；實測後分類不變。〔原：C（未明載）〕 | https://kits-challenge.org/kits23/ ；https://zenodo.org/records/7840134 |
| LiTS | 肝＋肝腫瘤 | 肝 | 201（131 train＋70 test） | 人工（多中心） | train 中位 1.0 mm（IQR 0.8–1.5）；test 中位 1.5 mm（IQR 0.8–4.0）；整體 0.45–6.0 mm（原頁：論文） | CC BY-SA 4.0（AbdomenCT-1K 論文所述） | CodaLab | 未明載 | B（中位 1.0／1.5 mm） | https://competitions.codalab.org/competitions/17094 ；https://arxiv.org/abs/1901.04056 |
| 3D-IRCADb-01 | 肝、腫瘤、血管等 | 肝 | 20 | 人工（75% 有肝腫瘤） | 官方頁僅列每人 voxel 大小表（未取值）；二手範圍不一致（0.625–2.5／1.6–4 mm 等），不採信 | 官方頁未明載 | IRCAD 網站下載 | 未明載 | C（二手矛盾） | https://www.ircad.fr/research/data-sets/liver-segmentation-3d-ircadb-01/ |
| SLIVER07 | 肝 | 肝 | 30（20 train／10 test） | 人工；測試標註不公開 | 官方頁未明載；二手：0.7–5.0 mm（arXiv 2102.12056）或 0.5–5／1–3 mm，來源間不一致 | 官方頁未明載 | Grand Challenge | 未明載 | C（二手矛盾） | https://sliver07.grand-challenge.org/ |
| Pancreas-CT（NIH，TCIA） | 胰 | 胰 | 82（TCIA v2 為 80） | 人工（醫學生逐切片，放射科醫師審核）；17 例為健康腎捐贈者 | 1.5–2.5 mm（搜尋摘要／AbdomenCT-1K 論文引述，二手） | CC BY 3.0 | TCIA | 未明載 | B（1.5–2.5 mm，二手） | https://doi.org/10.7937/K9/TCIA.2016.TNB1kqBU |
| PanTS | 胰腫瘤＋周邊結構（24 結構） | 胰 | 36,390（145 中心）；公開訓練 9,901，測試 26,489 保留 | AI 預標＋專家驗證 | 訓練集中位 2.50 mm（IQR 0.87–3.00）；測試集中位 1.25 mm（IQR 1.25–2.50）（原頁：論文） | CC BY-NC-SA | HF（訓練集） | 未明載 | B（中位 2.5／1.25 mm） | https://github.com/MrGiovanni/PanTS ；https://arxiv.org/abs/2507.01291 |
| PanTS-XL | 胰腫瘤＋88 結構 | 胰 | 47,315 | AI＋專家驗證 | 未明載 | 未明載（早期取得） | 早期取得 | 未明載 | C（未明載；缺官方頁佐證） | https://github.com/MrGiovanni/PanTS |
| PANORAMA | 胰管腺癌偵測／診斷（標註為病灶 mask） | 胰 | 公開 2,238（Radboud＋UMCG；另含 MSD 194＋NIH 80 重疊）（batch1） | 482 人工＋1,756 全自動（HF 鏡像統計） | 【實測(抽樣 12 例，batch_1 共 557 例)】z 0.8/1.5/4 mm（0.8、1、1.5×6、2.4×2、2.5、4）；NIfTI（nnU-Net 命名，CT 通道 _0000）；原生。〔原：未明載〕 | Zenodo 頁未逐字確認；HF 鏡像 CC BY-NC 4.0 | Zenodo 4 batch | batch 1 為 49.3 GB | B（中位 1.5 mm）；由 C 改為 B。〔原：C（未明載）〕 | https://zenodo.org/records/13715870 |
| ULS23 | 通用病灶 3D 分割 | 胸腹骨盆（肺、肝、腎、胰、結腸、骨、淋巴結等） | 訓練 38,693 病灶；評估 775 病灶／284 病患 | 全標註（人工）＋弱標註（DeepLesion 精修）混合；含 DeepLesion、KiTS21、LiTS、LIDC、MSD、NIH-LN 子集 | 【實測(三個 VOI 子集各 10 例，共 30 例)】Radboudumc_Pancreas 1/3/3 mm；DeepLesion3D 1/1/5（7 例 1 mm、3 例 5 mm；hard-negative mining 選樣，非隨機）；Radboudumc_Bone 0.7/1.15/1.5；NIfTI VOI（原 spacing）；kits21、LiTS 等其他分段未取樣。〔原：未明載（VOI 256×256×128 以原 spacing 提供；分佈見論文圖 A.8）〕 | CC BY-NC-SA 4.0 | Zenodo 分多 part（4 或 5 part，兩報告寫法不同） | 未明載 | C（各子集異質（跨群），僅抽 3 個子集 VOI，維持 C）；實測後分類不變。〔原：C（未明載）〕 | https://zenodo.org/records/10035161 ；https://arxiv.org/abs/2406.05231 |
| CRLM-CT（Colorectal-Liver-Metastases） | 肝、殘肝、門靜脈、腫瘤 | 肝（MSKCC） | 197 病患 | 半自動＋人工細修 | 【實測(抽樣 8 個 CT series，篩選 30–450 張)】z 1.5/5/7.5 mm（1.5×2〔tag 2.5，重疊重建〕、5×3、7.5×3）；DICOM 原始；篩選條件可能漏掉較厚的少張數 series；n<10 僅供參考。〔原：未明載（Sci Data 論文全文無數值）（TCIA 逾時）〕 | TCIA（未核實） | TCIA（DICOM＋SEG） | 約 10 GB | C（三群異質（1.5/5/7.5），中位 5 但 n=8；需逐例篩選）；實測後分類不變。〔原：C（未明載）〕 | https://wiki.cancerimagingarchive.net/x/wQWwC |
| HCC-TACE-Seg | 肝、腫瘤、血管 | 肝（MD Anderson） | 105 病患（214 檢查） | 人工＋臨床校正（AMIRA）；HCC_001 的 SEG 維度與 CT 不一致 | 【實測(抽樣 5 例；原定 8 例，TCIA 下載停滯)】z 2.5/2.5/2.5 mm；DICOM；HCC_001 tag=5.0 但實際間距 2.5（重疊重建）；n<10 僅供參考；文獻 0.63–5 mm 並列，未抽到極端值。〔原：0.63–5 mm（搜尋／論文摘要，TCIA 逾時）〕 | TCIA（未核實） | TCIA（DICOM-SEG） | 26.6 GB | B（n=5，僅供參考，證據偏弱）；由 C 改為 B。〔原：C（範圍橫跨 0.63–5 mm）〕 | https://doi.org/10.7937/TCIA.5FNA-0924 |
| LiMT | 肝／腫瘤分割＋病灶分類／偵測 | 肝（動脈期為主，單一機構） | 150 | 粗分割（LiTS 預訓練）＋臨床醫師校正 | 1–5 mm：表列 0.625/1/1.25/1.5/5 mm（原頁：論文） | 論文未明載 | GitHub（lvchw/LIMT_pre_annotation） | 未明載 | C（含 5 mm 與薄切混合） | https://arxiv.org/abs/2511.19889 |
| DAP Atlas | 全身 142 結構 | 全身 | 533（482 病患，來自 AutoPET） | 偽標籤（14 個來源資料集知識整合＋nnU-Net＋解剖規則）；專家核可但未參與製作 | 約 2.5 mm（HF 卡片 0.8×0.8×2.5 mm；論文選 slice thickness 相近者）（原頁） | mask Apache-2.0；影像 TCIA 條款 | HF | 約 55 GB（卡片） | B（約 2.5 mm） | https://huggingface.co/datasets/Angelou0516/DAP_Atlas ；https://arxiv.org/abs/2307.13375 |
| PASTA-Gen-30K | 合成病灶 CT（病灶 mask＋文字） | 15 類病灶；104 結構（TotalSegmentator v1） | 30,000 合成（每類 2,000） | 合成（PASTA-Gen 在健康器官生成病灶） | 合成資料 1×1×1 mm、280³ voxels（不具真實厚度意義）（原頁） | MIT | HF | 1.44 TB | B（合成 1 mm，慎用於真實 5 mm 假設） | https://huggingface.co/datasets/LWHYC/PASTA-Gen-30K ；https://arxiv.org/abs/2502.06171 |
| TotalSegmentator liver lesions | 查無此資料集 | — | — | — | — | — | — | — | —（兩次搜尋未找到；TotalSegmentator 本體無腫瘤標註） | （無） |
| Adrenal-ACC-Ki67-Seg | 腎上腺皮質癌腫瘤分割 | 腎上腺 | 53 病患／65 檢查 | 半自動（AMIRA）＋放射科醫師修正；附 Ki-67 | 【實測(抽樣 4 例；原定 8，TCIA 停滯)】z 1.25/3.75/5 mm（5、5、2.5、1.25）；DICOM；n<10 僅供參考。〔原：未明載（TCIA 頁無法連線）〕 | TCIA（未核實） | TCIA（DICOM＋SEG） | 9.9 GB | C（樣本不足（n<5））；實測後分類不變。〔原：C（未明載）〕 | https://wiki.cancerimagingarchive.net/x/NQdgCQ |
| Pediatric-CT-SEG | 兒童 CT 器官輪廓 | 全身（最多 29 結構，5 天–16 歲） | 359 | 專家人工輪廓（RTSTRUCT）；邊緣切片有插值偽影 | 【實測(抽樣 1 例；原定 8，TCIA 停滯)】z 2/2/2 mm；DICOM；n<10 僅供參考。〔原：297/359 例於輪廓前重採樣為 2.0 mm（其餘原始厚度未明載）（搜尋）〕 | TCIA（未核實） | TCIA | 未明載 | C（樣本不足（n=1））；實測後分類不變。〔原：C（約 17% 未明載）〕 | https://doi.org/10.7937/TCIA.X0H0-1706 |
| VEELA | 肝血管（肝／門靜脈）分割 | 肝（CHAOS 的 CTA，捐贈者） | 40 | 人工逐切片、多專家共識 | 2–3.2 mm（x/y 0.54–0.79 mm）（原頁：論文） | 未明載 | Synapse | 未明載 | B（2–3.2 mm） | https://arxiv.org/abs/2605.22357 |
| CADS | 全身解剖分割 | 全身（167 結構） | 22,022（100+ 中心；含新收 586 例三期腹部 CT） | 部分標註＋self-training 偽標籤補全＋shape QC | 未明載（論文僅述影像 1.5 mm 處理） | 依來源分層授權（另有分授權模型） | 見論文釋出頁 | 未明載 | C（未明載）；本輪未取得實測（HF mrmrx/CADS-dataset gated） | https://arxiv.org/abs/2507.22953 |
| SAROS | 全身區域／器官分割 | 全身（13 區域＋6 部位） | 900 CT／882 病患（TCIA） | 模型提案＋人工修正，只標每 5 張（約 20,150 張） | 重採樣為 5 mm 厚度後標註（原頁：Nature 論文） | CC BY 4.0（論文） | TCIA＋標註 | 未明載 | A（重採樣為 5 mm 後標註） | https://www.nature.com/articles/s41597-024-03337-6 |
| CURVAS | 多評分者多器官（不確定性／校準） | 腹部 | 90 | 多位人工評分者 | 0.6–1 mm（搜尋：Sci Data 參考頁片段） | 未明載 | Sci Data 描述 | 未明載 | B（全為薄切 0.6–1 mm） | https://www.nature.com/articles/s41597-025-06473-9 |
| Longitudinal whole-body CT（黑色素瘤，Tübingen） | 全身腫瘤病灶（基線／追蹤） | 全身 | 600 檢查／300 病患 | 人工（含病灶對應） | 3 mm 厚度與間隔（原頁：論文） | CC BY | Sci Data | 未明載 | B（3 mm） | https://www.nature.com/articles/s41597-026-07466-y |
| CT-Lesion（NeurIPS 2026） | 多區域共存病灶分割／偵測 | 腦、胸、腹（28 細項、9 大類） | 500（私有隊列，臨床確認） | 臨床確認 voxel mask | 未明載 | 未明載 | Kaggle | 未明載 | C（未明載） | https://neurips.cc/virtual/2026/poster/139728 |
| RECIST＋腫瘤／淋巴結 mask CT 資料集（2026） | 腫瘤與淋巴結分割＋RECIST | 腫瘤、淋巴結 | 未取得（PMC 擋 reCAPTCHA） | 未取得 | 未明載 | CC BY 4.0（論文） | 未取得 | 未明載 | C（資訊不足，需人工再查） | https://pmc.ncbi.nlm.nih.gov/articles/PMC12917031/ |
| autoPET FDG-PET-CT-Lesions | 全身腫瘤病灶（在 PET 上標註） | 全身 | 1,014 檢查／900 病患；AutoPET-III 增 PSMA 597 例，共 1,611 | 人工（PET 逐層） | CT 未明載（PET 為 5 mm） | TCIA 條款（具體授權未取得） | TCIA | 未明載 | C（CT 未明載；5 mm 為 PET） | https://autopet.grand-challenge.org/Dataset ；https://doi.org/10.7937/gkr0-xv29 |
| 3DLAND（2026-02） | 腹部病灶定位／分割 | 腹（7 器官） | >6,000 CT 容積，>20,000 病灶 | 3D 病灶 mask（非 box），影像取自 DeepLesion | 未明載 | CC BY 4.0（HF README）；DeepLesion 條款是否追加未確認 | Hugging Face | 未明載 | C（未明載；DeepLesion 一半為 5 mm）；實測不可行：HF 僅含 mask PNG 堆疊與 metadata CSV，無 CT 影像、無 spacing；可參考 ULS23_DeepLesion3D | https://huggingface.co/datasets/mehiii/3DLAND ；https://arxiv.org/abs/2602.12820 |
| QUBIQ 2021（CT 腎臟任務） | 不確定性量化分割 | 腎（7 個任務中僅腎為 CT） | 24 例（3 專家標註），訓練 20 | 3 位專家二值 mask | 未明載 | 未明載 | Grand Challenge | 未明載 | C（未明載） | https://qubiq21.grand-challenge.org/ |

**本章重點（腹部／全身）**

0. 【2026-12-07 實測更新】實測新增 A：MSD Task10 Colon（n=12，中位 5）；AbdomenAtlas 3.0 metadata 顯示其中 AMOS 來源中位 5（80% >=4.5），與 AMOS-CT 論文值相符。
1. 5 mm 來源：AMOS-CT（中位 5.0 mm，範圍 1.25–5.0）、SAROS（重採為 5 mm）、MSD Spleen（二手中位 5.0 mm）；AbdomenAtlas 1.0／1.1、BTCV、WORD、PanTS 訓練集、DAP Atlas、VEELA、Longitudinal CT 為 2.5–3 mm 中薄，歸 B。
2. 薄切為主：LiTS（中位 1.0／1.5）、MSD Liver、CURVAS（0.6–1）、PASTA-Gen-30K（合成 1 mm，不具真實意義）。
3. 厚度分佈未取得（C）：RAOS、KiTS19/21/23、FLARE 全系、TotalSegmentator、CADS、CRLM、PANORAMA、Adrenal-ACC 等，需自讀 NIfTI／DICOM header 統計。【2026-12-07 實測更新】已量測：TotalSegmentator（1.5 mm 重採樣版，B）、PANORAMA（B）、CHAOS（B，與 AMOS 論文不符）、MSD Colon（A）、KiTS（雙峰，仍 C）、CRLM（三群，仍 C）、ULS23（子集異質，仍 C）、HCC-TACE（B，n=5）；Adrenal-ACC、Pediatric-CT-SEG 樣本不足仍 C；RAOS、FLARE、CADS 需申請未取得。
4. TCIA 官網逾時，CT-ORG、CRLM、HCC-TACE、Adrenal、Pediatric 的授權與部分厚度只來自搜尋摘要或論文；「TotalSegmentator liver lesions」查無此資料集。
5. FLARE24/25、PanTS-XL、AbdomenAtlas 1.1 缺官方頁面佐證；3D-IRCADb、SLIVER07 的二手厚度互相矛盾，故不採信任何單一數值。

### 2.2 胸（肺結節、肺血管、氣道、COVID、縱膈）

| 名稱 | 任務 | 部位 | CT 數量 | 標註類型與來源 | 切片厚度（出處等級） | 授權 | 取得方式 | 大小 | 5 mm 分類 | 來源 URL |
|---|---|---|---|---|---|---|---|---|---|---|
| LIDC-IDRI | 肺結節偵測／分割／惡性度 | 胸 | 1,018 CT（1,010 位病人） | 結節輪廓 mask＋特徵評分（XML），4 位放射科醫師兩階段讀片；LUNA16 的標註來源 | 【實測(抽樣 8 例，TCIA NBIA 原始 DICOM)】z 2.0/2.5/3.0 mm；個案 tag 2.5 但位置間距 2.0（LIDC-0480、0610）；n<10 僅供參考。文獻稱 0.5–5 mm，本次抽樣未見 5 mm，並列。〔原：0.5–5 mm（比較表）；逐筆未明載單一值（搜尋）〕 | CC BY 3.0 | TCIA 下載（NBIA） | 未明載（搜尋未確認 124 GB） | B（僅供參考）；由 C 改為 B。〔原：C（範圍橫跨 0.5–5 mm）〕 | https://www.cancerimagingarchive.net/collection/lidc-idri/ |
| PARSE 2022 | 肺動脈多層級分割 | 胸（CTPA） | 200 CT（100 訓練／30 開放驗證／70 閉測）；總覽論文寫 203 | 體素級肺動脈 mask（10 位臨床醫師精修） | 1 mm（Harbin 醫大，雙源 64 排，228–376 層；來源頁單位誤寫成 mm/pixel）（搜尋） | 官網 2025-09-10 起可自由下載；授權名稱未顯示 | grand-challenge／Zenodo | 未明載 | B（1 mm） | https://parse2022.grand-challenge.org/Dataset/ ；https://zenodo.org/records/6361906 |
| FUMPE | 肺栓塞 CAD | 胸（CTA） | 35 位受試者（8,792 張） | 人工標註 PE 區域（3,438 個 ROI），像素級 mask | 未明載（僅知 NeuViz 16 準直 0.75 mm×16，非重建厚度）（搜尋） | CC BY 4.0（後續論文所述）；原文稱供研究／教育 | figshare | 未明載 | C（未明載）；本輪未取得實測（figshare 每例 .rar，taipei1 無 unrar/7z，安裝被權限拒絕） | https://figshare.com/collections/_/4107803 ；https://www.nature.com/articles/sdata2018180 |
| CAD-PE | 肺栓塞偵測 | 胸（CTPA） | 91 CTPA（20 公開＋20 評估＋51 賽後釋出） | 放射科醫師逐張 ROI／栓子分割 mask（原 40 例三位醫師 STAPLE 合併） | 未明載（論文 PDF 無法解析） | CC BY 4.0（IEEE DataPort） | IEEE DataPort | 未明載 | C（未明載）；本輪未取得實測（IEEE DataPort 需登入） | https://ieee-dataport.org/node/1758 ；https://arxiv.org/pdf/2003.13440 |
| AeroPath | 氣道分割 | 胸（CTA，肺／氣道病變） | 27 CT | 氣道 mask（手動修正之半自動，挪威 St. Olavs） | 0.5–1.25 mm（論文）（搜尋） | CC BY 4.0（HF 卡片；Zenodo license.md 待核） | Zenodo／HF | 約 5.0 GB | B（0.5–1.25 mm） | https://zenodo.org/records/10069289 ；https://huggingface.co/datasets/MedOtter/AeroPath |
| COVID-19-CT-Seg | COVID 肺／感染分割 | 胸 | 20 CT（10 Coronacases＋10 Radiopaedia） | 左肺／右肺／感染 mask，2 位放射科醫師標、1 位資深驗證 | 未明載（Zenodo 頁未寫）（原頁） | CC BY 4.0（Zenodo 頁） | Zenodo | 1.1 GB（總計） | C（未明載） | https://zenodo.org/records/3757476 |
| SegTHOR | 胸腔危及器官分割（心、主動脈、食道、氣管） | 胸 | 60 CT（訓練 40／測試 20） | 放射治療用手動輪廓 mask | z 解析度 2–3.7 mm（面內 0.90–1.37 mm）（原頁） | 未明載 | CodaLab 註冊下載 | 未明載 | C（範圍 2–3.7 mm，跨過 3 mm） | https://competitions.codalab.org/competitions/21145 ；https://arxiv.org/abs/1912.05950 |
| NSCLC-Radiomics | 肺癌預後／腫瘤分割 | 胸 | 422 病人 CT | 放射腫瘤科醫師手畫 3D GTV（RTSTRUCT＋DICOM SEG） | 【實測(抽樣 5 例，DICOM)】z 3/3/3 mm（LUNG1-085 相鄰間距 max 6.0 為缺切片）；n<10 僅供參考。〔原：未明載（TCIA 頁無，DICOM 內）（搜尋）〕 | CC BY-NC 3.0 | TCIA | PleThora 頁寫原 CT 402 例 24 GB | B（僅供參考）；由 C 改為 B。〔原：C（未明載；3 個 series 缺切片）〕 | https://www.cancerimagingarchive.net/collection/nsclc-radiomics/ |
| NSCLC-Radiogenomics | 影像基因體 | 胸 | 211 人（144 有 CT 腫瘤分割；201 有 PET/CT） | 腫瘤 seg（DICOM SEG） | 【實測(抽樣 5 例，DICOM)】z 1.25/2.0/4.25 mm（1.25、2、2、3.27、4.25）；R01-021 tag=5 但位置間距 4.25；AMC-001 tag 3.75 vs 位置 3.27；max 47、92 mm 為 series 內跳段；n<10 僅供參考。〔原：未明載（多廠牌、多厚度）（搜尋）〕 | CC BY 3.0＋TCIA 使用政策 | TCIA | 未明載 | C（5 例異質，維持 C）；實測後分類不變。〔原：C（未明載）〕 | https://www.cancerimagingarchive.net/collection/nsclc-radiogenomics/ |
| PleThora | 胸腔腔隙＋肋膜積液分割 | 胸 | 402 CT（來自 NSCLC-Radiomics）；積液 78 例 | U-Net 初分＋醫學生修正＋放射科醫師複核 mask（NIfTI） | 未明載（搜尋） | 遮罩 CC BY 3.0；搭配原 CT 受 CC BY-NC 3.0 限制 | TCIA | 未明載 | C（未明載）；本輪未取得實測：TCIA 公開 collection 清單查無；影像取自 NSCLC-Radiomics（實測 3 mm），推論 B，不改分類 | https://www.cancerimagingarchive.net/collection/plethora/ |
| Mediastinal-Lymph-Node-SEG（LNQ2023） | 縱膈淋巴結分割 | 胸（增強） | 513 CT（完整標註 120＋部分標註 393；IDC 頁寫 540 病患，論文 513，並列） | 3D Slicer 放射科醫師 DICOM SEG（約 66,400 切片）；多數為部分標註（弱監督） | 【實測(抽樣 5 例，DICOM)】z 2.5/3.0/5.0 mm（5／3／3／3／2.5），與文獻（2–5，中位 3.0）吻合；n<10 僅供參考。〔原：2–5 mm，中位 3.0 mm（IQR 2.5–3.8）（原頁：論文）；胸／骨報告記未明載（兩報告不一致）〕 | CC BY 4.0（胸／骨報告）；分割報告記未明載（TCIA/IDC 條款） | TCIA／IDC | 未明載 | B（實測吻合，僅供參考）；實測後分類不變。〔原：B（中位 3.0 mm）〕 | https://portal.imaging.datacommons.cancer.gov/collections/mediastinal_lymph_node_seg ；https://arxiv.org/abs/2408.10069 |
| MSD Task06 Lung | 肺腫瘤 | 胸 | 96（63 train／32 test） | 胸腔放射科醫師 | <1.5 mm（論文：thin-section）（原頁） | CC BY-SA 4.0 | Google Drive | 未明載 | B（薄切 <1.5 mm） | http://medicaldecathlon.com/ |
| HiPaS（2025） | 肺動脈／靜脈分割 | 胸 | 範例資料集（論文訓練 1,073 CT；PARSE 頁稱 250 例動靜脈） | 動靜脈 mask | 未明載（Zenodo 回 403）（搜尋） | 未顯示 | Zenodo／GitHub | 24.0 GB | C（未明載） | https://zenodo.org/records/14879605 |
| ATM'22 | 氣道樹分割 | 胸 | 500 CT（300/50/150） | 氣道樹 mask；部分來自 LIDC | 論文間衝突：0.5–5.0 mm（平均 0.56）／0.4–2.0 mm（搜尋） | 官方禁止再散布 | Zenodo／Grand Challenge | 未明載 | C（來源矛盾） | https://atm22.grand-challenge.org/ ；https://zenodo.org/record/6590026 |
| AIIB23 | 纖維化氣道＋預後 | 胸 HRCT | 訓練 120；驗證 52；測試 140 | 氣道 mask＋死亡狀態 | <=1 mm（二手：次級論文；官方未確認）（搜尋） | 未明載 | 挑戰網站 | 未明載 | B（<=1 mm，二手） | https://arxiv.org/abs/2312.13752 |

**本章重點（胸）**

0. 【2026-12-07 實測更新】LIDC-IDRI（n=8，2.0/2.5/3.0）、NSCLC-Radiomics（n=5，3）由 C 改 B；NSCLC-Radiogenomics（n=5 異質）仍 C；LNQ2023、LNDb 實測吻合文獻；LUNA25（n=8，2.0–2.5）由 C 改 B。實測無 A 類。
1. 本章無 A 類；多為薄切（PARSE 1 mm、AeroPath 0.5–1.25、COVID-CT-MD 2 mm 見分類章、MSD Lung <1.5、AIIB23 <=1），歸 B。
2. 範圍橫跨 5 mm 或來源矛盾者（LIDC 0.5–5、SegTHOR 2–3.7、ATM'22）歸 C，須量測。
3. TCIA 系列（LIDC、NSCLC 系列、PleThora、淋巴結）因官網逾時，厚度與授權多為搜尋摘要，標「未明載」。
4. Zenodo 部分記錄（HiPaS、AeroPath 等）回 403，授權未核實。
5. LUNA16／LNDb 等偵測型資料集見第三章。

### 2.3 骨骼（脊椎、骨盆、肋骨、骨質疏鬆）

| 名稱 | 任務 | 部位 | CT 數量 | 標註類型與來源 | 切片厚度（出處等級） | 授權 | 取得方式 | 大小 | 5 mm 分類 | 來源 URL |
|---|---|---|---|---|---|---|---|---|---|---|
| CTSpine1K | 椎體分割 | 脊椎 | 1,005 CT（>11,000 椎體；整併 MSD Liver／T10、COLONOG、HNSCC 等） | 椎體 mask（模型＋人工修正，半自動） | 【實測(抽樣 25 例，HF alexanderdann 鏡像，Range 讀 header)】z 0.7/1.5/5.0 mm；各子集：COLONOG 0.8、HNSCC-3DCT-RT 2.0、COVID-19 子集 1.0/5.0（5 例中 4 例 5 mm）、MSD-T10 混合 0.7–5.0。文獻（子集 1.55–4.5）與實測並列（COVID-19 子集見 5.0）。〔原：依子集 1.55–4.5 mm 不等（論文表 z 軸平均 0.88、2.0、1.55±1.22、4.5±1.34 mm 等）（原頁：論文）；胸／骨報告記未明載（兩報告不一致）〕 | 沿用各子集授權，最嚴為 CC BY-NC-SA | GitHub＋XNAT（xnat.bmia.nl）／Figshare | 未明載 | C（子集異質，需逐例使用，不能整集歸類）；實測後分類不變。〔原：C（子集混合 0.88–4.5 mm）〕 | https://github.com/MIRACLE-Center/CTSpine1K ；https://arxiv.org/abs/2105.14711 |
| VerSe（2019／2020） | 椎體標記與分割 | 脊椎（頸／胸／腰） | VerSe19 160；VerSe20 300 位、4,142 椎體；兩者合計 374 CT／355 人 | 椎體 mask＋標籤（人機混合）、解剖變異評分；含 30 例 Glocker 資料 | 【實測(抽樣 10 例，OSF 4skx2 訓練 rawdata)】z 0.6/0.9/3.0 mm（0.6×2、0.7、0.9×4〔dir-iso 重採樣版〕、1.25×2、3.0×1〔矢狀向 sag，第三軸為 L-R〕）；NIfTI。〔原：未明載（僅知 craniocaudal 最低 1.5 mm 要求；多廠牌）（搜尋）〕 | CC BY-SA 4.0 | OSF NIfTI | 未明載 | B（中位 0.9 mm）；由 C 改為 B。〔原：C（未明載）〕 | https://osf.io/t98fz/wiki ；https://osf.io/nqjyw |
| CTPelvic1K | 骨盆骨分割（腰椎、骶骨、左右髖） | 骨盆 | 1,184 CT | 4 類骨 mask | 子集平均 z 間距：ABDOMEN 3.80、COLONOG 0.81、MSD_T10 4.55、KITS19 1.25、CERVIX 2.50、CLINIC 0.80、CLINIC-metal 0.80 mm；全體平均 z 1.46 mm（為平均間距非逐例厚度）（原頁：論文） | 子集至少 CC BY-NC-SA；CLINIC 系 CC BY-NC-SA 4.0 | Zenodo（標註與 CLINIC，約 17 GB）＋各原始子集 | 約 17.0 GB | C（子集混合 0.8–4.55 mm；MSD_T10 子集 4.55 mm 近 5 mm） | https://zenodo.org/records/4588403 ；https://github.com/MIRACLE-Center/CTPelvic1K |
| PENGWIN | 骨盆骨折碎片分割 | 骨盆 | 150 CT（公開訓練 100）；2026 版擴到 500 例 | 骨碎片實例 mask（mha）；另有 Task2 合成 X 光 | 平均體素間距 (0.83, 0.83, 0.89) mm（論文，是間距非標示厚度）（原頁） | 未於摘要明載 | Zenodo | 未明載 | C（僅有平均間距，非標示厚度） | https://zenodo.org/records/10990768 ；https://pengwin2026.grand-challenge.org/ |
| RibFrac | 肋骨骨折偵測／分類／分割 | 肋骨／胸 | 660 CT、>5,000 骨折（訓練 420、驗證 80、測試 160） | 骨折實例 mask＋類型（人工，放射科醫師）；無 3D box，僅 mask | 【實測(抽樣 10 例，Zenodo val＋train part2，Range 讀 NIfTI header)】z 1.0/1.12/1.25 mm，與文獻 1–1.25 mm 吻合。〔原：1–1.25 mm（FracNet 論文）（原頁）〕 | 驗證集 CC BY-NC 4.0；訓練集 Zenodo 授權未顯示 | Zenodo（訓練 part1/2：3893498、3893496） | 未明載 | B（實測吻合）；實測後分類不變。〔原：B（1–1.25 mm）〕 | https://zenodo.org/records/3893508 ；https://pmc.ncbi.nlm.nih.gov/articles/PMC7670192 |
| RibSeg v2 | 肋骨標記（24 條）＋中心線 | 肋骨 | 660 CT（沿用 RibFrac；15,466 肋骨） | 肋骨實例 mask＋手標中心線（每肋 10 點內插成 500 點曲線） | 未明載（同 RibFrac，推測 1–1.25 mm 但論文未重述）（原頁） | 未明載（repo 有 LICENSE 檔，內容未讀到） | GitHub 連結 | 未明載 | B（影像沿用 RibFrac（實測 1.0–1.25 mm），結果檔判 B（推論，未另抽））；由 C 改為 B。〔原：C（未明載；建立在 RibFrac 之上）〕 | https://github.com/M3DV/RibSeg ；https://github.com/HINTLab/RibSeg |
| 公開脊椎 CT：BMD＋骨折分級（OSF，160 series） | 椎體分割＋機會性 BMD＋骨折分級 | 腰椎 | 160 | 椎體 mask＋BMD＋骨折分級 | 0.9–1 mm（Löffler 論文，另一說為此集；歸屬需複核）（搜尋） | 未讀到 | OSF | 未明載 | C（厚度歸屬需複核） | https://pmc.ncbi.nlm.nih.gov/articles/PMC8082364 |
| LUMOS（2025-10，骨質疏鬆） | 腰椎骨質疏鬆分類／BMD 預測 | 腰椎 | 280 腰椎 CT＋1,620 X 光／803 人 | BMD／骨質疏鬆標籤（影像級）；多模態，搜尋摘要稱首個公開腰椎骨質疏鬆集 | 【實測(抽樣 5 例，Zenodo DICOM)】z 0.7/2.0/4.0 mm（4／2／3／0.7／2）；ct_170 tag=1 但位置 0.7；ct_250 位置間距 1/2/3 不均勻；須按資料夾分組；n<10 僅供參考。〔原：未明載（Zenodo 頁被擋）（搜尋）〕 | 未讀到 | Zenodo | 未明載 | B（含 4 mm 例，僅供參考）；由 C 改為 B。〔原：C（未明載）〕 | https://zenodo.org/records/18173664 |
| CTSpinoPelvic1K（2026） | 脊椎＋骨盆＋肋骨＋股骨同座標 | 脊椎／骨盆 | 未讀到 | LSTV 解剖標註 | 未明載（只看到標題）（搜尋） | 未明載 | 見論文 | 未明載 | C（未明載） | https://arxiv.org/pdf/2609.22760 |
| Spinal-Multiple-Myeloma-SEG | 脊椎骨髓瘤與小梁骨分割（雙能 CT） | 腰椎 | 未讀到 | 小梁骨 mask | 未明載（只有搜尋標題）（搜尋） | 未明載 | 見論文 | 未明載 | C（未明載） | https://arxiv.org/pdf/2608.01482 |

**本章重點（骨）**

0. 【2026-12-07 實測更新】RibFrac 實測 1.0–1.25 吻合；VerSe（n=10）、LUMOS（n=5）由 C 改 B；CTSpine1K（n=25，0.7–5.0）子集異質仍 C（COVID-19 子集見 5 mm）；RibSeg 隨 RibFrac 推論 B。
1. 骨折 CT 僅 RibFrac（mask，1–1.25 mm）、PENGWIN（骨盆碎片 mask）、RSNA-CSF（頸椎，見第三章）、VerSe 系（含椎體骨折分級，另有 OSF 160 例）；類 FracAtlas 的 CT 版本本次未找到（FracAtlas 為 X 光，非 CT，不列表）。
2. 骨質疏鬆：LUMOS（280 CT）為搜尋中唯一明確 2025 公開集；其餘需自 VerSe／CTSpine1K 椎體 mask 衍生 HU。
3. 本章無 A 類；CTPelvic1K 與 CTSpine1K 為子集混合，MSD_T10 子集（4.55 mm）與 CERVIX 子集（2.5 mm）可作 5 mm 近似來源，但需逐子集量測。
4. 肋骨／脊椎資料以薄切為主（RibFrac 1–1.25 mm）（本專案不受 5 mm 規則限制，可直接使用）。
5. VerSe、LUMOS、RibSeg 的論文全文／Zenodo 頁未能解析，厚度標「未明載」。

### 2.4 頭頸／腦出血

| 名稱 | 任務 | 部位 | CT 數量 | 標註類型與來源 | 切片厚度（出處等級） | 授權 | 取得方式 | 大小 | 5 mm 分類 | 來源 URL |
|---|---|---|---|---|---|---|---|---|---|---|
| HaN-Seg | 頭頸 OAR 分割（CT＋MR） | 頭頸 | 公開 42 例訓練（全 56 例，測試 14 例不公開）；每例 CT＋T1 MR | 最多 30 個 OAR 的 CT mask（人工，Ljubljana） | 【實測(抽樣 10 例，Zenodo NRRD header)】z 2.0/2.0/3.0 mm（2.0×8、3.0×2）。〔原：未明載（搜尋）〕 | CC BY-ND 4.0（HF 鏡像所述，待與 Zenodo 核對） | Zenodo | 未明載 | B（中位 2.0 mm）；由 C 改為 B。〔原：C（未明載）〕 | https://zenodo.org/record/7442914 ；https://lit.fe.uni-lj.si/en/research/resources/HaN-Seg/ |
| PDDCA（MICCAI 2015） | 頭頸 OAR 分割 | 頭頸 | 48 CT（RTOG 0522；25 訓練＋8 追加訓練＋15 測試） | 9 類 OAR 手動 mask（腮腺、頜下腺、下頜、腦幹、視交叉、視神經） | 未明載（readme 未取得；2.0 mm 之說法未被證實）（搜尋） | 未明載 | 官網／鏡像 | 未明載 | C（未明載） | https://www.paperswithcode.com/dataset/miccai-2015-head-and-neck-challenge |
| SegRap2023 | 鼻咽癌 OAR＋GTV 分割 | 頭頸 | 200 位病人×（非對比＋對比）CT（120/20/60 切分） | 45 個 OAR＋GTVp／GTVnd mask | 3.0 mm（官網頁）（原頁） | 無資料授權條款；訓練／驗證免申請，測試需簽終端使用者協議；論文 CC BY-NC-ND 4.0 | GoogleOne／百度網盤；協議以 email | 未明載 | B（3.0 mm） | https://segrap2023.grand-challenge.org/dataset/ ；https://arxiv.org/abs/2312.09576 |
| CT-ICH（PhysioNet） | ICH 偵測／分割 | 腦 | 82 CT（36 例 ICH），NIfTI 版 75 例（#59–65 缺） | 2 位放射科醫師逐切片 mask | 5 mm（約 30 張／例）（原頁） | v1.0–1.3：CC BY 4.0；v1.3.1 為 PhysioNet Restricted Health Data License 1.5.0 | PhysioNet；1.3.1 需簽 DUA | 未明載 | A（5 mm） | https://physionet.org/content/ct-ich/ |
| INSTANCE 2022 | 腦出血分割 | 腦（NCCT） | 200（100/30/70；公開訓練 100） | 體素 mask | 5 mm（面內約 0.42–0.46 mm，20–70 張）（搜尋） | 未明載 | Grand Challenge | 未明載 | A（5 mm，搜尋摘要，建議抽樣驗證） | https://instance.grand-challenge.org ；https://arxiv.org/abs/2301.03281 |
| Seg-CQ500 | ICH 3D 分割（建於 CQ500） | 腦 | 51 CT | 2 位 Karolinska 放射科醫師 3D mask | 【實測(抽樣 20 例，Zenodo CT.nii)】z 0.62/0.63/5.10 mm（17 例 0.62–0.68、2 例 3.0、1 例 5.1〔CQ500-CT-65，32 slices〕）；僅適用 Seg-CQ500，原始 CQ500 未取得。〔原：未明載（搜尋）〕 | 標註 Zenodo 授權未顯示；原始 CQ500 另有條款 | Zenodo（標註）＋CQ500 影像 | 標註約 2.5 GB | B（中位 0.63 mm）；由 C 改為 B。〔原：C（未明載）〕 | https://zenodo.org/records/8063221 |
| MBH-Seg（查詢名稱 MHB-SEG，疑為 MBH-Seg；MICCAI 2025） | 多類別腦出血分割 | 腦 | 未明載（取自 RSNA-ICH，另加弱標註病例） | 多專家多類別 mask＋弱標註（case 級） | 未明載（原頁） | 未明載 | 挑戰網站 | 未明載 | C（未明載）；本輪未取得實測（RSNA MIRA／挑戰網站，需申請） | https://www.mbhseg.com/ |
| HemSeg-200 | 腦實質／腦室出血分割 | 腦 | 200 | 體素 mask | 未明載（PDF 無法解析）（搜尋） | 未明載 | 見論文 | 未明載 | C（未明載） | https://arxiv.org/pdf/2405.14559 |

**本章重點（頭頸／腦出血）**

0. 【2026-12-07 實測更新】HaN-Seg（n=10，2–3 mm）、Seg-CQ500（n=20，中位 0.63，含 3 mm×2、5.1 mm×1）由 C 改 B；其餘未實測。
1. 明確 5 mm 來源：CT-ICH（5 mm，原頁）與 INSTANCE 2022（5 mm，僅搜尋摘要）；兩者皆為 A，且 CT-ICH 最新版 v1.3.1 需簽 DUA。
2. SegRap2023 為 3.0 mm（B）；HaN-Seg、PDDCA 的厚度未明載。
3. RSNA-ICH、CQ500（分類）列於第一章；BHX、Hemorica（box）列於第三章。
4. MBH-Seg 取自 RSNA-ICH，CT 數量與厚度均未明載。
5. 本章資料量小（多為 50–200 例），僅 INSTANCE 與 CT-ICH 屬原生 5 mm。

### 2.5 血管／心臟

| 名稱 | 任務 | 部位 | CT 數量 | 標註類型與來源 | 切片厚度（出處等級） | 授權 | 取得方式 | 大小 | 5 mm 分類 | 來源 URL |
|---|---|---|---|---|---|---|---|---|---|---|
| ASOCA | 冠狀動脈管腔分割／狹窄偵測 | 心臟（CCTA） | 60（40 訓練：20 正常＋20 病變；20 測試） | 管腔 mask（手動） | 訓練集平均 0.6 mm（二手：次級論文）；測試集未明載 | 依 grand-challenge 使用條款，無明確 CC 名稱；有「僅限所述用途」之說法，版本間不一致 | Grand Challenge | 未明載 | B（訓練平均 0.6 mm；測試未明載）；本輪未取得實測（Grand Challenge 需註冊） | https://asoca.grand-challenge.org/ ；https://www.nature.com/articles/s41597-023-02016-2 |
| ImageCAS | 冠狀動脈分割 | 心臟（CCTA） | 1,000 病人 | 兩位放射科醫師獨立標註＋第三位仲裁的 mask | 間距 0.25–0.45 mm（512×512×206–275）（原頁） | CC BY-NC 4.0（Kaggle，據 2026 論文） | Kaggle（GitHub 另有 email 申請說法） | 未明載 | B（0.25–0.45 mm）；本輪未取得實測（Kaggle／信件申請；HF jethro682/imagecas 內容疑非 ImageCAS，不採信） | https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT ；https://arxiv.org/abs/2211.01607 |
| SEG.A. 2023／AVT | 主動脈血管樹分割 | 主動脈（CTA） | 56 CTA（來自 KiTS19、RIDER Lung CT、Dongyang 醫院）；私有測試集不公開 | 專家驗證 mask | 未明載（各子隊列不同）（搜尋） | 未明載 | Grand Challenge／figshare | 未明載 | C（未明載） | https://multicenteraorta.grand-challenge.org/ ；https://arxiv.org/abs/2510.24009 |
| MM-WHS | 全心臟分割 | 心臟 | 60 CT＋60 MR（訓練 20＋20、測試 40＋40） | 7 個心臟子結構 mask，手動；官方已停止維護 | CT 平均 1.60 mm（面內約 0.78 mm）（搜尋） | 簽署協議，不得散布（無開放授權） | 官網填表，FDU 或 Mega | 未明載 | B（平均 1.60 mm） | https://zmiclab.github.io/zxh/0/mmwhs/data.html ；https://arxiv.org/abs/1902.07880 |
| Stanford COCA（冠狀動脈鈣化） | CAC 評分／分割 | 心臟（gated）＋非 gated 胸 CT | 787 例（3D 冠脈 CT） | 鈣化 mask＋Agatston 分數；非 gated 子集 203 例有 8 類鈣化手標 | 未明載（頁面未取得）（搜尋） | Stanford AIMI 條款（頁面讀取被擋） | Stanford AIMI 申請 | 未明載 | C（未明載）；本輪未取得實測（Stanford AIMI 需申請） | https://aimi.stanford.edu/datasets/coca-coronary-calcium-chest-ct |
| DeepCAC2（NLST CAC，2026-03） | NLST 低劑量胸 CT 自動 CAC 分割與分數 | 心臟（胸 CT） | NLST 全體（數量未讀到） | AI 衍生鈣化 seg＋分數＋風險分級（非人工）；模型在 778 例 gated CT 上訓練 | 未明載（搜尋） | 未明載 | 見論文 | 未明載 | C（未明載）；本輪未取得實測（源自 NLST，CDAS 申請） | https://arxiv.org/abs/2603.24633 |

**本章重點（血管／心臟）**

1. 冠狀動脈與心臟 CTA 皆為薄切（ASOCA 0.6、ImageCAS 0.25–0.45、MM-WHS 1.60 mm），全屬 B，無 A 類。
2. 肺動脈（PARSE）、氣道（AeroPath、ATM'22、AIIB23）見 2.2 胸；肺栓塞偵測（RSNA-PE 等）見第一章。
3. COCA 需向 Stanford AIMI 申請；MM-WHS 簽協議且官方已停止維護。
4. 冠脈鈣化：OrCaScore、ORCADES 搜不到公開集；DeepCAC2 為 NLST 衍生 AI 標註，非人工。
5. SEG.A.、COCA、DeepCAC2 厚度未明載，需量測。

---

## 三、偵測（依標註型態區分：真 3D box／2D 框／點座標）

本章「標註類型與來源」欄開頭以【】標示偵測標註型態；實例 mask 者另註。

| 名稱 | 任務 | 部位 | CT 數量 | 標註類型與來源 | 切片厚度（出處等級） | 授權 | 取得方式 | 大小 | 5 mm 分類 | 來源 URL |
|---|---|---|---|---|---|---|---|---|---|---|
| DLCS（Duke Lung Cancer Screening） | 結節偵測／癌症分類 | 胸（低劑量篩檢） | 1,613 CT（取自 2,061 位病人；後續版本稱 >2,000 scans） | 【真 3D bounding box】2,487 個結節；LUNA16 偵測模型提案＋放射報告核對＋醫學生／胸腔放射科醫師手標，抽查 >90% 準確 | 未明載（Zenodo 頁未寫）（原頁） | CC BY-NC-ND 4.0（非商用） | Zenodo 受限檔，需填 access request；分 Part1(subset1-7)／Part2(8-9)／Part3(10) | 該版本頁顯示 235.5 TB（版本總量，疑為頁面錯置，單位待確認） | C（未明載）；本輪未取得實測（Zenodo restricted，需申請） | https://zenodo.org/records/13799069 ；https://cvit.duke.edu/resource/duke-lung-cancer-screening-dlcs-dataset/ |
| NLST（含 NLST-Sybil 標註、IDC 分割） | 篩檢 CT；NLST-Sybil 病灶標註 | 胸（低劑量） | 全 NLST：26,254 病人／73,118 studies／203,099 series／21.08M 影像；NLST-Sybil 標註涵蓋 581 病人／970 CT series | 【2D 框（逐切片，疊成 3D）】放射科醫師逐張 planar bounding boxes 共 9,280 個，IDC 取得 DICOM SR；IDC 版另有 AI 器官／腫瘤分割（非結節）；NLST 本身無影像內發現（異常在另外的 spiral CT abnormality 表） | 未明載（NLST 全體文獻稱 <=2.5 mm，未於標註頁確認）（搜尋） | Sybil 標註：Zenodo 授權未顯示；影像：TCIA 公開下載（舊頁寫限制存取，頁面互相不一致），完整臨床資料走 NCI CDAS 申請 | 影像：TCIA／IDC 直接下載或 CDAS；標註：IDC／Zenodo | 11.3 TB DICOM | C（未明載；文獻稱 <=2.5 mm 未確認） | https://www.cancerimagingarchive.net/collection/nlst/ ；https://zenodo.org/records/15643335 ；https://portal.imaging.datacommons.cancer.gov/analysis_results/NLST-Sybil |
| Lung-PET-CT-Dx（TCIA） | 肺癌偵測 | 胸 | 355 人 | 【2D 框（逐切片）】PASCAL VOC XML box；Zenodo 版為 DICOM SR | CT 間距 0.625–5 mm 不等（搜尋摘要） | TCIA 通用 CC BY 4.0（未於該集頁面確認） | TCIA；框標註見 Zenodo | 未明載 | C（範圍橫跨 0.625–5 mm） | https://www.cancerimagingarchive.net/collection/lung-pet-ct-dx/ ；https://zenodo.org/records/16989820 |
| BHX（Brain Hemorrhage Extended） | ICH bounding box | 腦 | 取自 RSNA-ICH 子集（具體 CT 數未於所讀頁） | 【2D 框】放射科醫師 2D 框，由厚切外推到薄切 | 標題為「thick to thin slice」，數值未讀到（原頁） | PhysioNet Open Access（授權名稱未讀到） | PhysioNet | 未明載 | C（數值未讀到） | https://physionet.org/content/bhx-brain-bounding-box/1.1/ |
| RSNA-CSF（2022 頸椎骨折） | 頸椎骨折偵測 | 頸椎 | 約 2,019 檢查（87 例做分割；235 例有 box） | 【2D／部分 box（型態未細述）】檢查級＋椎體級標籤；box 約 235 例（只在部分陽性案例）；87 例椎體 mask；12 個機構、6 大洲 | 未明載（搜尋） | RSNA MIRA 研究使用協議（非商用） | RSNA MIRA／Kaggle | 未明載 | C（未明載）；本輪未取得實測（RSNA MIRA 協議，需申請） | https://atlas.rsna.org/cards/93ec4f1f-c248-4eff-b8de-d5885c18db61 |
| DeepLesion（NIH） | 全身病灶偵測／RECIST | 全身（8 種病灶類型） | 32,120 axial 切片／10,594 檢查／4,427 病患（32,735 病灶） | 【2D】RECIST 長短徑書籤＋單切片框（非 3D box、非 3D 全 mask）；影像科醫師人工書籤＋弱標註 | ~1 mm（48.7%）與 5 mm（50.3%）為主，少數 0.625／2 mm（原頁：PMC6052252）；分割與胸／骨報告記未明載（報告間不一致，以讀到論文者為準） | HF 鏡像 CC BY-SA 4.0；NIH 官方授權頁未核實 | NIH Box 公開下載 | 未明載 | A（僅約 50.3% 為 5 mm，另一半約 1 mm 屬薄切，需逐例分流或模擬）；本輪未直接實測；間接參考：ULS23_DeepLesion3D 10 例 z 1/1/5 mm（7 例 1 mm、3 例 5 mm；hard-negative mining 非隨機，不代表全體）。分類維持文獻值 | https://nihcc.app.box.com/v/DeepLesion ；https://pmc.ncbi.nlm.nih.gov/articles/PMC6052252 |
| Hemorica（2025） | ICH 分類／分割／偵測 | 腦 | 372 例（另有論文稱 327，計數不一致）；5 亞型 | 【box 型態未明】逐亞型 mask＋box（標題稱 detection） | 未明載 | 未明載（v2 已撤回，需複核） | 見論文 | 未明載 | C（未明載） | https://arxiv.org/abs/2509.22993 |
| LUNA16 | 結節偵測、假陽性縮減 | 胸 | 888 CT | 【點座標＋直徑（非 box／mask）】來自 LIDC-IDRI，>=3 位醫師同意的結節中心座標＋直徑；另附肺 mask | 排除 >2.5 mm（官網）；原論文寫 3 mm → 兩者衝突，官網為準（原頁） | CC BY 4.0（資料）；LIDC 為 CC BY 3.0 | Zenodo／grand-challenge 直接下載 | 未明載 | B（<=2.5 mm 官網；論文 3 mm，皆 <=3） | https://luna16.grand-challenge.org/Data/ ；https://arxiv.org/pdf/1612.08012 |
| LUNA25 | 結節惡性度（NLST 衍生） | 胸 | 4,069 CT／2,120 病人 | 【點座標】結節座標＋惡性(555)／良性(5,608) 標籤（活檢證實／2 年穩定）；有 nodule block | 【實測(抽樣 8 例，第 1 個分卷)】z 2.0/2.0/2.5 mm（2.0×6、2.5×2）；MHA（ElementSpacing）；發佈版已重採樣/轉 mha；樣本集中於同一分卷，代表性有限；n<10 僅供參考。〔原：Zenodo 頁未寫；NLST 文獻 <=2.5 mm 僅供參考，LUNA25 本身未明載（原頁）〕 | CC BY 4.0 | Zenodo（grand-challenge 下載） | 影像 221.1 GB（46 個分卷＋nodule blocks） | B（僅供參考）；由 C 改為 B。〔原：C（未明載）〕 | https://zenodo.org/records/14223624 ；https://luna25.grand-challenge.org/ |
| CT-Lymph-Nodes | 淋巴結偵測／分割 | 縱膈＋腹部 | 176 位病人（縱膈 90、腹部 86），110,179 切片 | 【點座標（質心）】質心＋縱膈僅短軸；v5（2023-03）加 DICOM-SEG 遮罩；共 983 顆（388 縱膈＋595 腹部）；質心與 mask 各自獨立，索引不對齊 | 【實測(抽樣 2 例，僅腹部)】z 1.0/1.12/1.25 mm（ABD_LYMPH_003=1.0、045=1.25；tag 缺漏，由位置推算）；縱膈 series 未取得（NBIA 下載約 0.5 MB/s，被中止）；n<10 僅供參考。〔原：未明載（搜尋）〕 | CC BY 3.0 | TCIA／IDC | 未明載 | C（樣本不足（n=2<5），依規則維持 C（結果檔建議腹部部分為 B））；實測後分類不變。〔原：C（未明載）〕 | https://www.cancerimagingarchive.net/collection/ct-lymph-nodes/ ；https://portal.imaging.datacommons.cancer.gov/collections/ct_lymph_nodes |
| LNDb | 結節偵測／分割／Fleischner 分級 | 胸 | 294 CT（58 筆多醫師標註留作測試） | 【點座標（質心）＋mask】1–3 位放射科醫師標結節 mask／質心＋屬性；含非結節發現 | 【實測(294 例，Zenodo LNDbAcqParams.csv 的 SliceThickness；未下載影像)】z 1.0/1.0/2.0 mm（293 例 1.0、1 例 2.0）。〔原：論文：0.5–1.0 mm（中位 1.0）；v4 論文稱須 1 mm → 兩者略不一致（搜尋）〕 | CC BY（Zenodo） | Zenodo record 6613713 | 未明載 | B（與文獻吻合）；實測後分類不變。〔原：B（中位 1.0 mm）〕 | https://lndb.grand-challenge.org/Data/ ；https://zenodo.org/record/6613713 |

**本章重點（偵測）**

1. 真 3D box 的 CT 偵測集極少：只有 DLCS（CC BY-NC-ND，需申請，厚度未明載）。
2. 2D 框（逐切片）：NLST-Sybil（9,280 框）、Lung-PET-CT-Dx、BHX、RSNA-CSF（部分）、DeepLesion（RECIST＋單切片框）。
3. 點座標：LUNA16（點＋直徑）、LUNA25、CT-Lymph-Nodes（質心）、LNDb；骨折偵測多為實例 mask（RibFrac，見 2.3）而非 box。
4. （2026-12-07 補充：ULS23_DeepLesion3D 間接實測 10 例 1/1/5 mm，7 例 1 mm、3 例 5 mm，選樣非隨機，不代表全體。）5 mm 相關：DeepLesion 為唯一 A 類，但只有約一半（50.3%）為 5 mm；LUNA16 官網只保證 <=2.5 mm，非 5 mm 來源。
5. DLCS 的 235.5 TB 疑為頁面單位或錯置，使用前需確認實際大小。

---

## 四、預訓練與基礎模型

### 4.1 大型無標註／弱標註 CT 資料集（本章僅列未見於前三章者）

下列資料集已列於前面章節，不重複：CT-RATE、Merlin／Merlin Plus（第一章）；AbdomenAtlas 1.0／1.1／3.0（第一、二章）；NLST（第三章）；INSPECT、DeepLesion、TotalSegmentator、MSD（各章）；CT-3DRRG／BIMCV-R／BIMCV-RG（第一章）。

| 名稱 | 任務 | 部位 | CT 數量 | 標註類型與來源 | 切片厚度（出處等級） | 授權 | 取得方式 | 大小 | 5 mm 分類 | 來源 URL |
|---|---|---|---|---|---|---|---|---|---|---|
| PreCT-160K（VoCo 擴充） | 自監督預訓練 | 多部位（含 MRI） | 160K volumes／42M slices；彙整 TotalSegmentator、BTCV、AMOS22、FLARE22/23、AbdomenAtlas、MSD-10、KiTS、COVID、CC-CCII、LUNA16、IXI、OASIS、CTRG、CT-RATE 等 | 大部分無標註＋一部分有標註 | 【實測(抽樣 8 例：HealthyCT 4＋DeepLesion 4，僅讀 2 個小 zip)】z 0.7/1.25/5.0 mm（3.0、1.0、3.0、5.0、1.0、1.0、0.7、1.5）；NIfTI；保留來源集原始間距；NLST、COLONOGRAPHY 等其餘子集未量測；n<10 僅供參考。〔原：未明載（混合）〕 | repo Apache-2.0；各來源資料集授權各自適用 | HF 下載（部分需回原站申請） | 未明載 | C（混合來源，0.7–5 mm 皆有）；實測後分類不變。〔原：C（未明載；混合來源，含 CT-RATE）〕 | https://huggingface.co/datasets/Luffy503/PreCT-160K |
| SAT-DS | 文字提示通用分割訓練集 | 8 個身體區域 | 22,186 scans（72 公開集；CT／MRI／PET 混合） | 302,033 mask、497 類 | 訓練時重採樣 1×1×3 mm（預處理值，非原始厚度）（原頁） | 未明載（各子集自有） | 下載連結列於論文 Table 1／2 | 未明載 | C（原始厚度未明載）；本輪未取得實測（為既有資料集彙編，無單一下載來源） | https://github.com/zhaoziheng/SAT-DS |
| IDC（Imaging Data Commons）CT 集合 | 預訓練資料池（CT-FM 取用） | 多部位 | CT-FM 取其中約 148,000 CT | 無需標註 | 未明載 | 各 collection 不同（多為 CC BY） | 公開（GCP／AWS bucket） | 未明載 | C（未明載）；本輪未取得實測（上百個集合彙整，建議指定 collection 再量測） | https://portal.imaging.datacommons.cancer.gov |
| MetaStructAtlas（2026，PET/CT） | 器官 mask＋定位報告 | 全身 | 490 PET＋CT | 50,470 器官 mask＋定位報告 | 未明載 | 未驗證 | 未驗證 | 未明載 | C（未明載；PET/CT）；本輪未取得實測（無可直接下載來源） | https://arxiv.org/abs/2609.03690 |

備註：搜尋未找到「2025–2026 新發佈、Merlin 規模、公開可下載的腹部 CT＋報告」資料集；公開大規模 CT＋報告仍以 CT-RATE、Merlin、INSPECT 為主。Mayo／Stanford AIMI 其他 CT、CT-Foundation 相關本次未逐一查證，未列入。

### 4.2 3D CT 基礎模型／VLM（訓練資料組成）

此表為模型而非資料集，不計入 A／B／C 統計；「厚度」多為模型重採樣後的預處理值，不等於原始掃描厚度。

| 模型 | 任務 | 訓練資料組成與規模 | 厚度／重採樣（出處等級） | 權重 | 授權 | 來源 URL |
|---|---|---|---|---|---|---|
| HoloCT（4B／8B） | 病灶篩檢、VQA、報告生成、語言引導分割（grounded 報告；346 任務） | HoloDATA：195,921 CT，73 公開集＋6 院內 cohort；6.2M 指令對話；2.8M CT-mask 對。釋出下載僅 AMOS grounded、DeepTumorVQA grounded、BIMCV 含完整標註，其餘只給檔名／路徑／split | Detail branch 基準間距 1.5 mm；訓練切片厚度未明載 | HF 公開 HoloCT-4B（Qwen3-VL-4B）、8B | MIT（第三方元件另計） | https://arxiv.org/abs/2611.06471 ；https://github.com/alibaba-damo-academy/HoloCT |
| Merlin（模型） | 零樣本發現分類、表型分類、檢索、5 年疾病預測、報告生成、20 器官分割（6 類 752 任務） | Stanford 腹部 CT：訓練 15,331／驗證 5,060／測試 5,137（共 25,528）＋診斷碼＋報告；外部 44,098 CT（3 院）、VerSe、TotalSegmentator | 重採樣 1.5×1.5×3 mm、224×224×160 | 公開（HF stanfordmimi/Merlin） | 論文／頁面未明載（需查 repo LICENSE） | https://arxiv.org/abs/2406.06512 ；https://github.com/StanfordMIMI/Merlin |
| CT-CLIP／CT-CHAT | 零樣本多異常分類、檢索；CT-CHAT 對話（Llama 3.1） | CT-RATE 25,692 CT（20,000 病人訓練／1,304 驗證）＋2.7M VQA | 重採樣 0.75×0.75×1.5 mm，480×480×240 | 公開（GitHub／HF） | 資料 CC-BY-NC-SA 4.0；權重授權未明載 | https://arxiv.org/abs/2403.17834 |
| M3D／M3D-LaMed | 檢索、報告、VQA、定位／參考分割 | M3D-Data：Cap 120,092 影像（42,496 文字）、VQA 96,170 影像／509,755 QA、Seg 5,772、RefSeg 210；來源 Radiopaedia（非商用 ML 授權） | 輸入 1×32×256×256，未規定 spacing（厚度未明載） | M3D-CLIP、LaMed-Phi-3-4B、Llama-2-7B 公開 HF | 程式 MIT；Radiopaedia 非商用；權重未另述 | https://github.com/BAAI-DCAI/M3D ；https://arxiv.org/abs/2404.00578 |
| RadFM | 通用放射 2D／3D 多模態（診斷、VQA、報告） | MedMD 16M 2D／3D 掃描＋文字；RadMD 約 3M 放射影像文字對 | CT 厚度未明載 | 論文稱將公開（未驗證實際釋出） | 論文 CC BY 4.0；資料／權重未明載 | https://arxiv.org/abs/2308.02463 |
| MedGemma 1.5（含 3D CT／MRI） | 3D CT／MRI 條件分類、報告等 | 3D CT 訓練（Table 1）：內部 CT Dataset 1 共 1,229 volumes、公開 CT-RATE 1,558 volumes（取樣子集）；MRI 計數未取得；CT 提升約 +3 pt（內部評估） | 未明載 | 公開 HF | Health AI Developer Foundations 條款（未逐條核實） | https://arxiv.org/html/2604.05081v2 |
| Curia／Curia-2 | CT／MRI 自監督（DINOv2）影像特徵，2D slice 輸入（非 3D 模型）；下游 anatomy、ICH、KiTS、OASIS 等 | 一家大型醫院 15 萬檢查／130 TB，約 2 億影像（Curia-2：CT 164M＋MR 64M 影像，過濾前） | 未明載（2D slice） | HF 閘控公開（86M；Curia-2 B／L／g） | Research-only RAIL-M | https://arxiv.org/abs/2509.06830 ；https://huggingface.co/raidium/curia ；https://arxiv.org/abs/2604.01987 |
| CT-FM | 對比式（修改 SimCLR）預訓練；全身分割、腫瘤分割、頭 CT triage、檢索、語意 | IDC 約 148,000 CT，無標註 | 未明載 | 公開（HF／MONAI） | 權重授權未明載（論文 CC BY 4.0 僅指論文） | https://arxiv.org/abs/2501.09001 |
| Pillar-0（Atlas） | 與報告對比學習；RATE 評估（366 發現）；Merlin 上 202 發現外部驗證；Sybil-1.5 肺癌風險（NLST）；RSNA-2019 ICH | UCSF 2001–2025：訓練 abd-pelvis CT 42,990、chest CT 86,411、head CT 14,348、breast MRI 11,543（全部切分共 218,217 檢查）；取每檢查最薄 axial series | 輸入如 384³（腹）、256³（胸），厚度重採樣未明載 | HF 閘控公開（ChestCT 94.1M 參數） | HF 標 ECL-2.0；論文頁未明載 | https://arxiv.org/abs/2511.17803 ；https://huggingface.co/YalaLab/Pillar0-ChestCT |
| SuPreM | 監督式預訓練（遷移到分割／分類） | AbdomenAtlas 1.1：9,262 CT、25 器官＋7 類腫瘤偽標註（repo 權重表寫 2,100 CT，與前者不一致，原因未說明） | 未明載 | HF MrGiovanni/SuPreM：Swin UNETR 62.19M、U-Net、SegResNet | repo 有 LICENSE 但內容未取得；資料 CC BY-NC-SA 4.0（未核實）；論文內容 patent pending | https://github.com/MrGiovanni/SuPreM ；https://arxiv.org/abs/2501.11253 |
| VoCo | 自監督（體積對比，位置先驗）；下游 6+ 任務；擴充版 31M–1.2B 參數 | CVPR 版：1.6k 與 10k CT 預訓練集；擴充版 PreCT-160K（見 4.1） | 未明載 | 10k CT 預訓練權重公開；100k 版標「即將釋出」 | 未明載（repo 需再查） | https://github.com/Luffy03/VoCo ；https://arxiv.org/abs/2402.17300 ；https://arxiv.org/abs/2410.09890 |
| Swin UNETR 預訓練 | 自監督（遮罩影像修補、旋轉、對比）→ BTCV、MSD | 5,050 公開 CT（五個資料集彙整，涵蓋頭頸胸腹）；具體來源清單未取得 | 未明載 | 公開（Project MONAI） | 未驗證 | https://arxiv.org/abs/2111.14791 |
| TotalSegmentator（模型 v1／v2／MRI） | 全身 CT／MR 分割（CT 117 類、MR 50 類＋多 subtask） | v1：1,204 CT（104 結構）；v2 資料集：CT 1,228、MR 616；lung_nodules subtask 1,353 人（含 LIDC-IDRI） | v1 訓練重採樣 1.5 mm 等向（預處理） | 公開 | 程式 Apache-2.0；權重：total／total_mr 等 Apache-2.0，部分 subtask 需免費非商用或商用授權，brain_aneurysm CC BY-NC 4.0 | https://github.com/wasserth/TotalSegmentator ；https://arxiv.org/abs/2208.05868 ；https://arxiv.org/abs/2405.19492 |
| BiomedParse-3D 系（MedImageParse 3D／BiomedParse-V／VoxTell） | 3D 分割＋偵測＋辨識（文字提示） | 未取得 MedImageParse 3D 資料明細；VoxTell：62K+ CT／MRI／PET volumes、1K+ 類。查無名為「BiomedParse v2」之來源 | 未明載 | MedImageParse 3D 以 Azure 目錄提供；其餘未驗證 | 未驗證 | https://ai.azure.com/catalog/models/MedImageParse3D ；https://arxiv.org/abs/2511.11450 |
| SAT（Segment Anything with Text） | 文字提示通用分割，SAT-Nano 110M／SAT-Pro 447M | SAT-DS：22,186 scans、72 公開集、497 類、302K mask | 重採樣 1×1×3 mm（預處理） | 未確認（頁面僅見程式連結） | 未明載 | https://arxiv.org/abs/2312.17183 ；https://github.com/zhaoziheng/SAT |
| MedSAM2 | 3D 影像／影片提示式分割（SAM2 微調） | >455,000 3D image-mask pairs＋76,000 frames；CT 例：DeepLesion-MedSAM2、FLARE25 pan-cancer、LUNA25 | 未明載 | HF wanglab/MedSAM2 公開 | repo Apache-2.0；權重／資料另述未明載 | https://arxiv.org/abs/2504.03600 ；https://github.com/bowang-lab/MedSAM2 |
| VISTA3D | 127 類自動分割＋互動點擊 | 11,454 volumes、14 資料集評估；各來源明細未取得 | 未明載 | 公開（NVIDIA；亦有 NIM） | 程式 Apache-2.0；權重為 NVIDIA 授權（Community License 一類，未逐條核實） | https://arxiv.org/abs/2406.05285 ；https://github.com/Project-MONAI/VISTA |
| MedVL-SAM2（2026） | 3D CT 報告、VQA、提示式分割 | 未取得 | 未明載 | 未驗證 | 未驗證 | https://arxiv.org/abs/2601.09879 |
| R1Seg-3D（MICCAI 2025） | 3D CT 推理式分割 | 未取得 | 未明載 | 未驗證 | 未驗證 | https://papers.miccai.org/miccai-2025/paper/1982_paper.pdf |
| Dr. Seg（非 CT 模型） | 自然影像推理分割（GRPO） | 不適用 | 不適用 | repo eVI-group-SCU/Dr-Seg | 未驗證 | arXiv 2603.00152 |

**本章重點（預訓練與基礎模型）**

1. 沒有任何模型是原生 5 mm 專用：Merlin 3 mm、CT-CLIP 1.5 mm、SAT 3 mm 等皆為重採樣後數值，原始掃描厚度多數論文未明載。
2. 資料組成大宗：PreCT-160K（160K）、HoloDATA（195,921 CT，73 公開集）、Pillar-0（UCSF 218,217 檢查）、Curia（15 萬檢查）、CT-FM（IDC 約 148K）。
3. CT-RATE 相關權重（CT-CLIP／CT-CHAT、PreCT-160K 內含 CT-RATE、MedGemma 1.5 取 1,558 筆）若用於 CT-RATE 評估，需注意 train／val 洩漏與薄切來源問題。
4. Pillar-0 僅在 Merlin 上外部驗證（及 Stanford-only 變體訓練）；HoloCT 的 73 公開集含哪些未逐一列出，權重是否含 Merlin／CT-RATE 資料未能確認。
5. 「未驗證」欄（MSD／TotalSegmentator 資料集授權、SAT／VoCo／Swin UNETR 權重授權等）使用前需回原 repo 確認。

---

## 五、總結三節

### (a) 厚度約 5 mm 的資料集（資訊）

（原標題「A 類可立即使用清單」；本專案不受 5 mm 規則限制，此節僅供厚度資訊參考。**A 類很少**：僅列有實測或有可靠官方明載者。）

| 資料集 | 5 mm 依據 | 取得方式 | 注意 |
|---|---|---|---|
| MSD Task10 Colon（190 例） | **實測(抽樣 12 例)** z 3/5/5 mm，約 2/3 為 5 mm | Google Drive／AWS 鏡像 msd-for-monai，CC BY-SA 4.0 | 文獻 1–7.5 mm，本次未抽到 <3 mm；非增強結腸腫瘤 |
| AMOS22（AMOS-CT 500 例） | AMOS-CT 中位 5.0 mm（論文 Table 8，原頁）；AbdomenAtlas 3.0 metadata 的 AMOS 來源中位 5（間接佐證） | Grand Challenge／Zenodo，無需申請（授權未逐字確認） | 只取 CT，MRI 排除；重建厚度 2.5–5 mm（部分機構）；未直接實測 |
| SAROS（900 CT） | 重採樣為 5 mm 後標註（Nature 論文，原頁） | TCIA＋標註；CC BY 4.0（論文） | 只標每 5 張切片；TCIA 取得細節未核實，未實測 |
| CT-ICH（PhysioNet，82 CT） | 5 mm（約 30 張／例，原頁） | PhysioNet；v1.0–1.3 CC BY 4.0，v1.3.1 需簽 DUA | 未實測；NIfTI 版 75 例 |

**需逐例篩選（含 5 mm 子集，但非整集 5 mm）**

| 資料集 | 實測／依據 | 說明 |
|---|---|---|
| KiTS19／21／23 | 實測 20 例雙峰：5 mm×10、3×2、2.5/2/1.5/1 各 1、0.5×4；AA metadata 的 KiTS 來源 665 例中位 3、45% >=4.5 | 可逐例篩出 5 mm 子集（約一半）；HF 無 gating |
| CRLM-CT | 實測 8 series：1.5×2、5×3、7.5×3（n<10 僅供參考） | 三群，需逐例篩選 |
| DeepLesion | 文獻約 50.3% 為 5 mm、48.7% 約 1 mm（PMC 論文）；ULS23_DeepLesion3D 實測 10 例 1/1/5 mm（非隨機選樣） | 約一半 5 mm；標註為 2D RECIST／單切片框 |
| CTSpine1K | 實測 25 例：COVID-19 子集 5 例中 4 例 5 mm，MSD-T10 子集含 5.0 | 僅部分子集 |

**由原 A 類清單移出（證據不足，保留舊資料；未實測）**：MSD Task09 Spleen（AMOS Table 8 二手中位 5.0 mm，1.5–8.0；僅 61 例；表中分類仍為 A，建議抽樣驗證）、INSTANCE 2022（5 mm，僅搜尋摘要，公開訓練 100 例；表中分類仍為 A，建議抽樣驗證）。

已擁有（不屬 A 類）：CT-RATE（B，平均 1.231 mm）、Merlin（C，官方未載原始厚度）、CG10k（本調查未涵蓋），皆在 taipei1 /mnt/shared/p01/Tony/ 下。

### (a2) 可立即取得、無 gating 的資料集（不論厚度）

依據：官方頁載明公開，或本輪實測已實際連線讀取 header。「授權」欄不在此表，使用前仍請見各列；RSNA 系為研究使用協議、非商用。

| 名稱 | 規模 | 取得方式 | 實測厚度（z min/median/max mm） |
|---|---|---|---|
| AbdomenAtlas 3.0 Mini | 9,262 CT＋遮罩＋報告；586 GB | HF 公開無 gating；HF CLI 或 download_atlas_3.sh（CC-BY-NC-SA） | metadata 0.3/2.5/8 |
| CancerVerse | 24,422 CT；約 3.04 TB | HF BodyMaps/CancerVerse，公開無 gating | 抽樣 22 例 厚度分布不一（【12-09 已更正：原寫「約 1–1.25 中位」不可當全集；全量 24,422 個影像已下載完成（約 2.8 TiB），全量厚度未測，且至少約 618 例軸向置換，z 軸須依 axcodes 判斷】） |
| TotalSegmentator v1／v2 | 1,204／1,228 CT；28.4／23.6 GB | Zenodo 直接下載（6802614／10047292） | 1.5 等向（已重採樣） |
| KiTS19／21／23 | 300／300／489 train CT | HF neheller/KiTS-Challenge-Imaging（無 gating）；官方 GitHub get_imaging.py | 雙峰 0.5–5 |
| MSD（10 Task） | 各 Task 61–443 例 | Google Drive；AWS 公開鏡像 msd-for-monai | Colon 3/5/5 |
| AMOS22 | 500 CT＋100 MRI | Grand Challenge／Zenodo | （未實測）中位 5 |
| PANORAMA | 2,238；batch_1 49.3 GB | Zenodo 13715870（4 batch） | 0.8/1.5/4 |
| CHAOS CT | 40 CT；約 2.0 GB | Zenodo 3431873 | 1.0/1.6/2.0 |
| ULS23 | 訓練 38,693 病灶（VOI） | Zenodo 10035161（多 part） | 子集異質 0.7–5 |
| PreCT-160K | 160K volumes | HF Luffy503/PreCT-160K，無 gating（部分子集需回原站） | 混合 0.7–5 |
| CTSpine1K | 1,005 CT | GitHub／Figshare／HF 鏡像 | 0.7/1.5/5.0 |
| STOIC2021（公開訓練集） | 2,000 例 | AWS `--no-sign-request` | 0.5/0.71/1.5 |
| RSNA-PE／RSNA-ICH | >12,000／>25,000 檢查 | AWS Open Data（匿名 HTTP；RSNA 協議，非商用） | PE 1.25/1.25/3.0；ICH 無法量測 |
| LNDb／LUNA16／LUNA25 | 294／888／4,069 CT（LUNA25 影像 221.1 GB） | Zenodo | 1/1/2；（未實測）；2/2/2.5 |
| RibFrac／VerSe | 660 CT／374 CT | Zenodo／OSF | 1.0/1.12/1.25；0.6/0.9/3.0 |
| HaN-Seg／Seg-CQ500／LUMOS | 42 例／51 例／280 腰椎 CT | Zenodo | 2/2/3；0.62/0.63/5.1；0.7/2/4 |
| DeepLesion | 32,120 axial 切片／10,594 檢查 | NIH Box 公開下載（HF 鏡像 CC BY-SA 4.0） | 文獻約 1 mm 與 5 mm 各約一半 |
| TCIA 系列：LIDC-IDRI（1,018）、NSCLC-Radiomics（422）、NSCLC-Radiogenomics（211）、LNQ2023（513）、CT-Lymph-Nodes（176）、CRLM（197）、HCC-TACE-Seg（105）、Adrenal-ACC（53）、Pediatric-CT-SEG（359） | 各如括號 | TCIA NBIA 公開 API，無需登入；但下載慢（約 0.5 MB/s）且易停滯 | 見各列 |

CT 影像另需申請的（12-07 原寫法）：DeepTumorVQA（HF 只有 QA 與 ID mapping，CT 需寄信 zzhou82@jh.edu）、AbdomenAtlas 1.1、CADS、FLARE 系（gated／註冊）；詳見「六、實測彙整」之跳過清單。
【12-09 已更正】上句多項已過時：DeepTumorVQA 2.0（HF tumor-vqa/DeepTumorVQA_2.0）不 gated，QA 與 benchmark 991 CT 在 repo 內，其餘影像依 AbdomenAtlas 3.0 Mini（已下載完成）；CADS 14 子集、FLARE（HF FLARE-MedFM auto gated：Task4-CT-FM、PancancerCTSeg、Task2-LaptopSeg）、BIMCV-R（auto gated，已通過）已下載；INSPECT 已用 Stanford AIMI SAS 下載。目前仍待核准：RAD-ChestCT、DLCS、AMOS-MM（使用者 12-08 已申請）、FLARE26-MLLM-3D（HF 403，manual gated，待申請）；RAOS 需作者密碼。出處：各資料夾 README_download.md，詳 6.3／6.4。

### (b) 取得受阻或授權限制

- **M3D-Cap**：HF 已被 DMCA 停用（Access disabled）；M3D-VQA 僅 CSV 無影像，影像需自 M3D-Cap，目前取得受阻。HF 標 Apache-2.0 但頁面稱未經許可禁止商用，Radiopaedia 僅核准非商用 ML。
- **MedMD／RadMD（RadFM）**：Rad3D（Radiopaedia）3D CT 影像需寄信給 Radiopaedia 團隊核准；僅 CSV 公開。
- **INSPECT**：非商業 DUA，禁止轉散布與衍生，須註冊並同意條款（Stanford AIMI／Redivis）；CLIMB 論文標 CC BY-NC-SA 4.0 與 DUA 衝突，未驗證。
- **Merlin**：DUA 表單核准後才給 Azure Blob URL；僅個人非商業研究，商用另洽 AIMI；Merlin Plus 禁商用。
- **CT-RATE／RadGenome／3D-RAD／ReXGroundingCT／CT-SpatialVQA**：CT-RATE 為 gated、CC-BY-NC-SA 4.0；衍生資料須併守其條款，影像不另散布。【2026-12-07 更新】CT-RATE 已在 taipei1 擁有，上述 4 個衍生資料集影像已擁有、只缺標註；RadGenome 的 mask 在 CT-RATE 原始薄切上產生，本專案不受 5 mm 規則限制，可用。
- **BIMCV-R**：【12-09 更正：HF 為 auto gated，fenofista 已通過、已下載】HF 需申請核准（原寫法），授權矛盾（YAML 寫 MIT，內文限學術）；**BIMCV COVID-19+** 須接受 EULA，IEEE DataPort 需登入。
- **RAD-ChestCT**：Zenodo 受限存取，需寄信說明單位與用途。
- **DLCS**：Zenodo 受限檔需填 access request；CC BY-NC-ND 4.0（非商用、不可衍生）。
- **NLST**：影像 TCIA 公開下載，完整臨床資料需向 NCI CDAS 申請（舊頁寫限制存取，頁面互相不一致）。
- **CT-ICH v1.3.1**：改為 PhysioNet Restricted Health Data License，需簽 DUA。
- **RAOS**：寄信向作者索取解壓密碼，僅限學術；**SegRap2023** 測試需簽終端使用者協議；**MM-WHS** 簽協議且不得散布、官方已停止維護；**COCA** 需向 Stanford AIMI 申請；**ATM'22** 官方禁止再散布。
- **RSNA 系（RSNA-PE、RSNA-ICH、RSNA-CSF）**：RSNA MIRA 研究使用協議，非商用。
- **CancerVerse**：CC BY-NC-ND 4.0（不可衍生）；**VietPET-RoI** 需簽使用協議，論文接受後才釋出。
- **非商用授權（CC BY-NC／NC-SA 類）**：AbdomenAtlas 全系、PanTS、ULS23、KiTS19／23、CHAOS、ImageCAS、STOIC2021、MosMedData（CC BY-NC-ND 3.0）等，使用時需注意。

### (c) 未解問題與建議補查項目

1. **TotalSegmentator liver lesions 查無**：兩次搜尋未找到名為「TotalSegmentator liver lesions」的公開資料集，TotalSegmentator 本體無腫瘤標註；請提供更精確名稱（可能是另一資料集或內部子任務）。
2. **MHB-SEG 疑為 MBH-Seg**：查無 MHB-SEG 獨立資料集；判定為 MBH-Seg（MICCAI 2025，基於 RSNA-ICH），CT 數量與厚度均未明載；若指其他資料集請確認。
3. **DLCS「235.5 TB」疑單位異常**：Zenodo 該版本頁顯示 235.5 TB（版本總量），疑為頁面錯置或單位錯誤，實際大小待確認。
4. **TCIA 連線逾時導致未明載**：cancerimagingarchive.net 與 wiki 本機連線逾時，TCIA 系列（CT-ORG、CRLM-CT、HCC-TACE-Seg、Adrenal-ACC-Ki67-Seg、Pediatric-CT-SEG、LIDC-IDRI、NSCLC 系列、PleThora、淋巴結集、Pancreas-CT、Lung-PET-CT-Dx、NLST 等）的厚度與授權只靠搜尋摘要或 IDC／HF 鏡像，標「未核實／未明載」者請以瀏覽器確認。
5. **Zenodo 部分記錄回 403／PMC 被 reCAPTCHA 擋**：HiPaS、LUMOS、HaN-Seg、Seg-CQ500、ULS23、AeroPath 的 Zenodo 頁，以及 SAROS／DeepLesion JMI／RECIST 資料集的 PMC 頁未能直讀；RSNA-PE／ICH、CQ500、VerSe、FUMPE、CAD-PE、HemSeg-200 的資料論文全文未成功解析。
6. **數字互相矛盾待核實**：【12-09 補充：INSPECT 實際容器為 23,240 個 nii.gz（已更正 23,248）；CancerVerse 影像實際 24,422 個、標註資料夾 24,420，與 HF 24,422 一致，24,168／23,742 仍屬他處引述】INSPECT（20,078／23,248／21,266）、Merlin（25,494／25,528）、CancerVerse（24,422／24,168／23,742）、AMOS-MM（2,300／2,088）、BIMCV（163／2,239／6,687）、MedMD 3D 數量（180k／500k／615K）、AbdomenAtlas 1.1／SuPreM（9,262／2,100）、LUNA16 厚度（官網 2.5 mm／論文 3 mm）、BIMCV-R／M3D／3D-RAD 授權（Apache／MIT 與非商用並存）。
7. **厚度大量未明載**：多數 C 類資料集需下載後抽樣 DICOM／NIfTI header 自行量測；優先建議對大型且可直接下載者（AbdomenAtlas 3.0 Mini、DeepTumorVQA、CancerVerse、TotalSegmentator）與 Merlin 抽樣，並複核 INSTANCE 2022、MSD Spleen 的 5 mm 二手／搜尋數值。
8. **僅搜尋摘要、釋出狀況未證實**：RadImageNet-VQA、MedVista3D 改寫報告、CT-3DRRG、FLARE25（官方頁未證實）、PanTS-XL、HoloCT 等；DeepChestVQA（1,020 VQA）僅出現在搜尋摘要，未核實，未列表。
9. **CG10k**：使用者已擁有，但四份調查報告均未涵蓋其規格，需另行補充。
10. **模型權重授權多為未驗證**：SAT、VoCo、Swin UNETR、MedImageParse 3D、MedVL-SAM2、R1Seg-3D 等，使用前需到原 repo 確認；Pillar-0、CT-FM、MedSAM2 等權重授權亦未明載。
11. **【2026-12-07 實測後新增】樣本不足待補量**：Adrenal-ACC（n=4）、Pediatric-CT-SEG（n=1）、CT-Lymph-Nodes（n=2，僅腹部）、HCC-TACE-Seg（n=5）因 TCIA 下載停滯而不足；CRLM（n=8）三群需更大樣本；RSNA-ICH 需下載整個 study 才能重組位置間距。
12. **【2026-12-07 實測後新增】需申請／受阻、尚無實測**：見「六、實測彙整」之跳過清單；其中 CT-RATE 衍生 4 列（RadGenome、3D-RAD、ReXGroundingCT、CT-SpatialVQA）與 RibSeg 為「隨來源推論 B」，未自行實測。
13. **【2026-12-07 實測後新增】KiTS 與 AbdomenAtlas 的 metadata 校正**：使用 KiTS 或 AbdomenAtlas 3.0 的 spacing 欄須先校正軸序（見「七、實測方法注意事項」）。

---

## 六、實測彙整（2026-12-07，taipei1）

來源：taipei1 /mnt/shared/p01/Tony/ct_thickness_probe/ 下 results_abdomen.md、results_chest_bone.md、results_report_vqa.md。抽樣為等距抽樣（非隨機），只讀 header（HTTP Range 或小量下載，各資料集遠小於 2 GB）；n<10 僅供參考。

### 6.1 本輪實測的所有資料集

| 資料集 | 抽樣例數 | z min/median/max（mm） | 分類變化 |
|---|---|---|---|
| AbdomenAtlas 3.0 Mini | 實檔 9＋metadata 9,262 | 實檔 0.8/3/5；metadata 0.3/2.5/8 | C→B |
| DeepTumorVQA（間接） | 0 影像（metadata 9,262） | 0.3/2.5/8 | C→B（間接） |
| CancerVerse | 22（12＋10） | 批一 0.41/1/2（層間方向 1/1/2.5）；批二 1.0/1.25/2.5 | C→B |
| TotalSegmentator v1＋v2 | 24（各 12） | 1.5/1.5/1.5（已重採樣） | C→B |
| KiTS19／21（case 0–209） | 10 | 0.5/4/5 | C→C（雙峰，需逐例篩選） |
| KiTS23（case 300–588） | 10 | 0.5/3.75/5 | C→C（雙峰） |
| PANORAMA batch_1 | 12 | 0.8/1.5/4 | C→B |
| CHAOS CT | 20 | 1.0/1.6/2.0 | C→B（與 AMOS 論文 5.5–9 不符） |
| ULS23 Pancreas／DeepLesion3D／Bone | 各 10 | 1/3/3；1/1/5；0.7/1.15/1.5 | C→C（子集異質） |
| MSD Task10 Colon | 12 | 3/5/5 | C→A |
| CRLM-CT | 8 series | 1.5/5/7.5 | C→C（三群，需逐例篩選） |
| Adrenal-ACC-Ki67-Seg | 4 | 1.25/3.75/5 | C→C（樣本不足） |
| HCC-TACE-Seg | 5 | 2.5/2.5/2.5 | C→B（n=5，僅供參考） |
| Pediatric-CT-SEG | 1 | 2/2/2 | C→C（樣本不足） |
| LIDC-IDRI | 8 | 2.0/2.5/3.0 | C→B（文獻 0.5–5 並列；僅供參考） |
| NSCLC-Radiomics | 5 | 3/3/3 | C→B（僅供參考） |
| NSCLC-Radiogenomics | 5 | 1.25/2.0/4.25 | C→C（異質） |
| Mediastinal-Lymph-Node-SEG | 5 | 2.5/3.0/5.0 | B→B（吻合文獻；僅供參考） |
| CT-Lymph-Nodes | 2（僅腹部） | 1.0/1.12/1.25 | C→C（n=2，樣本不足） |
| LNDb | 294（Zenodo CSV） | 1.0/1.0/2.0 | B→B |
| RibFrac | 10 | 1.0/1.12/1.25 | B→B |
| VerSe | 10 | 0.6/0.9/3.0 | C→B |
| CTSpine1K | 25 | 0.7/1.5/5.0 | C→C（子集異質） |
| HaN-Seg | 10 | 2.0/2.0/3.0 | C→B |
| Seg-CQ500 | 20 | 0.62/0.63/5.10 | C→B |
| LUMOS（CT） | 5 | 0.7/2.0/4.0 | C→B（僅供參考） |
| LUNA25 | 8（單一分卷） | 2.0/2.0/2.5 | C→B（僅供參考） |
| STOIC2021 | 10 | 0.5/0.71/1.5 | C→B |
| RSNA-PE | 8 series | 1.25/1.25/3.0 | C→B（僅供參考） |
| RSNA-ICH | 10 張（單張 DICOM） | 無法量測（tag 被移除） | C→C |
| PreCT-160K（HealthyCT、DeepLesion 子集） | 8 | 0.7/1.25/5.0 | C→C（混合來源；僅供參考） |

未自行實測但改判（隨來源推論）：RadGenome-ChestCT、3D-RAD、ReXGroundingCT、CT-SpatialVQA 隨 CT-RATE，C→B；RibSeg v2 隨 RibFrac，C→B。

### 6.2 跳過／取得受阻（原因照三份結果檔）

| 資料集 | 原因 |
|---|---|
| AbdomenAtlas 1.1 Mini、CADS | HF gated（需登入同意），跳過（需申請）；AA 1.1 沿用 AA 3.0 結論 B（推論）。【12-09 更正：CADS 14 子集已下載完成；AA 1.1 Mini 本輪未更新】 |
| DeepTumorVQA（影像） | 完整 CT 需寄信 zzhou82@jh.edu（需申請）；僅以 metadata 間接對應。【12-09 已更正：此為 12-07 舊敘述；DeepTumorVQA 2.0 不 gated，影像依 AbdomenAtlas 3.0 Mini（已下載），見 6.3】 |
| FLARE22 | Grand Challenge 需登入，Google Drive／百度提供；間接：AA metadata 中 FLARE 來源 100 例中位 3（0.9–5；27% >=4.5），僅供參考 |
| FLARE23／24／25 | CodaLab／Codabench 註冊，或 HF FLARE-MedFM gated；FLARE25 的 Zenodo 19847954 只有論文 PDF。【12-09 更正：HF FLARE-MedFM 的 Task4-CT-FM、PancancerCTSeg、Task2-LaptopSeg 為 auto gated，已下載；FLARE23／Task3／FLARE21 不建議；見 6.3】 |
| RAOS | 需寄信向作者索取解壓密碼。【12-09 補充：RAOS-Real.zip 7.03 GB 已下載但加密，仍待密碼，見 6.3】 |
| CT-ORG | TCIA NBIA 公開 API 查無此 collection 名稱；間接：AA metadata 中 CT-ORG 來源 64 例中位 1（0.7–5） |
| MSD Task08 Hepatic Vessel | 9.3 GB tar 的 header 走訪逾 15 分鐘無回應，已終止（重試未超過 2 次）；間接：AA metadata 的 MSD 來源 742 例中位 3.75 |
| 3DLAND | HF 僅有 mask PNG 堆疊與 metadata CSV，無 CT 影像、無 spacing，無法量測 |
| AbdomenCT-1K、PanTS-XL、DeepLesion（2D PNG）、MSD 其他 Task、3D-IRCADb、SLIVER07、LiMT | 本輪時間內未處理；間接：AA metadata 中 AbdomenCT 來源 411 例中位 2.5（0.45–7） |
| RSNA-MBH-Seg（MBH-Seg） | RSNA MIRA 協議／Kaggle 登入，需申請，未嘗試 |
| CQ500（原始 DICOM） | qure.ai 連線逾時，torrent 非 HTTP Range 未做；Seg-CQ500 已涵蓋其 NIfTI |
| MosMedData | 從 taipei1 連 mosmed.ai 逾時（HTTP 000），未重試其他方法 |
| PleThora | TCIA NBIA 公開清單查無；影像取自 NSCLC-Radiomics（實測 3 mm），推論 B，未實測 |
| FUMPE | figshare 每例 .rar（約 95 MB），taipei1 無 unrar／7z，安裝套件被權限拒絕，未再繞過 |
| CAD-PE | IEEE DataPort 需登入 |
| ImageCAS | Kaggle／信件申請；HF jethro682/imagecas 內容為 BDMAP 命名（疑非 ImageCAS），不採信 |
| ASOCA、COCA、DeepCAC2、DLCS | Grand Challenge 註冊／Stanford AIMI 申請／NLST CDAS 申請／Zenodo restricted |
| AMOS-MM、BIMCV-R、BIMCV COVID-19+、CT-3DRRG、MedMD／RadMD | 需註冊、申請或寄信。【12-09 更正：BIMCV-R 為 auto gated 且已通過、已下載；AMOS-MM 使用者 12-08 已申請，等核准】 |
| M3D | HF M3D-Cap 因 DMCA Access disabled |
| CTRG | 僅 Baidu Pan |
| CT-GroundBench | HF 須登入同意（且為純文字） |
| SAT-DS、IDC | 彙編集或上百個集合，無單一代表來源，未抽樣 |
| CT-Bench、RadImageNet-VQA | 2D PNG 切片，無 3D 厚度可量 |
| VietPET-RoI、ViMed-PET、MetaStructAtlas、MedVista3D 衍生文字 | PET/CT 或尚未釋出／無下載連結 |
| CT-RATE 衍生 4 列 | 依規則不自行實測，隨 CT-RATE（原結果檔寫「需 CT-RATE 權限」，已被「影像已擁有」取代） |
| HF／Zenodo 以外未抽樣 | 其餘未列者本輪未處理 |

### 6.3 2026-12-07 至 12-09 新取得／檢查的資料集（出處：taipei1 各資料夾 README_download.md 之結論）

| 資料集 | 取得與授權 | 內容與規模 | 檢查結果與使用注意 |
|---|---|---|---|
| CancerVerse | 標註來自 JHU 主機（非 HF）；影像 HF；CC BY-NC-ND 4.0；影像 24,422 個、約 2.8 TiB 已下載（DL_DONE） | 標註 24,420 個病例資料夾、每個 13 個 *_lesion.nii.gz；12,529 個非空標註分布在 9,639 個 CT（liver 6,540、pancreas 1,001、kidney 994、stomach 851、adrenal 683、colon 637、bladder 432、prostate 417、esophagus 287、spleen 246、uterus 177、duodenum 172、gallbladder 92），與 README 一致；metadata 24,422 列、14,599 位病人，ICD-10 只有約 9,600 列有值 | 無 train/test 切分欄位；至少約 618 例軸向置換（z 不在 axis 2，例 CV_00005427、CV_00007587），z 軸須由 axcodes 判斷；標註包缺 CV_00011576、CV_00018563 |
| Merlin Plus | HF AbdomenAtlas/MerlinPlus，不 gated，107 GB，CC BY-NC-ND 4.0（JHU）；只有 mask，不含影像 | 腫瘤 mask 實際 1,199 個（README 1,193）、886 例，9 器官：adrenal 266、spleen 193、stomach 160、uterus 132、bladder 128、gallbladder 98、prostate 85、duodenum 83、esophagus 54（沒有肝、腎、胰、大腸）；44 類器官 AI 偽標註；縱向 metadata 25,154 列／18,093 位病患／3,830 位有 >=2 次掃描 | manifest 25,470 例，本地 Merlin 找到 20,348；mask 為 LAI，對薄切 CT（LAS）需翻 z，對 5 mm npz（RAS）需翻 x、z；886 例中 651 例在本地（train 501、val 150），235 例屬 test_locked 不可用 |
| ReXGroundingCT | 已下載；cc-by-nc-sa-4.0；4,451 檔、4.64 GB | mask 為多標籤 (F,H,W,D) | mask affine 為單位矩陣；對 CT-RATE 需翻 X、Y、面內縮放與 Z 合併；taipei1 只有 CT-RATE train+dev 的 5 mm，覆蓋率有限（原 train 1,078／2,992 等）；隱藏 test 無 mask |
| DeepTumorVQA 2.0 | HF tumor-vqa/DeepTumorVQA_2.0，不 gated；QA 與 metadata CC BY 4.0，影像依 AbdomenAtlas 3.0 Mini（CC BY-NC-SA） | 438K QA（train 428,050／benchmark 10,000）；repo 含 benchmark 991 CT（74.6 GB） | ID 100% 對上 AbdomenAtlas3.0Mini；train 與 val_pool 有 230 個 CT 重疊、與 benchmark 有 68 個（切分須去重）；QA spacing 欄軸序有問題 |
| INSPECT | Stanford AIMI SAS（容器層級，至 2027-01-06）；僅個人非商業研究、禁止散布與衍生（DUA）；EHR 不在容器 | full/CTPA 23,240 個 nii.gz、約 2 TB；6 個 tsv；splits train 18,945／valid 1,089／test 3,214；pe_positive 4,689／18,559（去重後 4,684／18,552；有 12 列整列重複） | 8 張影像只有 .gstmp（不存在）；17 個定位片、6 檔 z 軸退化、1 檔 1024×1024；幾乎全是薄層（NIfTI z 間距 <=1.5 mm 者 23,046 檔），厚度以 NIfTI z 間距為準、不要用 SliceThickness（一致率約 67%）；LAS 23,234 檔；HU 有 -3024／-2048 填充與極端值，dtype 混 int16／float64 |
| BIMCV-R | HF cyd0806/BIMCV-R，auto gated，fenofista 已通過；授權矛盾（YAML MIT，內文僅限學術且須申請核准） | 659 GiB，40 個 CT zip，8,069 CT（CSV 7,518 為子集）；英文報告為機器翻譯 | z spacing 有效 7,092 例（第 5/50/95 百分位 0.7/1.25/5.0 mm）、948 例無效；axcodes LAS 6,508、LSP 1,312、PSR 244，LSP／PSR 共 19% 的 affine 不可靠；scl_inter 有 -1024／0／-8192，須套用；同病人多掃描，切分要以 PatientID |
| FLARE（HF FLARE-MedFM） | 皆 gated auto（MLLM-3D 為 manual）；cc-by-nc-4.0 | FLARE-Task4-CT-FM 807 GB（10,000+ CT，預訓練，訓練時不得使用公開標註）；PancancerCTSeg 2.0 TB（17,000+ 標註癌症 CT，驗證集不得訓練，各子集授權不同，PanTS 為 CC BY-NC-ND）；FLARE-Task2-LaptopSeg 152 GB（2,050 CT，其中 2,000 偽標註）；FLARE22 50 例標註（Zenodo 7860267，CC BY 4.0，1.5 GB）；以上皆已下載 | FLARE26-MLLM-3D 為 403（manual gated，待申請）；Task3、FLARE21、FLARE23 不建議 |
| RAOS | Google Drive 3 個檔；僅限學術 | RAOS-Real.zip 7.03 GB 已下載；子集 CancerImages(Set1) 641、AfterSurgery(Set2) 47、MissingOrgans(Set3) 151、trained_weights 33 | zip 有密碼加密（848/877 項），需向作者索取，無授權檔；SyntheticMRI 與 RealCT-Crop 未下載 |

### 6.4 下載狀態彙整（2026-12-09）

- **已完成**：AbdomenAtlas 3.0 Mini（89 檔 0 不符；原 verify.sh 因 IFS=$"\t" 誤報，已更正）、CADS 14 子集、PanTS、RadGenome、CT-RATE 附加檔、TotalSegmentator v1／v2、KiTS、MSD(CT)、AMOS22、PANORAMA、CTSpine1K、VerSe、LUMOS、LNDb、RibFrac、LUNA16／LUNA25、HCC-TACE-Seg、IDC（394 GB），以及 6.3 所列 CancerVerse、Merlin Plus、ReXGroundingCT、DeepTumorVQA 2.0、INSPECT、BIMCV-R、FLARE 各項。
- **下載中（12-09 11:16 起）**：DeepLesion（238.1 GB，56 個 Box zip）、RSNA-ICH（194.7 GB，單一 DICOM zip，無 SliceThickness tag）。
- **仍暫停**：STOIC2021、RSNA-PE、PreCT-160K。
- **等核准**：RAD-ChestCT、DLCS、AMOS-MM（使用者 12-08 已申請）；另 FLARE26-MLLM-3D 待申請；RAOS 待作者密碼。

---

## 七、實測方法注意事項

1. **NIfTI 的 z 軸不一定是 pixdim[3]**：須依方向碼（axcodes）取 S/I 軸的 zoom。例：KiTS、AbdomenAtlas 部分檔案 z 在第 0 軸（axcodes=IPL），pixdim[3] 其實是面內間距；CancerVerse 有冠狀向取像（S/I 軸 0.4 mm、層間方向 2–2.5 mm）與軸向置換（CV_00005427；【12-09 補充：全量檢查至少約 618 例軸向置換，例 CV_00005427、CV_00007587】）；INSPECT 厚度以 NIfTI z 間距為準（SliceThickness tag 一致率約 67%）；BIMCV-R 有 19% affine 不可靠、948 例 z spacing 無效；DeepTumorVQA 2.0 的 QA spacing 欄軸序有問題；Merlin Plus mask 為 LAI，須依對象翻 z／x，VerSe 有矢狀向 sag 檔（第三軸為 L-R）。使用前須先檢查軸向，必要時取層間方向。
2. **AbdomenAtlas 3.0 meta CSV 的 spacing 欄有 489 例軸順序需校正**（欄位是陣列軸順序，z 在第 0 軸者，第三欄其實是面內間距）。校正檔：taipei1 上 AbdomenAtlas3Mini/meta_spacing_by_source_corrected.csv（位於 /mnt/shared/p01/Tony/ct_thickness_probe/ 之下）。未校正前請勿直接用該欄統計厚度。
3. **DICOM 的 SliceThickness tag 與實際相鄰間距可能不同**，以 ImagePositionPatient 沿切面法向投影算出的間距為準。例：CHAOS tag 3.2 的 11 例實際 1.6 或 2.0、tag 2.0 的 7 例實際 1.0；CRLM tag 2.5 實際 1.5；HCC_001 tag 5.0 實際 2.5；LIDC-0480／0610 tag 2.5 實際 2.0；NSCLC-Radiogenomics R01-021 tag 5 實際 4.25（以上皆為重疊重建或 tag 失準）。同一 series 內可能有缺切片造成的跳段（max 間距異常），取中位數。LUMOS 的 per-slice SeriesInstanceUID 皆不同，須按資料夾分組。
4. **發佈版已重採樣者，原始厚度不可還原**：TotalSegmentator（1.5 mm 等向）、LUNA25（2.0–2.5）、VerSe 的 dir-iso 版（0.9）。
5. **選樣偏差**：本輪皆為等距抽樣、非隨機；ULS23_DeepLesion3D 為 hard-negative mining 選樣；LUNA25 只讀第 1 個分卷；Seg-CQ500 僅適用該標註集。小 n（<10）之分類僅供參考。
