# Hand-written per-class conclusions (from the tables + manual reading of the top-30 FP / bottom-30 FN samples).
# keys: review = sample reading; cause = main loss reasons; recs = list of (建議, 預期增益, 成本); tag = summary short cause
N = {}

N["lung_nodule"] = dict(
    tag="小病灶＋特徵不足（全器官池化看不到 ≤5mm），標籤對小結節不一致",
    review="FP 前 30：22 例是否認句（「no mass」「no nodular or infiltrative lesion」「no active infiltration or mass」），10 例 unmentioned；其中 3–4 例是肋膜鈣化斑／結節狀肋膜增厚或腎上腺結節（模型把外觀相似的東西誤判），1 例報告寫「parenchymal coarse calcification focus…granulomatous sequelae」，依定義應為陽性（LLM 錯誤）。否認句多是在否認「可疑」或「腫塊」，影像上仍可能有未被報告的 1–3mm 結節，無法從文字判定。FN 後 30：約 15 例是 ≤5mm／millimetric，約 8 例是「nodular ground-glass」「round GGO」這類型態（落在結節與肺浸潤的定義邊界），2 例是 ≥10mm 的真漏判，1 例「50x4 mm nodule on the fissure」比較像葉間裂增厚（疑標籤錯）。另外，review_flags 標記的 114 例陽性（引句只有 consolidation、沒有 nodule／mass）AUROC 只有 .539，接近隨機，多半是標籤錯誤。估計：明確的標籤錯誤約 5–10%，無法判定（否認句、小結節）約 70%，模型錯誤約 20%。",
    cause="① 特徵不足：在 OWL／RADAR 這種全器官池化的特徵下，三種陰性（明確否認、只否認腫塊、unmentioned）對陽性的 AUROC 都在 .69–.72，代表模型對小結節基本上無法辨識；10–29mm 的 AUROC 可達 .83–.85，≤4mm 只有 .66，毛玻璃結節 .62。② 標籤層面：盛行率 50%，其中 1/3 是 millimetric 或未寫尺寸，報告寫不寫小結節因人而異，所以這一類的標籤上限本來就低。③ 影像條件：Philips A／B 平滑 kernel 的 AUROC 只有 .63–.64（dev .66／.57），而 Bl56f 肺 kernel 的報告陽性率偏高（.60）。④ 校正正常；t_f1 的特異度只有 .24，這個門檻不適合當操作點。",
    recs=[("專門的結節偵測特徵（TS lung_nodules 或 nnDetection）：各肺葉的顆數、最大徑、總體積、最大機率，放進堆疊", "+.03–.06（主要改善 ≥5mm）", "中（3080 已在跑 TS；之後只需 CPU 彙整）"),
          ("標籤依尺寸分級：≤4mm 與只寫 millimetric 的陽性降權（0.3）或改成獨立的「微小結節」任務；「只否認 mass」的陰性降權", "訓練更乾淨；在現行標籤上量到的 AUROC 約 +.01–.02，建議另外報告 ≥5mm 子集的 AUROC", "低（只改標籤與權重）"),
          ("高解析度肺葉 patch MIL（1–1.5mm、64³ patch、取 max 或 top-k 池化）取代整葉平均", "+.02–.04", "高（重新抽特徵，需要 GPU）"),
          ("把操作點改成固定特異度（例如 .70）或 Youden；不要用 t_f1", "AUROC 不變；臨床可用性提高", "極低")])

N["pulmonary_fibrotic_sequela"] = dict(
    tag="年齡捷徑＋輕微／單側病灶；部分 unmentioned 未報告",
    review="FP 前 30：全部是 unmentioned，年齡 53–89 歲，平均每例另有 4–8 個陽性疾病（肺氣腫、鈣化、肺結節）；只有 1 例的報告寫了「pleural recessions」，依定義應為陽性（LLM 漏標）。其餘無法判定，屬於報告沒寫的高齡多病肺，可能真的有未報告的瘢痕。FN 後 30：引句都明確（「pleuroparenchymal sequela」「fibroatelectatic changes」「parenchymal band」），標籤正確，年齡 19–80（中位數 33）。估計：標籤錯誤 ≤5%，FN 是模型錯誤。",
    cause="① 年齡捷徑：在陰性例中分數與年齡的 Spearman 為 .56；FP 平均 55 歲、TN 平均 39 歲；年齡配對後 AUROC 只剩 .673。② 小病灶與單側病灶：單側的 AUROC 為左 .618、右 .667，雙側 .735；只有 1 葉 .649；輕度字眼 .676；interstitial_fibrosis 子型 .837。③ 共病：FP 中動脈鈣化與冠狀動脈鈣化各是 TN 的 4 倍，肺氣腫 3.7 倍，模型把「高齡加多重共病」當成線索。④ 標籤：年齡配對後，陽性對 absent（.656）和對 unmentioned（.673）差不多，所以 unmentioned 的雜訊不是主因。⑤ 基底：RADAR（.692）和 OWL（.691）相同，留一移除後掉分 ≤.001；E1 單一窗位沒有幫助。",
    recs=[("逐肺葉輸出加上左右不對稱特徵：5 個肺葉單元的分數取 max、左右差、上下差，由分類頭直接學（目前只有全肺分數）", "+.02–.03", "低（在現有 OWL 單元特徵上改分類頭，CPU 或一張 GPU 幾小時）"),
          ("年齡配對的硬負例挖掘：每個 batch 依年齡分層取樣，或在損失中加入年齡去相關項", "整體 +.00–.01；年輕族群敏感度明顯上升（目前 <40 歲只有 .43）", "低"),
          ("肺尖與肋膜下的局部 crop 特徵（1mm、肺窗）", "+.01–.02", "中")])

N["atelectasis"] = dict(
    tag="小病灶（線狀／亞段）＋年齡捷徑；伴隨積液的被動性塌陷未報告",
    review="FP 前 30：全部是 unmentioned，年齡 53–94；25／30 合併肋膜積液，多數也有心臟肥大或積液。這類病人通常會有被動性或壓迫性肺塌陷，但報告只寫了積液，所以判斷多為未報告的陽性（標籤雜訊），不是 LLM 錯誤。FN 後 30：全部是引句明確的 linear／subsegmental 肺塌陷，年齡 20–47，標籤正確。估計：FP 端約 2／3 疑似未報告，FN 端標籤錯誤 0%。",
    cause="① 小病灶：linear_subsegmental 的 AUROC .732、敏感度 .67；segmental／lobar .912；passive .845。② 年齡：FP 平均 61 歲、TN 平均 38 歲；分數與年齡的 Spearman 為 .75，是 18 類中最高；年齡配對後只剩 .700；<40 歲敏感度 .27。③ 共病：FP 中肋膜積液是 TN 的 16 倍，心臟肥大 11 倍。④ 標籤：年齡配對後陽性對 absent .731、對 unmentioned .693，unmentioned 中有中度的未報告陽性。⑤ 側別：單側的 AUROC 左 .697、右 .735。",
    recs=[("標籤規則：中量以上的肋膜積液或大量心包膜積液、但報告沒提肺塌陷時，肺塌陷改成遮罩或軟標籤 0.5", "+.01–.02（減少 FP 端雜訊）", "極低"),
          ("肺底與背側重力區的局部特徵，加上幾何量（肺體積、橫膈高度、肺葉體積比）", "+.02", "中（肺葉遮罩已有，幾何量只需 CPU）"),
          ("linear_subsegmental 子型加權，並做年齡平衡取樣", "+.01", "低")])

N["bronchiectasis"] = dict(
    tag="特徵不足（沒有氣道特徵）＋輕微子型；unmentioned 有未報告陽性",
    review="FP 前 30：全部是 unmentioned，年齡 50–83；4 例報告寫了「fibroatelectatic changes causing structural distortion and volume loss」，牽引性支氣管擴張很可能存在但沒寫（疑似未報告）；1 例的關鍵字是「aorta ectatic」，與本類無關。FN 後 30：全部是引句明確的 minimal、tubular、central 支氣管擴張，年齡 18–79（中位數 31），標籤正確。估計：FP 端約 15% 疑似未報告，FN 端標籤錯誤 0%。",
    cause="① 特徵不足：OWL 的 16 個單元只有 trachea，沒有細支氣管的資訊；t_f1 下敏感度只有 .46。② 子型：cylindrical .743、not_stated .763、traction .799、cystic .869；病灶範圍 1 葉以下時 .75，3 葉 .87。③ 標籤：83% 的陰性是 unmentioned；年齡配對後陽性對 absent .775、對 unmentioned .742。④ 共病：FP 中肺氣腫是 TN 的 2.8 倍，支氣管周圍增厚 2.4 倍，纖維化 1.9 倍。⑤ 基底：RADAR lin_gate 與 shared_mlp 的係數最大；E1 縱膈窗最差（.703）。",
    recs=[("氣道與血管分割特徵（TS lung_vessels 任務可輸出 lung_trachea_bronchia）：每葉的支氣管與伴行動脈比值、周邊（距肋膜 2cm 內）可見氣道數、管壁厚度與管徑比", "+.04–.07（支氣管周圍增厚也會一起受益）", "中偏高（24k 例要 GPU 分割，約 3080 2–3 天；之後只需 CPU）"),
          ("與支氣管周圍增厚、纖維化後遺症做多任務共享氣道頭", "+.01", "低"),
          ("unmentioned 陰性降權到 0.3–0.5，或用 PU learning", "+.01", "低")])

N["peribronchial_thickening"] = dict(
    tag="unmentioned 雜訊最重（年齡配對後差距最大）＋特徵不足；Siemens／薄切片掉分",
    review="FP 前 30：全部是 unmentioned，年齡 57–95，FN 年齡 20–58，多重共病（肺氣腫、肋膜積液、淋巴結），無法判定，疑似未報告。FN 後 30：多數是「minimal peribronchial thickening」「segment bronchi wall thickness increase」這類輕微描述；約 3／30 的引句可疑（「Prominent bronchovascular interstitium」「Mild dilatations in the bronchial wall」「peribronchovascular areas…coalesce」），不完全符合定義（疑似 LLM 過寬）。估計：FN 端標籤錯誤約 10%，FP 端疑似未報告比例高。",
    cause="① 標籤雜訊：年齡配對後陽性對 absent .827、對 unmentioned .716，是 6 類中差距最大的，表示 unmentioned 中有不少未報告陽性；unmentioned 占陰性 86%。② 年齡：≥75 歲 AUROC .658、<40 歲 .787；FP 平均 65 歲。③ 影像條件：Siemens .724（Philips .797），0.8–1.25mm 切片 .719（1.25–1.5mm .796），dev 也一樣（.738／.732）。這兩個條件高度重疊，Siemens 多是 1mm 重建，報告習慣也可能不同（Siemens 的陽性率 .163，Philips .106）。④ 特徵不足：沒有管壁的量測。",
    recs=[("同支氣管擴張 ①：氣道管壁厚度特徵（wall area %、Pi10 近似值）", "+.04–.06", "中偏高（和支氣管擴張共用同一次分割）"),
          ("unmentioned 陰性降權或 PU learning；評估時加報告陽性對明確陰性的 AUROC", "+.01–.02", "低"),
          ("依 kernel 或廠牌做特徵標準化（per-kernel z-score），或把 kernel 當作輸入的條件變數", "+.005–.01；Siemens 薄切片子群 +.03", "低")])

N["emphysema"] = dict(
    tag="輕微病灶＋年齡捷徑；缺乏密度定量特徵",
    review="FP 前 30：全部是 unmentioned，年齡 47–91；1 例報告寫的是胸壁皮下氣腫（LLM 依定義正確排除，模型混淆），其餘無法判定。FN 後 30：約 25 例寫 minimal／mild emphysematous changes，3 例是孤立肺泡（bulla），2 例是 paraseptal；年齡 18–57；標籤正確。估計：標籤錯誤 0–3%，FN 都是模型錯誤，集中在輕度病灶與年輕人。",
    cause="① 輕微病灶：輕度字眼 AUROC .700、敏感度 .48；重度字眼 .919；mixed .909、paraseptal .776；dev 的 paraseptal 敏感度 .49。② 年齡：<40 歲敏感度 .14；FP 平均 63 歲、TN 41 歲；年齡配對後 .726。③ 標籤：absent 幾乎都是「雙肺正常」這類整體陰性句；年齡配對後陽性對 absent .721、對 unmentioned .725，沒有差別，所以 unmentioned 雜訊不是主因。④ 特徵：目前沒有低衰減區（LAA）的定量，而 LAA% 是肺氣腫最直接、和年齡無關的物理量。⑤ PNMS 的 AUROC 偏低（.750），dev 沒有複製（.792），不列為重點。",
    recs=[("以現有肺葉遮罩計算 LAA%-950、LAA%-910、Perc15，依肺葉與上下區各算一次，並依 kernel 校正（sharp kernel 先做 3D 平滑或 kernel 條件化），放進堆疊", "+.03–.06（mild 子型受益最多）", "很低（只需 CPU，遮罩已在 CT-rate；24k 例約數小時）"),
          ("肺尖與肋膜下局部 crop，針對 paraseptal 與 bulla", "+.01–.02", "中"),
          ("年齡平衡的硬負例挖掘", "+.00–.01；<40 歲敏感度上升", "低")])

N["hiatal_hernia"] = dict(
    tag="報告漏寫（所有陰性都是 unmentioned）＋小型滑動性疝氣",
    review="FP 前 22：全部是 unmentioned（這一類根本沒有 absent 標籤），年齡 45–84；2 例報告寫的是腹壁疝氣或腹股溝疝氣（模型混淆）。食道裂孔疝氣在胸部 CT 報告中常被省略，FP 端大多無法判定、疑似未報告。FN 後 22：多是「sliding type hiatal hernia at the lower end of the esophagus」，年齡 20–81，標籤正確；1 例是術後空腸環的疝出（依定義可爭議）。",
    cause="① 標籤：沒有明確陰性，全部陰性都是弱陰性（unmentioned 17,766）。② 小病灶：small .811、sliding .812；large .964。③ 年齡：<40 歲敏感度 .26；FP 平均 63 歲；年齡配對後 .781。④ 基底：OWL 明顯優於 RADAR（只用 OWL .820、只用 RADAR .798），E2 係數最大；食道與胃單元有效。",
    recs=[("食道裂孔區的專門量測：用食道與胃遮罩算胃食道交界相對於橫膈裂孔的高度、裂孔寬度、膈上胃體積", "+.03–.05", "中（遮罩已有，橫膈位置要另外估；CPU）"),
          ("unmentioned 陰性降權（漏報率高）", "+.005–.01", "低"),
          ("提高食道與胃單元的解析度（縱膈窗、1mm）", "+.01", "中")])

N["mosaic_attenuation_pattern"] = dict(
    tag="輕微、吸氣相影像難看出；FP 混入心臟與血管共病",
    review="FP 前 22：19 例 unmentioned、3 例整體陰性句（「aeration of both lungs is normal」），年齡 51–99，無法判定。FN 後 22：都是引句明確的 mosaic attenuation／perfusion，多為 minimal 或 mild，年齡 26–62；標籤正確。",
    cause="① 本質困難：CT-RATE 只有吸氣相，馬賽克衰減需要比較肺內密度的異質性，輕度病灶敏感度 .47。② 年齡與共病：FP 中心臟肥大是 TN 的 7.6 倍，FP 平均 66 歲。③ 單側很少（左側 23 例，AUROC .690）。④ 標籤：年齡配對後陽性對 absent .830、對 unmentioned .813，差距小。⑤ OWL 比 RADAR 好（.854 對 .848）；E1 肺窗 .850，縱膈窗 .823。",
    recs=[("肺實質密度異質性特徵：各肺葉 HU 直方圖的標準差、四分位距、區域間差異，以及分葉的低衰減與高衰減比例", "+.02–.03", "低（只需 CPU）"),
          ("與 LAA 和肺血管特徵共用（肺動脈直徑，對應慢性血栓栓塞相關的馬賽克灌注）", "+.01", "低到中")])

N["lymphadenopathy"] = dict(
    tag="覆蓋缺口（腋下、頸部、腹部沒有單元）＋10–14mm 邊界淋巴結；FP 有心衰竭共病",
    review="FP 前 22：11 例 absent（其中 5 例寫「short axis <1 cm」或「millimetric nodes」，影像上確實有淋巴結，只是未達 10mm，屬於定義邊界），7 例 unmentioned，2 例寫「stable lymph nodes」但沒寫大小。FN 後 22：腋下 6 例、鎖骨上與肺門與腹腔 5 例，縱膈短徑 12–16mm 的有 5 例；1 例自相矛盾（「9x11 mm…no enlarged」，疑標籤錯）。估計：FN 端標籤錯誤約 5%，FP 端定義邊界約 25%。",
    cause="① 覆蓋缺口：OWL 的 16 個單元沒有腋下、頸部和上腹部；腋下 AUROC .654（敏感度 .23），腹部 .813，縱膈 .894。② 尺寸：10–14mm .854、≥20mm .941。③ 共病：FP 中肋膜積液、心臟肥大、心包膜積液都是 TN 的 5 倍以上，屬於心衰竭的反應性淋巴結，或模型混淆。④ 年齡：≥75 歲 .733。⑤ 標籤：unmentioned 很少（679），其中年齡配對後陽性對 unmentioned 只有 .639，是「有提到淋巴結但沒寫大小」的灰區。",
    recs=[("新增腋下、鎖骨上、上腹部（腹腔動脈旁）單元：用 TS 的 axilla 近似（胸大肌與肩胛下區 bounding box）抽 OWL 特徵", "+.02–.03（腋下與腹部子群 +.10）", "中（要重抽部分單元特徵，GPU）"),
          ("縱膈淋巴結的軟組織 HU 帶（20–60 HU）體積與最大短徑估計（縱膈窗 blob 偵測）", "+.01–.02", "中"),
          ("unmentioned 與只寫「lymph nodes」的病例遮罩", "+.005", "極低")])

N["pericardial_effusion"] = dict(
    tag="minimal／smear 小量積液＋與心包膜增厚、肋膜積液混淆",
    review="FP 前 22：11 例明確否認（「Pericardial effusion-thickening was not observed」），3 例是心包膜增厚或結節狀心包膜（外觀相似、模型混淆），其餘 unmentioned。FN 後 22：都是 minimal、smear-like 或 3–10mm 的積液，2 例是「suspicious minimal effusion」，依 v6 規則應為 probable 或 uncertain（LLM 輕微錯誤）。估計：FN 端標籤錯誤約 10%，FP 端約 50% 是模型錯誤。",
    cause="① 小量：minimal 子型 AUROC .860、敏感度 .45；small、not_stated .92。② 共病混淆：FP 中肋膜積液是 TN 的 10 倍。③ 生理性心包液與 minimal 積液的界線本來就模糊（報告者間差異大）。④ OWL 明顯優於 RADAR（.877 對 .853），E2 係數最大。",
    recs=[("心包膜液體帶特徵：在心臟遮罩外 0–15mm 的殼層內，計算 0–30 HU 體素的厚度分布（最大厚度、體積）", "+.02–.04", "低（只需 CPU，心臟遮罩已有）"),
          ("與肋膜積液做多任務，加入「積液在心包或肋膜」的位置對比特徵", "+.01", "低"),
          ("「suspicious」與「smear-like」的標籤改為遮罩", "+.005", "極低")])

N["lung_opacity"] = dict(
    tag="小／局灶毛玻璃＋與結節、瘢痕的定義邊界；少量機器翻譯否定丟失",
    review="FP 前 22：6 例明確否認，3 例的報告寫「sequela／reticulonodular density」（v6 定義排除，屬定義邊界），1 例報告寫「appearance…in accordance with Covid-19」卻沒標為陽性（疑 LLM 漏標），其餘 unmentioned、分數 .97–.99，疑似報告措辭沒被定義收錄。FN 後 22：2 例「Active infiltration or mass lesion is observed in both lung parenchyma」，是機器翻譯丟失否定（應為陰性，標籤錯誤）；約 8 例是 nodular GGO 或 centrilobular GGO 結節（review_flags 標記，屬於結節與浸潤的定義邊界）；約 10 例是 faint、focal、small 的 GGO（真的小病灶）。估計：標籤錯誤加定義邊界約 40%。",
    cause="① 小病灶：ground_glass .813、other .799，mixed .962；單側左 .780、右 .773；只有 1 葉 .771；輕度字眼 .763。② 標籤：review_flags 標記的陽性有 1,959 例（22%），AUROC .851（未標記 .870）；全樣本中機器翻譯否定丟失的疑似例 26 例（量少，但都集中在 FN 尾端）。③ 年齡：≥75 歲 .776。④ 基底：RADAR 明顯強於 OWL（.865 對 .809）；OWL 的 E1 縱膈窗只有 .753，肺窗 .799。",
    recs=[("清理 review_flags 標記的 1,959 例陽性（用 LLM 第二次判讀，或依規則：引句只有 sequela／reticular 時改為陰性），並修正機器翻譯否定丟失的例子", "+.01–.015", "低（只要 LLM 重判約 2k 例）"),
          ("OWL 肺窗高解析度 MIL（局灶 GGO 需要 patch 層級）", "+.01–.02", "高"),
          ("肺葉 HU 直方圖特徵（-750 到 -300 HU 的毛玻璃帶比例）", "+.01", "低（只需 CPU）")])

N["consolidation"] = dict(
    tag="措辭定義邊界（infiltration 與 consolidation）＋小／局灶；少量機器翻譯否定丟失",
    review="FP 前 22：全部是 unmentioned，年齡 22–71；FP 中肺浸潤陽性占 71%（TN 只有 21%），代表影像有實質性病灶，但報告寫的是「infiltration／density increase」，沒有用 consolidation 這個字（依 v6 規則不算），屬於措辭造成的標籤雜訊。FN 後 22：6 例是「Active infiltration or mass lesion (is) detected」這類機器翻譯否定丟失，review_flags 也標記了，屬於標籤錯誤；其餘是 nodular consolidation、小局灶，以及「significant regression」的消退中病灶。估計：FN 尾端標籤錯誤約 30%。",
    cause="① 標籤：年齡配對後陽性對 absent .923、對 unmentioned .807，差距大，而且 unmentioned 中混有被寫成 infiltration 的實質化；review_flags 標記的陽性 AUROC .790（未標記 .898）。② 小病灶：單側 .844–.860、只有 1 葉 .841。③ 共病：FP 中肋膜積液是 TN 的 8 倍，小葉間隔增厚 7.9 倍。④ RADAR（.891）強於 OWL（.850）。",
    recs=[("修正機器翻譯否定丟失與 review_flags 標記的 117 例陽性；肺浸潤陽性且報告寫 pneumonic／dense infiltration、但 consolidation 為 unmentioned 的病例改成遮罩", "+.01–.02", "低"),
          ("肺葉 HU 直方圖的實質化帶（-100 到 +100 HU、去除血管後）體積", "+.01–.02", "低（只需 CPU）"),
          ("與肺浸潤做階層式多任務（實質化是肺浸潤的子集）", "+.005", "低")])

N["interlobular_septal_thickening"] = dict(
    tag="unmentioned 雜訊（年齡配對差距大）＋局灶或單側輕度病灶",
    review="FP 前 22：全部是 unmentioned，年齡 47–82，常合併肋膜積液或實質化（心衰竭圖像），疑似未報告。FN 後 22：多是局灶 crazy paving、「slight prominence in interlobular septa」；2 例的引句是「prominence in the interlobar fissures」，是葉間裂不是小葉間隔，屬 LLM 錯誤。估計：FN 端標籤錯誤約 10%。",
    cause="① 標籤：年齡配對後陽性對 absent .959、對 unmentioned .808，差距是 18 類中最大的之一，unmentioned 中有大量未報告陽性。② 單側：左 .751、右 .763，雙側 .886；輕度字眼 .789。③ 共病：FP 中肋膜積液是 TN 的 5.8 倍、實質化 5.1 倍。④ 年齡：≥75 歲 .767。⑤ RADAR 優於 OWL（.861 對 .835）；E1 縱膈窗只有 .787。",
    recs=[("unmentioned 陰性降權，或用心衰竭三聯（肋膜積液加心臟肥大加小葉間隔）做一致性的軟標籤", "+.01–.02", "低"),
          ("肋膜下 1cm 殼層的線狀高密度紋理特徵（Hessian 線狀濾波）", "+.01–.02", "中"),
          ("修正「interlobar fissure」與「septa」混淆的標籤規則", "+.002", "極低")])

N["medical_material"] = dict(
    tag="覆蓋缺口（乳房、腹部、頸部沒有單元）＋小型夾子；FP 疑似是未報告的管路",
    review="FP 前 22：全部是 unmentioned，而且分數 >.97，報告內容多是瀰漫性肺出血、腹膜癌病、新發實質化這類重症病人，很可能有中心靜脈導管、鼻胃管或氣管內管，只是報告沒寫，疑似未報告（標籤雜訊），要用金屬 HU 偵測驗證。FN 後 22：乳房植入物 6 例、腹部或頸部的手術縫線與夾子 8 例、頸椎 cage 與鎖骨或肩胛固定 4 例、異物或彈片 2 例；標籤正確，屬於覆蓋缺口。",
    cause="① 覆蓋缺口：乳房植入物 AUROC .694（敏感度 .14），夾子、縫線、釘子與網片 .794，骨科器材 .876；中心導管 .972、心臟裝置 .991。② 標籤：FP 極高信心集中在重症病人，疑似未報告。③ uncertain（切除手術）的平均分數只有 .156，遮罩是合理的。④ 年齡配對後 .891，影響不大。",
    recs=[("全身體積的金屬與高密度定量特徵：HU>2,000 的體素數與分布（依胸壁、縱膈、乳房、上腹部分區）、矽膠 HU 帶（乳房區 80–150 HU 的大塊均質區）", "+.02–.03（乳房與夾子子群 +.10 以上）", "很低（只需 CPU）"),
          ("用同樣的金屬特徵回頭稽核高信心 FP：金屬體素多、但報告沒寫的病例改成遮罩", "+.005–.01", "低")])

N["arterial_wall_calcification"] = dict(
    tag="年齡捷徑極重（年齡配對 .786）＋millimetric 小鈣化；uncertain 其實多為陽性",
    review="FP 前 22：全部是 unmentioned，年齡 67–90；6 例的報告只寫「calcific atheroma plaques in the coronary arteries」，主動脈鈣化很可能存在但沒寫（疑似未報告）。FN 後 22：全部是「millimetric／minimal calcific plaque in the aortic arch」，年齡 26–52，標籤正確；1 例「point calcification, which may belong to a small calcified lymph node」可疑。",
    cause="① 年齡捷徑：只用年齡的 AUROC 就有 .918；年齡配對後只剩 .786；≥75 歲 .734、60–74 歲 .812。模型主要學到年齡。② 小病灶：輕度字眼 AUROC .880、敏感度 .57；只寫主動脈弓分支的 .916，只寫腹主動脈的敏感度 .65。③ 標籤：uncertain（寫 atherosclerosis／plaque 但沒寫 calcific）有 1,214 例，平均分數 .629，接近陽性的 .680；它們對陰性的 AUROC 是 .940，代表多數其實是鈣化斑。④ RADAR 優於 OWL（.951 對 .926）。",
    recs=[("鈣化定量：用主動脈與大血管遮罩計算 HU≥130 的體素數、Agatston 近似分數，分弓部、降主動脈、腹主動脈", "整體 +.01–.02；年齡配對 AUROC +.05 以上", "很低（只需 CPU，遮罩已有）"),
          ("uncertain 的 1,214 例改成軟標籤 0.7，或用 HU 定量判斷後納入", "+.005–.01", "極低")])

N["coronary_artery_wall_calcification"] = dict(
    tag="年齡捷徑極重（年齡配對 .765）＋單一血管小鈣化；支架與縫線混淆",
    review="FP 前 22：5 例有冠狀動脈支架、CABG 或縫線（金屬被當成鈣化；依定義支架不算，而且有支架時報告通常不寫鈣化），其餘是 unmentioned 的高齡病人，疑似未報告。FN 後 22：多是只在 LAD 的單一或 millimetric 鈣化斑，年齡 29–59，標籤正確。",
    cause="① 年齡：只用年齡 .893；年齡配對 .765；≥75 歲 .686。② 小病灶：只寫一條血管（多為 LAD）的 AUROC .826、敏感度 .41；輕度字眼 .848。③ 標籤：uncertain 有 1,049 例，平均分數 .567，對陰性的 AUROC .920，多數其實是鈣化。④ 金屬混淆：FP 中醫療器材是 TN 的 3 倍。⑤ RADAR 優於 OWL（.932 對 .899）。",
    recs=[("冠狀動脈鈣化定量：在心臟遮罩內、排除主動脈根部與瓣膜後，計算 HU≥130 的體素數與 Agatston 近似分數，並排除 HU>2,000 的金屬", "整體 +.01–.02；年齡配對 +.05 以上", "低（只需 CPU；用 TS heartchambers 會更準）"),
          ("uncertain 改成軟標籤；有支架或 CABG 的病例遮罩", "+.005", "極低")])

N["cardiomegaly"] = dict(
    tag="高齡者心臟『正常』與否的判讀差異＋輕度擴大；整體已很好",
    review="FP 前 22：15 例明確寫「heart contour, size are normal」，年齡 60–99；其餘 unmentioned。這屬於模型錯誤加上報告者對高齡心臟大小判讀寬鬆，無法判定。FN 後 22：都是「heart size slightly increased」「cardiothoracic index slightly increased」，標籤正確。",
    cause="① 輕度：mild 的 AUROC .925、敏感度 .55，severe .998。② 年齡：≥75 歲 .860，FP 平均 69 歲。③ 共病：FP 中肋膜積液是 TN 的 5.5 倍。④ OWL 優於 RADAR（.954 對 .943）。",
    recs=[("心胸比與心臟體積：心臟遮罩的最大橫徑除以胸廓內徑，加上心臟體積除以體表面積近似（身高可用脊椎長度代替）", "+.005–.01", "很低（只需 CPU）")])

N["pleural_effusion"] = dict(
    tag="已接近上限；尾端是機器翻譯否定丟失的標籤錯誤＋minimal 積液＋與心包膜積液混淆",
    review="FP 前 22：約 8 例的報告只寫心包膜積液（模型把心包膜液體當成肋膜積液），2 例是「effusion…was not detected in the current examination」（已消退，標籤正確），其餘 unmentioned、分數 .99。FN 後 22：約 9 例是機器翻譯造成的錯誤陽性（「Significant pleural effusion, pneumothorax or no finding…were observed」「Contusion, pleural effusion or pneumothorax is observed」「Bilateral pleural effusion – no thickening was detected」），1 例寫的是心包膜前方的局部積液，約 8 例是 minimal 或葉間裂內的少量積液。估計：FN 尾端標籤錯誤約 40–45%。",
    cause="① 標籤錯誤：集中在 FN 尾端，對 AUROC 的影響是 .00x 等級，但會影響 FN 的解讀。② minimal：AUROC .968、敏感度 .69。③ 混淆：與心包膜積液混淆。",
    recs=[("修正機器翻譯否定丟失的規則：引句是「A, B or C is observed」形式、而且同一份報告沒有寫側別或量的病例，改成遮罩，或交給 LLM 重判", "+.002–.004", "極低"),
          ("肋膜腔的液體 HU 帶體積（肺遮罩外、胸壁內，0–30 HU）", "+.002", "低")])

ORDER_GLOBAL = None
