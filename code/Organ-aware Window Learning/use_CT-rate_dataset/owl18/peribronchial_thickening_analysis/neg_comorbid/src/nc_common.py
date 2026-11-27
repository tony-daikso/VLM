"""支氣管周圍增厚 unmentioned 陰性合併肺病：報告自由文字肺部發現抽取（taxonomy + NegEx-lite 否定／存疑判讀）。
Only reads report text already in work/master.pkl (official TRAIN reports; train/dev rows).  test_locked never read."""
import re
import numpy as np

NC = "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/neg_comorbid"

ORG = (r"thyroid|liver|hepat|kidney|renal|adrenal|spleen|splen|pancrea|breast|mamm|lymph|\bnodes?\b|gland|bone|vertebra|osseous|"
       r"ovar|uter|bladder|stomach|gastric|colon|bowel|thymus|thymic|esophag|soft tissue|skin|subcutan|axill|mediastin|hilar|hilum|"
       r"aort|coronary|pericard|cardiac|heart|valv|muscle|rib|sternum|costal|chest wall|abdom|perirenal|retroperit|gallbladder|gall bladder|cholecyst|portal|mesenter|fatty plane|hcc|prostat|testi|scrot|brain|neck")
LUNGW = r"lung|lobe|lobar|pulmon|parenchym|lingul|subpleur|segment|apex|apic|fissur|bronch|alveol|pleur|hemithora|basal|interstit"

# (key, 中文, English, group, regex, organ-filter)
TAX = [
    # ---------- 氣道 / airway
    ("emph_any", "肺氣腫（任何）", "emphysema, any", "氣道", r"emphysem", False),
    ("emph_centri", "小葉中心型肺氣腫", "centrilobular/centriacinar emphysema", "氣道",
     r"centr\w{0,3}.?(?:lobular|acinar)[^.;]{0,60}emphysem|emphysem[^.;]{0,40}centr\w{0,3}.?(?:lobular|acinar)", False),
    ("emph_parasep", "間隔旁型肺氣腫", "paraseptal emphysema", "氣道",
     r"para.?septal|subpleural (?:emphysem|bulla|bleb)|emphysem[^.;]{0,30}subpleural", False),
    ("emph_panlob", "全小葉型肺氣腫", "panlobular emphysema", "氣道", r"pan.?(?:lobular|acinar)", False),
    ("emph_bulla", "肺大泡／氣泡", "bulla/bleb", "氣道", r"\bbull(?:a|ae|ous)\b|\bblebs?\b", False),
    ("emph_mild", "肺氣腫（輕微 minimal/mild）", "emphysema, minimal/mild", "氣道",
     r"(?:minimal|mild|slight|minor|early|few|focal|faint)\w*\s+(?:\w+\s+){0,3}emphysem", False),
    ("emph_sev", "肺氣腫（中重度／瀰漫）", "emphysema, moderate-severe/diffuse", "氣道",
     r"(?:moderate|severe|marked|diffuse|widespread|advanced|significant|prominent|extensive|intense|evident|common|pronounced)\w*\s+(?:\w+\s+){0,3}emphysem"
     r"|emphysem\w*[^.;,]{0,20}(?:severe|marked|diffuse|widespread|advanced|extensive)", False),
    ("copd", "COPD／慢性支氣管炎字眼", "COPD / chronic bronchitis", "氣道", r"\bcopd\b|chronic obstructive|chronic bronchit", False),
    ("asthma", "氣喘字眼", "asthma", "氣道", r"asthma|reactive airway", False),
    ("small_airway", "小氣道疾病字眼", "small airway disease", "氣道", r"small airway", False),
    ("bronchiolitis", "細支氣管炎", "bronchiolitis", "氣道", r"bronchiolit", False),
    ("tib", "樹芽徵象", "tree-in-bud", "氣道", r"tree.?in.?bud|budding.?tree|tree.?bud|tree.?like|tree.?branch|\bbudding\b|\bbud\b", False),
    ("centrilob_nod", "小葉中心結節", "centrilobular nodules", "氣道",
     r"centr\w{0,3}.?(?:lobular|acinar)[^.;]{0,40}nodul|nodul[^.;]{0,40}centr\w{0,3}.?(?:lobular|acinar)", False),
    ("bx_any", "支氣管擴張（任何）", "bronchiectasis, any", "氣道",
     r"bronchiect|bronchiectat|bronch\w*[^.;]{0,20}ectasi|ectasi\w*[^.;]{0,30}bronch|bronchial dilat|dilat\w* (?:of )?(?:the )?bronch|dilated bronch|bronch\w* (?:were |are |is )?dilated", False),
    ("bx_traction", "牽拉性支氣管擴張", "traction bronchiectasis", "氣道", r"\btraction", False),
    ("bx_cyl", "圓柱狀支氣管擴張", "cylindrical bronchiectasis", "氣道", r"cylindric\w*[^.;]{0,20}bronch|tubular bronch", False),
    ("bx_cystic", "囊狀／曲張型支氣管擴張", "cystic/varicose bronchiectasis", "氣道", r"(?:cystic|varicose|saccular)[^.;]{0,20}bronch", False),
    ("mosaic", "馬賽克衰減", "mosaic attenuation", "氣道", r"mosaic", False),
    ("air_trap", "空氣滯留／過度充氣", "air trapping / hyperinflation", "氣道",
     r"air.?trap|hyperaerat|hyper.?inflat|hyperlucen|over.?aerat|hyperexpan|increased aeration", False),
    ("mucus_plug", "黏液栓", "mucus plugging / mucoid impaction", "氣道",
     r"mucus plug|mucous plug|mucoid plug|mucoid impact|mucus impact|mucous impact|bronchocele|plugging|impacted", False),
    ("secretion", "氣管／支氣管內分泌物", "tracheobronchial secretions", "氣道",
     r"secretion|debris|\bmucus\b(?! plug)|\bmucous\b(?! plug)|mucoid(?! (?:plug|impact))", False),
    ("aw_wall_kw", "支氣管壁增厚字眼（陰性中＝疑漏標）", "bronchial wall thickening wording", "氣道",
     r"bronch\w* wall\w*[^.;]{0,25}thick|thick\w*[^.;]{0,25}bronch\w* wall|wall thick\w*[^.;]{0,30}bronch|peribronch\w* thick|cuffing|peribronchovascular\w* (?:interstit\w* )?thick|thickened bronch|thickening of (?:the )?bronch", False),
    ("peri_infilt", "支氣管周圍浸潤／實質化", "peribronchial infiltration/consolidation", "氣道",
     r"(?:peribronch|peribronchovascular|bronchovascular)\w*[^.;]{0,40}(?:infiltrat|densit|opacit|consolid|ground.glass|reticul)"
     r"|(?:infiltrat|densit|opacit|consolid|ground.glass)\w*[^.;]{0,40}peribronch", False),
    ("bv_prom", "支氣管血管紋路增加", "prominent bronchovascular markings", "氣道",
     r"(?:bronchovascular|bronchial|pulmonary vascular|lung vascular|parenchymal vascular) (?:structures?|markings?|bundles?|traces?)[^.;]{0,30}(?:prominen|increas|accentuat|thick|dens)"
     r"|(?:prominen|increas|accentuat)\w*[^.;]{0,30}bronchovascular (?:structures?|markings?|bundles?|traces?)", False),
    ("aw_narrow", "支氣管狹窄／阻塞／管內病灶", "bronchial narrowing/obstruction/endobronchial lesion", "氣道",
     r"(?:bronch\w*|lumen|airway)[^.;]{0,30}(?:narrow|stenos|obstruct|occlu|obliterat)|endobronch|(?:narrow|stenos|obstruct|occlu)\w*[^.;]{0,25}bronch", False),
    # ---------- 肺泡／感染
    ("ggo", "毛玻璃密度", "ground-glass opacity", "肺泡／感染", r"ground.?glass|frosted", False),
    ("consol", "實質化", "consolidation", "肺泡／感染", r"consolid", False),
    ("air_bronchogram", "空氣支氣管徵象", "air bronchogram", "肺泡／感染", r"air.?bronchogr", False),
    ("pneu_infilt", "肺炎性浸潤／浸潤", "pneumonic infiltration / infiltrate", "肺泡／感染", r"pneumonic|infiltrat", True),
    ("bronchopneu", "支氣管肺炎", "bronchopneumonia", "肺泡／感染", r"broncho.?pneumon", False),
    ("pneumonia", "肺炎（任何）", "pneumonia, any", "肺泡／感染", r"pneumon(?!ectomy)|pneumonitis|pneumonic", False),
    ("covid_viral", "COVID／病毒性肺炎型態", "COVID-19 / viral pneumonia pattern", "肺泡／感染", r"(?<!post)(?<!post-)(?<!post )(?:covid|coivd)|coronavir|corona virus|\bcorona\b|viral|sars|cov.?2|pandemic", False),
    ("post_covid", "COVID 後遺症字眼", "post-COVID sequelae", "肺泡／感染", r"post.?(?:covid|coivd)", False),
    ("atypical", "非典型肺炎字眼", "atypical pneumonia", "肺泡／感染", r"atypical", False),
    ("crazy", "鋪路石徵象", "crazy paving", "肺泡／感染", r"crazy|paving", False),
    ("halo", "暈徵／反暈徵", "halo / reversed halo", "肺泡／感染", r"\bhalo\b|atoll", False),
    ("organizing", "機化性肺炎型態", "organizing pneumonia pattern", "肺泡／感染", r"organi[sz]", False),
    ("infect", "感染／發炎字眼", "infection / inflammation wording", "肺泡／感染", r"infect|inflamm", True),
    ("aspiration", "吸入", "aspiration", "肺泡／感染", r"aspirat", False),
    ("tb", "結核／特異性感染", "tuberculosis / specific infection", "肺泡／感染", r"tubercul|\btb\b|specific (?:infect|process|inflam)|mycobact|koch", False),
    ("fungal", "黴菌感染", "fungal infection", "肺泡／感染", r"fung|aspergill", False),
    ("density_ns", "非特異密度增加／opacity", "nonspecific density increase / opacity", "肺泡／感染",
     r"densit\w* increas|increas\w* (?:in )?(?:the )?densit|opacit|density areas?|dense areas?|increased attenuation", True),
    # ---------- 間質
    ("edema", "肺水腫／間質水腫", "pulmonary / interstitial edema, congestion", "間質", r"o?edema|congesti|fluid overload|cephali[sz]|redistribut|kerley", True),
    ("septal", "小葉間隔增厚", "interlobular septal thickening", "間質",
     r"(?:interlobular|septal|septa|septum)[^.;]{0,25}thick|thick\w*[^.;]{0,25}(?:interlobular|septal|septa\b)", False),
    ("reticular", "網狀密度（不含網狀結節）", "reticular opacity / reticulation", "間質", r"reticul(?!o.?nodul)", False),
    ("reticulonod", "網狀結節密度", "reticulonodular opacity", "間質", r"reticulo.?nodul", False),
    ("honeycomb", "蜂巢化", "honeycombing", "間質", r"honeycomb|honey.comb", False),
    ("ild", "間質性肺病／肺纖維化", "ILD / pulmonary fibrosis", "間質",
     r"interstitial (?:signs?|markings?|lung|pneumon|fibros|disease|involvement|pattern|change|thicken|densit|opacit|prominen)|pulmonary fibros|lung fibros"
     r"|\buip\b|\bnsip\b|\bild\b|\bipf\b|fibrosing|fibrotic interstitial|(?<!fibro)fibrosis", False),
    ("subpl_line", "胸膜下線／弧線", "subpleural (curvi)linear lines", "間質", r"subpleural[^.;]{0,15}(?:curvi)?linear|curvilinear", False),
    ("distortion", "結構扭曲", "architectural distortion", "間質", r"(?:structural|architectural|parenchymal|architecture) distortion|distortion of (?:the )?(?:parenchym|architect|lung|structur)|distort\w* (?:the )?(?:parenchym|architect)", False),
    ("volume_loss", "容積減少", "volume loss", "間質", r"volume (?:loss|reduc|decreas)|loss of volume|reduc\w* (?:in )?volume", False),
    ("fib_seq", "後遺症字眼（sequela）", "sequelae wording", "間質", r"sequel", "near"),
    ("fib_band", "纖維帶／纖維性密度", "fibrotic band / fibrous strand / scar", "間質",
     r"fibrotic (?:band|densit|change|strand|streak|line|trace|area|scar|appear|lesion|opacit)|fibrous|(?:parenchymal|fibrotic|linear) band|band.?like|"
     r"\bscar|strand|streak|fibrotic", False),
    ("apical_cap", "肺尖肋膜肺實質後遺症（apical cap）", "apical pleuroparenchymal sequelae (apical cap)", "間質",
     r"(?:apex|apic|apices)\w*\s+(?:\w+\s+){0,2}(?:sequel|pleuroparenchym|fibro|thicken)|(?:sequel|pleuroparenchym|fibro)[^.;,]{0,50}(?:apex|apic|apices)", False),
    # ---------- 肺塌陷
    ("atel_any", "肺塌陷（任何）", "atelectasis, any", "肺塌陷", r"atelect|collaps", True),
    ("atel_linear", "線狀／盤狀肺塌陷", "linear/plate/discoid atelectasis", "肺塌陷",
     r"(?:linear|plate|discoid|band|strip|lamellar)\w*[^.;]{0,25}atelect|atelect\w*[^.;]{0,20}(?:linear|band|plate)", False),
    ("atel_subseg", "亞節段肺塌陷", "subsegmental atelectasis", "肺塌陷", r"sub.?segment\w*[^.;]{0,20}atelect|atelect\w*[^.;]{0,30}sub.?segment", False),
    ("atel_compress", "壓迫性／被動性肺塌陷", "compressive/passive atelectasis", "肺塌陷",
     r"(?:compress|passive|relaxation|dependent)\w*[^.;]{0,25}atelect|atelect\w*[^.;]{0,40}(?:compress|passive|relaxation)"
     r"|atelect\w*[^.;]{0,40}(?:secondary to|due to|adjacent to|accompanying|associated with|caused by|neighbou?ring) (?:the )?(?:\w+ )?(?:pleural )?effusion", False),
    ("atel_lobar", "節段／葉性肺塌陷", "segmental/lobar collapse", "肺塌陷",
     r"(?:lobar|total|complete|massive)\s+(?:\w+\s+){0,2}(?:atelect|collaps)|collapse of|(?<!sub)(?<!sub-)segmental atelect|lobe (?:is |was )?collaps", False),
    ("fibroatel", "纖維性肺塌陷", "fibroatelectasis", "肺塌陷", r"fibro.?atelect", False),
    ("hypovent", "低通氣／重力依賴性密度", "hypoventilation / dependent density", "肺塌陷",
     r"hypoventil|hypoaerat|poor(?:ly)? aerat|dependent (?:densit|opacit|area|region|part|portion|zone|atelect|change)|gravit", False),
    # ---------- 結節／腫塊
    ("nod_any", "肺結節（任何）", "lung nodule, any", "結節／腫塊", r"(?<!reticulo)(?<!reticulo-)nodul(?!ar[- ](?:\w+[- ])?(?:consol|ground|densit|opacit|infiltrat|patch|area|appear))", True),
    ("nod_micro", "毫米級／非特異微結節", "millimetric / nonspecific micronodules", "結節／腫塊",
     r"(?:millimetric|millimet|micro.?nodul|tiny|nonspecific|non-specific|small)\w*\s+(?:\w+\s+){0,4}nodul", True),
    ("nod_calc", "鈣化結節／肉芽腫", "calcified nodule / granuloma", "結節／腫塊",
     r"calci\w*\s+(?:\w+\s+){0,3}nodul|nodul\w*[^.;]{0,30}calcif|granulom|calcific (?:focus|foci|densit)", True),
    ("nod_subsolid", "毛玻璃／部分實質結節", "ground-glass / part-solid nodule", "結節／腫塊",
     r"nodular ground|ground.?glass\w*[^.;]{0,10}nodul|sub.?solid|part.?solid|semi.?solid", False),
    ("mass", "腫塊／惡性疑慮", "mass / suspected malignancy", "結節／腫塊", r"\bmass|lung ca\b|\bca\b[^.;]{0,15}lung|tumou?r|malign|neoplas|carcinom|cancer|lymphangit", "strict"),
    ("metast", "轉移", "metastasis", "結節／腫塊", r"metasta", "strict"),
    ("cavity", "空洞", "cavitation", "結節／腫塊", r"(?<!thoracic )(?<!abdominal )(?<!pleural )(?<!oral )(?<!nasal )cavit(?!y of)", "strict"),
    ("lung_cyst", "肺囊腫", "lung cyst / pneumatocele", "結節／腫塊", r"\bcysts?\b|cystic (?:lesion|area|change|space)|pneumatocel", "strict"),
    # ---------- 肋膜
    ("pl_eff", "肋膜積液", "pleural effusion", "肋膜", r"pleural[^.;]{0,15}effusion|(?<!pericardial )effusion[^.;]{0,30}(?:pleura|hemithora)|(?:bilateral|right|left|right-sided|left-sided)(?: \w+){0,2} effusion|hydrothora", True),
    ("pl_thick", "肋膜增厚", "pleural thickening", "肋膜", r"pleura\w*[^.;]{0,20}thick|thick\w*[^.;]{0,35}pleura", False),
    ("pl_plaque", "肋膜斑塊／鈣化", "pleural plaque / calcification", "肋膜", r"pleura\w*[^.;]{0,20}(?:plaque|calcif)|(?:plaque|calcif)\w*[^.;]{0,20}pleura", False),
    ("ptx", "氣胸", "pneumothorax", "肋膜", r"pneumothora", False),
    # ---------- 血管
    ("ph", "肺高壓徵象（肺動脈擴大）", "pulmonary hypertension / PA enlargement", "血管",
     r"pulmonary (?:arter\w*|trunk|truncus|conus)[^.;]{0,60}(?:dilat|enlarg|widen|wide\b|increas|aneurys|prominen)|pulmonary hypertens"
     r"|(?:dilat|enlarg|widen|increas)\w*[^.;]{0,30}pulmonary (?:arter|trunk)", False),
    ("pe", "肺栓塞", "pulmonary embolism", "血管", r"(?:pulmonary|thrombo|septic)[ -]?embol|embolic|embolism|filling defect", "strict"),
    # ---------- 其他
    ("surgery", "肺部手術後", "post lung surgery", "其他", r"lobectom|pneumonectom|segmentectom|wedge resect|thoracotom|(?:lung|lobe|pulmonar|parenchym)\w*[^.;]{0,30}(?:resect|operat|surg)|(?:resect|operat|surg)\w*[^.;]{0,30}(?:lung|lobe)|operated lung", "strict"),
    ("radiation", "放射治療後", "post radiation", "其他", r"radiation|radiotherap|actinic", False),
]
KEYS = [t[0] for t in TAX]
ZHN = {t[0]: t[1] for t in TAX}; ENN = {t[0]: t[2] for t in TAX}; GRP = {t[0]: t[3] for t in TAX}
RX = {t[0]: re.compile(t[4]) for t in TAX}; ORGF = {t[0]: t[5] for t in TAX}

# ---------------- negation (NegEx-lite) ----------------
SUBS = [  # (pattern, replacement) applied before cue detection
    (r"(?:can ?not|could not|can't|couldn't|not)\s+be\s+(?:completely |definitively |clearly |entirely )?(?:excluded|ruled out)", " hedgex "),
    (r"(?:should|must|needs? to|to)\s+be\s+(?:excluded|ruled out)", " hedgex "),
    (r"no (?:significant |marked |obvious |remarkable |apparent |prominent )?(?:change|difference|progression|regression|increase|decrease|growth)s?", " stablex "),
    (r"(?:did|does|do|has|have) not (?:significantly |show any |show )?(?:change|progress|regress|increase|decrease|grow|differ)\w*|not (?:significantly )?changed", " stablex "),
    (r"not (?:exceed\w*|more than|larger than|greater than|bigger than)", " upto "),
    (r"not (?:\w+ )?(?:specific|characteristic|typical|suggestive|consistent|compatible|in the style \w+ \w+ \w+|in the style) (?:for|of|with|in)", " nox "),
    (r"(?:is |are |was |were )?not (?:specific|characteristic|typical|pathognomonic)", " nonspecific "),
    (r"(?:absent|not (?:present|observed|seen|detected|visuali[sz]ed)) (?:in|on) (?:the )?(?:patient'?s )?(?:previous|prior|old|former)", " newx "),
    (r"(?:active infiltration or )?mass lesion with distinguishable borders|active infiltration or mass lesion was detected", " templx "),
    (r"(?:mediastin\w*|structures?|it|they|this|these)\s+(?:can ?not|could not)\s+be\s+(?:evaluated|characteri[sz]ed|assessed|distinguished)", " limitx "),
]
SUBS = [(re.compile(a), b) for a, b in SUBS]
PRE = re.compile(r"\b(?:no|nox|without|absence of|negative for|free of|neither|nor|rather than|instead of)\b")
POST = re.compile(r"\b(?:(?:is|are|was|were|has been|have been|be)\s+)?not\s+(?:\w+\s+)?(?:observed|seen|detected|present|evident|identified|found|noted|"
                  r"visuali[sz]ed|apparent|encountered|determined|monitored|demonstrated|shown|considered|recorded|distinguished|monitorized)\b"
                  r"|\b(?:absent|disappeared|resolved|no longer|ruled out|excluded)\b|(?:complete|total|completely|totally|almost complete)\w*\s+(?:regress|resol|disappear)\w*")
CLAUSE = re.compile(r"\b(?:normal|natural|unremarkable|within normal limits|not)\b")
HARD = re.compile(r"\b(?:but|however|although|though|except|apart from|other than|whereas|while|yet|there (?:is|are|was|were))\b|[;:()?]")
VERB = re.compile(r"\b(?:is|are|was|were|observed|seen|detected|noted|present|identified|has|have|had|shows?|showed|reveals?|evaluated)\b")
HEDGE = re.compile(r"\?|hedgex|suspic|suspect|possib|probab|likely|may\b|might|could|question|rule out|r/o|cannot|\bvs\b|versus|differential|in terms of|in the etiology|considered|should be evaluated|evaluated for|recommended")
DDX_PRE = re.compile(r"such as|other (?:\w+ ){0,2}(?:pneumonias|diseases|processes|causes|agents)")   # list items follow the cue
DDX_POST = re.compile(r"similar appearance|may cause|cause a similar")                                       # list items precede the cue


def split_sent(t):
    return [s.strip() for s in re.split(r"(?<=[.;?!:])\s+|\n+", str(t).lower()) if s.strip()]


def norm(s):
    for p, r in SUBS:
        s = p.sub(r, s)
    return s


def neg_spans(s):
    """list of (a,b) char spans in s that are negated."""
    sp = []
    hard = [m.start() for m in HARD.finditer(s)] + [len(s)]
    hard_b = [m.end() for m in HARD.finditer(s)]
    commas = [m.start() for m in re.finditer(",", s)]
    for m in PRE.finditer(s):
        end = min(h for h in hard if h > m.end()) if any(h > m.end() for h in hard) else len(s)
        # stop at the first comma after which ... if the clause before the comma already has a verb (complete clause)
        for c in commas:
            if m.end() < c < end and VERB.search(s[m.end():c]):
                end = c; break
        sp.append((m.start(), end))
    for m in POST.finditer(s):
        st = max([h for h in hard_b if h <= m.start()] + [0])
        cs = [c for c in commas if st <= c < m.start()]
        b = m.start()
        # walk back across commas while preceding segment is short and verbless (lists)
        start = st
        for c in reversed(cs):
            seg_after = s[c + 1:b]
            start = c + 1
            prev_c = max([x for x in cs if x < c] + [st - 1])
            seg_before = s[prev_c + 1:c]
            if len(seg_before.split()) <= 4 and not VERB.search(seg_before):
                b = c; start = prev_c + 1
                continue
            break
        if not cs:
            start = st
        sp.append((start, m.end()))
    for m in CLAUSE.finditer(s):
        if POST.match(s, m.start()):
            continue
        a = max([h for h in hard_b if h <= m.start()] + [c + 1 for c in commas if c < m.start()] + [0])
        b = min([h for h in hard if h >= m.end()] + [c for c in commas if c >= m.end()] + [len(s)])
        sp.append((a, b))
    return sp


STRONG = r"lung|pulmon|lingul|subpleur|bronch|pleur|hemithora|alveol|interstit|fissur"


def lung_ok(s, a, b, mode=True):
    """organ filter.  True/strict: if another organ is named in the sentence, a strong lung word must also be in the sentence, and
    if the organ word lies within ±40 chars a strong lung word must lie there too ('lobe'/'segment' alone are not enough: thyroid/liver lobes).
    strict additionally needs a lung word within ±80 chars.  near: only reject when an organ / lymph-node word is within ±30 chars."""
    near = s[max(0, a - 40): b + 40]
    if mode == "near":
        return not re.search(ORG, s[max(0, a - 30): b + 30])
    if re.search(ORG, s):
        if not re.search(STRONG, s):
            return False
        if re.search(ORG, near) and not re.search(STRONG, near):
            return False
    if mode == "strict":
        return bool(re.search(LUNGW, s[max(0, a - 80): b + 80]))
    return True


def clause_of(s, a, b):
    hs = [m.end() for m in HARD.finditer(s) if m.end() <= a]
    he = [m.start() for m in HARD.finditer(s) if m.start() >= b]
    st = max(hs + [0]); en = min(he + [len(s)])
    # keep '?' attached to the clause it closes
    if en < len(s) and s[en] == "?":
        en += 1
    return s[st:en]


def extract(text, keys=KEYS):
    """returns dict key -> list of (sentence, status); status: pos=asserted, hedge=asserted with doubt (?/suspicious/cannot be excluded),
    ddx=only named in a differential list (not counted), neg=negated, org=term refers to another organ (not counted)"""
    out = {}
    for s0 in split_sent(text):
        s = norm(s0)
        sp = None
        for k in keys:
            ms = list(RX[k].finditer(s))
            if not ms:
                continue
            if sp is None:
                sp = neg_spans(s)
            st = "neg"; rank = {"neg": 0, "org": 0, "ddx": 1, "hedge": 2, "pos": 3}
            for m in ms:
                if ORGF[k] and not lung_ok(s, m.start(), m.end(), ORGF[k]):
                    st = "org" if st == "neg" else st
                    continue
                if any(a <= m.start() < b or a <= m.end() - 1 < b for a, b in sp):
                    continue
                cl = clause_of(s, m.start(), m.end())
                c0 = s.find(cl); rel = m.start() - c0
                ddx = any(d.start() <= rel for d in DDX_PRE.finditer(cl)) or any(d.start() >= rel for d in DDX_POST.finditer(cl))
                new = "ddx" if ddx else ("hedge" if HEDGE.search(cl) else "pos")
                if rank[new] > rank[st]:
                    st = new
                if st == "pos":
                    break
            out.setdefault(k, []).append((s0, st))
    return out


NEG_OLD = re.compile(r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b", re.I)


def extract_old(text, keys=KEYS):
    """kw_sent rule (sentence dropped if any NEG word) for comparison."""
    out = set()
    for s in re.split(r"(?<=[.;])\s+", str(text)):
        s = s.lower()
        if NEG_OLD.search(s):
            continue
        for k in keys:
            if RX[k].search(s):
                out.add(k)
    return out
