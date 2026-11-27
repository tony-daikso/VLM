"""bx_pbt_grade rules: report-text graded labels for CT-RATE 支氣管擴張 (bronchiectasis, bx) and
支氣管周圍增厚 (peribronchial_thickening, pbt).  Report text only (Findings_EN + Impressions_EN), train/dev only.

Grades (both findings):  確定 / 可能 / 陰性-明確否認 / 陰性-沒提到 / 不確定
Mention level (one keyword hit inside one sentence):
  neg    negation scope test (clause, sentence-lead and trailing negation), benign phrases removed first
         (pbt3/rules.py NEG cue list + BENIGN list, extended for the CT-RATE translation templates)
  hedge  possible / suspicious / cannot be excluded / '?' / may / likely / probable / questionable / versus / equivocal
  mild   minimal / mild / slight / minor / subtle / faint / borderline ... inside the same conjunct (scope ends at ' and ' / ',')
  strong bx: cystic / varicose / saccular / mucus plug or impaction / marked / severe / extensive / widespread / significant
         pbt: marked / severe / extensive / significant / prominent thickening is NOT used (prominent = 可能 per user list)
Report level: see grade_* below.
"""
import re

# ------------------------------------------------------------------ sentence / clause handling
SENT_SPLIT = re.compile(r"(?<=[.;?])\s+|\s{2,}|\n|:\s+(?=[A-Z])")


def sentences(txt):
    return [s.strip() for s in SENT_SPLIT.split(str(txt)) if s and s.strip()]


# phrases that contain a negation word but do not deny the finding -> replaced by a neutral token
BENIGN = re.compile(
    r"no (?:significant |apparent |obvious |remarkable )?(?:difference|change|progression|regression|new (?:finding|lesion)s?)\w*"
    r"|(?:did|does|do) not (?:show|differ|change|prevent|cause|obstruct|narrow)\w*(?: any)?(?: significant)?(?: difference| change)?"
    r"|not (?:typical|specific|common|characteristic)\w*|nonspecific|non-specific"
    r"|(?:was|were|is|are)? ?not (?:observed|detected|seen|present|noted|found|described) (?:in|on) (?:the |his |her |a )?(?:previous|prior|old|former|earlier)\w*(?: (?:examination|exam|study|ct|imaging|scan))?"
    r"|which (?:was|were) not (?:observed|detected|seen|present)[^,.;]{0,40}previous\w*"
    r"|no (?:finding|sign|evidence|signs|findings)s? (?:in favou?r of|of|compatible with|consistent with|suggestive of) (?:active |pneumonic |viral |covid[- ]?\d*\s?)?(?:pneumoni\w*|infiltrat\w*|infection|covid\w*|mass\w*|malignan\w*)(?![\w ]{0,25}(?:\bor\b|\band\b|,|-|/))"
    r"|no (?:active |pneumonic )?(?:infiltrat\w*|pneumoni\w*|consolidat\w*|mass\w*)(?: lesion)?(?![\w ]{0,25}(?:\bor\b|\band\b|,|-|/))"
    r"|than normal"
    r"|complete (?:resorption|resolution|regression) (?:was|is) not\w*"
    r"|not (?:be )?(?:clearly )?(?:differentiated|distinguished) (?:from|with)",
    re.I)
HEDGE_PHR = re.compile(
    r"cannot be (?:ruled out|excluded|differentiated|distinguished)|could not be (?:ruled out|excluded)|can ?not be excluded"
    r"|not (?:be )?(?:ruled out|excluded)|to be ruled out|rule out|r/o", re.I)
NEG = re.compile(r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural|none|no longer|resolved|disappeared)\b", re.I)
LEAD_NEG = re.compile(r"^(?:(?:apart from (?:this|these)|in addition|also|again|otherwise|furthermore)[, ]+)?(?:there (?:is|are|was|were) )?(?:no|without)\b", re.I)
TRAIL_NEG = re.compile(r"\b(?:was|were|is|are|could|can|has|have)?\s*(?:not|n't) (?:been )?(?:detected|observed|seen|distinguished|found|identified|noted|present|visualized|monitored|selected)\b", re.I)
POS_VERB = re.compile(r"\b(observed|detected|seen|present|noted|noteworthy|evident|remarkable|are|is) \b", re.I)
CONTRAST = re.compile(r"\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\bwhereas\b|\bwhile\b|\band there\b|\band also\b|\bwith the exception\b|\bapart from\b", re.I)
CLAUSE_BOUND = re.compile(r"[,;:()]|\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\bwhereas\b|\bwhile\b|\band there\b|\band also\b|\bwith the exception\b", re.I)
CONJ_BOUND = re.compile(r"[,;:(]|\band\b|\bor\b|\bwith\b|\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\bwhich\b|\baccompan\w*", re.I)

HEDGE = re.compile(r"\b(possible|possibly|suspicious|suspicion|suspected|suspect|questionable|equivocal|doubtful|may|might|likely|probable|probably|"
                   r"suggest\w*|versus|vs|presumed|presumably|indeterminate|query|evaluated for|in terms of|differential|thought to)\b|\?|HEDGETOKEN", re.I)
MILD = re.compile(r"\b(minimal|minimally|mild|mildly|slight|slightly|minor|subtle|faint|faintly|borderline|small|little|light|millimetric|"
                  r"limited|trace|discrete|insignificant|thin)\b", re.I)


def _prep(s):
    s = HEDGE_PHR.sub(" HEDGETOKEN ", s)
    return BENIGN.sub(" BENIGN ", s)


def _span(s, p, bound):
    """segment of s around position p delimited by regex bound."""
    st = 0
    for m in bound.finditer(s, 0, p):
        st = m.end()
    m = bound.search(s, p)
    en = m.start() if m else len(s)
    return st, en


def negated(s, p, q):
    """s = prepared sentence (lower), [p, q) = keyword span."""
    cs, ce = _span(s, p, CLAUSE_BOUND)
    clause = s[cs:ce]
    if NEG.search(clause):
        return True
    # sentence-lead negation ("no mass, infiltration or bronchiectasis was detected"): no contrast marker before the keyword
    lead = LEAD_NEG.search(s)
    if lead and not CONTRAST.search(s, lead.end(), p) and not re.search(r"\b(observed|detected|seen|present|noted)\b[^,]*,", s[lead.end():p]):
        return True
    # trailing negation over a list ("bronchiectasis, consolidation and effusion were not detected")
    t = TRAIL_NEG.search(s, q)
    if t and not CONTRAST.search(s, q, t.start()) and not re.search(r"\b(observed|detected|seen|present|noted|noteworthy)\b", s[q:t.start()]):
        return True
    return False


def near_miss(s, p, q):
    """a sentence-lead or trailing negation exists but the scope test blocked it (contrast marker / positive verb between)."""
    lead = LEAD_NEG.search(s)
    if lead and lead.end() <= p:
        return True
    t = TRAIL_NEG.search(s, q)
    return t is not None


def clause(s, p):
    cs, ce = _span(s, p, CLAUSE_BOUND)
    return s[cs:ce]


def hedged(s, p, q):
    cs, ce = _span(s, p, CLAUSE_BOUND)
    if HEDGE.search(s[cs:ce]):
        return True
    # '?' right after the keyword's conjunct (e.g. "bronchiectasis? bronchocele?")
    return bool(re.match(r"[^.;]{0,25}\?", s[q:]))


def conjunct(s, p, q):
    st, _ = _span(s, p, CONJ_BOUND)
    m = CONJ_BOUND.search(s, q)
    en = m.start() if m else len(s)
    return s[st:en]


# ------------------------------------------------------------------ bronchiectasis terms
BX_WORD = re.compile(r"\b(?:bronch\w*ect\w*|bornch\w*ect\w*|bronchiol\w*ectas\w*|bronshiect\w*|bronchiecta\w*|bronchiectas\w*|bronch\w*(?:ict|et)a[sz]\w*)", re.I)
ECTASIA = re.compile(r"(?<!atel)(?<!atl)(?<!cali)(?<!pyel)(?<!pelvicalyceal )\bec[s]?tas(?:ia|is|ic)\b|\bectatic\b|\bectastic\b", re.I)
DILAT = re.compile(r"\b(?:dilat\w*|bronchodilat\w*|(?:increase\w*|prominen\w*) in (?:the )?(?:\w+ ){0,2}calib\w*|calib\w* (?:increase|prominen)\w*|enlarg\w*|widen\w*|expan\w*|increase\w* in (?:the )?(?:calib\w*|diameter|lumen)|calib\w* increase\w*)", re.I)
BRONCHUS = re.compile(r"(?<!peri)(?<!endo)\bbronch(?:i|us|ial|ioles?|iolar|ials|ial structures?|ial tree)\b(?!.{0,3}(?:vascular|pneumon|genic|gram|ocele|scop|alveol|ial arter|ial vess))", re.I)
NONBRONCH = re.compile(r"aort\w*|arter\w*|pelvi\w*|calyc\w*|calic\w*|renal|kidney|ureter\w*|vein|venous|ven(?:a|ae)\b|duct\w*|esophag\w*|oesophag\w*|"
                       r"bil(?:e|iary)|choledoch\w*|cardiac|ventric\w*|atri(?:um|al)|lymph\w*|node\w*|pulmonary truncus|trunk|vessel\w*|vascular|"
                       r"trachea\w*|main bronch\w*", re.I)
SIGNET = re.compile(r"signet[- ]ring", re.I)
BX_MUCUS = re.compile(r"mucus plug\w*|mucous plug\w*|mucoid plug\w*|mucoid impaction|mucus impaction|mucous impaction|impacted mucus|plugging|"
                      r"glove[- ]finger|finger[- ]in[- ]glove|hand[- ]in[- ]glove|secretion\w*|air[- ]fluid level", re.I)
BX_STRONG = re.compile(r"\b(cystic|cyst-like|cystic-like|varicose|saccular|marked|markedly|severe|extensive|widespread|significant|significantly|"
                       r"advanced|massive|pronounced|thick-walled|destroyed|destructive)\b", re.I)
MORPH = {"cylindrical": re.compile(r"cylindric\w*|tubul\w*", re.I),
         "varicose": re.compile(r"varicose|varicoid|varoc\w*|fusiform", re.I),
         "cystic": re.compile(r"cystic|cyst-like|saccular", re.I)}
TRACTION_EXPL = re.compile(r"traction\w*|tractional|paracicatri\w*|pericicatri\w*|cicatri\w*|para\w{0,4}c\w{0,3}tri\w*", re.I)
FIB_CTX = re.compile(r"fibros\w*|fibrotic|honeycomb\w*|structural distortion|architectural distortion|distortion|volume loss|reticul\w*|"
                     r"sequela\w*|fibroatelecta\w*|uip|nsip|interstitial (?:lung )?disease|scar\w*", re.I)


def bx_mentions(sent):
    """yield (kind, start, end) of bronchiectasis keyword hits in a lower-cased sentence."""
    out = []
    for m in BX_WORD.finditer(sent):
        out.append(("bx_word", m.start(), m.end()))
    for m in SIGNET.finditer(sent):
        out.append(("signet", m.start(), m.end()))
    for m in ECTASIA.finditer(sent):
        if any(a <= m.start() < b for _, a, b in out):
            continue
        w0, w1 = max(0, m.start() - 70), min(len(sent), m.end() + 140)
        win = sent[w0:w1]
        b = BRONCHUS.search(win)
        if not b:
            # 'diffuse mild ectasia in the center of both lungs' / 'mild ectatic changes in the left lung lingula' (no bronchus word)
            if (re.search(r"\blungs?\b|lingul|\blobes?\b|peribronch", sent[max(0, m.start() - 40):m.end() + 60], re.I)
                    and not NONBRONCH.search(sent[max(0, m.start() - 50):m.end() + 70])
                    and not re.search(r"ascending|descending|thoracic|abdominal|kidney|renal", sent[m.start():m.end() + 70], re.I)):
                out.append(("ectasia", m.start(), m.end()))
            continue
        # the organ named closest to the ectasia word decides (aorta / kidney ... vs bronchus)
        nb = NONBRONCH.search(sent[max(0, m.start() - 35):m.end() + 35])
        dist_b = min(abs((w0 + b.start()) - m.start()), abs((w0 + b.end()) - m.end()))
        if nb:
            nb_abs = max(0, m.start() - 35) + nb.start()
            if abs(nb_abs - m.start()) < dist_b:
                continue
        out.append(("ectasia", m.start(), m.end()))
    for m in DILAT.finditer(sent):
        if any(a <= m.start() < b for _, a, b in out):
            continue
        w = sent[max(0, m.start() - 45):m.end() + 90]
        if not BRONCHUS.search(w):
            continue
        if re.search(r"lymph|node|\blap\b|vascular|vessel|arter|vein|venous|pulmonary trunk|trachea|main bronch|heart|cardiac|atri|ventric|"
                     r"esophag|aort|airway (?:lumen|calib)", w, re.I):
            continue
        out.append(("dilat", m.start(), m.end()))
    return out


# ------------------------------------------------------------------ peribronchial thickening terms
W = r"[\w-]+"
PERIB = r"(?:(?:per|pr)[a-z]{0,10}ch(?:i|o)?al)"                            # peribronchial + translation typos (peribrochial, pribronchial ...)
PERIBV = r"(?:(?!perivascular)per[a-z]{2,7}ovascular|bronchovascular)"     # peribronchovascular + typos
BRW = (r"(?:bronch\w* walls?|walls? of (?:the )?(?:" + W + r" ){0,3}bronch\w*|bronch\w* structures?|bronch\w* sheaths?|bronchial tree"
       r"|bronchial branch\w*|(?:segment[\w-]*|subsegment[\w-]*|lobar|main|the) bronch(?:i|us)\b)")
THK = r"(?:thick(?!est)\w*|cuff\w*)"
WN = r"(?!and\b|or\b|with\b)[\w-]+"                                          # gap word that is not a list conjunction
PBT_PAT = re.compile(
    PERIB + r"(?: " + WN + r"){0,4}? " + THK                                 # peribronchial (diffuse mild increase in) thickening
    + r"|" + THK + r"(?: " + W + r"){0,7}? " + PERIB + r"(?: sheath\w*| area\w*| wall\w*)?"   # thickening (... of the) peribronchial (sheath)
    + r"|(?:" + PERIB + r"|" + PERIBV + r") sheath(?:s|ing)\b|cuffing"      # peribronchial sheathing = cuffing
    + r"|" + PERIBV + r"(?: " + W + r"){0,6}? " + THK                       # peribronchovascular (axial interstitial) thickening
    + r"|" + THK + r"(?: " + W + r"){0,7}? " + PERIBV + r"(?: sheath\w*| interstiti\w*)?"
    + r"|" + BRW + r"(?: " + WN + r"){0,5}? " + THK                          # bronchial walls (of both lungs are) thickened
    + r"|" + THK + r"(?: " + W + r"){0,7}? " + BRW                          # thickening (and luminal narrowing of the segmental) bronchial walls
    + r"|walls?(?: " + W + r"){0,2}? thick\w*(?: " + W + r"){0,6}? (?:bronch(?:i|us|ial|iectat\w*)\b|small airway\w*|airway\w*)"   # wall thickness increases in segmental bronchi
    + r"|thick-walled(?: " + W + r"){0,2} bronch\w*|thickened walls?|thickened bronch\w*|bronchial thickening\w*|wall thickness"
    + r"|bronch\w* (?:wall )?thickness|mucosal thick\w*(?: " + W + r"){0,4} bronch\w*"
    + r"|" + THK + r" (?:" + W + r" ){0,3}(?:around|vicinity of|surrounding)(?: " + W + r"){0,5} bronch(?:i|us)\b", re.I)
BVT = r"(?:" + PERIBV + r" (?:structures?|signs?|tree|markings?|interstitium|sheaths?|bundles?)|bronchial walls?|" + PERIB + r" sheaths?)"
PBT_PROM = re.compile(r"(?<!more )(?:prominen(?!tly)\w*|increase\w*|accentuat\w*)(?: " + W + r"){0,3} (?:central |the )?" + BVT
                      + r"|" + BVT + r"(?: " + W + r"){0,4} (?:prominen(?!tly)\w*|evident|accentuat\w*)", re.I)
PREV = re.compile(r"\b(?:previous|prior|former|earlier|old) (?:\w+ ){0,2}(?:examination|exam|study|ct|imaging|scan)s?\b|\bpreviously\b", re.I)
CURRENT = re.compile(r"\b(?:current|present|this|today|still|again|also|persist\w*|stable|unchanged|continu\w*|BENIGN|ha(?:ve|s) increased|increased in|new\w*|progress\w*|develop\w*)\b", re.I)
REGRESS = re.compile(r"\bregress\w*|\bdecreas\w*|\bdisappear\w*", re.I)
PBT_EXCL = re.compile(r"lymph|node|\blap\b|infiltrat|ground[- ]glass|consolidat|opacit|densit|nodul|mass|tumou?r|budding|tree|"
                      r"esophag|pleura|gall|bladder|bowel|colon|stomach|gastric|aort", re.I)
PBT_STRONG = re.compile(r"\b(marked|markedly|severe|extensive|widespread|significant|significantly|advanced|pronounced|diffuse|diffusely)\b", re.I)


def _pbt_excluded(sent, m):
    span = sent[m.start():m.end()]
    if re.search(r"lymph|node|infiltrat|ground|consolidat|densit|opacit|pleura|fissur|esophag|gall|bladder|bowel|colon|stomach|"
                 r"gastric|aort|tumou?r|\bmass|lesion|soft tissue|nodul|budd", span, re.I):
        return True
    if re.fullmatch(r"thickened walls?|wall thickness", span, re.I) and (
            not re.search(r"bronch(?!ovascular)|airway", sent, re.I)
            or re.search(r"aort|arter|cardi|ventric|esophag|gall|bladder|bowel|colon|stomach|gastric|pleura|cyst|cavit|abscess", sent, re.I)):
        return True
    # 'septal thickening(s) in the peribronchovascular area' = septal, not peribronchial
    if re.match(THK, span, re.I) and re.search(r"sept\w*\s+$", sent[max(0, m.start() - 25):m.start()], re.I):
        return True
    if re.search(r"septa\w* thick", span, re.I) and not re.search(r"sheath|wall|cuff|axial|interstiti|peribronchial thick", span, re.I):
        return True
    if re.match(r"\s*(?:localiz|distribut|locat)", sent[m.end():m.end() + 20], re.I):
        return True
    # thickening that belongs to another structure: '... and focal thickening of the pleura', 'nodular thickening on the wall'
    if re.match(r"\s*(?:of|in|on) (?:the )?(?:\w+ )?(?:pleura|septa|fissur|interlobular|interlobar|esoph|gall|cyst|cavit)", sent[m.end():m.end() + 30], re.I):
        return True
    if re.search(r"(?:nodular|cavit\w*|soft tissue|pleural|septal|irregular|tumou?ral)\s+$", sent[max(0, m.start() - 20):m.start()], re.I):
        return True
    return False


def pbt_mentions(sent):
    out = []
    pos = 0
    while True:
        m = PBT_PAT.search(sent, pos)
        if not m:
            break
        if (m.start() > 0 and sent[m.start() - 1].isalnum()) or _pbt_excluded(sent, m):   # excluded long match must not swallow an overlapping real mention
            pos = m.start() + 1
            continue
        pos = m.end()
        out.append(("thick", m.start(), m.end()))
    if not out:
        th = re.search(r"\b" + THK, sent, re.I)
        tg = re.search(r"(?:" + PERIB + r"|" + PERIBV + r") (?:sheath|interstiti)\w*|bronch\w* walls?\b", sent, re.I)
        if th and tg and not re.search(r"pleura\w* thick|lymph|node|soft tissue|lesion|mass|tumou?r|consolid|ground|densit|infiltrat|extend|along|through", sent, re.I):
            a0, b0 = min(th.start(), tg.start()), max(th.end(), tg.end())
            out.append(("thick", a0, b0))
    for m in PBT_PROM.finditer(sent):
        if any(a <= m.start() < b or a < m.end() <= b for _, a, b in out):
            continue
        if re.search(r"densit|ground|nodul|consolid|infiltrat|budd", sent[m.start():m.end()], re.I) or re.search(r"\bhil(?:um|ar|us|i)\b", sent, re.I):
            continue
        out.append(("prominent", m.start(), m.end()))
    return out


# ------------------------------------------------------------------ blanket normal lung statements (v6 prompt list)
BLANKET = re.compile(
    r"\b(?:aeration|ventilation)\b(?: of)?(?: the)?(?: both| bilateral)?(?: lungs?)?(?: parenchyma)?(?: \w+){0,2} (?:is|was|are|were|appears?) (?:normal|natural)"
    r"|\b(?:both|bilateral) lungs?(?: parenchyma)? (?:aeration |ventilation )?(?:is|are|was|were|appear) (?:normal|natural)"
    r"|\blung parenchyma(?:l)? (?:aeration )?(?:is|was|appears?) (?:normal|natural)|\bparenchymal aeration is (?:normal|natural)"
    r"|\blungs? (?:are|is) (?:normal|natural|clear)\b", re.I)
BLANKET_BAD = re.compile(r"except|\bbut\b|however|other than|decreas|increas|reduc|limited", re.I)
RESOLVED = re.compile(r"(?:not|no longer) (?:be )?(?:detected|observed|seen|present|visualized|selected)\w* (?:in|on|at) (?:the )?(?:current|present|this|today|last|recent|control)\w*|\bno longer\b|(?<!almost )(?<!nearly )completely (?:resolved|regressed|disappeared)|\bdisappeared\b|\bresolved\b", re.I)


# ------------------------------------------------------------------ v2 (2026-11-25, user review)
# explicit current-exam wording: a positive mention counts as 'this exam' when a report also says the finding regressed / vanished
CURRENT_EXPL = re.compile(r"\b(?:current|present|this|today'?s?) (?:examination|exam|study|ct|imaging|scan)\b|\bstill\b|\bpersist\w*|\bstable\b|"
                          r"\bunchanged\b|\bnew(?:ly)?\b|\bagain\b|\bcontinu\w*|BENIGN", re.I)
CAUSE_CUE = re.compile(r"thought to|suggest\w*|in terms of|evaluated for|in favou?r of|"
                       r"may (?=be (?:compatible|consistent|related|due|secondary)|belong|develop)|likely (?=due|related|secondary)", re.I)
FINDING_CUE = re.compile(r"suspect\w*|suspicious|suspicion|possibl\w*|probabl\w*|questionable|equivocal|doubtful|versus|\bvs\b|query|"
                         r"indeterminate|presum\w*|HEDGETOKEN|\?", re.I)


def hedge_is_cause(s, p, q):
    """True when the hedge word in a hedged mention qualifies the CAUSE / interpretation, not the finding itself.
    a) finding stated first, then an interpretation cue ('... thickenings suggest an infective process',
       '... it was thought to be secondary to small airway involvement', 'peribronchial sheathing (small airway disease?)');
    b) 'thought to be related to radiotherapy accompanied by traction bronchiectasis' (etiology clause, finding after 'accompanied by').
    Checked by hand on all 19 hedged train/dev positives of v1 (README)."""
    cs, ce = _span(s, p, CLAUSE_BOUND)
    before, after = s[cs:p], s[q:ce]
    if HEDGE.search(before):
        return bool(re.search(r"(?:thought to be|may be|likely|probably|possibly) (?:related|due|secondary|attributed) to [^,;]*?"
                              r"(?:accompanied by|together with|along with)\s+(?:[\w-]+\s+){0,3}$", before, re.I))
    qm = re.match(r"[^.;]{0,25}\?", s[q:])
    if qm and "(" not in s[q:q + qm.end()]:
        return False                                   # 'bronchiectasis?'
    ha = HEDGE.search(after)
    if ha is None:
        return bool(qm)                                # only a parenthetical '(small airway disease?)'
    if FINDING_CUE.fullmatch(ha.group(0)):
        return False
    return bool(CAUSE_CUE.match(after, ha.start()))

# a finite verb / observation word: a positive sentence that has none is a bare restatement (typically an impression item)
OBS = re.compile(r"\b(?:observed|seen|detected|present|noted|noteworthy|evident|visible|remarkable|is|are|was|were|has|have|show\w*|"
                 r"develop\w*|continu\w*|persist\w*|draws?|attract\w*)\b", re.I)
NOT_PREV_ONLY = re.compile(r"according to (?:the |his |her )?previous|compared (?:to|with) (?:the |his |her )?previous|than (?:in )?(?:the |his |her )?previous|"
                           r"more prominent|progress\w*|ha(?:ve|s) increased|increased compared", re.I)
