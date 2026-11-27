"""pbt3 rules: report-based 3-class label for CT-RATE peribronchial_thickening (支氣管周圍增厚).
2 = 確定, 1 = 可能, 0 = 陰性.  Labels come from the report only (v6 LLM status/quotes + regexes over report text);
no image / detector input.  Applies to train and dev; test_locked is never read.

Definitions (v1, 2026-11-18):
  確定 (2): v6 present AND the v6 quote really writes thickening/cuffing  (THICKQ, as pt_analyze.py `thickq`).
            flags: mild  = quote has a mild word (MILD, as pt_build.py `mild`);
                   clear = thickq & sev != mild-only & (diffuse word | >=2 lobes | severe word | cuffing)  (pt_analyze.py `clear`).
  可能 (1): a) v6 present but quote does not write thickening (pos_loc_only / pos_caliber / pos_other)
            b) v6 status uncertain (v6_uncertain)
            c) v6 unmentioned AND any L1 high-relation reason (see REASONS_L1)
            L2 additionally: unmentioned & emphysema label = 1 (L2_emphysema)
  陰性 (0): everything else (absent blanket-normal, absent explicit denial, other unmentioned).
            6 'absent' cases whose quote is only 'trachea / main bronchi normal/open' (TRACHEA_ONLY) are re-typed unmentioned.
Sentence-level negation: a keyword counts only in a sentence (split on . ;) with no NEG cue, after BENIGN phrases are removed.
"""
import re

# ---------------- positives: quote type (pt_analyze.py) ----------------
THICKQ = r"thick|cuff"          # v3: "wall" dropped (5 train positives = wall irregularity / dilatation, not thickening -> 可能)
DILQ = r"calib|ectas|ectat|enlarg|diamet|dilat|widen"
LOCQ = r"peribron|perbron|peribon|bronchovasc"
MILD = r"\b(minimal|mild|mildly|slight|slightly|minor|few|tiny|subtle|focal|minimally|limited|borderline|faint|small)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|severe|marked|markedly|significant|prominent|advanced|widespread|evident|obvious|increased)\b"
DIFFUSE = r"\b(?:diffuse|diffusely|widespread|both lungs|bilateral|both|throughout|generali[sz]ed)\b"
CUFF = r"cuff"
SPEC = r"bronch|wall|cuff"          # absent quote is an explicit denial if it mentions these (pt_build.py)
# absent 'explicit denials' that are only central-airway template sentences -> re-typed unmentioned
TRACHEA_ONLY = r"trache|main bronch|air passage|bronchial distribution"
TRACHEA_EXCL = r"thick|wall|peribronch|cuff"

# ---------------- sentence negation ----------------
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"   # pt_build.py kw_sent
# phrases removed before the NEG test (they do not deny the finding)
BENIGN = (r"does not (?:prevent|cause|obstruct|narrow|completely obstruct)\w*|cannot be (?:ruled out|excluded|differentiated|distinguished)"
          r"|could not be (?:ruled out|excluded|differentiated|distinguished)|not (?:be )?(?:ruled out|excluded)")


def sentences(txt):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", str(txt)) if s.strip()]


def negated(s):
    return re.search(NEG, re.sub(BENIGN, " ", s, flags=re.I), re.I) is not None


def hit_sents(txt, pat, post=None):
    """non-negated sentences matching pat (optional post(sentence)->bool filter)."""
    out = []
    for s in sentences(txt):
        if re.search(pat, s, re.I) and not negated(s) and (post is None or post(s)):
            out.append(s)
    return out


# ---------------- L1 high-relation reasons (unmentioned negatives) ----------------
# tree-in-bud / centrilobular(centriacinar) nodules.  v1 FIX vs pt_build.py c_tib: 'centrilobular/centriacinar' followed by
# emphysema (321 of 1,195 unmentioned c_tib hits) is emphysema, not small-airway disease -> such spans are removed first.
TIB = r"tree.in.bud|budding.tree|tree-like|\bbud\b|budding|centri?.?acinar|centrilobular"
# v3 FIX: v1 span regex missed 'centrilobular paraseptal minimal emphysematous' / 'paraseptal centrilobular diffuse emphysematous'.
# A centri* hit is dropped when 'emphysem' follows within 60 chars with no nodule/density word in between.
CENTRI = r"centri?.?acinar|centrilobular|centri.lobular|centracinar"
NODW = r"nodul|densit|opacit|ground|glass|infiltr|bud|tree|micronod|consolid"


def centri_is_emph(s, m):
    nxt = s[m.end():m.end() + 60]
    e = re.search(r"emphysem", nxt, re.I)
    return e is not None and not re.search(NODW, nxt[:e.start()], re.I)


def tib_post(s):
    if re.search(r"tree.in.bud|budding.tree|tree-like|\bbud\b|budding", s, re.I):
        return True
    return any(not centri_is_emph(s, m) for m in re.finditer(CENTRI, s, re.I))


SAD = r"(?:small|distal|minor|peripheral|small-)\s*airways?\b"            # small-airway disease differential wording
BRONCHITIS = r"bronchitis|bronchiolitis|bronchial (?:disease|pathology|inflam)|(?<!small )(?<!distal )(?<!minor )airway disease|reactive airway"
PERI_INFILT = (r"(?:peribronch|peribronchovascular|bronchovascular)\w*[^.;]{0,40}(?:infiltrat|densit|opacit|consolid|ground.glass|reticul)"
               r"|(?:infiltrat|densit|opacit|consolid|ground.glass)\w*[^.;]{0,40}peribronch")       # pt_build.py c_peri_infilt
MUCUS = (r"mucus plug|mucous plug|mucoid plug|mucus impaction|mucoid impaction|mucous impaction|impacted mucus|plugging"
         r"|(?:mucus|mucous|mucoid|secretion)\w*[^.;]{0,60}(?:bronch|airway)"
         r"|(?:bronch|airway)\w*[^.;]{0,60}(?:mucus|mucous|mucoid|secretion)")


NONAIRWAY = r"esophag|oesophag|stomach|gastric|gall|biliar|bladder|kidney|ureter|bowel|colon|sinus"
MASSW = r"\bmass\b|tumou?r|neoplas|malignan"      # v3: intraluminal lesion that may be tumour -> not counted


def mucus_post(s):
    # tracheal-only secretion is not a bronchial finding; other organs / possible tumour excluded (v3)
    if re.search(NONAIRWAY, s, re.I) or re.search(MASSW, s, re.I):
        return False
    return not (re.search(r"trache", s, re.I) and not re.search(r"bronch|airway", s, re.I))


# neg_wording sentence classes counted as 'implicit possible thickening' (airway_sentences_classified.csv cls prefix)
IMPLICIT_CLS_PREFIX = "可能增厚"
# v3: drop implicit sentences that are air bronchograms / compression / mass / narrowing (audit: 2 of 4 were these)
IMPLICIT_EXCL = r"bronchogram|compress|\bmass\b|tumou?r|narrow|obstruct|lesion|ectasi|ectatic|calibr"

REASONS_L1 = ["bronchiectasis", "tib_centrilobular", "bronchitis", "mosaic_or_sad", "peri_infilt", "mucus",
              "implicit_wording", "edema_pattern"]
REASONS_POS = ["pos_loc_only", "pos_caliber", "pos_other"]
REASON_UNC = "v6_uncertain"
REASON_L2 = "L2_emphysema"

# ---------------- L3 (added v2, coordinator request 11-18) ----------------
# 可能 for unmentioned negatives = any '高'-tier finding of the neg_comorbid report-text inventory
# (neg_comorbid/tables/nc_main_table.csv 關聯分層 == 高) + centrilobular nodules (adj. OR 2.97, direct mechanism).
# Flags = neg_comorbid/work/nc_flags.pkl f_<key> (1 = asserted or hedged; negated / differential-only / other-organ not counted;
# extraction + negation in neg_comorbid/src/nc_common.py).  Snapshot copied to labels/nc_flags_L3_snapshot.csv.gz.
# NOT in L3: mosaic, interlobular septal thickening, emphysema.  a) / b) (positives without thickening wording, uncertain) as L1.
L3_KEYS = ["peri_infilt", "bronchiolitis", "bx_any", "bx_cyl", "bx_cystic", "bronchopneu", "mucus_plug", "air_trap", "secretion",
           "tib", "bv_prom", "copd", "centrilob_nod"]

# v3: sentence-level filters applied on neg_comorbid/work/nc_hits.pkl for these L3 keys (status pos/hedge, as nc f_ flags)
L3_HIT_FILTER = {
    "secretion": lambda s: mucus_post(s),       # audit: esophageal / tracheal-only secretions counted by inventory
    "mucus_plug": lambda s: mucus_post(s) and not re.search(r"impacted stone|calcul|polyp", s, re.I),
    "air_trap": lambda s: not re.search(r"emphysem|bull", s, re.I),   # 'increased aeration and emphysema' = emphysema (excluded from L3)
}
