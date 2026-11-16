"""Text-only detector and decision rule for machine-translation lost negations in CT-RATE reports
(v6.1 label cleaning, problem 1).

The reports were machine-translated from Turkish; the translation sometimes drops the negative ending
(-madi / -medi), so a routine template denial reads as a positive finding:
  "Aktif infiltrasyon veya kitle lezyonu saptanmadi" -> "Active infiltration or mass lesion was detected".
A candidate is a clause with NO negation word that has the shape of one of these templates. The rule below then
decides, from the report text alone, whether the clause is a lost denial ("lost_denial") or a real finding ("real").
Only lost denials go to Qwen, which is told to read them as denials and to judge the finding from the whole report.

Decision rules (all on the report text):
  T1 infiltration_or_mass ("active infiltration or mass lesion", "mass or infiltrative lesion", "nodular or
     infiltrative lesion", "mass-nodule-infiltration"): always a lost denial; the template is never used for a
     real finding.
  T2 effusion templates ("pericardial-pleural effusion or increased thickness", "effusion-thickening",
     "contusion, pleural effusion or pneumothorax", "pleural or pericardial effusion", "pericardial and pleural
     effusion"): a lost denial when the clause has no amount / size word or number, no left / right side, no hedge
     or "appearance" word and no comparison word, AND the effusion type (pleural / pericardial) is not affirmed in
     any other sentence or in the impression; or, with the same clause conditions, when another sentence denies
     the same effusion type (contradiction).
  T3 pathological_lymph_node ("lymph nodes in/of pathological size and appearance were observed in <regions>"):
     a lost denial when the clause has no number / measurement, no "largest", no count and no describing word
     (conglomerate, necrotic, metastatic, enlarged, increasing, lymphadenopathies), AND the impression does not
     affirm lymph nodes; also when the clause says "millimetric", or when the impression only mentions lymph
     nodes in a negated sentence (e.g. "lymph nodes that are not pathological in size").
"""
import re

NEG = re.compile(r"\b(no|not|non|nor|neither|without|none|absent|free of|negative|normal|natural|unremarkable|"
                 r"cannot|could not|can not|undetected|unobserved)\b|n't", re.I)

T_INF = re.compile(r"infiltrat\w*\s*(,|or|/)\s*(a\s+)?(mass|nodul)|(mass|nodul)\w*\s*(,|or|/)\s*(an?\s+)?infiltrat|"
                   r"mass[\s-]+nodul\w*[\s-]+infiltrat", re.I)  # not "infiltrative mass" (a real finding)
T_EFF = re.compile(r"(pleural )?effusion,? or pneumothorax|contusion,? (pleural )?effusion|"
                   r"pneumothorax,? or (pleural )?effusion|"
                   r"pericardial[\s,-]+(and[\s-]+|or[\s-]+)?pleural|pleural[\s,-]+(and[\s-]+|or[\s-]+)?pericardial|"
                   r"effusion[\s-]*(or|and|-)[\s-]*(increased |an increase in )?(thick|wall)", re.I)
T_LAP = re.compile(r"lymph nodes? (of|in|at|with) (a )?patholog\w* (size|dimension|appearance|configuration)|"
                   r"patholog\w*[\s-]+(sized?|enlarged|dimension\w*) lymph|"
                   r"lymphadenopath\w* (of|in) patholog", re.I)
VERB = re.compile(r"\b(is|are|was|were|be|been|has been|have been)\s+(\w+\s+)?(detected|observed|seen|noted|"
                  r"monitored|identified|found|present|visualized|determined|encountered)\b|\b(detected|observed)\b",
                  re.I)
CLAUSE = re.compile(r";|,\s*(?:and|but|while|whereas)\s+|\s+(?:and|but)\s+(?=(?:there|a|an|the|no)\s)", re.I)

EFF_DETAIL = re.compile(r"\d|minimal|mild|small|slight|smear|thin|trace|moderate|large|massive|marked|significant|"
                        r"prominent|loculat|encapsul|free fluid|\bleft\b|\bright\b|appearance|compatible|consistent|"
                        r"suggest|favou?r|likely|suspicious|\bmay\b|thought|evaluat|previous|compar|regress|progress|"
                        r"decreas|\bnew\b|newly|persist|stable|still|again|just occurred|clearly", re.I)
LAP_DETAIL = re.compile(r"\d|\bmm\b|\bcm\b|largest|short axis|conglomer|necro|metasta|enlarg|increas|lymphadenopath|"
                        r"several|multiple|\bfew\b|numerous|number|one or two|fusiform|previous|compar|stable|"
                        r"progress|regress", re.I)
LYMPH = re.compile(r"lymph nod|lymphadenopath|\blap\b", re.I)          # not "lymphoma"
NEG_SIMPLE = re.compile(r"\b(no|not|without|neither|nor)\b|normal limits", re.I)  # "non-Hodgkin" is not a denial


def sentences(report):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+", report) if s.strip()]


def clauses(sentence):
    return [c for c in CLAUSE.split(sentence) if c and c.strip()]


def _impression(report):
    i = report.upper().rfind("IMPRESSION")
    return report[i + len("IMPRESSION"):] if i >= 0 else ""


def _other(report, sent):
    return [s for s in sentences(report) if s != sent]


def _eff_type_words(text):
    t = text.lower()
    return [f for f, w in (("pleural_effusion", "pleural"), ("pericardial_effusion", "pericard")) if w in t]


def _eff_mentions(sents, f):
    """(affirmed, denied): does any sentence affirm / deny the effusion type f?"""
    w = "pleural" if f == "pleural_effusion" else "pericard"
    aff = den = False
    for s in sents:
        sl = s.lower()
        if "effusion" not in sl and "fluid" not in sl:
            continue
        if w not in sl and not (f == "pleural_effusion" and "hemithora" in sl):
            continue
        if NEG.search(sl):
            den = True
        else:
            aff = True
    return aff, den


def candidates(report):
    """[(finding, template, sentence, decision)] for every sentence holding an un-negated template clause.
    decision is "lost_denial" or "real"."""
    out = []
    imp_sents = sentences(_impression(report))
    for s in sentences(report):
        for cl in clauses(s):
            if NEG.search(cl) or not VERB.search(cl):
                continue
            others = _other(report, s)
            if T_INF.search(cl):
                for f in ("lung_opacity", "consolidation", "lung_nodule"):
                    out.append((f, "infiltration_or_mass", s, "lost_denial"))
            if T_EFF.search(cl) or re.search(r"(pleural|pericardial) effusion", cl, re.I) and \
                    re.search(r"effusion[\s-]+thicken", cl, re.I):
                for f in _eff_type_words(cl):
                    aff, den = _eff_mentions(others, f)
                    ok = not EFF_DETAIL.search(cl) and (not aff or den)
                    out.append((f, "effusion_template", s, "lost_denial" if ok else "real"))
            if T_LAP.search(cl):
                imp_aff = any(LYMPH.search(x) and not NEG_SIMPLE.search(x) for x in imp_sents if x != s)
                imp_neg_only = any(LYMPH.search(x) and NEG_SIMPLE.search(x) for x in imp_sents if x != s) \
                    and not imp_aff
                ok = ("millimetric" in cl.lower()) or imp_neg_only or (not LAP_DETAIL.search(cl) and not imp_aff)
                out.append(("lymphadenopathy", "pathological_lymph_node", s, "lost_denial" if ok else "real"))
    seen, res = set(), []
    for x in out:
        if (x[0], x[2]) not in seen:
            seen.add((x[0], x[2]))
            res.append(x)
    return res
