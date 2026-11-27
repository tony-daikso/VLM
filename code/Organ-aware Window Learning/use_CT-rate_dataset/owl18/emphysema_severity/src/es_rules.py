"""肺氣腫 severity rules (report-derived only; no image features).
Parses the v6 LLM emphysema quote(s) and assigns 嚴重 / 輕微 / 未寫程度 with scope-aware matching:
severity words count only when they modify an emphysema anchor (emphysema/emphysematous incl. typos, bulla/bleb,
emphysematous aeration increase, density decrease consistent with emphysema).
Two word classes:
  intensity words  (mild/minimal/... vs moderate/marked/severe/advanced/significant/prominent/intense ...)
  extent words     (focal/local/occasional/few/small/millimetric/in places vs diffuse/extensive/widespread/common/generalized ...)
Primary rule A : intensity decides; if no intensity word, extent decides.        ("diffuse mild" -> 輕微, ambiguous)
Variant B      : intensity only; extent words ignored (diffuse-only and focal-only -> 未寫程度).
Variant C      : severe-extent ignored, mild-extent kept (diffuse-only -> 未寫程度, focal-only -> 輕微).
"""
import re

# ---------------- vocabulary (lower-case tokens after hyphen split)
MILD_I = {"minimal", "minimally", "mild", "mildly", "slight", "slightly", "minor", "subtle", "early", "faint", "trace",
          "minimum", "milimal", "minial", "minimial", "mininal", "minmal", "mimimal", "minimall", "mınımal", "mıld"}
SEV_I = {"moderate", "moderately", "marked", "markedly", "severe", "severely", "advanced", "significant", "significantly",
         "prominent", "prominently", "pronounced", "intense", "considerable", "considerably", "dense",
         "serious", "heavy", "moderete", "sever", "severs"}
MILD_E = {"focal", "local", "locally", "localized", "localised", "occasional", "occasionally", "few", "small", "tiny",
          "millimetric", "millimeter", "limited", "isolated", "sparse", "scattered", "minute"}
SEV_E = {"diffuse", "diffusely", "extensive", "extensively", "widespread", "widely", "wide", "common", "generalized",
         "generalised", "massive", "giant", "large", "numerous", "panlobar", "general"}
# words that turn the following severity word into a distribution phrase ("more prominent in the upper lobes")
DISTRIB = {"more", "most", "especially", "particularly", "predominantly", "predominant", "mainly"}
NEGW = {"no", "not", "without", "neither", "nor", "absence"}
TYPEW = {"paraseptal", "centriacinar", "centrilobular", "centracinar", "panlobular", "panacinar", "centrolobular",
         "centrelobular", "centralobular", "centriobular", "paracinar", "centracinary", "subpleural", "bullous",
         "lobular", "central", "acinar", "pan", "centri", "septal", "para", "senriacinar", "centrsiacinar", "sentracinar",
         "paracetal", "preseptal", "paraspetal", "parsseptal", "centraacinar", "centiracinar", "centricinar", "centreacinar",
         "synthracinar", "centresiner", "cetricacinar", "paracepotal", "parasinar", "centriacineral", "centrinodular",
         "pancinar", "panobular", "snetrilobular", "centriolebular", "paracicatricial", "cicatricial", "parserptal",
         "paracentral", "bilateral", "apical", "peripheral", "thin", "walled", "nodular", "emphysematous", "type"}
FILLER = {"a", "an", "the", "amount", "of", "in", "increase", "increased", "increases", "decrease", "decreased",
          "decreases", "reduction", "reductions", "density", "densities", "attenuation", "aeration", "areas", "area",
          "changes", "change", "appearance", "appearances", "findings", "finding", "signs", "sign", "formation",
          "formations", "non", "specific", "nonspecific", "parenchymal", "degree", "level", "extent", "form",
          "pattern", "involvement", "bilaterally", "pulmonary", "lung", "hypodense", "hypoattenuating", "lucent",
          "lucency", "hyperlucent", "grade", "scale", "large-scale"}
CONNECT = {"and", "or", "to", "-", "/", ","}
FWD_COPULA = {"is", "are", "was", "were", "appear", "appears", "appearing", "seem", "seems", "which", "that", "of",
              "being", "changes", "change", "appearance", "appearances", "areas", "findings", "formations", "-", ",",
              "considered", "rather", "quite", "very", "relatively"}
ANCHOR = re.compile(r"^(\w*(emph|amph|amys|amdis|amgys|emfiz|emphyz|mphys|ysemat|isemat)\w*|bull\w*|bula|bulae|bleb\w*|blep\w*|aeration|hyperaer\w*|"
                    r"hyperinfl\w*|copd|panlobular|panacinar|parasinar)$")
HIST = re.compile(r"previous|compared|prior (stud|exam|ct)|progress|regress|stable|unchanged|no (significant )?(difference|change)|"
                  r"(emphysem\w*|changes|emphysema) (has |have )?(increased|decreased|progressed)|increased compared|in the past")
TYPO_ANCHOR = re.compile(r"amph|amys|amdis|amgys|emphysea|emphyset|emfiz|emphysemato\b|bula\b|blep|\bbull\b")

TYPE_RX = {
    "panlobular": r"pan-? ?lobul|panacinar|pan-? ?acinar|pancinar|panobular",
    "bullous": r"bull(a|ae|ous)?\b|bulla|bleb|blep|\bbula",
    "centrilobular": r"cent\w*(lobul|acin|asin|siner|nodul)|centracin|sentracin|senriacin|centrsiacin|synthracin|cetricacin|"
                     r"snetrilobul|centriolebul|centri ?acinar|central lobular",
    "paraseptal": r"para-?septal|parasept|paracetal|preseptal|paraspetal|parsseptal|paracepotal|parserptal|paracinar|parasinar|"
                  r"distal acinar",
}


def tokens(clause):
    c = clause.lower().replace("’", "'")
    c = re.sub(r"(?<=[a-z])-(?=[a-z])", " - ", c)
    return re.findall(r"[a-zıöüçşğ]+|\d+(?:[.,]\d+)?|[,/\-]", c)


def classify(w):
    if w in MILD_I: return "mild_i"
    if w in SEV_I: return "sev_i"
    if w in MILD_E: return "mild_e"
    if w in SEV_E: return "sev_e"
    return None


def is_anchor(w):
    return bool(ANCHOR.match(w))


def scan_clause(cl):
    """returns list of (word, class, direction, anchor) hits + notes set"""
    T = tokens(cl)
    hits, notes = [], set()
    anchors = [i for i, w in enumerate(T) if is_anchor(w)]
    # "density decrease / decrease in density ... consistent|compatible with emphysema": treat density/decrease as anchors
    if anchors and re.search(r"(consistent|compatib\w*) with\b.{0,30}(emph|copd)", cl.lower()):
        anchors += [i for i, w in enumerate(T) if w in {"density", "densities", "attenuation", "decrease", "reduction",
                                                         "aeration", "hyperaeration"}]
    anchors = sorted(set(anchors))
    used = set()
    for a in anchors:
        bulla_anchor = bool(re.match(r"bull|bula|bleb|blep", T[a]))
        # ---- backward
        j, steps = a - 1, 0
        while j >= 0 and steps < 9:
            w = T[j]; steps += 1
            c = classify(w)
            if c:
                prev = T[j - 1] if j > 0 else ""
                prev2 = T[j - 2] if j > 1 else ""
                if prev in DISTRIB:
                    notes.add("distribution_phrase"); j -= 2; continue
                if prev in NEGW or prev2 in NEGW:
                    notes.add("negated_severity"); j -= 1; continue
                nxt = T[j + 1] if j + 1 < len(T) else ""
                if nxt in DISTRIB:
                    notes.add("distribution_phrase"); j -= 1; continue  # "slightly more prominent ..."
                if w == "general" and prev == "in":
                    j -= 2; continue  # "In general, emphysematous changes ..."
                if bulla_anchor:
                    notes.add("bulla_size")
                    if j not in used:
                        hits.append((w, "bulla_desc", "back", a)); used.add(j)
                    j -= 1; continue
                if w == "small" and j + 1 < len(T) and T[j + 1] == "amount":
                    c = "mild_i"
                if j not in used:
                    hits.append((w, c, "back", a)); used.add(j)
                j -= 1; continue
            if w == "with" and j > 0 and T[j - 1] in {"consistent", "compatible", "concordant"}:
                j -= 2; continue  # "mild appearance compatible with emphysema"
            if w in CONNECT:
                prev = T[j - 1] if j > 0 else ""
                # cross a connector only inside the emphysema noun phrase ("diffuse centrilobular and paraseptal",
                # "mild to moderate", "extensive and advanced"); never across a list of other findings
                if classify(prev) or prev in TYPEW or is_anchor(prev):
                    j -= 1; continue
                if w in {"and", ","} and any(classify(x) for x in T[max(0, j - 4):j]) and not any(h[3] == a for h in hits):
                    notes.add("coord_modifier")  # "Mild bronchiectatic and emphysematous changes": shared modifier?
                break
            if w in TYPEW or w in FILLER or is_anchor(w) or w.isdigit() or w in {"mm", "cm"}:
                j -= 1; continue
            if w in DISTRIB:
                j -= 1; continue
            break
        # ---- forward (predicative / post-modifier only)
        k, steps = a + 1, 0
        while k < len(T) and steps < 5:
            w = T[k]; steps += 1
            c = classify(w)
            if c:
                prev = T[k - 1]
                if prev in DISTRIB:
                    notes.add("distribution_phrase"); break
                if w in {"prominent", "prominently", "evident", "common", "widely"}:
                    notes.add("distribution_phrase"); break  # "... prominent on the right" = distribution
                if w in {"places"}:
                    if prev == "in" or (k > 1 and T[k - 2] == "in"):
                        hits.append(("in places", "bulla_desc" if bulla_anchor else "mild_e", "fwd", a))
                    break
                # next word must not be a different finding noun ("changes, occasional atelectasis")
                nxt = T[k + 1] if k + 1 < len(T) else ""
                if is_anchor(nxt):
                    break  # modifies the NEXT anchor ("changes, occasional blebs"): handled by that anchor's backward scan
                if nxt and not (nxt in FILLER or nxt in TYPEW or nxt in {"in", "at", "on", ",", "and", "-", "to", "degree"}):
                    notes.add("fwd_word_modifies_other"); break
                if bulla_anchor:
                    notes.add("bulla_size"); hits.append((w, "bulla_desc", "fwd", a)); break
                if k not in used:
                    hits.append((w, c, "fwd", a)); used.add(k)
                k += 1; continue
            if w in FWD_COPULA or is_anchor(w) or w in TYPEW:
                k += 1; continue
            if w == "in" and k + 1 < len(T) and T[k + 1] in {"places", "a"}:
                if T[k + 1] == "places":
                    hits.append(("in places", "bulla_desc" if bulla_anchor else "mild_e", "fwd", a)); used.add(k + 1)
                    break
                k += 1; continue
            break
    # "in a few places" anywhere in an emphysema clause
    if anchors and re.search(r"in (a )?few places|in places", cl.lower()) and not any(h[0] in ("in places", "few") for h in hits):
        hits.append(("in places", "mild_e", "phrase", ""))
    if anchors and re.search(r"in an? (small |single )?(focal|limited|localized|small) (area|region|zone)", cl.lower()) \
            and not any(c for _, c, _, _ in hits):
        hits.append(("in a focal area", "mild_e", "phrase", ""))
    if anchors and re.search(r"\b(no|not|without)\b", cl.lower()):
        notes.add("negation_word_in_clause")
    return hits, notes, bool(anchors)


def parse(quote):
    """quote: ' || '-joined v6 quotes.  Returns dict."""
    q = str(quote or "")
    parts = [p for p in re.split(r"\s*\|\|\s*", q) if p.strip()]
    hits, notes = [], set()
    per_part = []
    any_anchor = False
    for p in parts:
        for cl in re.split(r"(?<=[a-z\)])[.;](?=\s|$)|;", p):
            h, n, an = scan_clause(cl)
            m = re.match(r"^\s*(it|this|which|the emphysema|emphysema)\s+(is|was|are|were)\s+(of\s+)?(an?\s+)?([a-z]+)\s+"
                         r"(grade|degree|severity|level|in severity|in degree)", cl.lower())
            if m and not an and classify(m.group(5)):
                h = [(m.group(5), classify(m.group(5)), "sep_sentence", -1)]
            any_anchor |= an
            hits += h; notes |= n
            per_part.append({c for _, c, _, _ in h})
    cls = [c for _, c, _, _ in hits]
    if not any_anchor:
        notes.add("no_anchor")
    if HIST.search(q.lower()):
        notes.add("historical_or_comparison")
    if TYPO_ANCHOR.search(q.lower()):
        notes.add("typo")
    words = "; ".join(f"{w}[{c}]" for w, c, _, _ in hits)
    I_m, I_s = "mild_i" in cls, "sev_i" in cls
    E_m, E_s = "mild_e" in cls, "sev_e" in cls
    amb = []

    def decide(use_mild_e, use_sev_e):
        if I_s:
            return "嚴重"
        if I_m:
            return "輕微"
        em, es = E_m and use_mild_e, E_s and use_sev_e
        if es:
            return "嚴重"
        if em:
            return "輕微"
        return "未寫程度"

    A = decide(True, True); B = decide(False, False); C = decide(True, False)
    if I_s and I_m:
        if re.search(r"(minimal|mild)\w*\s*(to|-|/|or)\s*(mild|moderate|marked|severe|advanced|significant)", q.lower()):
            amb.append("範圍字眼（mild to moderate 等）→取較重")
        else:
            amb.append("輕重字眼並存（不同肺區／不同句）→取較重")
    if I_m and E_s and not I_s:
        amb.append("程度輕＋範圍廣（如 diffuse mild）→輕微")
    if I_s and E_m and not I_m:
        amb.append("程度重＋範圍小（如 focal severe）→嚴重")
    if not I_s and not I_m and E_s and E_m:
        amb.append("範圍字眼互相衝突→取較重")
    sev_i_words = {w for w, c, _, _ in hits if c == "sev_i"}
    if A == "嚴重" and sev_i_words and sev_i_words <= {"prominent", "prominently"} and not E_s:
        amb.append("只靠 prominent 判嚴重（belirgin＝明顯可見？或 more prominent 省略）→暫歸嚴重")
    if "negated_severity" in notes: amb.append("否定的程度字（如 no significant）→忽略")
    if "historical_or_comparison" in notes: amb.append("比較／前次檢查字句")
    if "bulla_size" in notes: amb.append("肺大泡描述字（small／large／few／prominent bulla）→不算程度")
    if "no_anchor" in notes: amb.append("無肺氣腫錨點字")
    if "coord_modifier" in notes and A == "未寫程度": amb.append("並列修飾語（如 Mild bronchiectatic and emphysematous）→不算")
    if "typo" in notes: amb.append("錨點拼字錯誤")
    if "negation_word_in_clause" in notes: amb.append("子句含否定字")
    direct = [(w, c) for w, c, d, _ in hits if d in ("back", "sep_sentence") and c in ("mild_i", "sev_i", "mild_e", "sev_e")]
    return dict(_q=q, sev=A, sev_B=B, sev_C=C, words=words, notes=",".join(sorted(notes)), amb=" | ".join(amb), direct=direct,
                I_mild=I_m, I_sev=I_s, E_mild=E_m, E_sev=E_s)


def type_tag(quote, dtype=None):
    q = str(quote).lower()
    f = {k: bool(re.search(r, q)) for k, r in TYPE_RX.items()}
    if dtype in ("centrilobular", "paraseptal", "panlobular", "bullous", "mixed"):
        if dtype == "mixed":
            f["centrilobular"] = f["paraseptal"] = True
        else:
            f[dtype] = True
    has = [k for k in ["centrilobular", "paraseptal", "panlobular", "bullous"] if f[k]]
    if not has:
        return "generic", ""
    if len(has) == 1:
        return has[0], has[0]
    return "mixed", "+".join(has)


EXCL_REP = re.compile(r"subcutaneous|mediastin|soft tissue|chest wall|interstitial emphysem|subcutan", re.I)


def report_sentences(findings, impression):
    """emphysema sentences of the report text (findings + impression), subcutaneous / mediastinal emphysema excluded"""
    out = []
    for t in [findings, impression]:
        for s in re.split(r"(?<=[.;])\s+", str(t or "")):
            if re.search(r"emph|amph|bulla|bleb|blep|aeration", s, re.I) and not EXCL_REP.search(s):
                out.append(s.strip())
    return " || ".join(out)


def supplement(quote_res, rep_res):
    """quote says 未寫程度 but the report's own emphysema sentence (usually the impression line the LLM did not quote) has a
    DIRECT pre-modifier severity word -> adopt it.  Only direct pre-modifiers (no 'in places' / forward / phrase hits)."""
    if quote_res["sev"] != "未寫程度" or not rep_res["direct"]:
        return None
    # impression "Prominent X" after findings "X, more prominent in the upper lobes" = distribution, not severity
    if {w for w, _ in rep_res["direct"]} <= {"prominent", "prominently"} and \
            re.search(r"(more|most) prominent", quote_res.get("_q", ""), re.I):
        return None
    cls = {c for _, c in rep_res["direct"]}
    words = "; ".join(f"{w}[{c}]" for w, c in rep_res["direct"])
    def dec(use_me, use_se):
        if "sev_i" in cls: return "嚴重"
        if "mild_i" in cls: return "輕微"
        if use_se and "sev_e" in cls: return "嚴重"
        if use_me and "mild_e" in cls: return "輕微"
        return "未寫程度"
    amb = ""
    if dec(True, True) == "嚴重" and {w for w, c in rep_res["direct"] if c == "sev_i"} <= {"prominent", "prominently"} \
            and "sev_i" in cls and "sev_e" not in cls:
        amb = "只靠 prominent 判嚴重（belirgin＝明顯可見？或 more prominent 省略）→暫歸嚴重"
    return dict(sev=dec(True, True), sev_B=dec(False, False), sev_C=dec(True, False), words=words, amb=amb)
