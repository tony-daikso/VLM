"""g1_label: rule-based graded labels for 支氣管擴張 / 支氣管周圍增厚 from report text (train + dev only).
Input work/base.pkl (g0_build.py; official TRAIN reports only).  Outputs:
  labels/grade_labels.csv   one row per train/dev volume (23,868)
  work/mentions.pkl         one row per keyword hit (for audit / review sampling)
No LLM call (Spark GPU was in use by other processes at run time; see README)."""
import hashlib, re, sys
import numpy as np, pandas as pd

G = "/media/daikso/Tony/CT-rate/owl18/bx_pbt_grade"
sys.path.insert(0, G + "/src")
import rules as R

M = pd.read_pickle(G + "/work/base.pkl")
assert set(M.split) == {"train", "dev"} and M.index.str.startswith("train_").all()

LOBE_R = [("RUL", r"right (?:lung )?upper lobe|upper lobe of the right"), ("RML", r"middle lobe"),
          ("RLL", r"right (?:lung )?lower lobe|lower lobe of the right"),
          ("LUL", r"left (?:lung )?upper lobe|upper lobe of the left|lingul\w*"), ("LLL", r"left (?:lung )?lower lobe|lower lobe of the left")]
BILAT = re.compile(r"both lung|bilateral\w*|both (?:upper|middle|lower) lobes|(?:upper|lower) lobes of both|in both|both sides|both hemithora", re.I)


def extent(sents):
    t = " ".join(sents)
    lobes = {k for k, p in LOBE_R if re.search(p, t, re.I)}
    right = re.search(r"\bright\b", t, re.I) is not None
    left = re.search(r"\bleft\b|lingul", t, re.I) is not None
    if BILAT.search(t) or ({"RUL", "RML", "RLL"} & lobes and {"LUL", "LLL"} & lobes):
        return "bilateral"
    if len(lobes) >= 2:
        return "multi_lobe"
    if len(lobes) == 1:
        return "single_lobe"
    if right or left:
        return "unilateral"
    return "not_stated"


def analyse(findings, impression):
    rows = []
    for sec, txt in (("F", findings), ("I", impression)):
        for si, raw in enumerate(R.sentences(txt)):
            s = R._prep(raw.lower())
            resolved_at = [m.start() for m in R.RESOLVED.finditer(s)]
            for fnd, fn in (("bx", R.bx_mentions), ("pbt", R.pbt_mentions)):
                for kind, p, q in fn(s):
                    neg = R.negated(s, p, q)
                    res = any(r > p for r in resolved_at) or (neg and bool(R.PREV.search(s)) and R.TRAIL_NEG.search(s, q) is not None)
                    conj = R.conjunct(s, p, q)
                    cst = s.find(conj) if conj else p
                    conj = s[min(cst, p):min(len(s), q + 25)] if len(conj) > (q - min(cst, p)) + 25 else conj
                    pre = s[max(0, p - 30):p]
                    hed = R.hedged(s, p, q)
                    hcause = hed and R.hedge_is_cause(s, p, q)
                    mw = R.MILD.search(re.sub(r"small airway\w*|small bronch\w*", " ", conj))
                    mild = bool(mw)
                    hw = R.HEDGE.search(R.clause(s, p)) if hed else None
                    hedge_word = (hw.group(0).replace("HEDGETOKEN", "cannot be excluded") if hw else ("?" if hed else ""))
                    if fnd == "bx":
                        strong_w = R.BX_STRONG.search(conj)
                        mucus = R.BX_MUCUS.search(s) and not re.search(r"\bno\b[^,.;]{0,30}(?:mucus|mucous|mucoid|secretion|plug)", s)
                        strong = bool(strong_w) or bool(mucus)
                        morph = [k for k, r in R.MORPH.items() if r.search(conj) or r.search(pre)]
                        trac = "explicit" if (R.TRACTION_EXPL.search(conj) or R.TRACTION_EXPL.search(pre)) else (
                            "context" if R.FIB_CTX.search(s) else "none")
                        strong_why = (strong_w.group(0) if strong_w else "") + (" mucus" if mucus else "")
                    else:
                        strong_w = R.PBT_STRONG.search(conj)
                        strong, morph, trac, strong_why = bool(strong_w), [], "", strong_w.group(0) if strong_w else ""
                    # 'complex' = a negation cue exists in the sentence but the scope test did not apply it (near miss)
                    complex_ = (not neg) and (not res) and R.near_miss(s, p, q)
                    # comparison-only statements (keyword's own clause): finding described for the previous exam only, or as regressed
                    cl = R.clause(s, p)
                    prev_only = ((bool(R.PREV.search(cl)) or bool(re.match(r"(?:in|on) (?:the|her|his) (?:previous|prior)", s)))
                                 and not R.CURRENT.search(s) and not R.NOT_PREV_ONLY.search(s))
                    regressed = bool(R.REGRESS.search(cl)) and bool(R.PREV.search(s)) and not re.search(r"partial\w*|slight\w*|mild\w*|minimal\w*|\bsome\b", cl)
                    rows.append(dict(finding=fnd, kind=kind, sec=sec, si=si, sentence=raw.strip(), kw=s[p:q], conj=conj.strip(),
                                     neg=bool(neg or res), resolved=res, hedge=hed and not hcause, hedge_v1=hed, hedge_cause=hcause, mild=mild, mild_word=mw.group(0) if mw else "", hedge_word=hedge_word, strong=strong, strong_why=strong_why.strip(),
                                     morph="+".join(morph), traction=trac, complex=complex_,
                                     prev_only=prev_only, regressed=regressed))
    blanket = [raw.strip() for sec, txt in (("F", findings), ("I", impression)) for raw in R.sentences(txt)
               if R.BLANKET.search(raw) and not R.BLANKET_BAD.search(raw)]
    return rows, blanket


def lobes_of(sent):
    return {k for k, p in LOBE_R if re.search(p, sent, re.I)}


def grade(ms, blanket, fnd):
    """v2.  past = mentions described as seen before and now resolved / regressed / previous-only."""
    past = [m for m in ms if m["resolved"] or ((not m["neg"]) and (m["prev_only"] or m["regressed"]))]
    cur = [m for m in ms if not m["neg"] and not (m["prev_only"] or m["regressed"])]
    if past:
        # another positive mention is dropped only when it is a bare restatement (no verb, e.g. an impression item) of the
        # same place as the past mention; statements with a verb, explicit current wording, a definite descriptor or other lobes stay
        pl = set().union(*[lobes_of(m["sentence"]) for m in past])
        keep = [m for m in cur if R.OBS.search(m["sentence"]) or R.CURRENT_EXPL.search(R._prep(m["sentence"].lower()))
                or (fnd == "bx" and (m["strong"] or m["morph"]))
                or (lobes_of(m["sentence"]) and not (lobes_of(m["sentence"]) <= pl))]
        if not keep:
            return "不確定", "previous_or_resolved", past
        cur = keep
    pos = cur
    clean = [m for m in pos if not m["hedge"]]
    if fnd == "bx":
        # v2: dilatation / calibre wording only (no 'bronchiectasis', no definite descriptor) -> 不確定 (masked)
        if pos and all(m["kind"] == "dilat" for m in pos) and not any(m["strong"] or m["morph"] for m in clean):
            return "不確定", "dilat_only", pos
        # morphology (cylindrical / tubular / cystic / varicose) written = definite description (user list)
        strong = [m for m in clean if m["strong"] or m["morph"]]
        plain = [m for m in clean if m not in strong and not m["mild"] and m["kind"] in ("bx_word", "signet")]
        mildm = [m for m in clean if m not in strong and (m["mild"] or m["kind"] in ("ectasia", "dilat"))]
    else:
        # v2: 'prominent bronchovascular structures / bronchial walls' only -> 陰性-沒提到
        if pos and all(m["kind"] == "prominent" for m in pos):
            return "陰性-沒提到", "prominent_only", []
        pos = [m for m in pos if m["kind"] != "prominent"]
        clean = [m for m in pos if not m["hedge"]]
        strong = []      # pbt: severity words do not override a mild word; 確定 = thickening written without mild wording
        plain = [m for m in clean if not m["mild"]]
        mildm = [m for m in clean if m["mild"]]
    hedm = [m for m in pos if m["hedge"]]
    if pos and all(m["complex"] for m in pos) and not strong:
        return "不確定", "complex_negation", pos
    if strong:
        return "確定", "strong", strong + plain
    # a bare mention and a mild-worded mention of the same finding: the mild wording is the more specific statement
    # (typically findings 'minimal X' + impression 'X'); weaker word types (ectasia / dilatation) do not override
    mild_expl = [m for m in mildm if m["mild"]]
    if plain and not mild_expl:
        return "確定", "plain", plain
    if plain and mild_expl:
        return "可能", "mixed_plain_mild", plain + mild_expl
    if mildm:
        return "可能", "mild", mildm
    if hedm:
        return "可能", "hedge", hedm
    negs = [m for m in ms if m["neg"] and not m["resolved"]]
    if negs:
        return "陰性-明確否認", "specific_denial", negs
    if blanket:
        return "陰性-明確否認", "blanket_normal", []
    return "陰性-沒提到", "silent", []


def h12(sents):
    return hashlib.sha1("\n".join(sorted(set(sents))).encode()).hexdigest()[:12] if sents else ""


# one analysis per unique report text (reconstructions of one scan share the text)
key = M.findings + "\x00" + M.impression
cache = {}
for k in key.unique():
    f, i = k.split("\x00", 1)
    cache[k] = analyse(f, i)

out, ment = [], []
for v, r in M.iterrows():
    rows, blanket = cache[key[v]]
    rec = {"volume": v, "split": r.split}
    for fnd in ("bx", "pbt"):
        ms = [m for m in rows if m["finding"] == fnd]
        g, why, used = grade(ms, blanket, fnd)
        rec[fnd + "_grade"] = g
        rec[fnd + "_rule"] = why
        rel = [m["sentence"] for m in ms] or (blanket if why == "blanket_normal" else [])
        rec[fnd + "_sent_hash"] = h12(rel)
        rec[fnd + "_n_mentions"] = len(ms)
        rec[fnd + "_neg_detail"] = {"specific_denial": "具體否認", "blanket_normal": "整體正常句", "silent": "完全沒提",
                                    "prominent_only": "只寫prominent"}.get(why, "")
        posm = [m for m in ms if not m["neg"]]
        if fnd == "bx":
            if g in ("確定", "可能", "不確定"):
                tr = [m["traction"] for m in posm]
                rec["bx_traction"] = "explicit" if "explicit" in tr else ("context" if "context" in tr else "none")
                mo = sorted({x for m in posm for x in m["morph"].split("+") if x})
                rec["bx_morph"] = "+".join(mo) if mo else "not_stated"
                rec["bx_extent"] = extent([m["sentence"] for m in posm])
            else:
                rec["bx_traction"] = rec["bx_morph"] = rec["bx_extent"] = ""
        for m in ms:
            ment.append({"volume": v, "split": r.split, **m})
    rec["bx_source"] = rec["pbt_source"] = "rule"
    out.append(rec)
L = pd.DataFrame(out).set_index("volume")
L["pbt_with_bx"] = np.where(L.pbt_grade.isin(["確定", "可能"]), L.bx_grade.isin(["確定", "可能"]).astype(int).astype(str), "")
for f in ("bx", "pbt"):
    L.loc[L[f + "_grade"] == "不確定", f + "_source"] = "rule_uncertain"
cols = ["split", "bx_grade", "bx_traction", "bx_morph", "bx_extent", "pbt_grade", "pbt_with_bx", "bx_source", "pbt_source",
        "bx_sent_hash", "pbt_sent_hash", "bx_rule", "pbt_rule", "bx_neg_detail", "pbt_neg_detail"]
L = L[cols]
L["v6_bronchiectasis"] = M.v6_bronchiectasis.reindex(L.index)
L["v6_peribronchial_thickening"] = M.v6_peribronchial_thickening.reindex(L.index)
L["v6st_bronchiectasis"] = M.v6st_bronchiectasis.reindex(L.index)
L["v6st_peribronchial_thickening"] = M.v6st_peribronchial_thickening.reindex(L.index)
L["age"] = M.age.reindex(L.index)
STG = sys.argv[1] if len(sys.argv) > 1 else "staging_"
L.to_csv(G + f"/labels/{STG}grade_labels.csv")
MT = pd.DataFrame(ment)
MT.to_pickle(G + "/work/mentions.pkl")
for f in ("bx", "pbt"):
    print(f, pd.crosstab(L[f + "_grade"], L.split).to_string())
    print(pd.crosstab(L[f + "_rule"], L["v6st_" + ("bronchiectasis" if f == "bx" else "peribronchial_thickening")]).to_string())
print(L.bx_traction.value_counts().to_dict(), L.bx_morph.value_counts().to_dict(), L.bx_extent.value_counts().to_dict(), L.pbt_with_bx.value_counts().to_dict())
