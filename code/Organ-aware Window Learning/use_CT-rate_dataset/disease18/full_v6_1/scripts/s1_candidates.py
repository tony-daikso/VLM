#!/usr/bin/env python3
"""v6.1 step 1 (text only): build the re-judge candidates and apply the calcification rule for one pool.

  python s1_candidates.py open|locked

Writes work/<pool>_cands.jsonl   one row per (text_id, finding) to send to Qwen:
          reasons: "mtneg" (template sentence that mtneg.py decides is a lost denial, and v6 status
                             present/probable/uncertain)
                   "review_flag" (v6 review_flags on lung_opacity / consolidation / lung_nodule)
       work/<pool>_calc.jsonl    calcification rule result for every v6 `uncertain` cell of the two calcification
                                 findings (rule R3, below), changed or not.
Prints counts only (for the locked pool: total counts, nothing per report).

Rule R3 (calcification, uncertain only). The v6 definition puts "atheroma / atheromatous plaque" without a
calcification word under `uncertain`. In these reports (mostly non-contrast CT) the plaque the radiologist sees and
names is the calcified plaque, so R3 reads the v6 quotes:
  - a quote with a soft / non-calcified / lipid / fibrofatty word -> stays uncertain;
  - a quote with a calcification word (calcif-, calcium) or a plaque word (plaque, atheroma, atheromatous)
    placed at an in-scope site -> present;
        coronary: the quote names a coronary artery (coronar, LAD, RCA, circumflex, left main, descending artery);
        arterial: after removing coronary phrases the quote names a non-coronary artery (aorta, arch, iliac,
                  carotid, subclavian, brachiocephalic, vascular, vessel, artery ...) or names no site at all;
  - atherosclerosis / atherosclerotic changes with no plaque or calcification word -> stays uncertain.
Quotes are first checked to be in the report text (case and punctuation / whitespace normalised; a quote with
"..." is checked piece by piece); quotes not in the report are ignored.
"""
import json
import re
import sys

from mtneg import candidates

POOL = sys.argv[1]
assert POOL in ("open", "locked")
RF_FINDINGS = ("lung_opacity", "consolidation", "lung_nodule")
POSUNC = ("present", "probable", "uncertain")

SOFT = re.compile(r"\bsoft\b|non-?calcif|noncalcif|lipid|fibro-?fatty|fatty plaque|hypodense plaque", re.I)
CALC = re.compile(r"calcif|calcium", re.I)
PLAQ = re.compile(r"plaque|atherom", re.I)
COR_PHRASE = re.compile(r"(left |right )?(main |anterior descending |circumflex )?coronar\w*( arter(y|ies))?|"
                        r"\b(lad|rca|lmca|lcx|cx)\b|circumflex( artery)?|left main( coronary)?( artery)?|"
                        r"(left )?anterior descending( artery)?", re.I)
ART_SITE = re.compile(r"aort|arrowa|arch|arter|iliac|carotid|subclavian|brachiocephalic|innominate|vascul|vessel|celiac|"
                      r"renal|mesenteric|femoral|splenic", re.I)


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def calc_rule(finding, quotes, report):
    rn = norm(report)
    qs = [q for q in quotes if q.strip() and all(norm(p) in rn for p in q.split("...") if norm(p))]
    if not qs:
        return "uncertain", "R3_no_valid_quote"
    if any(SOFT.search(q) for q in qs):
        return "uncertain", "R3_soft_plaque"
    for q in qs:
        if not (CALC.search(q) or PLAQ.search(q)):
            continue
        if finding == "coronary_artery_wall_calcification":
            if COR_PHRASE.search(q):
                return "present", "R3_calc_word" if CALC.search(q) else "R3_plaque"
        else:
            rest = COR_PHRASE.sub(" ", q)
            if ART_SITE.search(rest) or not COR_PHRASE.search(q):
                return "present", "R3_calc_word" if CALC.search(q) else "R3_plaque"
    return "uncertain", "R3_atherosclerosis_only"


reports = json.load(open(f"work/{POOL}_reports.json"))
nc = {"mtneg": 0, "review_flag": 0, "both": 0, "rows": 0}
ncalc = {}
with open(f"work/{POOL}_v6.jsonl") as f, open(f"work/{POOL}_cands.jsonl", "w") as fc, \
        open(f"work/{POOL}_calc.jsonl", "w") as fk:
    for line in f:
        r = json.loads(line)
        t, ans, rep = r["text_id"], r["answer"], reports[r["text_id"]]["report"]
        mt, mtt = {}, {}
        for fnd, tmpl, sent, decision in candidates(rep):
            nc[f"mt_detect_{decision}"] = nc.get(f"mt_detect_{decision}", 0) + 1
            if decision == "lost_denial" and ans[fnd]["status"] in POSUNC:
                mt.setdefault(fnd, []).append(sent)
                mtt.setdefault(fnd, set()).add(tmpl)
        rf = [x for x in r["review_flags"] if x in RF_FINDINGS]
        for fnd in sorted(set(mt) | set(rf)):
            reasons = (["mtneg"] if fnd in mt else []) + (["review_flag"] if fnd in rf else [])
            fc.write(json.dumps({"text_id": t, "finding": fnd, "reasons": reasons,
                                 "mt_sentences": list(dict.fromkeys(mt.get(fnd, []))),
                                 "mt_templates": sorted(mtt.get(fnd, [])),
                                 "v6_status": ans[fnd]["status"]}) + "\n")
            nc["rows"] += 1
            nc["both" if len(reasons) == 2 else reasons[0]] += 1
        for fnd in ("arterial_wall_calcification", "coronary_artery_wall_calcification"):
            if ans[fnd]["status"] != "uncertain":
                continue
            new, rule = calc_rule(fnd, ans[fnd]["quotes"], rep)
            fk.write(json.dumps({"text_id": t, "finding": fnd, "v6_status": "uncertain", "new_status": new,
                                 "rule": rule}) + "\n")
            ncalc[(fnd, rule)] = ncalc.get((fnd, rule), 0) + 1
if POOL == "locked":  # processing counts only
    print("locked: re-judge requests to send", nc["rows"], "| calcification cells checked by R3", sum(ncalc.values()))
else:
    print(POOL, "re-judge candidates:", nc)
    print(POOL, "calcification uncertain cells:", sum(ncalc.values()), "->present:",
          sum(v for (f, r), v in ncalc.items() if r in ("R3_plaque", "R3_calc_word")))
