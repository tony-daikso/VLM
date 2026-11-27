#!/usr/bin/env python3
"""Decoding sweep, cheap metrics (no Qwen): per generated jsonl vs the greedy jsonl of the same arm and vs the val
reference (target). Pure python, runs anywhere.

  python decode_sweep_metrics.py --data val600.jsonl --greedy X2=<greedy.jsonl> X3=... \
      --gen X2:rp105=<gen.jsonl> X2:ng8=<gen.jsonl> ... [--cap 600] [--out table.json]

loop      = hit the token cap (n_new_tokens >= cap) OR any word 6-gram repeated >= 3 times (bracket tags removed)
eq_greedy = raw text identical to greedy
side      = hydronephrosis side from [hydronephrosis]-tagged lines: none / L / R / B (regex, positive mentions only)
level     = set of vertebral levels (T1-T12, L1-L5, S1) in [fracture]-tagged lines
bad_tag   = cases with a tagged line whose tag list has an unknown finding name (e.g. "[bowel_obstructio]": n-gram
            blocking can mangle a repeated tag); lost_key = (case, finding) pairs present in greedy's findings dict
            but missing in this config's (evaluate.py scores the findings dict = first line per tag)
Agreement is reported vs greedy (drift) and vs reference (quality proxy; exact match incl. none/none).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

TAG = re.compile(r"^\[([^\]]+)\]\s*")
NEG = re.compile(r"\b(no|without|negative for|resolved|resolution of)\b[^.;]*hydroneph", re.I)
LEVEL = re.compile(r"\b([TL])\s?(\d{1,2})\b|\b(S1)\b")


def tagged(text, key):
    out = []
    for ln in text.split("\n"):
        m = TAG.match(ln.strip())
        if m and key in [t.strip() for t in m.group(1).split(",")]:
            out.append(ln.strip()[m.end():])
    return " ".join(out)


def side(text):
    s = tagged(text, "hydronephrosis")
    if not s or "hydroneph" not in s.lower() and "pelviectasis" not in s.lower() and "pelvocaliectasis" not in s.lower():
        return "none"
    pos = [c for c in re.split(r"(?<=[.;])\s+", s) if re.search(r"hydroneph|pelviectasis|caliectasis", c, re.I)
           and not NEG.search(c)]
    if not pos:
        return "none"
    t = " ".join(pos).lower()
    if "bilateral" in t or ("left" in t and "right" in t):
        return "B"
    if "left" in t:
        return "L"
    if "right" in t:
        return "R"
    return "unk"


def levels(text):
    s = tagged(text, "fracture")
    out = set()
    for m in LEVEL.finditer(s):
        if m.group(3):
            out.add("S1")
        else:
            n = int(m.group(2))
            if (m.group(1) == "T" and 1 <= n <= 12) or (m.group(1) == "L" and 1 <= n <= 5):
                out.add(m.group(1) + str(n))
    return frozenset(out)


KNOWN = {"hepatic_steatosis", "surgically_absent_gallbladder", "splenomegaly", "hydronephrosis",
         "abdominal_aortic_aneurysm", "atherosclerosis", "osteopenia", "bowel_obstruction", "appendicitis", "ascites",
         "free_air", "gallstones", "biliary_ductal_dilation", "fracture"}


def bad_tag(text):
    for ln in text.split("\n"):
        m = TAG.match(ln.strip())
        if m and any(t.strip() not in KNOWN for t in m.group(1).split(",")):
            return True
    return False


def loop6(text):
    w = re.sub(r"\[[^\]]*\]", " ", text).lower().split()
    c = Counter(tuple(w[i:i + 6]) for i in range(len(w) - 5))
    return bool(c) and max(c.values()) >= 3


def read(p):
    return {r["case_id"]: r for r in map(json.loads, open(p))}


def stats(g, ref, gr, cap):
    ids = sorted(ref)
    assert set(g) == set(ids), (len(g), len(ids))
    n = len(ids)
    capd = [c for c in ids if g[c].get("n_new_tokens", 0) >= cap]
    lp = [c for c in ids if c in capd or loop6(g[c]["raw"])]
    ref_side = {c: side(ref[c]["target"]) for c in ids}
    ref_lv = {c: levels(ref[c]["target"]) for c in ids}
    pos_side = [c for c in ids if ref_side[c] in "LRB"]
    pos_lv = [c for c in ids if ref_lv[c]]
    r = {"n": n, "cap": len(capd), "loop": len(lp),
         "mean_tok": round(sum(g[c].get("n_new_tokens", 0) for c in ids) / n, 1),
         "eq_greedy": round(sum(g[c]["raw"] == gr[c]["raw"] for c in ids) / n, 3) if gr else None,
         "side_eq_greedy": round(sum(side(g[c]["raw"]) == side(gr[c]["raw"]) for c in ids) / n, 3) if gr else None,
         "level_eq_greedy": round(sum(levels(g[c]["raw"]) == levels(gr[c]["raw"]) for c in ids) / n, 3) if gr else None,
         "side_ref_pos_exact": f"{sum(side(g[c]['raw']) == ref_side[c] for c in pos_side)}/{len(pos_side)}",
         "side_ref_all_exact": round(sum(side(g[c]["raw"]) == ref_side[c] for c in ids) / n, 3),
         "level_ref_pos_exact": f"{sum(levels(g[c]['raw']) == ref_lv[c] for c in pos_lv)}/{len(pos_lv)}",
         "level_ref_pos_any": f"{sum(bool(levels(g[c]['raw']) & ref_lv[c]) for c in pos_lv)}/{len(pos_lv)}",
         "n_mention_level": sum(bool(levels(g[c]["raw"])) for c in ids),
         "bad_tag": sum(bad_tag(g[c].get("raw_model", g[c]["raw"])) for c in ids),
         "bad_tag_after_repair": sum(bad_tag(g[c]["raw"]) for c in ids),
         "lost_key": sum(len(set(gr[c]["findings"]) - set(g[c]["findings"])) for c in ids) if gr else None,
         "new_key": sum(len(set(g[c]["findings"]) - set(gr[c]["findings"])) for c in ids) if gr else None,
         "findings_eq_greedy": round(sum(g[c]["findings"] == gr[c]["findings"] for c in ids) / n, 3) if gr else None}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--greedy", nargs="+", required=True, help="ARM=path")
    ap.add_argument("--gen", nargs="*", default=[], help="ARM:name=path")
    ap.add_argument("--cap", type=int, default=600)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ref = {r["case_id"]: r for r in map(json.loads, open(a.data))}
    assert all(r["split"] == "val" for r in ref.values()), "non-val rows"
    gre = {k: read(v) for k, v in (x.split("=", 1) for x in a.greedy)}
    rows = []
    for arm, g in gre.items():
        rows.append({"arm": arm, "cfg": "greedy", **stats(g, ref, g, a.cap)})
    for x in a.gen:
        k, p = x.split("=", 1)
        arm, name = k.split(":", 1)
        rows.append({"arm": arm, "cfg": name, **stats(read(p), ref, gre.get(arm), a.cap)})
    cols = list(rows[0])
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
