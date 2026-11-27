#!/usr/bin/env python3
"""Repair finding tags mangled by n-gram blocking (decode config 11-24, no_repeat_ngram_size 8).

no_repeat_ngram_size forbids repeating any 8-token span, and a repeated "\\n[bowel_obstruction] There is a" is such a
span, so the model sometimes writes "[bowel_obSTRUCTION]", "[bowel_obstructio]", "[gallstones,surgically_absent_spleen]".
m4_common.parse_output drops unknown tags (and TAG_RE only accepts [a-z_,\\s]), so those lines would be lost.
Each unknown tag -> exact lower-case match, else the closest of the 14 finding names (difflib ratio >= 0.75), else the
tag is dropped (line left as generated if no tag survives). Known tags and untagged lines are never touched, so a
report without mangled tags comes out byte-identical.

  python tag_repair.py in.jsonl out.jsonl      (rewrites raw + findings; original text kept as raw_model)
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from m4_common import DISEASES, parse_output  # noqa: E402

ANY_TAG = re.compile(r"^(\s*)\[([^\]\n]{1,120})\](.*)$")


def fix_tag(t):
    t = t.strip()
    if t in DISEASES:
        return t
    if t.lower() in DISEASES:
        return t.lower()
    m = difflib.get_close_matches(t.lower().replace(" ", "_"), DISEASES, n=1, cutoff=0.75)
    return m[0] if m else None


def repair_text(text):
    """-> (repaired text, number of tags changed or dropped)"""
    out, n = [], 0
    for ln in text.split("\n"):
        m = ANY_TAG.match(ln)
        if not m:
            out.append(ln)
            continue
        tags = [t.strip() for t in m.group(2).split(",")]
        if all(t in DISEASES for t in tags):
            out.append(ln)
            continue
        new = []
        for t in tags:
            f = fix_tag(t)
            if f and f not in new:
                new.append(f)
        n += sum(1 for t in tags if t not in DISEASES)
        out.append(f"{m.group(1)}[{','.join(new)}]{m.group(3)}" if new else ln)
    return "\n".join(out), n


def repair_row(row):
    text, n = repair_text(row["raw"])
    if n:
        row = dict(row, raw_model=row["raw"], raw=text, findings=parse_output(text), tag_repairs=n)
    return row


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    tot = rows = 0
    with open(dst, "w") as f:
        for line in open(src):
            r = repair_row(json.loads(line))
            tot += r.get("tag_repairs", 0)
            rows += "tag_repairs" in r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"tag_repair: {rows} rows, {tot} tags changed/dropped -> {dst}")
