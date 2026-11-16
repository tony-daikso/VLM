#!/usr/bin/env python3
"""v6.1 step 2b: after the lung_opacity focus block was revised (ground-glass nodular wording: plural / multiple ->
present, one or a small count in one lobe -> uncertain), re-send the lung_opacity re-judge cells whose report has
nodular ground-glass wording (text-only selection, same regex for every pool). Their old answers are moved to
work/<pool>_qwen_pre_gg.jsonl and s2_qwen.py is then rerun (resumable) to fill them in.
  python s2b_select_gg.py open|locked
"""
import json
import re
import sys

POOL = sys.argv[1]
RX = re.compile(r"nodul\w*[\s-]+(light |faint |mild |pure )?(ground|frosted)|(ground|frosted)[\s-]+glass[\s-]+"
                r"(density |densities |opacit\w* )?nodul|nodul\w* (of|with) (light |faint )?(ground|frosted)", re.I)
rep = json.load(open(f"work/{POOL}_reports.json"))
keys = {(c["text_id"], c["finding"]) for c in map(json.loads, open(f"work/{POOL}_cands.jsonl"))
        if c["finding"] == "lung_opacity" and RX.search(rep[c["text_id"]]["report"])}
keep, moved = [], []
for l in open(f"work/{POOL}_qwen.jsonl"):
    r = json.loads(l)
    (moved if (r["text_id"], r["finding"]) in keys else keep).append(l)
open(f"work/{POOL}_qwen_pre_gg.jsonl", "a").writelines(moved)
open(f"work/{POOL}_qwen.jsonl", "w").writelines(keep)
print(POOL, "lung_opacity cells re-sent for the ground-glass rule:", len(keys))
