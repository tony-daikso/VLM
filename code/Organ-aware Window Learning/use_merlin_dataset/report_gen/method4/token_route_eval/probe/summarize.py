#!/usr/bin/env python3
"""Probe table (results/*.json from probe.py) -> markdown; aggregates only. Extra dirs = reference rows (e.g. the 11-23
P_gt step-(c) results copied to <E>/probe/ref_P_gt). usage: summarize.py <results dir> [<ref dir> ...]"""
import json
import sys
from pathlib import Path


def f(r, k):
    lo, hi = r[k + "_ci"]
    return f"{r[k]:.3f} [{lo:.3f}-{hi:.3f}]"


def layer(r):
    t = r["tag"]
    return int(t.rsplit("_L", 1)[1]) if "_L" in t else -1


rows = []
for d in sys.argv[1:]:
    rows += [json.load(open(p)) for p in sorted(Path(d).glob("*.json"))]
print("| features | kidney AUROC | side exact (n) | vertebra AUROC | level top-1 (n) | C kid/vert |")
print("|---|---|---|---|---|---|")
o = rows[0]["owl_ref"]
print(f"| OWL raw unit probe (ref) | {f(o, 'kid_auroc')} | {f(o, 'side_exact')} ({o['side_n']}) | "
      f"{f(o, 'vert_auroc')} | {f(o, 'level_top1')} ({o['level_n']}) | - |")
for r in sorted(rows, key=lambda r: (r["tag"].rsplit("_L", 1)[0], layer(r))):
    print(f"| {r['tag']} | {f(r, 'kid_auroc')} | {f(r, 'side_exact')} ({r['side_n']}) | "
          f"{f(r, 'vert_auroc')} | {f(r, 'level_top1')} ({r['level_n']}) | {r['C_kid']:g}/{r['C_vert']:g} |")
