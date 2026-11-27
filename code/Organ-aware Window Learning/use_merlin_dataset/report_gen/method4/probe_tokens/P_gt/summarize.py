#!/usr/bin/env python3
"""print the probe table (results/*.json) -> markdown; aggregates only."""
import json
import sys
from pathlib import Path


def f(r, k):
    lo, hi = r[k + "_ci"]
    return f"{r[k]:.3f} [{lo:.3f}-{hi:.3f}]"


rows = []
for p in sorted(Path(sys.argv[1]).glob("*.json")):
    r = json.load(open(p))
    rows.append(r)
print("| features | protocol | kidney AUROC | side exact (n) | vertebra AUROC | level top-1 (n) | C kid/vert |")
print("|---|---|---|---|---|---|---|")
seen = set()
for r in sorted(rows, key=lambda r: (r["protocol"], r["tag"])):
    if r["protocol"] not in seen:
        seen.add(r["protocol"])
        o = r["owl_ref"]
        print(f"| OWL raw ref | {r['protocol']} | {f(o, 'kid_auroc')} | {f(o, 'side_exact')} ({o['side_n']}) | "
              f"{f(o, 'vert_auroc')} | {f(o, 'level_top1')} ({o['level_n']}) | - |")
    print(f"| {r['tag']} | {r['protocol']} | {f(r, 'kid_auroc')} | {f(r, 'side_exact')} ({r['side_n']}) | "
          f"{f(r, 'vert_auroc')} | {f(r, 'level_top1')} ({r['level_n']}) | {r['C_kid']:g}/{r['C_vert']:g} |")
