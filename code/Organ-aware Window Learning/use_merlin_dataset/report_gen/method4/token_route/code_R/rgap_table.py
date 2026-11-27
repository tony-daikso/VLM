#!/usr/bin/env python3
"""R: table of rgap_eval.py outputs (token-pooled mean log p_own - log p_donor per group; case bootstrap 95% CI and
one-sided paired case-bootstrap p for ARM > BASE). Aggregates only.
python rgap_table.py --arm W1=logs/R/rgap_W1.json --arm R0=... --arm R1=... --test R1:W1 --test R1:R0 --out x.md --json x.json"""
import argparse
import json
import random

ap = argparse.ArgumentParser()
ap.add_argument("--arm", action="append", required=True)
ap.add_argument("--test", action="append", default=[])
ap.add_argument("--out", required=True)
ap.add_argument("--json", required=True)
ap.add_argument("--nboot", type=int, default=5000)
a = ap.parse_args()
arms = {}
for s in a.arm:
    k, p = s.split("=", 1)
    arms[k] = json.load(open(p))
names = list(arms)
groups = list(arms[names[0]]["summary"])
cases = sorted(arms[names[0]]["per_case"])
for k in names:
    assert sorted(arms[k]["per_case"]) == cases
LAB = {"all": "全部報告 token", "diff": "diff token（D，訓練時對比的那些）", "shared": "共有 token（非 D）",
       "heldout_any": "held-out 屬性詞（全部）", "heldout_any_diff": "held-out 屬性詞 ∩ D"}


def pooled(pc, g, idx):
    s = sum(pc[cases[i]][g][0] for i in idx)
    n = sum(pc[cases[i]][g][1] for i in idx)
    return s / n if n else float("nan")


rnd = random.Random(0)
boots = [[rnd.randrange(len(cases)) for _ in cases] for _ in range(a.nboot)]
full = list(range(len(cases)))
out = {"groups": {}, "tests": {}}
lines = ["| 詞組 | token 數（病例數） | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
for g in groups:
    row = []
    for k in names:
        pc = arms[k]["per_case"]
        m = pooled(pc, g, full)
        bs = sorted(pooled(pc, g, b) for b in boots)
        bs = [x for x in bs if x == x]
        lo, hi = (bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]) if bs else (float("nan"),) * 2
        out["groups"].setdefault(g, {})[k] = {"mean": m, "ci95": [lo, hi]}
        row.append(f"{m:.3f} [{lo:.2f}, {hi:.2f}]")
    sm = arms[names[0]]["summary"][g]
    lab = LAB.get(g, g.replace("kwD:", "").replace("kw:", "") + ("（∩ D）" if g.startswith("kwD:") else "（全部）"))
    lines.append(f"| {lab} | {sm['n_tokens']}（{sm['n_cases']}） | " + " | ".join(row) + " |")
lines += ["", "成對 case bootstrap（%d 次），單尾 p（ARM > BASE）：" % a.nboot, "",
          "| 詞組 | " + " | ".join(t.replace(":", " vs ") for t in a.test) + " |", "|---|" + "---|" * len(a.test)]
for g in groups:
    cells = []
    for t in a.test:
        x, y = t.split(":")
        px, py = arms[x]["per_case"], arms[y]["per_case"]
        d = pooled(px, g, full) - pooled(py, g, full)
        le = sum(1 for b in boots if not (pooled(px, g, b) - pooled(py, g, b) > 0))
        p = (le + 1) / (a.nboot + 1)
        out["tests"].setdefault(g, {})[t] = {"diff": d, "p": p}
        cells.append(f"{d:+.3f}（p={p:.3g}）")
    lab = LAB.get(g, g.replace("kwD:", "").replace("kw:", "") + ("（∩ D）" if g.startswith("kwD:") else "（全部）"))
    lines.append(f"| {lab} | " + " | ".join(cells) + " |")
open(a.out, "w").write("\n".join(lines) + "\n")
json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)
print("\n".join(lines))
