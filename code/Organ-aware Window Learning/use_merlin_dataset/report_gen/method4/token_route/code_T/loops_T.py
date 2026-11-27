#!/usr/bin/env python3
"""Loop count per generation file (definition of code/decode_sweep_metrics.py: hit the token cap OR any word 6-gram
repeated >= 3 times, bracket tags removed), on the REPORT part only (Y1 rows: "report"; T rows: "raw" = report), so
the forced / generated "Abnormal units:" line never counts. Aggregates only.

  python loops_T.py --code <token_route>/code NAME=path[:cap] ... [--out loops.json]
"""
import argparse
import json
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--out", default="")
ap.add_argument("files", nargs="+")
a = ap.parse_args()
sys.path.insert(0, a.code)
from decode_sweep_metrics import loop6  # noqa: E402

res = []
for s in a.files:
    name, p = s.split("=", 1)
    cap = 800
    if p.rsplit(":", 1)[-1].isdigit():
        p, cap = p.rsplit(":", 1)
        cap = int(cap)
    rows = [json.loads(l) for l in open(p)]
    capd = sum(r.get("n_new_tokens", 0) >= cap for r in rows)
    lp = sum(r.get("n_new_tokens", 0) >= cap or loop6(r.get("report", r["raw"])) for r in rows)
    tok = sum(r.get("n_new_tokens", 0) for r in rows) / len(rows)
    rep = sum(1 for r in rows if r.get("tag_repairs"))
    res.append({"arm": name, "n": len(rows), "cap": cap, "n_cap": capd, "loop": lp, "mean_new_tok": round(tok, 1),
                "rows_tag_repaired": rep})
    print(json.dumps(res[-1]))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
