#!/usr/bin/env python3
"""Two-step generation (arms T1 / T2), step 0 (CPU, nano5b): calibration split + oracle prefixes. Val rows only.

calib     = N val rows NOT in val600 (seed 20261125, sorted by case_id first) -> infer/calibT/calib<N>.jsonl
aux input = calib + val600 rows (one jsonl, calib first)                     -> infer/calibT/aux_calib_val600.jsonl
oracle    = val600 "Abnormal units:" lines from the unit-abnormal labels Y1 was trained on (aux, --aux-fx-other neg),
            built with code_Y1/tr_data.unit_list_line                         -> infer/calibT/prefix_oracle_val600.jsonl
Test split: refused (rows must have split == val).

  python make_calib.py --root <token_route> [--n 1200]
"""
import argparse
import json
import random
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--n", type=int, default=1200)
ap.add_argument("--seed", type=int, default=20261125)
a = ap.parse_args()
root = Path(a.root)
sys.path[:0] = [str(root / "code_Y1"), str(root / "code_Y1/m4lib")]
import numpy as np  # noqa: E402
import torch  # noqa: E402,F401
from tr_data import unit_list_line  # noqa: E402

lay = json.loads((root / "data/unit_layout.json").read_text())
val = [json.loads(l) for l in open(root / "data/val.jsonl")]
v600 = [json.loads(l) for l in open(root / "data/val600.jsonl")]
assert all(r["split"] == "val" for r in val + v600), "non-val rows"
ids600 = {r["case_id"] for r in v600}
assert len(ids600) == 600 and ids600 <= {r["case_id"] for r in val}
pool = sorted((r for r in val if r["case_id"] not in ids600), key=lambda r: r["case_id"])
random.Random(a.seed).shuffle(pool)
cal = pool[:a.n]
o = root / "infer/calibT"
o.mkdir(parents=True, exist_ok=True)
with open(o / f"calib{a.n}.jsonl", "w") as f:
    for r in cal:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(o / "aux_calib_val600.jsonl", "w") as f:
    for r in cal + v600:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def aux_y(r):  # = TRDataset.aux_tensor with aux_fx_other="neg"
    y = np.full((len(lay["units"]), 14), -1, dtype=np.int8)
    for u, d, v, src in r["aux"]:
        if src == 2 and v == 1:
            continue
        y[u, d] = v
    return y


with open(o / "prefix_oracle_val600.jsonl", "w") as f:
    for r in v600:
        f.write(json.dumps({"case_id": r["case_id"], "unit_list": unit_list_line(lay, aux_y(r)), "source": "oracle"})
                + "\n")
print(f"val {len(val)}, val600 {len(v600)}, pool outside val600 {len(pool)}, calib {len(cal)} -> {o}")
