#!/usr/bin/env python3
"""Arm Y1 leak check + list statistics (CPU, no GPU). Train + val rows only (test never read).

Checks that the unit-abnormal label set behind the "Abnormal units:" line (= X2 aux labels, --aux-fx-other neg) cannot
encode a held-out attribute:
  腹水出血性   : no hemorrhage unit; ascites units (morison / perisplenic / pelvic) carry only the case-level label
  闌尾炎穿孔   : only the rlq unit, case-level appendicitis label
  膽管擴張部位 : one hilum / bile-duct unit only (no intra- vs extrahepatic split), case-level label
  骨折部位(非椎體): non-vertebral bone units never positive (neg semantics: fracture-positive cases masked)
  腸阻塞類型   : duodenum / small bowel / colon carry the same case-level label (no SBO / LBO split)
Also: list round trip (unit_list_line -> parse_unitlist), list token length, prompt + target + list max length.
usage: python leak_check_Y1.py --root <token_route> --llm <Lingshu-7B> [--out leak_check_Y1.json]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from m4_common import DISEASES  # noqa: E402
from tr_data import REPORT_HEAD, TRDataset, chatml_tr, parse_unitlist, unit_list_line  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--llm", required=True)
ap.add_argument("--out", default="")
a = ap.parse_args()
from transformers import AutoTokenizer  # noqa: E402
tk = AutoTokenizer.from_pretrained(a.llm)
root = Path(a.root)
lay = json.loads((root / "data/unit_layout.json").read_text())
U = lay["units"]
key = [u["key"] for u in U]
ki = {k: i for i, k in enumerate(key)}
res = {"label_set": [], "checks": {}, "stats": {}}
for i, u in enumerate(U):
    for d, src in u["aux"].items():
        res["label_set"].append({"unit": u["key"], "label": u["label"], "disease": d, "source": src,
                                 "in_list": "never (neg semantics: positives masked)" if src == "case_bone" else "if 1"})
bowel = [ki[k] for k in ("duodenum", "small_bowel", "colon")]
asc = [ki[k] for k in ("morison", "perisplenic", "pelvic_recess")]
nonvert = [i for i, u in enumerate(U) if u["aux"].get("fracture") == "case_bone"]
hil = [i for i, u in enumerate(U) if "biliary_ductal_dilation" in u["aux"]]
appx = [i for i, u in enumerate(U) if "appendicitis" in u["aux"]]
D = {d: i for i, d in enumerate(DISEASES)}
bad = Counter()
for sp in ("train", "val"):
    ds = TRDataset(root / f"data/{sp}.jsonl", tk, lay, str(root / "features"), train=False, with_labels=False,
                   aux=True, aux_fx_other="neg")
    npairs, lens, tot, none = [], [], [], 0
    for r in ds.rows:
        assert r["split"] in ("train", "val")
        y = ds.aux_tensor(r).numpy()
        if len({int(y[i, D["bowel_obstruction"]]) for i in bowel}) > 1:
            bad["bowel units disagree"] += 1
        if len({int(y[i, D["ascites"]]) for i in asc}) > 1:
            bad["ascites units disagree"] += 1
        if (y[nonvert, D["fracture"]] == 1).any():
            bad["non-vertebral bone unit positive"] += 1
        line = unit_list_line(lay, y)
        pos = {(int(u), int(d)) for u, d in zip(*np.nonzero(y == 1))}
        got, nb = parse_unitlist(line, lay)
        if got != pos or nb:
            bad["round trip"] += 1
        none += line.endswith(" none")
        npairs.append(len(pos))
        nl = len(tk(line + "\n" + REPORT_HEAD + "\n", add_special_tokens=False)["input_ids"])
        lens.append(nl)
        p = len(tk(chatml_tr(r["prompt"], lay), add_special_tokens=False)["input_ids"])
        t = len(tk(r["target"], add_special_tokens=False)["input_ids"]) + 1
        tot.append(p + t + nl)
    q = lambda v: {k: float(np.percentile(v, x)) for k, x in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}
    res["stats"][sp] = {"rows": len(ds.rows), "rows_list_none": none, "pairs_per_row": q(npairs),
                        "mean_pairs": float(np.mean(npairs)), "list_tokens": q(lens), "total_tokens": q(tot),
                        "n_over_1536": int(sum(x > 1536 for x in tot)), "n_over_1664": int(sum(x > 1664 for x in tot))}
    if sp == "val":
        res["examples"] = [unit_list_line(lay, ds.aux_tensor(r).numpy()) for r in ds.rows[:8]]
    print(sp, json.dumps(res["stats"][sp]), flush=True)
res["checks"] = {
    "units_with_bile_duct_label": [key[i] for i in hil],
    "units_with_appendicitis_label": [key[i] for i in appx],
    "ascites_units": [key[i] for i in asc], "bowel_units": [key[i] for i in bowel],
    "nonvertebral_bone_units": [key[i] for i in nonvert],
    "unit_level_sources": sorted({f"{u['key']}:{d}" for u in U for d, s in u["aux"].items() if s == "unit"}),
    "violations": dict(bad)}
print(json.dumps(res["checks"], indent=1))
for e in res.get("examples", []):
    print("EX", e)
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
sys.exit(1 if bad else 0)
