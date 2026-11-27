#!/usr/bin/env python3
"""U6: one JSON summary of an output dir (train-OOF numbers + selected hyper-parameters from each meta.json; no dev metric)."""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
r = {}
m = json.load(open(os.path.join(a.out, "R4", "meta.json")))
r["R4"] = {k: m[k] for k in ("C_A", "C_B", "C_soft", "oof_A", "oof_B", "oof_cum_ovr", "oof_soft_ovr", "n_feat")}
m = json.load(open(os.path.join(a.out, "R2", "meta.json")))
r["R2"] = {k: m[k] for k in ("C", "oof_auroc_v6", "platt", "n_inputs")}
m = json.load(open(os.path.join(a.out, "R3", "meta.json")))
r["R3"] = {"selection": m["selection"], "oof_M1": m["oof_selected"]["M1 AUROC"], "oof_M1_agematched": m["oof_selected"]["M1 年齡配對"],
           "oof_M4": m["oof_selected"]["M4 AUROC"], "sanity_binary_recipe_oof_D0": m["sanity"]["binary_recipe_oof_D0"]}
r["paths"] = {k: os.path.join(a.out, k) for k in ("R4", "R2", "R3")}
print(json.dumps(r, indent=1, ensure_ascii=False, default=float))
