#!/usr/bin/env python3
"""Bone attribute probe, step 1 (Mac): fracture-positive train/val cases -> compact label table.

Labels = reference-report Qwen extraction labels_disease14.jsonl (same file / same detail fields the 21-attribute
evaluation table compares against: fracture.detail.sites / acute / vertebral_compression). Fracture positive =
OWL binarisation (yes | probably_yes). Test rows are skipped before any field is read.
Cue baseline = report_gen/oof/out/scores_trval_prob.csv fracture column (train = Platt-calibrated OOF, val = full-train
model) = the probabilities written into method-4 prompts. Age / sex from metadata.csv (extra baseline).
Output holds case ids -> written only under data/ or the CT-rate Tony folder, never git.
usage: python build_labels.py --out <labels_bone.csv>
"""
import argparse
import csv
import json
import os
from pathlib import Path

MERLIN = Path(os.environ.get("MERLIN_DATA", "/Users/tony.tu/Desktop/戴承智慧/VLM/data/CT/merlin"))
SITE_GROUPS = {"rib": {"rib"}, "vertebra": {"vertebra"}, "pelvis": {"pelvis", "sacrum"}, "other": {"hip_femur", "other"}}

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()

prob = {}
for r in csv.DictReader(open(MERLIN / "report_gen/oof/out/scores_trval_prob.csv")):
    if r["split"] in ("train", "val"):
        prob[r["study_id"]] = r["fracture"]
meta = {r["study id"]: r for r in csv.DictReader(open(MERLIN / "disease14/metadata.csv"))}

rows = []
for line in open(MERLIN / "disease14/labels_disease14.jsonl"):
    d = json.loads(line)
    if d["split"] not in ("train", "val"):
        continue
    f = d["answer"]["fracture"]
    if f["category"] not in ("yes", "probably_yes"):
        continue
    dt = f.get("detail") or {}
    sites = set(dt.get("sites") or [])
    m = meta.get(d["study_id"], {})
    row = {"case_id": d["study_id"], "split": d["split"], "fx_prob": prob.get(d["study_id"], ""),
           "age": m.get("Age", ""), "female": int(m.get("Gender", "") == "Female"),
           "acute": dt.get("acute", ""), "vc": dt.get("vertebral_compression", ""),
           "sites_raw": "|".join(sorted(sites))}
    for g, s in SITE_GROUPS.items():
        row["site_" + g] = int(bool(sites & s))
    rows.append(row)
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows ->", a.out)
