#!/usr/bin/env python3
"""SYNTHETIC S6 dry-run inputs (no real report text, no real labels): stands in for targets_v2 / S5 scores / metadata / calib / cue_gt
so build_unit_labels -> build_jsonl -> build_tr_data and a multi-GPU smoke test can run before S5 exists. Train/val ids only.
usage: make_synth_s6.py --m5 $M5 --out $SM/m4 --n-train 48 --n-val 16
Writes <out>/inputs/{targets_v2/targets_{train,val}.jsonl, metadata.csv, scores_trval_prob.csv, measure_calibration.json}, <out>/cue/cue_gt.json
and symlink <out>/features -> feat5. Pass these paths explicitly to the build scripts (never the real m4_5mm/data)."""
import argparse, csv, json, os, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "m4lib"))
from m4_common import DISEASES, RENDER_ORDER

ap = argparse.ArgumentParser()
ap.add_argument("--m5", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n-train", type=int, default=48); ap.add_argument("--n-val", type=int, default=16)
a = ap.parse_args()
rng = random.Random(7)
M5, out = Path(a.m5), Path(a.out)
(out / "inputs/targets_v2").mkdir(parents=True, exist_ok=True); (out / "cue").mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(M5 / "lists/split_trval.csv")))
ids = {"train": [r["study_id"] for r in rows if r["split"] == "train"][:a.n_train],
       "val": [r["study_id"] for r in rows if r["split"] == "val"][:a.n_val]}
SENT = {d: f"Synthetic sentence about {d.replace('_', ' ')} with some neutral filler words to get a realistic token count here." for d in DISEASES}
for sp, L in ids.items():
    with open(out / f"inputs/targets_v2/targets_{sp}.jsonl", "w") as f:
        for cid in L:
            per, lines = {}, []
            for d in RENDER_ORDER:
                st = rng.choices(["pos", "neg", "uncertain", "not_mentioned"], [.2, .6, .1, .1])[0]
                at = {}
                if st == "pos" and d == "hydronephrosis": at = {"side": rng.choice(["left", "right", "bilateral"])}
                if st == "pos" and d == "fracture": at = {"vertebral_levels": [rng.choice(["T12", "L1", "L2"])], "rib_desc": ["left 5th-7th ribs"]}
                if st == "pos" and d == "bowel_obstruction": at = {"type": rng.choice(["SBO", "LBO"])}
                per[d] = {"status": st, "sentence_clean": SENT[d] if st != "not_mentioned" else "", "attributes": at}
                if st != "not_mentioned": lines.append({"clean": SENT[d], "diseases": [d]})
            f.write(json.dumps({"case_id": cid, "split": sp, "diseases": per, "target_lines": lines}) + "\n")
allids = [(sp, c) for sp, L in ids.items() for c in L]
with open(out / "inputs/scores_trval_prob.csv", "w") as f:
    w = csv.writer(f); w.writerow(["study_id", "split"] + DISEASES)
    for sp, c in allids: w.writerow([c, sp] + [f"{rng.random() ** 3:.4f}" for _ in DISEASES])
with open(out / "inputs/metadata.csv", "w") as f:
    w = csv.writer(f); w.writerow(["study id", "phase", "manufacturer", "manufacturermodelname", "Age", "Gender"])
    for sp, c in allids: w.writerow([c, "portal_venous", "SYN", "X", rng.randint(30, 85), rng.choice(["Male", "Female"])])
mcols = next(csv.reader(open(M5 / "feat5/measure_trval.csv")))
cal = {"aaa_cm": {"col": "all_eq_max", "a": 1.0, "b": 0.0}, "spleen_cm": {"col": "all_eq_max", "a": 1.0, "b": 0.0}}
assert "all_eq_max" in mcols
(out / "inputs/measure_calibration.json").write_text(json.dumps(cal))
pools = {d: {"pos": [round(rng.uniform(.3, .9), 2) for _ in range(50)], "neg": [round(rng.uniform(.0, .3), 2) for _ in range(50)]} for d in DISEASES}
lab = {c: [rng.randint(0, 1) for _ in DISEASES] for c in ids["train"]}
(out / "cue/cue_gt.json").write_text(json.dumps({"labels_train": lab, "thresholds": {d: 0.3 for d in DISEASES}, "pools": pools, "meta": {"synthetic": True}}))
if not (out / "features").exists(): os.symlink(M5 / "feat5", out / "features")
print({sp: len(L) for sp, L in ids.items()}, "->", out)
