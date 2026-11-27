#!/usr/bin/env python3
"""CT-RATE method 4 dataset builder (replaces Merlin build_jsonl.py): prep targets + leak-free classifier scores -> jsonl.

Inputs:
  --targets   report_gen/prep build_targets.py targets_train.jsonl targets_dev.jsonl (test_locked file is refused)
  --scores    volume-keyed csv(s) with the 18 finding columns: train = 5-fold OOF, dev = full-train model
              (now: owl18 radar_probe/organ_gate/{oof,dev}_scores.csv; later the A6000 calibrated RADAR / OWL scores)
  --manifest  pack_radar.py manifest.csv (optional; without it feature_path = <feat-root>main/<volume>.npz)
Output rows (<out>/train.jsonl, <out>/val.jsonl; dev is written as split "val" so the Merlin train/infer code applies):
  case_id (= volume), split, feature_path, prompt (one "<image>" marker), target, target_diseases, n_patients_text
Target modes (--target-mode):
  findings_full (default)  every findings sentence in report order, one per line, tagged with the findings that cite it
                           ("[lung_nodule,lung_opacity] ...") or [other] when none of the 18 cites it
  findings_18              only the sentences cited by at least one finding (Merlin-style 14-class targets)
Optional --drop-comparison removes [other] sentences that only speak of a previous exam (default: keep the wording).
The rows contain CT-RATE report text (public dataset, CC BY-NC-SA): build on the server, never commit.
usage: python build_jsonl_ctrate.py --targets targets_train.jsonl targets_dev.jsonl --scores oof.csv dev.csv --out <dir>
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m4_common import DISEASES, NAME, OTHER_TAG, RENDER_ORDER  # noqa: E402

COMPARE = re.compile(r"previous|compared|comparison|prior exam|control exam|current exam|present exam", re.I)
TAGS_TXT = ", ".join(DISEASES)


def make_target(row, mode, drop_cmp):
    cites = {}
    for d in DISEASES:
        for part, j in row["d"][d]["sent"]:
            if part == "F":
                cites.setdefault(j, set()).add(d)
    lines, ds = [], set()
    for j, s in enumerate(row["f_sents"]):
        tags = sorted(cites.get(j, ()), key=RENDER_ORDER.index)
        if not tags:
            if mode == "findings_18" or (drop_cmp and COMPARE.search(s)):
                continue
            tags = [OTHER_TAG]
        lines.append(f"[{','.join(tags)}] {s}")
        ds.update(t for t in tags if t != OTHER_TAG)
    return "\n".join(lines), sorted(ds, key=RENDER_ORDER.index)


def make_prompt(row, probs):
    parts = ["Chest CT."]
    age = row.get("age") or ""
    sex = {"M": "male", "F": "female"}.get((row.get("sex") or "").strip().upper(), "")
    try:
        age = f"{int(round(float(age)))}-year-old"
    except ValueError:
        age = ""
    demo = " ".join(x for x in (age, sex) if x)
    if demo:
        parts.append(f"Patient: {demo}.")
    parts.append("<image>")
    if probs:
        parts.append("Image classifier probabilities (0-1): " +
                     "; ".join(f"{NAME[d]} {probs[d]:.2f}" for d in DISEASES if probs.get(d) is not None) + ".")
    parts.append("Write the FINDINGS section of this chest CT report in the department's usual wording, one sentence "
                 "per line. Start each line with the tag(s) of the findings it covers in brackets (" + TAGS_TXT +
                 ") or [other] for any other sentence.")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--feat-root", default="/home/advantech/Desktop/Tony/VLM/ctrate_report_gen/features/")
    ap.add_argument("--target-mode", default="findings_full", choices=["findings_full", "findings_18"])
    ap.add_argument("--drop-comparison", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    probs = {}
    for sf in a.scores:
        for r in csv.DictReader(open(sf)):
            probs[r["volume"]] = {d: round(float(r[d]), 4) for d in DISEASES if r.get(d) not in (None, "")}
    man = {r["study_id"]: r for r in csv.DictReader(open(a.manifest))} if a.manifest else {}
    os.makedirs(a.out, exist_ok=True)
    fh, st, tw = {}, {}, {}
    for tf in a.targets:
        if "LOCKED" in os.path.basename(tf):
            raise SystemExit(f"{tf}: test_locked is locked")
        for n, line in enumerate(open(tf)):
            if a.limit and n >= a.limit:
                break
            r = json.loads(line)
            sp = {"train": "train", "dev": "val"}.get(r["split"])
            if sp is None:
                raise SystemExit(f"{r['volume']}: split {r['split']!r} refused (train/dev only)")
            s = st.setdefault(sp, {"rows": 0, "written": 0, "no_scores": 0, "no_features": 0, "empty_target": 0})
            s["rows"] += 1
            cid = r["volume"]
            if cid not in probs:
                s["no_scores"] += 1
            if man and cid not in man:
                s["no_features"] += 1
                continue
            tgt, tds = make_target(r, a.target_mode, a.drop_comparison)
            s["empty_target"] += int(not tgt)
            s["written"] += 1
            tw.setdefault(sp, []).append(len(tgt.split()))
            row = {"case_id": cid, "split": sp, "text_id": r["text_id"], "n_patients_text": r["n_patients_text"],
                   "feature_path": a.feat_root + (man[cid]["path"] if man else f"main/{cid}.npz"),
                   "n_valid": int(man[cid]["n_valid"]) if man else None,
                   "prompt": make_prompt(r, probs.get(cid)), "target": tgt, "target_diseases": tds}
            if sp not in fh:
                fh[sp] = open(Path(a.out) / f"{sp}.jsonl", "w")
            fh[sp].write(json.dumps(row, ensure_ascii=False) + "\n")
    for f in fh.values():
        f.close()
    for sp, v in tw.items():
        st[sp]["target_words"] = {"mean": round(statistics.mean(v), 1), "max": max(v)}
    st["_args"] = vars(a)
    json.dump(st, open(Path(a.out) / "build_stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
