#!/usr/bin/env python3
"""CT-RATE cue file for --cue-source gt_dropout (train.py) and the error-cue test (infer.py --cue-flip-*).
Same format as the Merlin build_cue_gt.py: labels_train {volume: [18 x 1/0/null]} (TRAIN rows only; v6 binary,
masked/uncertain -> null), thresholds {finding: t_f1}, pools {finding: {pos, neg}} = train OOF scores (2 decimals) of
label-positive volumes >= t and label-negative volumes < t. No report text; ids + labels only (keep on the server).
usage: python build_cue_gt.py --labels labels_disease18.csv --split split.csv --scores <train OOF csv>
                              --thresholds method1/thresholds_provisional.csv --out <dir>
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m4_common import DISEASES  # noqa: E402


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="owl18 labels_disease18.csv (volume, 18 v6 binary, blank = masked)")
    ap.add_argument("--split", required=True, help="owl18 split.csv")
    ap.add_argument("--scores", required=True, help="train OOF scores csv (volume, 18 findings)")
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--threshold-col", default="t_f1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    split = {r["volume"]: r["split"] for r in csv.DictReader(open(a.split))}
    thr = {r["finding"]: float(r[a.threshold_col]) for r in csv.DictReader(open(a.thresholds))}
    assert set(thr) == set(DISEASES)
    labels = {}
    for r in csv.DictReader(open(a.labels)):
        if split.get(r["volume"]) != "train":
            continue                                    # dev / test_locked labels never enter the cue file
        labels[r["volume"]] = [None if r[d] == "" else int(r[d]) for d in DISEASES]
    pools = {d: {"pos": [], "neg": []} for d in DISEASES}
    n = 0
    for r in csv.DictReader(open(a.scores)):
        if split.get(r["volume"]) != "train":
            sys.exit(f"{r['volume']}: non-train row in the OOF score file")
        n += 1
        for k, d in enumerate(DISEASES):
            y = labels[r["volume"]][k]
            if y is None or r.get(d, "") == "":
                continue
            v = round(float(r[d]), 2)
            if y == 1 and v >= thr[d]:
                pools[d]["pos"].append(v)
            elif y == 0 and v < thr[d]:
                pools[d]["neg"].append(v)
    for d in DISEASES:
        for s in ("pos", "neg"):
            pools[d][s].sort()
            assert pools[d][s], f"empty {s} pool for {d}"
    meta = {"labels_md5": md5(a.labels), "scores_md5": md5(a.scores), "thresholds_md5": md5(a.thresholds),
            "n_train_labels": len(labels), "n_train_scores": n,
            "pool_sizes": {d: {s: len(pools[d][s]) for s in ("pos", "neg")} for d in DISEASES}}
    os.makedirs(a.out, exist_ok=True)
    Path(a.out, "cue_gt.json").write_text(json.dumps({"labels_train": labels, "thresholds": thr, "pools": pools,
                                                      "meta": meta}))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
