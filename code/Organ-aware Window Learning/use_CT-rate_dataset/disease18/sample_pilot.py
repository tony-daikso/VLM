#!/usr/bin/env python3
"""Pick the pilot text_ids: train-only texts, stratified on the official labels so rare findings are present.

Method (fixed seed):
  1. Candidates = texts whose split is exactly "train" and whose official labels are consistent across the scans
     that share the text.
  2. Findings are visited from the rarest official-positive rate to the most common. For each one, random
     official-positive candidates are added until the sample holds at least --min-pos positives for it.
  3. The rest is filled with a simple random draw from the remaining candidates, up to --n.

Usage:
  python sample_pilot.py --reports reports_ctrate.json --map text_id_map.csv \
      --labels train_predicted_labels.csv --n 100 --min-pos 5 --seed 20261111 --out pilot_ids.txt
"""
import argparse
import json
import random

from official_labels import FINDINGS, ZH, load_official


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--labels", action="append", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--min-pos", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    reports = json.load(open(a.reports, encoding="utf-8"))
    official = load_official(a.map, a.labels)
    train_only = [t for t, r in reports.items() if r["split"] == "train"]
    cand = [t for t in train_only if t in official and all(v is not None for v in official[t].values())]
    print(f"{len(reports)} texts, {len(train_only)} train-only, {len(cand)} candidates "
          f"({len(train_only) - len(cand)} dropped: missing or conflicting official labels)")

    rng = random.Random(a.seed)
    prev = {k: sum(official[t][k] for t in cand) / len(cand) for k in FINDINGS}
    picked, picked_set = [], set()
    for k in sorted(FINDINGS, key=prev.get):
        have = sum(official[t][k] for t in picked)
        pool = [t for t in cand if official[t][k] and t not in picked_set]
        rng.shuffle(pool)
        for t in pool[: max(0, a.min_pos - have)]:
            picked.append(t)
            picked_set.add(t)
    n_strat = len(picked)
    rest = [t for t in cand if t not in picked_set]
    rng.shuffle(rest)
    for t in rest[: max(0, a.n - n_strat)]:
        picked.append(t)
    with open(a.out, "w") as f:
        f.write("\n".join(picked) + "\n")

    print(f"picked {len(picked)}: {n_strat} from stratification, {len(picked) - n_strat} random -> {a.out}")
    print(f"{'finding':36s} {'train prevalence':>16s} {'pilot positives':>16s}")
    for k in FINDINGS:
        print(f"{ZH[k]}\t{k:36s} {prev[k]:16.3f} {sum(official[t][k] for t in picked):16d}")


if __name__ == "__main__":
    main()
