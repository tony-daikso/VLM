#!/usr/bin/env python3
"""Extend the 100 pilot text_ids to --n (500): keep the existing ids first, then add train-only texts.

Same method as sample_pilot.py, applied on top of the kept ids (fixed seed):
  1. Candidates = texts whose split is exactly "train", official labels consistent across the scans sharing the
     text, and not already in --keep.
  2. Findings are visited from the rarest official-positive rate to the most common; random official-positive
     candidates are added until the whole sample (kept + new) holds at least --min-pos positives for it.
  3. The rest is a simple random draw from the remaining candidates, up to --n.

Usage (run next to official_labels.py / run_disease18.py):
  python sample_pilot500.py --reports reports_ctrate.json --map text_id_map.csv \
      --labels train_predicted_labels.csv --keep pilot_ids.txt --n 500 --min-pos 25 --seed 20261112 \
      --out pilot500_ids.txt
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
    ap.add_argument("--keep", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--min-pos", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    reports = json.load(open(a.reports, encoding="utf-8"))
    official = load_official(a.map, a.labels)
    keep = [l.strip() for l in open(a.keep) if l.strip()]
    cand_all = [t for t, r in reports.items() if r["split"] == "train" and t in official
                and all(v is not None for v in official[t].values())]
    prev = {k: sum(official[t][k] for t in cand_all) / len(cand_all) for k in FINDINGS}
    picked, picked_set = list(keep), set(keep)
    cand = [t for t in cand_all if t not in picked_set]
    rng = random.Random(a.seed)
    for k in sorted(FINDINGS, key=prev.get):
        have = sum(official.get(t, {}).get(k) or 0 for t in picked)
        pool = [t for t in cand if official[t][k] and t not in picked_set]
        rng.shuffle(pool)
        for t in pool[: max(0, a.min_pos - have)]:
            picked.append(t)
            picked_set.add(t)
    n_strat = len(picked) - len(keep)
    rest = [t for t in cand if t not in picked_set]
    rng.shuffle(rest)
    picked += rest[: max(0, a.n - len(picked))]
    assert len(picked) == len(set(picked)) == a.n and picked[: len(keep)] == keep
    with open(a.out, "w") as f:
        f.write("\n".join(picked) + "\n")
    print(f"{len(cand_all)} train-only candidates; kept {len(keep)}, +{n_strat} stratified, "
          f"+{len(picked) - len(keep) - n_strat} random = {len(picked)} -> {a.out}")
    for k in FINDINGS:
        print(f"{ZH[k]}\t{k:36s} train prevalence {prev[k]:.3f}  positives in sample "
              f"{sum(official.get(t, {}).get(k) or 0 for t in picked)}")


if __name__ == "__main__":
    main()
