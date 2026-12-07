#!/usr/bin/env python3
"""Build the id whitelist from the Merlin official split csv.  Test rows are dropped IN MEMORY before anything is written:
lists/ids_trval.txt (sorted study ids, train+val) and lists/split_trval.csv (columns study_id,id,split; train/val rows only).
No test id is ever written, so every later stage can only see the whitelist.
usage: make_lists.py --split-csv split.csv --out-dir lists [--expect 20364 --expect-train 15309 --expect-val 5055]
(the split csv may already be train/val only; --expect* are optional sanity checks, exit 1 on mismatch)"""
import argparse
import csv
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expect", type=int, default=0)
    ap.add_argument("--expect-train", type=int, default=0)
    ap.add_argument("--expect-val", type=int, default=0)
    a = ap.parse_args()
    rows = {}
    for r in csv.DictReader(open(a.split_csv)):
        sid = r.get("study_id") or r.get("id")
        if r["split"] in ("train", "val"):
            rows[sid] = r["split"]
    ids = sorted(rows)
    nt, nv = sum(v == "train" for v in rows.values()), sum(v == "val" for v in rows.values())
    print(f"train {nt} val {nv} total {len(ids)}")
    bad = [(a.expect, len(ids)), (a.expect_train, nt), (a.expect_val, nv)]
    if any(e and e != g for e, g in bad):
        sys.exit(f"count mismatch (expected, got): {bad}")
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "ids_trval.txt"), "w") as f:
        f.write("\n".join(ids) + "\n")
    with open(os.path.join(a.out_dir, "split_trval.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study_id", "id", "split"])
        w.writerows([i, i, rows[i]] for i in ids)


if __name__ == "__main__":
    main()
