#!/usr/bin/env python3
"""ids[i::N] of the whitelist (optionally a second level j::K for K processes sharing one GPU / node).
usage: shard_ids.py --ids lists/ids_trval.txt --shard i/N [--sub j/K] --out FILE      (--shard may be 'env' = $SLURM_ARRAY_TASK_ID/$NSHARD)
Prints the number of ids.  Also usable as a module: shard(ids, "i/N")."""
import argparse
import os
import sys


def shard(ids, spec):
    i, n = map(int, spec.split("/"))
    assert 0 <= i < n, spec
    return ids[i::n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--sub", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = f"{os.environ['SLURM_ARRAY_TASK_ID']}/{os.environ['NSHARD']}" if a.shard == "env" else a.shard
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    if ids != sorted(ids):
        sys.exit("ids file must be sorted (ids[i::N] must be reproducible)")
    ids = shard(ids, spec)
    if a.sub:
        ids = shard(ids, a.sub)
    open(a.out, "w").write("\n".join(ids) + ("\n" if ids else ""))
    print(len(ids))


if __name__ == "__main__":
    main()
