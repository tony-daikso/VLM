#!/usr/bin/env python3
"""Agent B (11-23), probe_attr/abdomen: read each method-4 feature npz ONCE (sequential, manifest order) and cache only
the OWL units needed for the abdomen attribute probes, only for cases positive (yes / probably_yes) for ascites,
bowel_obstruction, free_air or appendicitis in labels_disease14_all.jsonl (train / val rows; test rows are skipped on
read, the feature manifest has no test rows).

Units cached (token index ranges from features/token_meta.csv):
  organ3 liver, spleen, stomach, small_bowel, colon   (5 windows, mean)
  ru_ascites (12 crops x 10), ru_free_air (8 x 12), ru_bowel (6 x 10), ru_rlq (4 x 10)
Masked tokens are zero-filled. The cache holds no case ids: row r = manifest row index rows.npy[r].

writes <out>/cache_tok.npy (float16 [N, T, 448]), cache_mask.npy (bool [N, T]), cache_rows.npy (int32 manifest rows),
       cache_tokidx.npy (int32 [T] token indices), cache.log
usage (CT-rate, radar env): nice -n 10 ionice -c2 -n7 python cache_units.py --out <dir>
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

BK = Path("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL")
FEAT = BK / "report_gen/m4/features"
LABELS = BK / "data/labels_disease14_all.jsonl"
POS = {"yes", "probably_yes"}
DIS = ["ascites", "bowel_obstruction", "free_air", "appendicitis"]
ORGANS = {"liver", "spleen", "stomach", "small_bowel", "colon"}
RU = {"ru_ascites", "ru_free_air", "ru_bowel", "ru_rlq"}


def token_index():
    idx = []
    for r in csv.DictReader(open(FEAT / "token_meta.csv")):
        if (r["group"] == "organ3" and r["unit"] in ORGANS) or r["group"] in RU:
            idx.append(int(r["tok"]))
    return np.array(idx, np.int32)


def positive_ids():
    out = set()
    for line in open(LABELS):
        r = json.loads(line)
        if r.get("split") not in ("train", "val"):
            continue
        a = r["answer"]
        if isinstance(a, dict) and any(a[d]["category"] in POS for d in DIS):
            out.add(r["study_id"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "cache.log", "a")
    tidx = token_index()
    pos = positive_ids()
    man = list(csv.DictReader(open(FEAT / "manifest.csv")))
    assert all(m["split"] in ("train", "val") for m in man)
    sel = [i for i, m in enumerate(man) if m["study_id"] in pos]
    N, T = len(sel), len(tidx)
    print(f"tokens {T}, cases {N} of {len(man)}", file=log, flush=True)
    tok = np.lib.format.open_memmap(out / "cache_tok.npy", "w+", np.float16, (N, T, 448))
    msk = np.zeros((N, T), bool)
    t0 = time.time()
    for k, i in enumerate(sel):
        z = np.load(FEAT / man[i]["path"])
        m = z["mask"][tidx]
        x = z["tok"][tidx]
        x[~m] = 0
        tok[k] = x
        msk[k] = m
        if (k + 1) % 250 == 0:
            el = time.time() - t0
            print(f"{k + 1}/{N} {el:.0f}s {(k + 1) / el:.1f} files/s eta {(N - k - 1) * el / (k + 1) / 60:.1f} min",
                  file=log, flush=True)
    tok.flush()
    np.save(out / "cache_mask.npy", msk)
    np.save(out / "cache_rows.npy", np.array(sel, np.int32))
    np.save(out / "cache_tokidx.npy", tidx)
    print(f"done {N} cases {time.time() - t0:.0f}s", file=log, flush=True)


if __name__ == "__main__":
    main()
