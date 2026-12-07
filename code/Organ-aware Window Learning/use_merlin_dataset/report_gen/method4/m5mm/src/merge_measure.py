#!/usr/bin/env python3
"""S3 merge: per-shard csv parts (feat5/parts/<name>_s<i>.csv) -> feat5/<name>.csv for aaa_geom, sp_geom, bd_hu, hu_feats, and the
study-id-aligned merge feat5/measure_trval.csv (study_id, split, all aaa_geom columns, all sp_geom columns that are not in aaa_geom).
(The old merge script is not in the repo; the old file is exactly this id-aligned merge of the two geometry scripts' output.)
Only whitelist ids are kept (anything else is a hard error).  Duplicates across parts are an error.
usage: merge_measure.py --root $M5_ROOT"""
import argparse
import glob
import os
import sys

import pandas as pd

NAMES = ["aaa_geom", "sp_geom", "bd_hu", "hu_feats"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("M5_ROOT", "/mnt/home/tony.tu/Tony/merlin_m4"))
    a = ap.parse_args()
    fd = f"{a.root}/feat5"
    sp = pd.read_csv(f"{a.root}/lists/split_trval.csv", dtype=str)
    white = dict(zip(sp["study_id"], sp["split"]))
    dfs = {}
    for n in NAMES:
        fs = sorted(glob.glob(f"{fd}/parts/{n}_s*.csv"))
        if not fs:
            sys.exit(f"no parts for {n}")
        df = pd.concat([pd.read_csv(f, dtype={"study_id": str}) for f in fs], ignore_index=True)
        if df["study_id"].duplicated().any():
            sys.exit(f"{n}: duplicated study_id across parts")
        out = set(df["study_id"]) - set(white)
        if out:
            sys.exit(f"{n}: {len(out)} ids outside the whitelist")
        df = df.sort_values("study_id").reset_index(drop=True)
        df.to_csv(f"{fd}/{n}.csv", index=False)
        dfs[n] = df
        print(n, len(df), "rows", len(fs), "parts")
    m = dfs["aaa_geom"].merge(dfs["sp_geom"][["study_id"] + [c for c in dfs["sp_geom"].columns if c not in dfs["aaa_geom"].columns]],
                              on="study_id", how="outer")
    m.insert(1, "split", m["study_id"].map(white))
    m.to_csv(f"{fd}/measure_trval.csv", index=False)
    print("measure_trval", len(m), "rows,", len(m.columns), "columns")


if __name__ == "__main__":
    main()
