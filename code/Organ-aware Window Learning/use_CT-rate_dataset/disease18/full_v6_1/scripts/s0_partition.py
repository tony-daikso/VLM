#!/usr/bin/env python3
"""v6.1 label cleaning, step 0: split the 24,446 report texts into an OPEN pool and a LOCKED pool.

LOCKED = every text_id carried by at least one scan of the official CT-RATE valid split (owl18 test_locked plus the
valid scans that owl18 excludes). This includes the 46 texts shared by official train and valid. Everything else is
OPEN; its role is train (any owl18 train scan), else dev (any dev scan), else exclude.

Only counts are printed. The LOCKED files are only ever read by the automatic pipeline (s1 rules, s2 Qwen, s3 apply),
which prints counts only.
Run on Spark from ~/Desktop/Tony/CT-rate/label_v6_1.
"""
import json
import pandas as pd

split = pd.read_csv("in/split.csv")
tmap = pd.read_csv("in/text_id_map.csv")
tmap["volume"] = tmap.VolumeName.str.replace(".nii.gz", "", regex=False)

locked = set(tmap.loc[tmap.split.str.contains("valid"), "text_id"]) | \
    set(split.loc[(split.official_split == "valid") | (split.split == "test_locked"), "text_id"])
role = {}
for r in ["exclude", "dev", "train"]:  # later wins
    for t in split.loc[split.split == r, "text_id"]:
        role[t] = r
reports = json.load(open("in/reports_ctrate.json"))
allids = list(reports)
open_rows = [(t, role.get(t, "exclude")) for t in allids if t not in locked]
pd.DataFrame(open_rows, columns=["text_id", "role"]).to_csv("work/open_ids.csv", index=False)
with open("work/locked_ids.txt", "w") as f:
    f.write("\n".join(t for t in allids if t in locked) + "\n")

json.dump({t: reports[t] for t, _ in open_rows}, open("work/open_reports.json", "w"))
json.dump({t: reports[t] for t in allids if t in locked}, open("work/locked_reports.json", "w"))

keep = ("text_id", "answer", "review_flags", "quotes_bad")
n = {"open": 0, "locked": 0}
with open("in/full_v6_merged.jsonl") as f, open("work/open_v6.jsonl", "w") as fo, open("work/locked_v6.jsonl", "w") as fl:
    for line in f:
        r = json.loads(line)
        c = {k: r[k] for k in keep}
        if r["text_id"] in locked:
            fl.write(json.dumps(c) + "\n"); n["locked"] += 1
        else:
            fo.write(json.dumps(c) + "\n"); n["open"] += 1
roles = pd.Series([r for _, r in open_rows]).value_counts().to_dict()
print("texts total", len(allids), "| open", len(open_rows), roles, "| locked", len(allids) - len(open_rows))
print("v6 rows written", n)
