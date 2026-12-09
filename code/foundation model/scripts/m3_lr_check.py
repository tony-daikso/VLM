#!/usr/bin/env python
"""對 seg 資料表每個資料集抽樣 N 例，檢查左右成對器官的質心 x（RAS：右 > 左）。輸出 JSON 與每集通過率。
  python scripts/m3_lr_check.py --table seg_train.csv --n 8 --out lr_check.json
"""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.data.cache import CacheVolume  # noqa: E402
from fm.seg.labels import NODES, LabelSpace, resolve_dataset  # noqa: E402
from fm.seg.lrcheck import check_lr  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--table", required=True); ap.add_argument("--n", type=int, default=8)
ap.add_argument("--out", required=True); a = ap.parse_args()
t = pd.read_csv(a.table); sp = LabelSpace(NODES, 1); res = {}
for ls, d in t.groupby("label_set"):
    spec = resolve_dataset(ls, sp, ignore_policy=True)
    rows = []
    for _, r in d.head(a.n).iterrows():
        for c in check_lr(CacheVolume(r["mask"]).read_all(), spec, sp):
            rows.append({"uid": r["uid"], **c})
    npair = len({(x["left"], x["right"]) for x in rows})
    res[ls] = {"n_cases": min(a.n, len(d)), "n_pairs_checked": len(rows), "n_distinct_pairs": npair,
               "frac_ok": (sum(x["ok"] for x in rows) / len(rows)) if rows else None,
               "failures": [x for x in rows if not x["ok"]][:20]}
    print(ls, res[ls]["frac_ok"], len(rows), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
