"""d117_5mm_full step 3 (CT-rate): merge per-platform outputs into out/ and check completeness.
  sources: out/ (3080 here), out_nano/ (H100, via Spark), out_spark/ (GB10, from Spark out/)
  --merge : report ids present in >1 source (by emb5x); move files of out_nano / out_spark into out/ (never overwrite; a
            duplicate is kept in its source dir and reported)
  always  : completeness of the 23,868 rows over emb5 emb5x seg5 aux5 pwall5 quant5; platform per case from aux5 meta
            ('gpu', 'host') -> work/platform.csv; summary -> results/merge_summary.json
usage: python -B merge_collect.py [--merge]"""
import json
import os
import shutil
import sys
from collections import Counter

import numpy as np
import pandas as pd

D = "/media/daikso/Tony/CT-rate/owl18/d117_5mm_full"
SUB = {"emb5": ".npz", "emb5x": ".npz", "seg5": ".b2", "aux5": ".npz", "pwall5": ".b2", "quant5": ".json"}
SRC = ["out", "out_nano", "out_spark"]


def ids_in(d, sub, ext):
    p = f"{D}/{d}/{sub}"
    if not os.path.isdir(p):
        return set()
    return {f[: -len(ext)] for f in os.listdir(p) if f.endswith(ext) and ".tmp" not in f}


def main():
    rows = [l.strip() for l in open(D + "/lists/ids_rows_all.txt") if l.strip()]
    summ = {}
    if "--merge" in sys.argv:
        have = {s: ids_in(s, "emb5x", ".npz") for s in SRC}
        cnt = Counter(i for s in SRC for i in have[s])
        dup = sorted(i for i, c in cnt.items() if c > 1)
        summ["sources_emb5x"] = {s: len(v) for s, v in have.items()}
        summ["duplicates"] = dup
        print("sources", summ["sources_emb5x"], "duplicates", len(dup), dup[:10])
        moved = Counter()
        for s in SRC[1:]:
            for sub, ext in SUB.items():
                os.makedirs(f"{D}/out/{sub}", exist_ok=True)
                for i in ids_in(s, sub, ext):
                    src, dst = f"{D}/{s}/{sub}/{i}{ext}", f"{D}/out/{sub}/{i}{ext}"
                    if os.path.exists(dst):
                        continue
                    shutil.move(src, dst)
                    moved[f"{s}/{sub}"] += 1
        summ["moved"] = dict(moved)
        print("moved", dict(moved))
    have = {sub: ids_in("out", sub, ext) for sub, ext in SUB.items()}
    miss = {sub: sorted(set(rows) - v) for sub, v in have.items()}
    summ["n_rows"] = len(rows)
    summ["missing"] = {sub: {"n": len(v), "ids": v[:50]} for sub, v in miss.items()}
    print({k: v["n"] for k, v in summ["missing"].items()})
    P = []
    for i in sorted(have["aux5"] & set(rows)):
        with np.load(f"{D}/out/aux5/{i}.npz") as z:
            m = json.loads(str(z["meta"]))
        P.append({"id": i, "gpu": m.get("gpu", ""), "host": m.get("host", "")})
    P = pd.DataFrame(P)
    P.to_csv(D + "/work/platform.csv", index=False)
    pil = set(l.strip() for l in open(D + "/lists/ids_pilot.txt") if l.strip())
    P["pilot"] = P.id.isin(pil)
    summ["platform_counts"] = P.gpu.value_counts().to_dict()
    summ["platform_by_pilot"] = {str(k): v for k, v in pd.crosstab(P.gpu, P.pilot).to_dict().items()}
    print(summ["platform_counts"], summ["platform_by_pilot"])
    json.dump(summ, open(D + "/results/merge_summary.json", "w"), ensure_ascii=False, indent=1, default=int)


if __name__ == "__main__":
    main()
