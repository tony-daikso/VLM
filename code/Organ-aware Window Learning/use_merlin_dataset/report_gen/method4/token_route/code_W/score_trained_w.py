#!/usr/bin/env python3
"""W arms: image dependence on trained-attribute QA (val600) — own image vs other image, paired one-sided exact McNemar
per question type (check-B types of score_qa_checkB.py). CPU, aggregates only.
  python score_trained_w.py --pair W1=own.jsonl:other.jsonl ... --out x.md --json x.json"""
import argparse
import json

from score_qa import mcnemar_one, norm
from score_qa_checkB import first, qtype

ap = argparse.ArgumentParser()
ap.add_argument("--pair", action="append", required=True, help="NAME=own.jsonl:other.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--json", required=True)
a = ap.parse_args()
GZ = {("presence", True): "有無題－14 個 cue 疾病", ("presence", False): "有無題－其他發現",
      ("detail", True): "細節題－14 個 cue 疾病", ("detail", False): "細節題－其他發現"}
L = ["## 訓練過的屬性（val600）：自己影像 vs 別人影像（皆無 cue）", "",
     "是非題＝參考以 yes/no 開頭，比第一個字；細節題（非是非）＝正規化完全一致。p＝單尾 exact McNemar（自己 > 別人），括號＝勝:負。", "",
     "| 組 | 題型 | n | 自己影像 | 別人影像 | 差（點） | p（勝:負） |", "|---|---|---|---|---|---|---|"]
res = {}
for x in a.pair:
    n, ps = x.split("=", 1)
    po, pt = ps.split(":")
    own = {(r["case_id"], r["q"]): r for r in map(json.loads, open(po))}
    oth = {(r["case_id"], r["q"]): r for r in map(json.loads, open(pt))}
    ks = sorted(own)
    assert sorted(oth) == ks
    res[n] = {}
    for g, lab in list(GZ.items()) + [("all", "全部")]:
        sel = [k for k in ks if g == "all" or (qtype(own[k])[0], qtype(own[k])[1] is not None) == g]
        yn = [k for k in sel if first(own[k]["a"]) in ("yes", "no")]
        if g != "all" and g[0] == "presence":
            f1 = [int(first(own[k]["answer"]) == first(own[k]["a"])) for k in yn]
            f2 = [int(first(oth[k]["answer"]) == first(oth[k]["a"])) for k in yn]
        else:
            f1 = [int(norm(own[k]["answer"]) == norm(own[k]["a"])) for k in sel]
            f2 = [int(norm(oth[k]["answer"]) == norm(oth[k]["a"])) for k in sel]
        if not f1:
            continue
        p, w, l = mcnemar_one(f1, f2)
        res[n][lab] = {"n": len(f1), "own": sum(f1) / len(f1), "other": sum(f2) / len(f2), "p": p, "win": w, "loss": l}
        L.append(f"| {n} | {lab} | {len(f1)} | {100 * sum(f1) / len(f1):.1f}% | {100 * sum(f2) / len(f2):.1f}% | "
                 f"{100 * (sum(f1) - sum(f2)) / len(f1):+.1f} | {p:.2g}（{w}:{l}） |")
open(a.out, "w").write("\n".join(L) + "\n")
json.dump(res, open(a.json, "w"), indent=1, ensure_ascii=False)
print("\n".join(L))
