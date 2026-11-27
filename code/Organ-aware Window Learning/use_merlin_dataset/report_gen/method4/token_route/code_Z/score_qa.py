#!/usr/bin/env python3
"""Z arms: score direct-question answers (CPU only, aggregates only; no report text written).

held-out (full val): answers -> category by rules, correct = category == reference (fracture: non-vertebral site set
== reference non-vertebral set, as attr_table.py sites_nonvert). Baselines: train-majority answer, Z1-shuffle.
Stats: accuracy + Wilson 95% CI; one-sided exact McNemar (Z1 > majority, Z1 > shuffle); Z2 - Z1 paired bootstrap
95% CI (10,000 resamples) + two-sided exact McNemar; balanced accuracy (mean per-class recall) as a secondary number.
trained (val600, attributes asked in Z1 training): normalised exact match, token F1, yes/no accuracy.

  python score_qa.py --stats data_Z/qa_build_stats.json --arm Z1=infer/qa/Z1/heldout_val.jsonl \
     --arm Z1-shuffle=infer/qa/Z1/heldout_val_shuffle.jsonl --arm Z2=infer/qa/Z2/heldout_val.jsonl \
     --trained Z1=...,Z1-shuffle=...,Z2=... --out results.md --json results.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re

HO = ["ascites.hemorrhagic", "appendicitis.perforated", "biliary_ductal_dilation.site", "fracture.sites_nonvert",
      "bowel_obstruction.type"]
HO_ZH = {"ascites.hemorrhagic": "腹水出血性", "appendicitis.perforated": "闌尾炎穿孔",
         "biliary_ductal_dilation.site": "膽管擴張部位", "fracture.sites_nonvert": "骨折部位－非椎體",
         "bowel_obstruction.type": "腸阻塞類型"}


def yesno(s, pos_word, neg_words):
    s = s.lower().strip()
    if re.match(r"^(yes|yeah)\b", s):
        return "yes"
    if re.match(r"^no\b", s):
        return "no"
    if re.search(neg_words, s):
        return "no"
    if re.search(pos_word, s):
        return "yes"
    return None


def parse(key, ans):
    s = ans.lower()
    if key == "ascites.hemorrhagic":
        return yesno(s, r"hemorrhag|blood|hemoperiton|high[- ]density", r"non-?hemorrhagic|not hemorrhagic|simple|serous")
    if key == "appendicitis.perforated":
        return yesno(s, r"perforat|ruptur", r"non-?perforated|not perforated|without perforation|no perforation|"
                                            r"uncomplicated")
    if key == "biliary_ductal_dilation.site":
        intra = re.search(r"intra", s)
        extra = re.search(r"extra|common bile duct|\bcbd\b|common duct|common hepatic", s)
        if re.search(r"\bboth\b", s) or (intra and extra):
            return "both"
        return "intrahepatic" if intra else "extrahepatic" if extra else None
    if key == "bowel_obstruction.type":
        small = re.search(r"small|\bsbo\b|jejun|ileal|ileum", s)
        large = re.search(r"large|\blbo\b|colon|colonic|sigmoid|cecal|cecum|rectal", s)
        if re.search(r"\bboth\b", s) or (small and large):
            return "both"
        return "SBO" if small else "LBO" if large else None
    if key == "fracture.sites_nonvert":
        out = set()
        if re.search(r"\bribs?\b|costal", s):
            out.add("rib")
        if re.search(r"sacr(um|al)", s):
            out.add("sacrum")
        if re.search(r"pelvi|pubi|ramus|\brami\b|ilium|iliac|ischi|acetabul", s):
            out.add("pelvis")
        if re.search(r"\bhips?\b|femur|femoral|trochant", s):
            out.add("hip_femur")
        if re.search(r"stern|scapul|clavic|humer|coccy|other", s):
            out.add("other")
        return sorted(out)
    raise KeyError(key)


def correct(key, pred, ref):
    if key == "fracture.sites_nonvert":
        return pred is not None and sorted(pred) == sorted(ref)
    return pred == ref


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def binom_sf(k, n):
    """P(X >= k), X ~ Bin(n, .5)"""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def mcnemar_one(a, b):
    """one-sided exact McNemar: H1 a better than b; a, b lists of 0/1 on the same items."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    return binom_sf(n10, n10 + n01), n10, n01


def mcnemar_two(a, b):
    p, n10, n01 = mcnemar_one(a, b)
    q, _, _ = mcnemar_one(b, a)
    return min(1.0, 2 * min(p, q)), n10, n01


def boot_diff(a, b, n=10000, seed=0):
    rnd = random.Random(seed)
    N = len(a)
    ds = []
    for _ in range(n):
        idx = [rnd.randrange(N) for _ in range(N)]
        ds.append(sum(a[i] - b[i] for i in idx) / N)
    ds.sort()
    return ds[int(.025 * n)], ds[int(.975 * n) - 1]


def bal_acc(rows, flags, key):
    by = collections.defaultdict(list)
    for r, f in zip(rows, flags):
        by[json.dumps(r["ref"])].append(f)
    return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else float("nan")


def norm(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9.\s]", " ", s)
    s = re.sub(r"\b(the|a|an|is|are|of|there|it)\b", " ", s)
    return " ".join(s.replace(".", " ").split())


def tok_f1(p, r):
    p, r = norm(p).split(), norm(r).split()
    if not p or not r:
        return float(p == r)
    c = sum((collections.Counter(p) & collections.Counter(r)).values())
    if not c:
        return 0.0
    pr, rc = c / len(p), c / len(r)
    return 2 * pr * rc / (pr + rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--arm", action="append", default=[], help="NAME=heldout answers jsonl")
    ap.add_argument("--trained", action="append", default=[], help="NAME=val600 trained-attribute answers jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    maj = json.load(open(a.stats))["majority"]
    arms = {}
    for x in a.arm:
        n, p = x.split("=", 1)
        arms[n] = [json.loads(l) for l in open(p)]
    names = list(arms)
    base = arms[names[0]]
    keyof = lambda r: (r["case_id"], r["key"])  # noqa: E731
    for n in names:
        assert sorted(map(keyof, arms[n])) == sorted(map(keyof, base)), f"{n}: question set differs"
        arms[n] = {keyof(r): r for r in arms[n]}
    res = {"heldout": {}, "trained": {}}
    L = ["## Held-out 屬性直接問答（val 全量 5,055 中參考有寫該屬性的病例）", "",
         "正確率（Wilson 95% CI）。多數類別＝每題都答 train 最常見的值。p 為單尾 exact McNemar（Z1 > 對照）。", ""]
    hdr = "| 屬性 | n | 多數類別 | " + " | ".join(names) + " | Z1 vs 多數 p | Z1 vs Z1-shuffle p |"
    L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    L2 = ["", "### Balanced accuracy（各參考類別 recall 平均）", "",
          "| 屬性 | 多數類別 | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 2)]
    L3 = ["", "### Z2 − Z1 差距（同一批題目，成對）", "", "| 屬性 | Z1 | Z2 | 差（點） | bootstrap 95% CI | 雙尾 McNemar p |",
          "|---|---|---|---|---|---|"]
    L4 = ["", "### 答案無法對應到類別的比例", "", "| 屬性 | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    for key in HO:
        ks = sorted(k for k in arms[names[0]] if k[1] == key)
        rows = [arms[names[0]][k] for k in ks]
        if not ks:
            continue
        mv = maj[key]["value"]
        fl = {"多數類別": [int(correct(key, mv, r["ref"])) for r in rows]}
        unp = {}
        for n in names:
            preds = [parse(key, arms[n][k]["answer"]) for k in ks]
            fl[n] = [int(correct(key, p, r["ref"])) for p, r in zip(preds, rows)]
            unp[n] = sum(1 for p in preds if p is None or p == []) / len(preds)
        N = len(ks)
        cell = lambda f: f"{100 * sum(f) / N:.1f}%（{sum(f)}/{N}）[{100 * wilson(sum(f), N)[0]:.1f}, {100 * wilson(sum(f), N)[1]:.1f}]"  # noqa: E731
        r = {"n": N, "majority_value": mv, "acc": {n: sum(f) / N for n, f in fl.items()},
             "bal_acc": {n: bal_acc(rows, f, key) for n, f in fl.items()}, "unparsed": unp}
        pm = mcnemar_one(fl["Z1"], fl["多數類別"]) if "Z1" in fl else (float("nan"), 0, 0)
        ps = mcnemar_one(fl["Z1"], fl["Z1-shuffle"]) if "Z1" in fl and "Z1-shuffle" in fl else (float("nan"), 0, 0)
        r["p_z1_gt_majority"], r["p_z1_gt_shuffle"] = pm[0], ps[0]
        L.append(f"| {HO_ZH[key]} | {N} | {cell(fl['多數類別'])} | " + " | ".join(cell(fl[n]) for n in names)
                 + f" | {pm[0]:.3g}（{pm[1]}:{pm[2]}） | {ps[0]:.3g}（{ps[1]}:{ps[2]}） |")
        L2.append(f"| {HO_ZH[key]} | {r['bal_acc']['多數類別']:.3f} | " + " | ".join(f"{r['bal_acc'][n]:.3f}" for n in names) + " |")
        L4.append(f"| {HO_ZH[key]} | " + " | ".join(f"{100 * unp[n]:.1f}%" for n in names) + " |")
        if "Z1" in fl and "Z2" in fl:
            lo, hi = boot_diff(fl["Z2"], fl["Z1"])
            p2 = mcnemar_two(fl["Z2"], fl["Z1"])
            r["z2_minus_z1"] = {"diff": (sum(fl["Z2"]) - sum(fl["Z1"])) / N, "ci": [lo, hi], "p_two": p2[0]}
            L3.append(f"| {HO_ZH[key]} | {100 * sum(fl['Z1']) / N:.1f}% | {100 * sum(fl['Z2']) / N:.1f}% | "
                      f"{100 * (sum(fl['Z2']) - sum(fl['Z1'])) / N:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {p2[0]:.3g} |")
        # prediction distribution per arm (category counts only)
        r["pred_dist"] = {n: collections.Counter(json.dumps(parse(key, arms[n][k]["answer"])) for k in ks).most_common(6)
                          for n in names}
        res["heldout"][key] = r
    L += L2 + (L3 if len(L3) > 4 else []) + L4
    if a.trained:
        L += ["", "## 訓練過的屬性問答（val600，每例最多 3 題，Z1 過濾後的題目）", "",
              "| 組別 | 題數 | 正規化完全一致 | token F1 | 是非題正確率 |", "|---|---|---|---|---|"]
        for x in a.trained:
            n, p = x.split("=", 1)
            rows = [json.loads(l) for l in open(p)]
            em = [int(norm(r["answer"]) == norm(r["a"])) for r in rows]
            f1 = [tok_f1(r["answer"], r["a"]) for r in rows]
            yn = [(r, norm(r["a"]).split()[0]) for r in rows if norm(r["a"]).split()[:1] in (["yes"], ["no"])]
            ynacc = [int(norm(r["answer"]).split()[:1] == [w]) for r, w in yn]
            res["trained"][n] = {"n": len(rows), "em": sum(em) / len(rows), "f1": sum(f1) / len(rows),
                                 "yn_n": len(yn), "yn_acc": sum(ynacc) / max(1, len(yn))}
            L.append(f"| {n} | {len(rows)} | {100 * sum(em) / len(rows):.1f}% | {sum(f1) / len(rows):.3f} | "
                     f"{100 * sum(ynacc) / max(1, len(yn)):.1f}%（n={len(yn)}） |")
    open(a.out, "w").write("\n".join(L) + "\n")
    json.dump(res, open(a.json, "w"), indent=1, ensure_ascii=False, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
