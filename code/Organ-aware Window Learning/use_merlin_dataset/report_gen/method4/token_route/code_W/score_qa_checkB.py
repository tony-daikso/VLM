#!/usr/bin/env python3
"""Check B add-on to score_qa.py (CPU, aggregates only): trained-attribute (val600) QA broken down by question type,
and answer-change rates versus the unmodified Z1 run.

Question type = (presence / detail) x (one of the 14 prompt-cue findings / other finding):
  presence : attr == "presence" (yes/no questions about whether something is there)
  detail   : every other attr (size, location, character, severity, type, ...)
  cue14    : the question text names one of the 14 findings on the classifier cue line (keyword rules below)

  python score_qa_checkB.py --arm Z1=...trained_val600.jsonl --arm Z1-shuffle=... ... --heldout Z1=... ... \
     --out logs/Z/qa_results_checkB_types.md --json logs/Z/qa_results_checkB_types.json
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_qa import HO, HO_ZH, norm, parse, tok_f1  # noqa: E402

CUE14 = [  # (Chinese name, regex on the lower-cased question)
    ("脂肪肝", r"steatosis|fatty (liver|infiltration)|hepatic fat"),
    ("膽囊切除", r"gallbladder (present|surgically|absent|removed)|cholecystectomy|surgically absent"),
    ("脾腫大", r"splenomegaly|spleen (enlarged|size)|size of the spleen|enlarged spleen"),
    ("腎水腫", r"hydronephrosis|hydroureteronephrosis|pelvicaliectasis|caliectasis"),
    ("腹主動脈瘤", r"aneurysm"),
    ("動脈粥樣硬化", r"atherosclero|vascular calcification|atherosclerotic"),
    ("骨質減少", r"osteopenia|osteoporosis|bone density|demineraliz"),
    ("腸阻塞", r"obstruction"),
    ("闌尾炎", r"appendicitis"),
    ("腹水", r"ascites|free fluid"),
    ("游離氣體", r"free air|pneumoperitoneum|free intraperitoneal air|extraluminal air"),
    ("膽結石", r"gallstone|cholelithiasis"),
    ("膽管擴張", r"(biliary|bile duct|ductal|cbd|common bile duct).{0,20}dilat|dilat.{0,30}(biliary|bile duct|cbd)"),
    ("骨折", r"fracture"),
]


def qtype(r):
    q = r["q"].lower()
    cue = next((zh for zh, rx in CUE14 if re.search(rx, q)), None)
    kind = "presence" if r.get("attr") == "presence" else "detail"
    return kind, cue


def first(s):
    w = norm(s).split()
    return w[0] if w else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", default=[], help="NAME=trained val600 answers jsonl (first = reference)")
    ap.add_argument("--heldout", action="append", default=[], help="NAME=held-out answers jsonl (first = reference)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    res = {"trained_types": {}, "trained_change": {}, "heldout_change": {}}
    arms = {}
    for x in a.arm:
        n, p = x.split("=", 1)
        arms[n] = {(r["case_id"], r["q"]): r for r in map(json.loads, open(p))}
    names = list(arms)
    ref = names[0]
    keys = sorted(arms[ref])
    for n in names:
        assert sorted(arms[n]) == keys, f"{n}: question set differs"
    groups = collections.defaultdict(list)
    for k in keys:
        kind, cue = qtype(arms[ref][k])
        groups[(kind, "cue14" if cue else "other")].append(k)
    GZ = {("presence", "cue14"): "有無題－14 個 cue 疾病", ("presence", "other"): "有無題－其他發現",
          ("detail", "cue14"): "細節題－14 個 cue 疾病", ("detail", "other"): "細節題－其他發現"}
    L = ["## 訓練過的屬性問答：依題型拆解（val600，1,799 題）", "",
         "題型：有無題＝attr 為 presence（是非題）；細節題＝其他 attr（大小、位置、性質、嚴重度、類型…）。"
         "「14 個 cue 疾病」＝題目文字提到 prompt 分類器分數那 14 個疾病之一（關鍵字規則）。", "",
         "### 正規化完全一致", "", "| 題型 | 題數 | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 2)]
    LF = ["", "### token F1", "", "| 題型 | 題數 | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 2)]
    LY = ["", "### 是非題正確率（參考答案以 yes / no 開頭的題目）；最後一欄＝全答參考多數（yes 或 no）", "",
          "| 題型 | 是非題數 | " + " | ".join(names) + " | 全答多數 |", "|" + "---|" * (len(names) + 3)]
    LC = ["", f"### 答案與 {ref} 不同的比例（第一個字 yes/no 翻轉率；是非題）", "",
          "| 題型 | 是非題數 | " + " | ".join(n for n in names if n != ref) + " |", "|" + "---|" * (len(names) + 1)]
    order = [("presence", "cue14"), ("presence", "other"), ("detail", "cue14"), ("detail", "other")]
    for g in order + ["all"]:
        ks = keys if g == "all" else groups[g]
        if not ks:
            continue
        lab = "全部" if g == "all" else GZ[g]
        d = {"n": len(ks)}
        em, f1, yn, ch = {}, {}, {}, {}
        ynk = [k for k in ks if first(arms[ref][k]["a"]) in ("yes", "no")]
        for n in names:
            rs = [arms[n][k] for k in ks]
            em[n] = sum(norm(r["answer"]) == norm(r["a"]) for r in rs) / len(rs)
            f1[n] = sum(tok_f1(r["answer"], r["a"]) for r in rs) / len(rs)
            yn[n] = sum(first(arms[n][k]["answer"]) == first(arms[n][k]["a"]) for k in ynk) / max(1, len(ynk))
            ch[n] = sum(first(arms[n][k]["answer"]) != first(arms[ref][k]["answer"]) for k in ynk) / max(1, len(ynk))
        cnt = collections.Counter(first(arms[ref][k]["a"]) for k in ynk)
        majv = cnt.most_common(1)[0] if cnt else ("-", 0)
        d.update(em=em, f1=f1, yn_n=len(ynk), yn_acc=yn, yn_change_vs_ref=ch,
                 yn_majority=(majv[0], majv[1] / max(1, len(ynk))))
        res["trained_types"][lab] = d
        L.append(f"| {lab} | {len(ks)} | " + " | ".join(f"{100 * em[n]:.1f}%" for n in names) + " |")
        LF.append(f"| {lab} | {len(ks)} | " + " | ".join(f"{f1[n]:.3f}" for n in names) + " |")
        LY.append(f"| {lab} | {len(ynk)} | " + " | ".join(f"{100 * yn[n]:.1f}%" for n in names)
                  + f" | {100 * majv[1] / max(1, len(ynk)):.1f}%（{majv[0]}） |")
        LC.append(f"| {lab} | {len(ynk)} | " + " | ".join(f"{100 * ch[n]:.1f}%" for n in names if n != ref) + " |")
    # per cue disease (presence questions only): yes/no accuracy
    LD = ["", "### 有無題－各 cue 疾病的是非題正確率（n ≥ 10）", "",
          "| 疾病 | 是非題數 | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 2)]
    byd = collections.defaultdict(list)
    for k in groups[("presence", "cue14")]:
        if first(arms[ref][k]["a"]) in ("yes", "no"):
            byd[qtype(arms[ref][k])[1]].append(k)
    for zh, _ in CUE14:
        ks = byd.get(zh, [])
        if len(ks) < 10:
            continue
        acc = {n: sum(first(arms[n][k]["answer"]) == first(arms[n][k]["a"]) for k in ks) / len(ks) for n in names}
        res["trained_types"].setdefault("per_cue_disease", {})[zh] = {"n": len(ks), "yn_acc": acc}
        LD.append(f"| {zh} | {len(ks)} | " + " | ".join(f"{100 * acc[n]:.1f}%" for n in names) + " |")
    L += LF + LY + LC + LD
    # held-out: category change vs reference
    if a.heldout:
        ho = {}
        for x in a.heldout:
            n, p = x.split("=", 1)
            ho[n] = {(r["case_id"], r["key"]): r for r in map(json.loads, open(p))}
        hn = list(ho)
        L += ["", f"## Held-out 屬性：答案類別與 {hn[0]} 不同的比例", "",
              "| 屬性 | n | " + " | ".join(hn[1:]) + " |", "|" + "---|" * (len(hn) + 1)]
        for key in HO:
            ks = sorted(k for k in ho[hn[0]] if k[1] == key)
            if not ks:
                continue
            base = [json.dumps(parse(key, ho[hn[0]][k]["answer"])) for k in ks]
            row = {}
            for n in hn[1:]:
                row[n] = sum(json.dumps(parse(key, ho[n][k]["answer"])) != b for k, b in zip(ks, base)) / len(ks)
            res["heldout_change"][key] = row
            L.append(f"| {HO_ZH[key]} | {len(ks)} | " + " | ".join(f"{100 * row[n]:.1f}%" for n in hn[1:]) + " |")
    open(a.out, "w").write("\n".join(L) + "\n")
    json.dump(res, open(a.json, "w"), indent=1, ensure_ascii=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
