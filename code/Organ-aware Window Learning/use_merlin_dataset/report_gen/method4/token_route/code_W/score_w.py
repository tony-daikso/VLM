#!/usr/bin/env python3
"""W arms: score held-out direct QA (full val) and balanced 14-disease presence QA (val600). CPU, aggregates only.

  python score_w.py --stats data_Z/qa_build_stats.json \
     --ho W1=infer/qa/W1/heldout_val_nocue.jsonl --ho W1-shuf=infer/qa/W1/heldout_val_shufimg_nocue.jsonl ... \
     --test W1:W1-shuf --test W2:W2-shuf ... --table "無 cue=Z1-nc,Z2-nc,W1,W1-shuf,W2,W2-shuf" \
     --presence W1=infer/qa/W1/presence_val600_nocue.jsonl ... --out W_qa.md --json W_qa.json
Per attribute: accuracy and balanced accuracy (mean per-reference-class recall; majority = train-majority answer).
Tests per --test A:CTRL: one-sided exact McNemar on accuracy (A > majority, A > CTRL) and one-sided paired bootstrap
(10,000 resamples of the questions) on balanced accuracy (A > majority, A > CTRL). Success cell = BA bootstrap p < .05
against both majority and CTRL.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_qa import HO, HO_ZH, correct, mcnemar_one, parse  # noqa: E402

PROBE_BA = {"ascites.hemorrhagic": .68, "appendicitis.perforated": .70, "bowel_obstruction.type": .48,
            "biliary_ductal_dilation.site": .51, "fracture.sites_nonvert": .07}
PROBE_AUC = {"ascites.hemorrhagic": .79, "appendicitis.perforated": .81, "bowel_obstruction.type": .85,
             "biliary_ductal_dilation.site": .72, "fracture.sites_nonvert": .69}
DZH = {"hepatic_steatosis": "脂肪肝", "surgically_absent_gallbladder": "膽囊切除術後", "splenomegaly": "脾腫大",
       "hydronephrosis": "腎水腫", "abdominal_aortic_aneurysm": "腹主動脈瘤", "atherosclerosis": "動脈粥樣硬化",
       "osteopenia": "骨質減少", "bowel_obstruction": "腸阻塞", "appendicitis": "闌尾炎", "ascites": "腹水",
       "free_air": "游離氣體", "gallstones": "膽結石", "biliary_ductal_dilation": "膽管擴張", "fracture": "骨折"}


def ba(classes, flags, idx=None):
    by = collections.defaultdict(list)
    for i in (range(len(flags)) if idx is None else idx):
        by[classes[i]].append(flags[i])
    return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else float("nan")


def boot_ba(classes, fa, fb, n=10000, seed=0):
    """one-sided p for BA(a) > BA(b), paired resampling of questions"""
    rnd = random.Random(seed)
    N = len(fa)
    le = 0
    for _ in range(n):
        idx = [rnd.randrange(N) for _ in range(N)]
        if ba(classes, fa, idx) - ba(classes, fb, idx) <= 0:
            le += 1
    return (le + 1) / (n + 1)


def yn(s):
    w = s.lower().strip().split()
    return "yes" if w and w[0].startswith("yes") else "no" if w and w[0].startswith("no") else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--ho", action="append", default=[])
    ap.add_argument("--test", action="append", default=[], help="ARM:CONTROL")
    ap.add_argument("--table", action="append", default=[], help="TITLE=arm,arm,...")
    ap.add_argument("--presence", action="append", default=[])
    ap.add_argument("--ptest", action="append", default=[], help="ARM:CONTROL for the presence set")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--nboot", type=int, default=10000)
    a = ap.parse_args()
    maj = json.load(open(a.stats))["majority"]
    arms = {}
    for x in a.ho:
        n, p = x.split("=", 1)
        arms[n] = {(r["case_id"], r["key"]): r for r in map(json.loads, open(p))}
    names = list(arms)
    keys0 = sorted(arms[names[0]]) if names else []
    for n in names:
        assert sorted(arms[n]) == keys0, f"{n}: question set differs"
    res = {"heldout": {}, "presence": {}}
    L = []
    flags, classes = {}, {}
    for key in HO:
        ks = [k for k in keys0 if k[1] == key]
        rows = [arms[names[0]][k] for k in ks]
        cl = [json.dumps(r["ref"]) for r in rows]
        classes[key] = cl
        fl = {"多數類別": [int(correct(key, maj[key]["value"], r["ref"])) for r in rows]}
        for n in names:
            fl[n] = [int(correct(key, parse(key, arms[n][k]["answer"]), r["ref"])) for k, r in zip(ks, rows)]
        flags[key] = fl
        res["heldout"][key] = {"n": len(ks), "acc": {n: sum(f) / len(f) for n, f in fl.items()},
                               "ba": {n: ba(cl, f) for n, f in fl.items()},
                               "pred_dist": {n: collections.Counter(json.dumps(parse(key, arms[n][k]["answer"]))
                                                                    for k in ks).most_common(5) for n in names}}
    for t in a.table:
        title, cols = t.split("=", 1)
        cols = cols.split(",")
        L += [f"## Held-out 屬性直接問答（{title}）：正確率／balanced accuracy", "",
              "| 屬性 | n | 多數類別 | " + " | ".join(cols) + " | probe BA |", "|" + "---|" * (len(cols) + 4)]
        for key in HO:
            r = res["heldout"][key]
            L.append(f"| {HO_ZH[key]} | {r['n']} | {100 * r['acc']['多數類別']:.1f}% / {r['ba']['多數類別']:.3f} | "
                     + " | ".join(f"{100 * r['acc'][c]:.1f}% / {r['ba'][c]:.3f}" for c in cols)
                     + f" | {PROBE_BA[key]:.2f} |")
        L.append("")
    if a.test:
        L += ["## 顯著性（單尾）：McNemar＝正確率；bootstrap＝balanced accuracy（10,000 次成對重抽）", "",
              "| 組 | 屬性 | BA | 對照 BA | McNemar vs 多數 p（勝:負） | McNemar vs 對照 p（勝:負） | BA boot vs 多數 p | "
              "BA boot vs 對照 p | 通過 |", "|---|---|---|---|---|---|---|---|---|"]
        for t in a.test:
            arm, ctrl = t.split(":")
            npass = 0
            res.setdefault("tests", {})[t] = {}
            for key in HO:
                fl, cl = flags[key], classes[key]
                pm = mcnemar_one(fl[arm], fl["多數類別"])
                pc = mcnemar_one(fl[arm], fl[ctrl])
                bm = boot_ba(cl, fl[arm], fl["多數類別"], a.nboot)
                bc = boot_ba(cl, fl[arm], fl[ctrl], a.nboot)
                ok = bm < .05 and bc < .05
                npass += ok
                res["tests"][t][key] = {"mcnemar_maj": pm, "mcnemar_ctrl": pc, "boot_ba_maj": bm, "boot_ba_ctrl": bc,
                                        "pass": ok}
                L.append(f"| {arm} | {HO_ZH[key]} | {ba(cl, fl[arm]):.3f} | {ba(cl, fl[ctrl]):.3f} | {pm[0]:.3g}（{pm[1]}:{pm[2]}） | "
                         f"{pc[0]:.3g}（{pc[1]}:{pc[2]}） | {bm:.3g} | {bc:.3g} | {'✔' if ok else '✗'} |")
            res["tests"][t]["n_pass"] = npass
            L.append(f"| **{arm}** | **通過 {npass}/5**（對照 {ctrl}） | | | | | | | |")
        L.append("")
    if a.presence:
        P = {}
        for x in a.presence:
            n, p = x.split("=", 1)
            P[n] = {(r["case_id"], r["key"]): r for r in map(json.loads, open(p))}
        pn = list(P)
        k0 = sorted(P[pn[0]])
        L += ["## 14 病有無題（val600 平衡題組，無 cue）：balanced accuracy", "",
              "| 疾病 | n（陽:陰） | " + " | ".join(pn) + " |", "|" + "---|" * (len(pn) + 2)]
        pf, pc = {}, {}
        allf = {n: [] for n in pn}
        allc = []
        for d in DZH:
            ks = [k for k in k0 if k[1] == d]
            if not ks:
                continue
            cl = [P[pn[0]][k]["ref"] for k in ks]
            fl = {n: [int(yn(P[n][k]["answer"]) == P[n][k]["ref"]) for k in ks] for n in pn}
            pf[d], pc[d] = fl, cl
            for n in pn:
                allf[n] += fl[n]
            allc += [d + ":" + c for c in cl]
            res["presence"][d] = {"n": len(ks), "ba": {n: ba(cl, fl[n]) for n in pn},
                                  "yes_rate": {n: sum(yn(P[n][k]["answer"]) == "yes" for k in ks) / len(ks) for n in pn}}
            L.append(f"| {DZH[d]} | {cl.count('yes')}:{cl.count('no')} | " + " | ".join(f"{res['presence'][d]['ba'][n]:.3f}" for n in pn) + " |")
        mean = {n: sum(res["presence"][d]["ba"][n] for d in pf) / len(pf) for n in pn}
        res["presence"]["_mean_ba"] = mean
        L.append("| **平均（14 病）** | | " + " | ".join(f"**{mean[n]:.3f}**" for n in pn) + " |")
        L.append("| 答 yes 比例（全部） | | " + " | ".join(
            f"{100 * sum(res['presence'][d]['yes_rate'][n] * res['presence'][d]['n'] for d in pf) / sum(res['presence'][d]['n'] for d in pf):.0f}%"
            for n in pn) + " |")
        if a.ptest:
            L += ["", "| 組 vs 對照 | 合併 BA 差 | bootstrap 單尾 p | 個別疾病顯著（p<.05） |", "|---|---|---|---|"]
            for t in a.ptest:
                arm, ctrl = t.split(":")
                nsig = sum(boot_ba(pc[d], pf[d][arm], pf[d][ctrl], 2000) < .05 for d in pf)
                p = boot_ba(allc, allf[arm], allf[ctrl], a.nboot)
                res["presence"].setdefault("_tests", {})[t] = {"diff": ba(allc, allf[arm]) - ba(allc, allf[ctrl]), "p": p,
                                                              "n_sig": nsig}
                L.append(f"| {arm} vs {ctrl} | {ba(allc, allf[arm]) - ba(allc, allf[ctrl]):+.3f} | {p:.3g} | {nsig}/{len(pf)} |")
    Path(a.out).write_text("\n".join(L) + "\n")
    json.dump(res, open(a.json, "w"), indent=1, ensure_ascii=False, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
