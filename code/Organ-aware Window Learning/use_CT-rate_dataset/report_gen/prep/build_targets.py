#!/usr/bin/env python3
"""CT-RATE report_gen step 1: volume-keyed target table + per-finding sentence bank statistics (train only).

Inputs (--src): split.csv (owl18), reports_ctrate.json (disease18), full_v6_merged.jsonl (disease18 v6 labels).
Outputs (--out):
  targets_train.jsonl, targets_dev.jsonl       one row per volume (split train / dev of owl18 split.csv):
        volume, scan_id, patient_id, text_id, split, fold, n_patients_text, findings, impression,
        f_sents / i_sents (sentence split of findings / impression),
        d: {finding: {status, quotes, detail, sent: [[part F|I, sentence index], ...]}}, quotes_bad, review_flags
  LOCKED_targets_test_locked.jsonl             same rows for test_locked volumes, field "LOCKED": true. Written only so
        the table is complete; no statistic, bank or template in this script reads them. Never use for training,
        tuning or evaluation until the user unlocks the test split.
  bank_stats.json / bank_stats.md              sentence-bank statistics, train texts only (unique text_id)
  bank_top_sentences.csv                       top sentences per finding x status (train texts only)
  sent_index_train.jsonl                       per unique train findings sentence: key, surface, count, mean relative
        position, citation counts {finding:status: n} -> input of m1_templates.py
Excluded volumes (owl18 exclude) are dropped.
usage: python3 build_targets.py --src <dir> --out <dir>
"""
import argparse
import collections
import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rg_common import FINDINGS, POS, STATUSES, ZH, map_quote, norm_sent, parse_report, sentences, skey  # noqa: E402

TEMPLATE_MIN = 20       # a sentence (normalised) seen in >= 20 train texts counts as a "template sentence"


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vols = [r for r in csv.DictReader(open(os.path.join(a.src, "split.csv"))) if r["split"] != "exclude"]
    reports = json.load(open(os.path.join(a.src, "reports_ctrate.json")))
    need = {r["text_id"] for r in vols}
    lab = {}
    for line in open(os.path.join(a.src, "full_v6_merged.jsonl")):
        r = json.loads(line)
        if r["text_id"] in need:
            lab[r["text_id"]] = {"answer": r["answer"], "quotes_bad": r.get("quotes_bad") or [],
                                 "review_flags": r.get("review_flags") or []}
    pats = collections.defaultdict(set)
    for r in vols:
        pats[r["text_id"]].add(r["patient_id"])

    # ---- per text: sentence split + quote -> sentence mapping (shared by all volumes of the text)
    per_text, unmapped = {}, collections.Counter()
    for tid in need:
        f, i = parse_report(reports[tid]["report"])
        fs, is_ = sentences(f), sentences(i)
        d = {}
        for k in FINDINGS:
            x = lab[tid]["answer"][k]
            sent = []
            for q in x["quotes"]:
                hf = map_quote(q, fs)
                hi = [] if hf else map_quote(q, is_)
                sent += [["F", j] for j in hf] + [["I", j] for j in hi]
                if not hf and not hi:
                    unmapped[k] += 1
            d[k] = {"status": x["status"], "quotes": x["quotes"], "detail": x["detail"],
                    "sent": [list(t) for t in dict.fromkeys(tuple(s) for s in sent)]}
        per_text[tid] = {"findings": f, "impression": i, "f_sents": fs, "i_sents": is_, "d": d}

    fh = {"train": open(os.path.join(a.out, "targets_train.jsonl"), "w"),
          "dev": open(os.path.join(a.out, "targets_dev.jsonl"), "w"),
          "test_locked": open(os.path.join(a.out, "LOCKED_targets_test_locked.jsonl"), "w")}
    nvol = collections.Counter()
    for r in vols:
        t = per_text[r["text_id"]]
        row = {"volume": r["volume"], "scan_id": r["scan_id"], "patient_id": r["patient_id"], "text_id": r["text_id"],
               "split": r["split"], "fold": r["fold"], "age": r["age"], "sex": r["sex"],
               "n_patients_text": len(pats[r["text_id"]]), **t,
               "quotes_bad": lab[r["text_id"]]["quotes_bad"], "review_flags": lab[r["text_id"]]["review_flags"]}
        if r["split"] == "test_locked":
            row["LOCKED"] = True
        fh[r["split"]].write(json.dumps(row, ensure_ascii=False) + "\n")
        nvol[r["split"]] += 1
    for f in fh.values():
        f.close()

    # ---- statistics: TRAIN texts only (unique text_id of train volumes); test_locked never enters below
    train_t = sorted({r["text_id"] for r in vols if r["split"] == "train"})
    dev_t = {r["text_id"] for r in vols if r["split"] == "dev"}
    st = {"n_volumes": dict(nvol), "n_train_texts": len(train_t), "n_dev_texts": len(dev_t),
          "train_texts_also_in_dev": len(set(train_t) & dev_t), "quote_unmapped_all_texts": dict(unmapped)}
    # report structure
    fw = [len(per_text[t]["findings"].split()) for t in train_t]
    iw = [len(per_text[t]["impression"].split()) for t in train_t]
    fn = [len(per_text[t]["f_sents"]) for t in train_t]
    cov = []
    for t in train_t:
        n = len(per_text[t]["f_sents"])
        cited = {j for k in FINDINGS for p, j in per_text[t]["d"][k]["sent"] if p == "F"}
        if n:
            cov.append(len(cited) / n)
    shared_vol = sum(1 for r in vols if r["split"] == "train" and len(pats[r["text_id"]]) > 1)
    st["report"] = {"findings_words": {"median": statistics.median(fw), "p10": pct(fw, .1), "p90": pct(fw, .9)},
                    "impression_words": {"median": statistics.median(iw), "p10": pct(iw, .1), "p90": pct(iw, .9)},
                    "findings_sentences": {"median": statistics.median(fn), "p10": pct(fn, .1), "p90": pct(fn, .9)},
                    "empty_impression_texts": sum(1 for x in iw if x == 0),
                    "findings_sentence_share_cited_by_18": {"mean": round(statistics.mean(cov), 3),
                                                            "median": round(statistics.median(cov), 3)},
                    "train_volumes_with_text_shared_by_gt1_patient": shared_vol,
                    "train_volumes": nvol["train"]}

    # sentence index over train findings sentences (+ impression for the per-status tables)
    sidx = {}
    occ = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))   # k -> status -> key -> n
    surf = collections.defaultdict(collections.Counter)
    part_cnt = collections.defaultdict(collections.Counter)
    for t in train_t:
        T = per_text[t]
        n = len(T["f_sents"])
        cites = collections.defaultdict(set)
        for k in FINDINGS:
            for p, j in T["d"][k]["sent"]:
                cites[(p, j)].add(f"{k}:{T['d'][k]['status']}")
        for j, s in enumerate(T["f_sents"]):
            key = skey(s)
            e = sidx.setdefault(key, {"n": 0, "pos": [], "cites": collections.Counter(), "uncited": 0})
            e["n"] += 1
            e["pos"].append(j / max(n - 1, 1))
            if cites.get(("F", j)):
                e["cites"]["|".join(sorted(cites[("F", j)]))] += 1
            else:
                e["uncited"] += 1
            surf[key][s] += 1
        for p, ss in (("F", T["f_sents"]), ("I", T["i_sents"])):
            for j, s in enumerate(ss):
                surf[skey(s)][s] += 1 if p == "I" else 0
        for k in FINDINGS:
            x = T["d"][k]
            for p, j in x["sent"]:
                s = (T["f_sents"] if p == "F" else T["i_sents"])[j]
                occ[k][x["status"]][skey(s)] += 1
                part_cnt[(k, x["status"])][p] += 1

    with open(os.path.join(a.out, "sent_index_train.jsonl"), "w") as f:
        for key, e in sorted(sidx.items(), key=lambda kv: -kv[1]["n"]):
            if e["n"] < 3:
                continue
            f.write(json.dumps({"key": key, "surface": norm_sent(surf[key].most_common(1)[0][0]), "n": e["n"],
                                "pos_mean": round(statistics.mean(e["pos"]), 4), "uncited": e["uncited"],
                                "cites": dict(e["cites"])}, ensure_ascii=False) + "\n")

    # per finding x status
    per = {}
    rows = []
    for k in FINDINGS:
        sc = collections.Counter(per_text[t]["d"][k]["status"] for t in train_t)
        quoted = collections.Counter(per_text[t]["d"][k]["status"] for t in train_t if per_text[t]["d"][k]["sent"])
        e = {"status_counts": {s: sc[s] for s in STATUSES},
             "texts_with_mapped_sentence": {s: quoted[s] for s in STATUSES if s != "unmentioned"},
             "explicit_negative_rate": round(sc["absent"] / max(sc["absent"] + sc["unmentioned"], 1), 3)}
        for s in ("present", "probable", "uncertain", "absent"):
            c = occ[k][s]
            tot = sum(c.values())
            if not tot:
                continue
            tmpl = sum(n for key, n in c.items() if sidx.get(key, {}).get("n", 0) >= TEMPLATE_MIN or n >= TEMPLATE_MIN)
            e[s] = {"sentence_occurrences": tot, "distinct": len(c), "top1_share": round(c.most_common(1)[0][1] / tot, 3),
                    "top10_share": round(sum(n for _, n in c.most_common(10)) / tot, 3),
                    "template_share": round(tmpl / tot, 3), "impression_share": round(part_cnt[(k, s)]["I"] / tot, 3)}
            for rank, (key, n) in enumerate(c.most_common(15), 1):
                rows.append({"finding": k, "疾病": ZH[k], "status": s, "rank": rank, "count": n,
                             "share": round(n / tot, 4), "sentence": norm_sent(surf[key].most_common(1)[0][0])})
        # positive sentence length (words), findings + impression, unique sentence occurrences
        L = []
        for t in train_t:
            x = per_text[t]["d"][k]
            if x["status"] in POS:
                for p, j in x["sent"]:
                    L.append(len((per_text[t]["f_sents"] if p == "F" else per_text[t]["i_sents"])[j].split()))
        if L:
            e["positive_sentence_words"] = {"n": len(L), "p10": pct(L, .1), "p25": pct(L, .25), "median": pct(L, .5),
                                            "p75": pct(L, .75), "p90": pct(L, .9), "max": max(L)}
        per[k] = e
    st["per_finding"] = per
    # negatives covering several findings in one sentence
    multi = collections.Counter()
    for key, e in sidx.items():
        for c, n in e["cites"].items():
            ab = [x for x in c.split("|") if x.endswith(":absent")]
            if len(ab) >= 2 and all(x.endswith(":absent") for x in c.split("|")):
                multi[len(ab)] += n
    st["absent_only_sentences_by_n_findings_denied"] = dict(sorted(multi.items()))
    json.dump(st, open(os.path.join(a.out, "bank_stats.json"), "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "bank_top_sentences.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_md(os.path.join(a.out, "bank_stats.md"), st)
    print(json.dumps({k: v for k, v in st.items() if k != "per_finding"}, indent=1, ensure_ascii=False))


def write_md(path, st):
    L = ["# CT-RATE 句庫統計（只用 train 的不重複報告文字；test_locked 未讀）", "",
         f"- volume 數：{st['n_volumes']}；train 不重複報告 {st['n_train_texts']}、dev {st['n_dev_texts']}"
         f"（train 與 dev 共用的報告文字 {st['train_texts_also_in_dev']}）", ""]
    r = st["report"]
    L += ["## 報告結構（train）", "",
          f"- Findings 字數中位數 {r['findings_words']['median']}（p10 {r['findings_words']['p10']}、p90 {r['findings_words']['p90']}）；"
          f"句數中位數 {r['findings_sentences']['median']}（p10 {r['findings_sentences']['p10']}、p90 {r['findings_sentences']['p90']}）",
          f"- Impression 字數中位數 {r['impression_words']['median']}（p10 {r['impression_words']['p10']}、p90 {r['impression_words']['p90']}）；空白 {r['empty_impression_texts']} 份",
          f"- Findings 句子中被 18 類任一類引用的比例：平均 {r['findings_sentence_share_cited_by_18']['mean']}、中位數 {r['findings_sentence_share_cited_by_18']['median']}",
          f"- 報告文字被 >1 位病人共用（範本報告）的 train volume：{r['train_volumes_with_text_shared_by_gt1_patient']} / {r['train_volumes']}",
          f"- 只寫陰性、同一句否定 ≥2 類的句子出現次數（依否定類數）：{st['absent_only_sentences_by_n_findings_denied']}", ""]
    L += ["## 各類 status 與引句", "",
          "| 疾病 | present | probable | uncertain | absent | unmentioned | 明寫陰性率 | 陽性句次數 | 陽性 top1 | 陽性 top10 | 陽性範本句比例 | 陽性在 Impression 比例 | 陰性句次數 | 陰性 top1 | 陰性 top10 | 陰性範本句比例 | 陽性句字數 p10/中位/p90 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in FINDINGS:
        e = st["per_finding"][k]
        sc = e["status_counts"]
        p, n = e.get("present", {}), e.get("absent", {})
        ln = e.get("positive_sentence_words", {})
        L.append(f"| {ZH[k]} | {sc['present']} | {sc['probable']} | {sc['uncertain']} | {sc['absent']} | {sc['unmentioned']} | "
                 f"{e['explicit_negative_rate']} | {p.get('sentence_occurrences', 0)} | {p.get('top1_share', '—')} | {p.get('top10_share', '—')} | "
                 f"{p.get('template_share', '—')} | {p.get('impression_share', '—')} | {n.get('sentence_occurrences', 0)} | {n.get('top1_share', '—')} | "
                 f"{n.get('top10_share', '—')} | {n.get('template_share', '—')} | {ln.get('p10', '—')}/{ln.get('median', '—')}/{ln.get('p90', '—')} |")
    L += ["", "- 明寫陰性率＝absent /（absent＋unmentioned）。範本句＝正規化後在 ≥20 份 train 報告出現的句子。",
          "- top1／top10＝最常見 1／10 種句子佔該 status 引句次數的比例。", ""]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
