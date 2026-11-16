#!/usr/bin/env python3
"""Merge the 7 full_v6 output files, verify, recompute review_flags, write label tables and summary statistics.

Dedup rule: files are read in the fixed order FILES below, lines in file order; only parse_ok lines count; when a
text_id has more than one parse_ok line, the LAST one in that order is kept (same convention as
make_distribution.load_labels). No status is changed. review_flags is recomputed for every kept row with the
current run_disease18.review_flags. A `source` field (file name the kept row came from) is added.

Usage: python3 merge_full_v6.py --raw DIR --out DIR [--extra more.jsonl ...]
"""
import argparse
import collections
import csv
import json
import os
import sys

W = "/datadrive/Tony/ctrate_disease18"
sys.path.insert(0, os.path.join(W, "v6"))
sys.dont_write_bytecode = True
from run_disease18 import FINDINGS, OFFICIAL, STATUSES, binarise, review_flags  # noqa: E402

ZH = {
    "medical_material": "醫療器材", "arterial_wall_calcification": "動脈壁鈣化", "cardiomegaly": "心臟肥大",
    "pericardial_effusion": "心包膜積液", "coronary_artery_wall_calcification": "冠狀動脈鈣化",
    "hiatal_hernia": "食道裂孔疝氣", "lymphadenopathy": "淋巴結腫大", "emphysema": "肺氣腫", "atelectasis": "肺塌陷",
    "lung_nodule": "肺結節", "lung_opacity": "肺浸潤", "pulmonary_fibrotic_sequela": "纖維化後遺症",
    "pleural_effusion": "肋膜積液", "mosaic_attenuation_pattern": "馬賽克衰減",
    "peribronchial_thickening": "支氣管周圍增厚", "consolidation": "實質化", "bronchiectasis": "支氣管擴張",
    "interlobular_septal_thickening": "小葉間隔增厚",
}
assert list(ZH) == FINDINGS
FILES = ["full_v6_l40s.jsonl", "full_v6_l40s2.jsonl", "full_v6_l40s3.jsonl", "full_v6_spark.jsonl",
         "full_v6_spark2.jsonl", "full_v6_a6000.jsonl", "full_v6_a100.jsonl"]
SPLIT_NAME = {"train": "train", "validation": "valid", "train,validation": "both"}


def load_official(map_csv, label_csv):
    """{text_id: {finding: 0 / 1 / None}} from one official csv; None = the scans sharing the text disagree."""
    vol2tid = {}
    with open(map_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            vol2tid[r["VolumeName"]] = r["text_id"]
    seen = {}
    with open(label_csv, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tid = vol2tid.get(r["VolumeName"].strip())
            if tid is None:
                continue
            d = seen.setdefault(tid, {k: set() for k in FINDINGS})
            for k in FINDINGS:
                d[k].add(int(float(r[OFFICIAL[k]])))
    return {tid: {k: (next(iter(v)) if len(v) == 1 else None) for k, v in d.items()} for tid, d in seen.items()}


def kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    if not n:
        return None
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else None


def fmt(x):
    return "" if x is None else "%.3f" % x


def dump(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="append", default=[], help="top-up files, read after FILES")
    ap.add_argument("--check-only", action="store_true", help="stop after the completeness check")
    a = ap.parse_args()
    log = []

    def say(s=""):
        print(s, flush=True)
        log.append(s)

    reports = json.load(open(os.path.join(W, "v2/reports_ctrate.json"), encoding="utf-8"))

    # ---- 1. read, dedup
    kept, allrows = {}, collections.defaultdict(list)  # tid -> row ; tid -> [(file, status tuple)]
    file_stats = []
    paths = [os.path.join(a.raw, f) for f in FILES] + a.extra
    for p in paths:
        name = os.path.basename(p)
        n = badjson = fail = ok = notv2 = 0
        ids = set()
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            n += 1
            try:
                j = json.loads(l)
                assert isinstance(j, dict)
            except Exception:  # noqa: BLE001
                badjson += 1
                continue
            if not j.get("parse_ok"):
                fail += 1
                continue
            if j.get("version") != "v2":
                notv2 += 1
                continue
            ok += 1
            tid = j["text_id"]
            ids.add(tid)
            allrows[tid].append((name, tuple(j["answer"][k]["status"] for k in FINDINGS)))
            j["source"] = name
            kept[tid] = j
        file_stats.append({"file": name, "lines": n, "bad_json_lines": badjson, "parse_fail_lines": fail,
                           "other_version_lines": notv2, "parse_ok_lines": ok, "unique_ids": len(ids),
                           "within_file_dup_lines": ok - len(ids)})
    for s in file_stats:
        s["kept_rows_in_merged"] = sum(r["source"] == s["file"] for r in kept.values())
    say("| 檔案 | 列數 | 壞 JSON 列 | parse 失敗列 | parse_ok 列 | 不重複 id | 檔內重複列 | 合併檔採用列數 |")
    say("|---|---|---|---|---|---|---|---|")
    for s in file_stats:
        say("| %s | %d | %d | %d | %d | %d | %d | %d |" % (s["file"], s["lines"], s["bad_json_lines"],
            s["parse_fail_lines"], s["parse_ok_lines"], s["unique_ids"], s["within_file_dup_lines"],
            s["kept_rows_in_merged"]))
    say("total lines %d, parse_ok lines %d, parse-fail lines %d, bad json %d" % (
        sum(s["lines"] for s in file_stats), sum(s["parse_ok_lines"] for s in file_stats),
        sum(s["parse_fail_lines"] for s in file_stats), sum(s["bad_json_lines"] for s in file_stats)))

    # duplicates
    multi = {t: v for t, v in allrows.items() if len(v) > 1}
    cross = {t: v for t, v in multi.items() if len({f for f, _ in v}) > 1}
    within = {t: v for t, v in multi.items() if len({f for f, _ in v}) < len(v)}

    def incons(d):
        ids = cells = 0
        per = collections.Counter()
        for t, v in d.items():
            diff = [k for i, k in enumerate(FINDINGS) if len({s[i] for _, s in v}) > 1]
            ids += bool(diff)
            cells += len(diff)
            per.update(diff)
        return ids, cells, per
    ci, cc, cper = incons(cross)
    wi, wc, _ = incons(within)
    say("\nids with >1 parse_ok line: %d (cross-file: %d, within one file: %d)" % (len(multi), len(cross), len(within)))
    say("cross-file duplicate ids with any status difference: %d ids, %d cells (of %d ids x 18 = %d cells)" % (
        ci, cc, len(cross), len(cross) * 18))
    say("within-file duplicate ids with any status difference: %d ids, %d cells" % (wi, wc))
    if cper:
        say("cross-file inconsistent cells per finding: " + ", ".join("%s %d" % (ZH[k], n) for k, n in cper.most_common()))
    pairs = collections.Counter(tuple(sorted({f for f, _ in v})) for v in cross.values())
    for k, n in pairs.most_common():
        say("  cross-file dup %s: %d ids" % (" + ".join(k), n))

    # ---- 2. completeness
    have, want = set(kept), set(reports)
    missing, extra = sorted(want - have), sorted(have - want)
    say("\nunique ids %d, reports %d, missing %d, not in reports %d, identical sets: %s" % (
        len(have), len(want), len(missing), len(extra), have == want))
    os.makedirs(a.out, exist_ok=True)
    mp = os.path.join(a.out, "missing_ids.txt")
    if missing:
        open(mp, "w").write("\n".join(missing) + "\n")
    elif os.path.exists(mp):
        os.remove(mp)
    if a.check_only:
        return
    if missing or extra:
        raise SystemExit("id set differs from reports; not writing the merged file")
    splitbad = sum(kept[t].get("split") != reports[t]["split"] for t in kept)
    say("rows whose split field differs from reports_ctrate.json: %d" % splitbad)

    # ---- 3. review_flags recomputed, merged file written in reports order
    changed = 0
    order = list(reports)
    with open(os.path.join(a.out, "full_v6_merged.jsonl"), "w", encoding="utf-8") as f:
        for t in order:
            r = kept[t]
            new = review_flags(r["answer"])
            changed += new != r.get("review_flags")
            r["review_flags"] = new
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rows = [kept[t] for t in order]
    n = len(rows)
    fl = collections.Counter(k for r in rows for k in r["review_flags"])
    say("\nmerged rows %d; review_flags recomputed, rows whose stored flags differed: %d" % (n, changed))
    say("review_flags: %d rows (%.2f%%), %d cells" % (sum(bool(r["review_flags"]) for r in rows),
        100.0 * sum(bool(r["review_flags"]) for r in rows) / n, sum(fl.values())))
    qb = collections.Counter(k for r in rows for k in r["quotes_bad"])
    rb = collections.Counter(k for r in rows for k in r["rule_bad"])
    say("quotes_bad: %d rows (%.2f%%), %d cells of %d (%.3f%%)" % (sum(bool(r["quotes_bad"]) for r in rows),
        100.0 * sum(bool(r["quotes_bad"]) for r in rows) / n, sum(qb.values()), n * 18, 100.0 * sum(qb.values()) / n / 18))
    say("rule_bad: %d rows, %d cells" % (sum(bool(r["rule_bad"]) for r in rows), sum(rb.values())))
    say("finish != stop: %d" % sum(r.get("finish") != "stop" for r in rows))
    say("\n| 疾病 | review_flags 格數 | quotes_bad 格數 | rule_bad 格數 |")
    say("|---|---|---|---|")
    for k in FINDINGS:
        say("| %s | %d | %d | %d |" % (ZH[k], fl[k], qb[k], rb[k]))
    dump(os.path.join(a.out, "stats_flags.csv"),
         [{"finding": k, "zh": ZH[k], "review_flags_cells": fl[k], "quotes_bad_cells": qb[k], "rule_bad_cells": rb[k]}
          for k in FINDINGS]
         + [{"finding": "ROWS_WITH_ANY", "zh": "有任一格的列數", "review_flags_cells": sum(bool(r["review_flags"]) for r in rows),
             "quotes_bad_cells": sum(bool(r["quotes_bad"]) for r in rows),
             "rule_bad_cells": sum(bool(r["rule_bad"]) for r in rows)}])
    dump(os.path.join(a.out, "stats_files.csv"), file_stats)

    # ---- 4. label tables
    with open(os.path.join(a.out, "full_v6_labels.csv"), "w", encoding="utf-8", newline="") as f1, \
            open(os.path.join(a.out, "full_v6_labels_binary.csv"), "w", encoding="utf-8", newline="") as f2:
        w1, w2 = csv.writer(f1), csv.writer(f2)
        w1.writerow(["text_id", "split"] + FINDINGS)
        w2.writerow(["text_id", "split"] + FINDINGS)
        for t, r in zip(order, rows):
            sp = SPLIT_NAME[reports[t]["split"]]
            st = [r["answer"][k]["status"] for k in FINDINGS]
            assert all(s in STATUSES for s in st)
            w1.writerow([t, sp] + st)
            w2.writerow([t, sp] + ["" if binarise("v2", s) is None else binarise("v2", s) for s in st])

    # ---- 5. statistics per split (texts in both splits count in both; "all" counts each text once)
    mapcsv = os.path.join(W, "official/text_id_map.csv")
    off = {"train": load_official(mapcsv, os.path.join(W, "official/train_predicted_labels.csv")),
           "valid": load_official(mapcsv, os.path.join(W, "official/valid_predicted_labels.csv"))}
    groups = {"train": [t for t in order if "train" in reports[t]["split"].split(",")],
              "valid": [t for t in order if "validation" in reports[t]["split"].split(",")],
              "all": order}
    both = [t for t in order if reports[t]["split"] == "train,validation"]
    bdiff = sum(off["train"][t][k] != off["valid"][t][k] for t in both for k in FINDINGS)
    say("\nsplit: train-only %d, valid-only %d, both %d; train group %d, valid group %d" % (
        sum(reports[t]["split"] == "train" for t in order), sum(reports[t]["split"] == "validation" for t in order),
        len(both), len(groups["train"]), len(groups["valid"])))
    say("texts in both splits: official train-side vs valid-side label differs in %d of %d cells" % (bdiff, len(both) * 18))

    dist, comp = [], []
    for g, ids in groups.items():
        for k in FINDINGS:
            c = collections.Counter(kept[t]["answer"][k]["status"] for t in ids)
            pos, msk = c["present"] + c["probable"], c["uncertain"]
            neg = len(ids) - pos - msk
            dist.append({"split": g, "finding": k, "zh": ZH[k], "n": len(ids), **{s: c[s] for s in STATUSES},
                         "positive": pos, "negative": neg, "masked": msk,
                         "positive_rate_unmasked": fmt(pos / (pos + neg) if pos + neg else None),
                         "positive_rate_all": fmt(pos / len(ids)), "masked_rate": "%.4f" % (msk / len(ids))})
            tp = fp = fn = tn = skipped = masked = 0
            for t in ids:
                ours = binarise("v2", kept[t]["answer"][k]["status"])
                if g == "all":  # official label over all scans of the text (None if the two sides disagree)
                    vals = {o[t][k] for o in off.values() if t in o}
                    o = next(iter(vals)) if len(vals) == 1 else None
                else:
                    o = off[g].get(t, {}).get(k)
                if ours is None:
                    masked += 1
                elif o is None:
                    skipped += 1
                elif o and ours:
                    tp += 1
                elif ours:
                    fp += 1
                elif o:
                    fn += 1
                else:
                    tn += 1
            m = tp + fp + fn + tn
            comp.append({"split": g, "finding": k, "zh": ZH[k], "n": m, "skipped": skipped, "masked": masked,
                         "official_pos": tp + fn, "ours_pos": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "official_pos_rate": fmt((tp + fn) / m if m else None),
                         "ours_pos_rate": fmt((tp + fp) / m if m else None),
                         "agreement": fmt((tp + tn) / m if m else None), "kappa": fmt(kappa(tp, fp, fn, tn)),
                         "ppv": fmt(tp / (tp + fp) if tp + fp else None), "npv": fmt(tn / (tn + fn) if tn + fn else None),
                         "sensitivity": fmt(tp / (tp + fn) if tp + fn else None),
                         "specificity": fmt(tn / (tn + fp) if tn + fp else None)})
    dump(os.path.join(a.out, "stats_distribution.csv"), dist)
    dump(os.path.join(a.out, "stats_compare_official.csv"), comp)

    for g in groups:
        say("\n### status 分布 %s (n=%d)" % (g, len(groups[g])))
        say("| 疾病 | present | probable | uncertain | absent | unmentioned | 陽性 | 陽性率(排除遮罩) | 遮罩率 |")
        say("|---|---|---|---|---|---|---|---|---|")
        for d in dist:
            if d["split"] == g:
                say("| %s | %d | %d | %d | %d | %d | %d | %s | %s |" % (d["zh"], d["present"], d["probable"],
                    d["uncertain"], d["absent"], d["unmentioned"], d["positive"], d["positive_rate_unmasked"],
                    d["masked_rate"]))
        mk = sum(d["masked"] for d in dist if d["split"] == g)
        say("cells %d, masked (uncertain) %d (%.3f%%)" % (len(groups[g]) * 18, mk, 100.0 * mk / len(groups[g]) / 18))
    for g in groups:
        say("\n### 與官方標籤比較 %s" % g)
        say("| 疾病 | n | 遮罩 | 略過 | 官方陽性 | 我方陽性 | FP | FN | 一致率 | kappa | PPV | NPV | sens | spec |")
        say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m in comp:
            if m["split"] == g:
                say("| %s | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s | %s | %s | %s |" % (m["zh"], m["n"],
                    m["masked"], m["skipped"], m["official_pos"], m["ours_pos"], m["fp"], m["fn"], m["agreement"],
                    m["kappa"], m["ppv"], m["npv"], m["sensitivity"], m["specificity"]))
        tot = sum(m["n"] for m in comp if m["split"] == g)
        dis = sum(m["fp"] + m["fn"] for m in comp if m["split"] == g)
        say("cells %d, disagreements %d (%.3f%%)" % (tot, dis, 100.0 * dis / tot))
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
