#!/usr/bin/env python3
"""Compare our labels (binarised) with the official CT-RATE labels, per finding and per report.

Binarisation: yes, probably_yes -> 1; probably_no, no -> 0.
The official label of a text is taken from the scans that share it (text_id_map.csv); texts whose scans disagree
on a finding, or that have no official row, are left out of that finding's comparison.

Per finding: n, official positives, our positives, agreement, Cohen's kappa, and PPV / NPV / sensitivity /
specificity with the official label as the reference.

Outputs:
  --out-csv        metrics table
  --out-disagree   one row per disagreeing (text, finding): text_id, finding, official, our category, quotes,
                   why, detail, report
  --out-review     one row per (text, finding) for every labelled text (manual review sheet)

Usage:
  python compare_official.py --labels pilot_labels.jsonl --reports reports_ctrate.json --map text_id_map.csv \
      --official train_predicted_labels.csv [--official valid_predicted_labels.csv] \
      --out-csv compare_official.csv --out-disagree disagreements.csv --out-review pilot_review.csv
"""
import argparse
import csv
import json

from make_distribution import load_labels
from official_labels import FINDINGS, ZH, load_official

POS = {"yes", "probably_yes"}


def ratio(a, b):
    return a / b if b else None


def kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    if not n:
        return None
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else None


def fmt(x):
    return "" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--reports", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--official", action="append", required=True)
    ap.add_argument("--out-csv")
    ap.add_argument("--out-disagree")
    ap.add_argument("--out-review")
    a = ap.parse_args()

    ok, _ = load_labels(a.labels)
    reports = json.load(open(a.reports, encoding="utf-8"))
    official = load_official(a.map, a.official)

    metrics, review = [], []
    for k in FINDINGS:
        tp = fp = fn = tn = skipped = 0
        for tid, r in ok.items():
            x = r["answer"][k]
            ours = int(x["category"] in POS)
            off = official.get(tid, {}).get(k)
            review.append({"text_id": tid, "finding": k, "zh": ZH[k], "official": "" if off is None else off,
                           "ours_binary": ours, "agree": "" if off is None else int(off == ours),
                           "category": x["category"], "mentioned": x["mentioned"], "p": x["p"],
                           "quotes": " || ".join(x["quotes"]), "why": x["why"],
                           "detail": json.dumps(x["detail"], ensure_ascii=False),
                           "quotes_bad": int(k in (r.get("quotes_bad") or [])),
                           "report": reports[tid]["report"]})
            if off is None:
                skipped += 1
            elif off and ours:
                tp += 1
            elif ours:
                fp += 1
            elif off:
                fn += 1
            else:
                tn += 1
        n = tp + fp + fn + tn
        metrics.append({"finding": k, "zh": ZH[k], "n": n, "skipped": skipped, "official_pos": tp + fn,
                        "ours_pos": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                        "agreement": fmt(ratio(tp + tn, n)), "kappa": fmt(kappa(tp, fp, fn, tn)),
                        "ppv": fmt(ratio(tp, tp + fp)), "npv": fmt(ratio(tn, tn + fn)),
                        "sensitivity": fmt(ratio(tp, tp + fn)), "specificity": fmt(ratio(tn, tn + fp))})

    print("| 疾病 | n | 官方陽性 | 我方陽性 | 我方多判(FP) | 我方少判(FN) | 一致率 | kappa | PPV | NPV | sensitivity |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in metrics:
        print(f"| {m['zh']} | {m['n']} | {m['official_pos']} | {m['ours_pos']} | {m['fp']} | {m['fn']} | "
              f"{m['agreement']} | {m['kappa']} | {m['ppv']} | {m['npv']} | {m['sensitivity']} |")
    tot = sum(m["n"] for m in metrics)
    dis = sum(m["fp"] + m["fn"] for m in metrics)
    print(f"\ncells {tot}, disagreements {dis} ({dis / tot:.3%}); "
          f"ours 1 / official 0: {sum(m['fp'] for m in metrics)}, ours 0 / official 1: {sum(m['fn'] for m in metrics)}")

    def dump(path, rows):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    if a.out_csv:
        dump(a.out_csv, metrics)
    if a.out_review and review:
        dump(a.out_review, review)
    if a.out_disagree:
        cols = ["text_id", "finding", "zh", "official", "category", "mentioned", "p", "quotes", "why", "detail",
                "report"]
        rows = [{c: r[c] for c in cols} for r in review if r["agree"] == 0]
        if rows:
            dump(a.out_disagree, rows)
        print(f"{len(rows)} disagreement rows -> {a.out_disagree}")


if __name__ == "__main__":
    main()
