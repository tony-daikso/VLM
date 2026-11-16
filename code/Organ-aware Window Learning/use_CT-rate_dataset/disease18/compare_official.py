#!/usr/bin/env python3
"""Compare our labels (binarised) with the official CT-RATE labels, per finding and per report.

Works on v1 and v2 label files; the version is read from each line's `version` field (lines without it are v1;
pass --version if a file holds both).
Binarisation: v1  yes, probably_yes -> 1; probably_no, no -> 0; nothing masked.
              v2  present, probable -> 1; absent, unmentioned -> 0; uncertain -> masked: left out of agreement,
                  kappa, PPV / NPV / sensitivity / specificity and of the positive counts, and reported in the
                  `masked` column.
The official label of a text is taken from the scans that share it (text_id_map.csv); texts whose scans disagree
on a finding, or that have no official row, are left out of that finding's comparison.

Per finding: n (unmasked cells with an official label), masked, official positives, our positives, agreement,
Cohen's kappa, and PPV / NPV / sensitivity / specificity with the official label as the reference.

Outputs:
  --out-csv        metrics table
  --out-disagree   one row per disagreeing (text, finding): text_id, finding, official, our category / status,
                   quotes, why, detail, report (masked cells are not disagreements)
  --out-review     one row per (text, finding) for every labelled text (manual review sheet); masked cells have
                   ours_binary and agree empty and masked = 1

Usage:
  python compare_official.py --labels pilot_labels_v2.jsonl --reports reports_ctrate.json --map text_id_map.csv \
      --official train_predicted_labels.csv [--official valid_predicted_labels.csv] \
      --out-csv compare_official_v2.csv --out-disagree disagreements_v2.csv --out-review pilot_review_v2.csv
  python compare_official.py --labels pilot_labels.jsonl ... (v1, same arguments)
"""
import argparse
import csv
import json

from make_distribution import load_labels
from official_labels import FINDINGS, ZH, load_official
from run_disease18 import LABEL_FIELD, VERSIONS, binarise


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
    ap.add_argument("--version", choices=VERSIONS, help="default: read from the file")
    ap.add_argument("--reports", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--official", action="append", required=True)
    ap.add_argument("--out-csv")
    ap.add_argument("--out-disagree")
    ap.add_argument("--out-review")
    a = ap.parse_args()

    ok, _, ver = load_labels(a.labels, a.version)
    field = LABEL_FIELD[ver]
    label_cols = ["category", "mentioned", "p"] if ver == "v1" else ["status"]
    print(f"version {ver}, {len(ok)} labelled texts")
    reports = json.load(open(a.reports, encoding="utf-8"))
    official = load_official(a.map, a.official)

    metrics, review = [], []
    for k in FINDINGS:
        tp = fp = fn = tn = skipped = masked = 0
        for tid, r in ok.items():
            x = r["answer"][k]
            ours = binarise(ver, x[field])  # None = masked (v2 uncertain)
            off = official.get(tid, {}).get(k)
            review.append({"text_id": tid, "finding": k, "zh": ZH[k], "official": "" if off is None else off,
                           "ours_binary": "" if ours is None else ours,
                           "agree": "" if off is None or ours is None else int(off == ours),
                           "masked": int(ours is None),
                           **{c: x[c] for c in label_cols},
                           "quotes": " || ".join(x["quotes"]), "why": x["why"],
                           "detail": json.dumps(x["detail"], ensure_ascii=False),
                           "quotes_bad": int(k in (r.get("quotes_bad") or [])),
                           "report": reports[tid]["report"]})
            if ours is None:
                masked += 1
            elif off is None:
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
        metrics.append({"finding": k, "zh": ZH[k], "n": n, "skipped": skipped, "masked": masked, "official_pos": tp + fn,
                        "ours_pos": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                        "agreement": fmt(ratio(tp + tn, n)), "kappa": fmt(kappa(tp, fp, fn, tn)),
                        "ppv": fmt(ratio(tp, tp + fp)), "npv": fmt(ratio(tn, tn + fn)),
                        "sensitivity": fmt(ratio(tp, tp + fn)), "specificity": fmt(ratio(tn, tn + fp))})

    print("| 疾病 | n | 遮罩 | 官方陽性 | 我方陽性 | 我方多判(FP) | 我方少判(FN) | 一致率 | kappa | PPV | NPV | sensitivity |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in metrics:
        print(f"| {m['zh']} | {m['n']} | {m['masked']} | {m['official_pos']} | {m['ours_pos']} | {m['fp']} | {m['fn']} | "
              f"{m['agreement']} | {m['kappa']} | {m['ppv']} | {m['npv']} | {m['sensitivity']} |")
    tot = sum(m["n"] for m in metrics)
    dis = sum(m["fp"] + m["fn"] for m in metrics)
    print(f"\ncells {tot} (masked {sum(m['masked'] for m in metrics)} and skipped "
          f"{sum(m['skipped'] for m in metrics)} not included), disagreements {dis} "
          f"({ratio(dis, tot) or 0:.3%}); "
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
        cols = ["text_id", "finding", "zh", "official", *label_cols, "quotes", "why", "detail", "report"]
        rows = [{c: r[c] for c in cols} for r in review if r["agree"] == 0]
        if rows:
            dump(a.out_disagree, rows)
        print(f"{len(rows)} disagreement rows -> {a.out_disagree}")


if __name__ == "__main__":
    main()
