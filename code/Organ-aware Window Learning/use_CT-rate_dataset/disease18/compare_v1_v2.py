#!/usr/bin/env python3
"""Compare the v1 and v2 label runs of the same texts, against each other and against the official CT-RATE labels.

Binarisation: v1  yes, probably_yes -> 1; probably_no, no -> 0.
              v2  present, probable -> 1; absent, unmentioned -> 0; uncertain -> masked (left out of every
                  agreement / kappa that involves v2, counted separately).
Only text_ids with a parse_ok line in both files are compared. The official label of a text comes from
official_labels.load_official (None when the scans sharing the text disagree or there is no row; such cells are
left out of the comparisons with the official label only).

Outputs (all under --out-dir, default: next to --v2):
  v1_v2_crosstab.csv   per finding, v1 category (4 rows) x v2 status (5 columns)
  v1_v2_metrics.csv    per finding: v1 / v2 positives, v2 uncertain, v1-v2 binary agreement (v2 masked cells
                       excluded), agreement and kappa of each version with the official label, and the same for
                       v1 on the cells v2 did not mask (same cells as the v2 figures)
  v1_v2_cases.csv      one row per (text, finding) where the binaries differ or v2 is uncertain: text_id,
                       finding, official, v1 category, v2 status, v1 / v2 quotes, v1 / v2 why, report
  v1_v2_summary.md     summary in Traditional Chinese

Usage:
  python compare_v1_v2.py --v1 pilot_labels.jsonl --v2 pilot_labels_v2.jsonl --reports reports_ctrate.json \\
      --map text_id_map.csv --official train_predicted_labels.csv [--official valid_predicted_labels.csv] \\
      [--out-dir compare_v1_v2]
"""
import argparse
import csv
import json
import os

from compare_official import fmt, kappa, ratio
from make_distribution import load_labels
from official_labels import FINDINGS, ZH, load_official
from run_disease18 import CATEGORIES, STATUSES, binarise


class Pair:
    """2x2 counts of two binary raters; cells where either side is None are counted in `left_out`."""

    def __init__(self):
        self.c = {(1, 1): 0, (1, 0): 0, (0, 1): 0, (0, 0): 0}
        self.left_out = 0

    def add(self, a, b):
        if a is None or b is None:
            self.left_out += 1
        else:
            self.c[(a, b)] += 1

    @property
    def n(self):
        return sum(self.c.values())

    @property
    def agreement(self):
        return ratio(self.c[(1, 1)] + self.c[(0, 0)], self.n)

    @property
    def kappa(self):
        return kappa(self.c[(1, 1)], self.c[(1, 0)], self.c[(0, 1)], self.c[(0, 0)])


def dump(path, rows, cols=None):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True, help="v1 labels jsonl")
    ap.add_argument("--v2", required=True, help="v2 labels jsonl")
    ap.add_argument("--reports", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--official", action="append", required=True)
    ap.add_argument("--out-dir", help="default: the folder of --v2")
    a = ap.parse_args()

    ok1, _, _ = load_labels(a.v1, "v1")
    ok2, _, _ = load_labels(a.v2, "v2")
    if not ok1 or not ok2:
        raise SystemExit(f"no parse_ok lines: v1 {len(ok1)} (in {a.v1}), v2 {len(ok2)} (in {a.v2})")
    reports = json.load(open(a.reports, encoding="utf-8"))
    official = load_official(a.map, a.official)
    ids = [t for t in ok1 if t in ok2]
    if not ids:
        raise SystemExit("v1 and v2 share no text_id")
    out_dir = a.out_dir or os.path.dirname(os.path.abspath(a.v2))
    os.makedirs(out_dir, exist_ok=True)

    crosstab, metrics, cases = [], [], []
    total = {c: {s: 0 for s in STATUSES} for c in CATEGORIES}
    for k in FINDINGS:
        ct = {c: {s: 0 for s in STATUSES} for c in CATEGORIES}
        v12, v1off, v2off, v1off_sub = Pair(), Pair(), Pair(), Pair()
        v1_pos = v2_pos = v2_unc = no_off = 0
        for tid in ids:
            x1, x2 = ok1[tid]["answer"][k], ok2[tid]["answer"][k]
            b1, b2 = binarise("v1", x1["category"]), binarise("v2", x2["status"])
            off = official.get(tid, {}).get(k)
            ct[x1["category"]][x2["status"]] += 1
            total[x1["category"]][x2["status"]] += 1
            v1_pos += b1
            v2_pos += b2 == 1
            v2_unc += b2 is None
            no_off += off is None
            v12.add(b1, b2)
            v1off.add(b1, off)
            v2off.add(b2, off)
            if b2 is not None:
                v1off_sub.add(b1, off)
            if b2 is None or b1 != b2:
                cases.append({"text_id": tid, "finding": k, "zh": ZH[k], "official": "" if off is None else off,
                              "reason": "v2_uncertain" if b2 is None else "binary_differs",
                              "v1_category": x1["category"], "v2_status": x2["status"],
                              "v1_quotes": " || ".join(x1["quotes"]), "v2_quotes": " || ".join(x2["quotes"]),
                              "v1_why": x1["why"], "v2_why": x2["why"], "report": reports[tid]["report"]})
        for c in CATEGORIES:
            crosstab.append({"finding": k, "zh": ZH[k], "v1_category": c, **ct[c]})
        metrics.append({
            "finding": k, "zh": ZH[k], "n": len(ids), "v1_pos": v1_pos, "v2_pos": v2_pos, "v2_uncertain": v2_unc,
            "v1_v2_n": v12.n, "v1_v2_differ": v12.c[(1, 0)] + v12.c[(0, 1)],
            "v1_pos_v2_neg": v12.c[(1, 0)], "v1_neg_v2_pos": v12.c[(0, 1)], "v1_v2_agreement": fmt(v12.agreement),
            "no_official": no_off,
            "v1_official_n": v1off.n, "v1_official_agreement": fmt(v1off.agreement),
            "v1_official_kappa": fmt(v1off.kappa),
            "v2_official_n": v2off.n, "v2_official_agreement": fmt(v2off.agreement),
            "v2_official_kappa": fmt(v2off.kappa),
            "v1_official_agreement_v2_unmasked": fmt(v1off_sub.agreement),
            "v1_official_kappa_v2_unmasked": fmt(v1off_sub.kappa)})

    case_cols = ["text_id", "finding", "zh", "official", "reason", "v1_category", "v2_status", "v1_quotes",
                 "v2_quotes", "v1_why", "v2_why", "report"]
    paths = {n: os.path.join(out_dir, f"v1_v2_{n}") for n in ("crosstab.csv", "metrics.csv", "cases.csv",
                                                              "summary.md")}
    dump(paths["crosstab.csv"], crosstab)
    dump(paths["metrics.csv"], metrics)
    dump(paths["cases.csv"], cases, case_cols)

    cells = len(ids) * len(FINDINGS)
    unc = sum(m["v2_uncertain"] for m in metrics)
    differ = sum(m["v1_v2_differ"] for m in metrics)
    md = ["# CT-RATE 18 類報告標籤：v1 與 v2 比較", "",
          f"- v1 檔：`{a.v1}`（parse_ok {len(ok1)} 份）",
          f"- v2 檔：`{a.v2}`（parse_ok {len(ok2)} 份）",
          f"- 兩版都有的報告：{len(ids)} 份（只有 v1：{len(ok1) - len(ids)}，只有 v2：{len(ok2) - len(ids)}），"
          f"共 {cells} 格（報告 × 疾病）",
          f"- v2 判為 uncertain（遮罩）的格數：{unc}（{unc / cells:.2%}）",
          f"- 兩版二元結果不同的格數：{differ}（未遮罩 {cells - unc} 格中的 {ratio(differ, cells - unc) or 0:.2%}）",
          f"- 匯出待檢視案例：{len(cases)} 列（`{os.path.basename(paths['cases.csv'])}`）", "",
          "二元化規則：v1 的 yes、probably_yes 為陽性，probably_no、no 為陰性；"
          "v2 的 present、probable 為陽性，absent、unmentioned 為陰性，uncertain 遮罩，"
          "不納入任何與 v2 有關的一致率與 kappa。官方標籤缺漏或同一報告的多筆掃描互相矛盾的格子，"
          "只在與官方比較時排除。", "",
          "## 各疾病摘要", "",
          "「v1（同子集）」是把 v1 限制在 v2 未遮罩的格子上再與官方比較，分母與 v2 欄相同，兩欄可以直接比。", "",
          md_table(["疾病", "v1 陽性", "v2 陽性", "v2 uncertain", "兩版不同", "兩版一致率", "v1 對官方 一致率",
                    "v1 對官方 kappa", "v2 對官方 n", "v2 對官方 一致率", "v2 對官方 kappa",
                    "v1（同子集）一致率", "v1（同子集）kappa"],
                   [[m["zh"], m["v1_pos"], m["v2_pos"], m["v2_uncertain"], m["v1_v2_differ"], m["v1_v2_agreement"],
                     m["v1_official_agreement"], m["v1_official_kappa"], m["v2_official_n"],
                     m["v2_official_agreement"], m["v2_official_kappa"], m["v1_official_agreement_v2_unmasked"],
                     m["v1_official_kappa_v2_unmasked"]] for m in metrics]), "",
          "## v1 category × v2 status 交叉表（18 類合計）", "",
          md_table(["v1 \\ v2", *STATUSES], [[c, *[total[c][s] for s in STATUSES]] for c in CATEGORIES]), "",
          "## 各疾病交叉表", ""]
    for k in FINDINGS:
        rows = [r for r in crosstab if r["finding"] == k]
        md += [f"### {ZH[k]}", "",
               md_table(["v1 \\ v2", *STATUSES], [[r["v1_category"], *[r[s] for s in STATUSES]] for r in rows]), ""]
    with open(paths["summary.md"], "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("\n".join(md[:md.index("## 各疾病交叉表")]))
    for p in paths.values():
        print(f"-> {p}")


if __name__ == "__main__":
    main()
