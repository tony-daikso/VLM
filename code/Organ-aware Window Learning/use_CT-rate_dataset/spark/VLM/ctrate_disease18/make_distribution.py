#!/usr/bin/env python3
"""Per-finding distribution of the 4 categories and of `mentioned`, plus run statistics, from a labels jsonl.

Only parse_ok lines are counted; when a text_id occurs more than once the last parse_ok line wins.

Usage:
  python make_distribution.py --labels pilot_labels.jsonl [--out-csv distribution.csv]
"""
import argparse
import csv
import json

from official_labels import FINDINGS, ZH

CATEGORIES = ["yes", "probably_yes", "probably_no", "no"]


def load_labels(path):
    """Returns (rows keyed by text_id for parse_ok lines, list of all parsed lines)."""
    ok, lines = {}, []
    for l in open(path, encoding="utf-8"):
        try:
            j = json.loads(l)
        except Exception:  # noqa: BLE001  half-written last line
            continue
        lines.append(j)
        if j.get("parse_ok"):
            ok[j["text_id"]] = j
    return ok, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-csv")
    a = ap.parse_args()

    ok, lines = load_labels(a.labels)
    rows = list(ok.values())
    n = len(rows)

    # run statistics
    usage = [r["usage"] for r in rows if r.get("usage")]
    pt = [u["prompt_tokens"] for u in usage]
    ct = [u["completion_tokens"] for u in usage]
    sec = [r["sec"] for r in rows]
    print(f"lines {len(lines)}, parse_ok texts {n}, parse failures {sum(not j.get('parse_ok') for j in lines)}")
    print(f"finish != stop: {sum(r['finish'] != 'stop' for r in rows)}")
    qb = [r for r in rows if not r["quotes_ok"]]
    print(f"quotes_ok false: {len(qb)}/{n} reports; bad finding cells: {sum(len(r['quotes_bad']) for r in rows)}/{n * 18}")
    print(f"rule_bad: {sum(bool(r['rule_bad']) for r in rows)} reports, {sum(len(r['rule_bad']) for r in rows)} cells")
    if pt:
        print(f"prompt tokens mean {sum(pt) / len(pt):.0f} max {max(pt)}; completion tokens mean {sum(ct) / len(ct):.0f} max {max(ct)}")
    print(f"sec per request (latency, not wall/throughput) mean {sum(sec) / len(sec):.1f} max {max(sec):.1f}")

    out = []
    for k in FINDINGS:
        c = {x: 0 for x in CATEGORIES}
        m = 0
        for r in rows:
            c[r["answer"][k]["category"]] += 1
            m += bool(r["answer"][k]["mentioned"])
        out.append({"finding": k, "zh": ZH[k], "n": n, **c, "mentioned_true": m, "mentioned_false": n - m})

    print("\n| 疾病 | yes | probably_yes | probably_no | no | mentioned true | mentioned false |")
    print("|---|---|---|---|---|---|---|")
    for o in out:
        print(f"| {o['zh']} | {o['yes']} | {o['probably_yes']} | {o['probably_no']} | {o['no']} | "
              f"{o['mentioned_true']} | {o['mentioned_false']} |")
    if a.out_csv:
        with open(a.out_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, list(out[0]))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
