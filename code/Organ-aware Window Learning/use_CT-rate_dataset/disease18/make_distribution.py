#!/usr/bin/env python3
"""Per-finding distribution of the labels, plus run statistics, from a labels jsonl (v1 or v2).

The version is read from each line's `version` field (lines without it are v1). A file must hold one version;
if it holds both, pass --version to pick one.
  v1: the 4 categories and `mentioned`.
  v2: the 5 statuses, and the binary counts positive (present, probable) / negative (absent, unmentioned) /
      masked (uncertain).

Only parse_ok lines are counted; when a text_id occurs more than once the last parse_ok line wins.

Usage:
  python make_distribution.py --labels pilot_labels_v2.jsonl [--out-csv distribution_v2.csv]
  python make_distribution.py --labels pilot_labels.jsonl    [--out-csv distribution_v1.csv]
"""
import argparse
import csv
import json

from official_labels import FINDINGS, ZH
from run_disease18 import LABEL_FIELD, LEVELS, VERSIONS, binarise, row_version

CATEGORIES = LEVELS["v1"]


def load_labels(path, version=None):
    """Returns (rows keyed by text_id for parse_ok lines, list of all parsed lines, version).

    version=None: the file must hold a single version, which is returned. Otherwise only lines of that version
    are kept."""
    lines = []
    for l in open(path, encoding="utf-8"):
        try:
            j = json.loads(l)
        except Exception:  # noqa: BLE001  half-written last line
            continue
        if isinstance(j, dict):
            lines.append(j)
    found = sorted({row_version(j) for j in lines})
    if version is None:
        if len(found) > 1:
            raise SystemExit(f"{path} holds versions {found}; pass --version")
        version = found[0] if found else "v1"
    lines = [j for j in lines if row_version(j) == version]
    ok = {j["text_id"]: j for j in lines if j.get("parse_ok")}
    return ok, lines, version


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--version", choices=VERSIONS, help="default: read from the file")
    ap.add_argument("--out-csv")
    a = ap.parse_args()

    ok, lines, ver = load_labels(a.labels, a.version)
    rows = list(ok.values())
    n = len(rows)
    print(f"version {ver}")

    # run statistics
    usage = [r["usage"] for r in rows if r.get("usage")]
    pt = [u["prompt_tokens"] for u in usage]
    ct = [u["completion_tokens"] for u in usage]
    sec = [r["sec"] for r in rows]
    print(f"lines {len(lines)}, parse_ok texts {n}, parse failures {sum(not j.get('parse_ok') for j in lines)}")
    if not n:
        return
    print(f"finish != stop: {sum(r['finish'] != 'stop' for r in rows)}")
    qb = [r for r in rows if not r["quotes_ok"]]
    print(f"quotes_ok false: {len(qb)}/{n} reports; bad finding cells: {sum(len(r['quotes_bad']) for r in rows)}/{n * 18}")
    print(f"rule_bad: {sum(bool(r['rule_bad']) for r in rows)} reports, {sum(len(r['rule_bad']) for r in rows)} cells")
    if pt:
        print(f"prompt tokens mean {sum(pt) / len(pt):.0f} max {max(pt)}; completion tokens mean {sum(ct) / len(ct):.0f} max {max(ct)}")
    print(f"sec per request (latency, not wall/throughput) mean {sum(sec) / len(sec):.1f} max {max(sec):.1f}")

    field, levels = LABEL_FIELD[ver], LEVELS[ver]
    out = []
    for k in FINDINGS:
        c = {x: 0 for x in levels}
        m = 0
        b = {1: 0, 0: 0, None: 0}
        for r in rows:
            x = r["answer"][k]
            c[x[field]] += 1
            b[binarise(ver, x[field])] += 1
            m += bool(x.get("mentioned"))
        o = {"finding": k, "zh": ZH[k], "n": n, **c}
        if ver == "v1":
            o.update({"mentioned_true": m, "mentioned_false": n - m})
        else:
            o.update({"positive": b[1], "negative": b[0], "masked": b[None]})
        out.append(o)

    if ver == "v1":
        print("\n| 疾病 | yes | probably_yes | probably_no | no | mentioned true | mentioned false |")
        print("|---|---|---|---|---|---|---|")
        for o in out:
            print(f"| {o['zh']} | {o['yes']} | {o['probably_yes']} | {o['probably_no']} | {o['no']} | "
                  f"{o['mentioned_true']} | {o['mentioned_false']} |")
    else:
        print("\n| 疾病 | present | probable | uncertain | absent | unmentioned | 陽性 | 陰性 | 遮罩 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for o in out:
            print(f"| {o['zh']} | {o['present']} | {o['probable']} | {o['uncertain']} | {o['absent']} | "
                  f"{o['unmentioned']} | {o['positive']} | {o['negative']} | {o['masked']} |")
        tot = n * len(FINDINGS)
        mk = sum(o["masked"] for o in out)
        print(f"\ncells {tot}, masked (uncertain) {mk} ({mk / tot:.3%})")
    if a.out_csv:
        with open(a.out_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, list(out[0]))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
