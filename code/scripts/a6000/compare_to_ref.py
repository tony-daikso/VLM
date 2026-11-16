"""Compare Qwen outputs (raw.json) against the Claude reference labels.

Usage:
  python compare_to_ref.py --ref ../data/claude_ref/out \
      --pred full=../data/qwen_out_vllm/raw.json compact=/path/raw.json:A   # ':A' = id prefix used in that run
"""
import argparse
import glob
import json
import os
import re

from qwen_report_parse import ORGANS


def norm(s):
    s = re.sub(r"\(?\s*se\s*\d+[\s,:/]*im\s*\d+[\d~\-]*\s*\)?", " ", s.lower())  # drop (Se5, Im30)
    return set(re.sub(r"[^a-z0-9 ]", " ", s).split())


def load_ref(path):
    ref = {}
    for f in sorted(glob.glob(os.path.join(path, "claude_*.json"))):
        ref.update(json.load(open(f)))
    return ref


def evaluate(ref, pred, prefix):
    tp = fp = fn = tn = 0
    st_ok = st_n = ab_hit = ab_n = 0
    abd_ok = 0
    f1s, errs = [], []
    for rid, r in ref.items():
        p = pred[prefix + rid[1:] if prefix else rid]
        abd_ok += r["includes_abdomen"] == p["includes_abdomen"]
        for o in ORGANS:
            ro = r["organs"].get(o)
            po = p["organs"][o] if p["organs"][o]["mentioned"] else None
            if ro and po:
                tp += 1
                st_n += 1
                st_ok += ro["status"] == po["status"]
                if ro["status"] != po["status"]:
                    errs.append((rid, o, f"status ref={ro['status']} pred={po['status']}", ro["description"][:80]))
                a, b = norm(ro["description"]), norm(po["description"])
                f1s.append(2 * len(a & b) / (len(a) + len(b)) if a or b else 1.0)
            elif ro:
                fn += 1
                errs.append((rid, o, "missed", ro["description"][:80]))
            elif po:
                fp += 1
                errs.append((rid, o, "extra", po["description"][:80]))
            else:
                tn += 1
            if ro and ro["status"] == "abnormal":
                ab_n += 1
                ab_hit += bool(po) and po["status"] == "abnormal"
    n = len(ref)
    return {
        "includes_abdomen": f"{abd_ok}/{n}",
        "mention_agree": f"{100 * (tp + tn) / (tp + tn + fp + fn):.2f}%",
        "mention_precision": f"{100 * tp / (tp + fp):.1f}%",
        "mention_recall": f"{100 * tp / (tp + fn):.1f}%",
        "status_agree": f"{100 * st_ok / st_n:.1f}%",
        "abnormal_recall": f"{ab_hit}/{ab_n} ({100 * ab_hit / ab_n:.1f}%)",
        "desc_F1": f"{100 * sum(f1s) / len(f1s):.1f}%",
        "missed / extra / status_diff": f"{fn} / {fp} / {st_n - st_ok}",
    }, errs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--pred", nargs="+", required=True, help="name=path/raw.json[:id_prefix]")
    p.add_argument("--show_errors", action="store_true")
    args = p.parse_args()

    ref = load_ref(args.ref)
    n_ref = sum(len(r["organs"]) for r in ref.values())
    print(f"reference: {len(ref)} reports, {n_ref} mentioned anatomies\n")
    results = {}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        prefix = ""
        if ":" in path:
            path, prefix = path.rsplit(":", 1)
        results[name] = evaluate(ref, json.load(open(path)), prefix)

    names = list(results)
    metrics = list(results[names[0]][0])
    w = max(len(m) for m in metrics)
    print(" " * w + "".join(f"  {n:>22s}" for n in names))
    for m in metrics:
        print(m.ljust(w) + "".join(f"  {results[n][0][m]:>22s}" for n in names))
    if args.show_errors:
        for n in names:
            print(f"\n=== {n} errors")
            for e in results[n][1]:
                print("  ", e)


if __name__ == "__main__":
    main()
