#!/usr/bin/env python3
"""CT-RATE report csv(s) -> deduplicated reports json for run_disease18.py, plus a text_id / scan / volume map.

Input csv columns: VolumeName, ClinicalInformation_EN, Technique_EN, Findings_EN, Impressions_EN.
One row per reconstruction (train_1_a_1.nii.gz, train_1_a_2.nii.gz, ...); rows of one scan share the same text,
and different scans can share it too, so reports are deduplicated on the Findings + Impressions text.

  text_id = first 16 hex chars of sha1 over the whitespace-collapsed "findings \\n impression" text
  report  = "FINDINGS:\\n<findings>\\n\\nIMPRESSION:\\n<impression>"   (an empty section becomes "(none)")
  scan_id = VolumeName without ".nii.gz" and without the reconstruction index (train_1_a_1.nii.gz -> train_1_a)

Outputs:
  --out-json  {text_id: {"report": ..., "split": ...}}   first-seen order; split is "train", "validation",
              or "train,validation" when the same text occurs in both
  --out-map   csv with columns text_id, scan_id, VolumeName, split   (one row per input row that has text)

Rows where both Findings and Impressions are empty are skipped and counted.

Usage:
  python make_reports_json.py --csv train=train_reports.csv --csv validation=validation_reports.csv \
      --out-json reports_ctrate.json --out-map text_id_map.csv
"""
import argparse
import csv
import hashlib
import json
import re

EMPTY = "(none)"
NULLS = {"", "nan", "none", "null"}


def clean(s):
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    return "" if s.lower() in NULLS else s


def text_id(findings, impression):
    key = re.sub(r"\s+", " ", findings) + "\n" + re.sub(r"\s+", " ", impression)
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16], key


def build_report(findings, impression):
    return f"FINDINGS:\n{findings or EMPTY}\n\nIMPRESSION:\n{impression or EMPTY}"


def scan_id(volume):
    stem = re.sub(r"\.nii(\.gz)?$", "", volume.strip())
    return re.sub(r"_\d+$", "", stem)


def convert(sources):
    """sources: [(split, csv_path)]. Returns (reports, map_rows, stats)."""
    reports, keys, splits, map_rows = {}, {}, {}, []
    stats = {"rows": 0, "empty": 0, "no_impression": 0}
    for split, path in sources:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                stats["rows"] += 1
                findings, impression = clean(r.get("Findings_EN")), clean(r.get("Impressions_EN"))
                if not findings and not impression:
                    stats["empty"] += 1
                    continue
                tid, key = text_id(findings, impression)
                if tid not in reports:
                    reports[tid] = {"report": build_report(findings, impression), "split": split}
                    keys[tid], splits[tid] = key, [split]
                    stats["no_impression"] += not impression
                elif keys[tid] != key:
                    raise SystemExit(f"hash collision on {tid}; lengthen the text_id")
                elif split not in splits[tid]:
                    splits[tid].append(split)
                    reports[tid]["split"] = ",".join(splits[tid])
                map_rows.append({"text_id": tid, "scan_id": scan_id(r["VolumeName"]),
                                 "VolumeName": r["VolumeName"].strip(), "split": split})
    return reports, map_rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="append", required=True, metavar="SPLIT=PATH",
                    help="repeatable, e.g. --csv train=train_reports.csv --csv validation=validation_reports.csv")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-map", required=True)
    a = ap.parse_args()

    sources = [tuple(s.split("=", 1)) for s in a.csv]
    if any(len(s) != 2 for s in sources):
        raise SystemExit("--csv takes SPLIT=PATH")
    reports, map_rows, stats = convert(sources)

    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=1, ensure_ascii=False)
    with open(a.out_map, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["text_id", "scan_id", "VolumeName", "split"])
        w.writeheader()
        w.writerows(map_rows)

    scans = {m["scan_id"] for m in map_rows}
    both = sum("," in r["split"] for r in reports.values())
    print(f"{stats['rows']} rows -> {len(map_rows)} volumes, {len(scans)} scans, {len(reports)} unique texts")
    print(f"skipped {stats['empty']} rows with no text; {stats['no_impression']} unique texts have no impression; "
          f"{both} texts occur in more than one split")


if __name__ == "__main__":
    main()
