#!/usr/bin/env python3
"""Merge cases/index.json with the case folders on disk (standard library only).

- Keeps every entry already in cases/index.json (written by the data-export job) and its fields.
- Adds any cases/<id>/ folder that has case.json + ct.nii.gz but is not listed yet
  (fields derived from case.json; folders starting with '_' are marked is_mock).
- Marks listed entries whose folder is incomplete with "missing": true (the worklist greys them out).
Atomic write, so the browser never reads half a file. Safe to run while cases are still being written.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "cases"


def from_case_json(d):
    try:
        c = json.loads((d / "case.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    fs = c.get("findings") or []
    return {
        "case_id": c.get("case_id", d.name),
        "age": c.get("age"),
        "sex": c.get("sex"),
        "study_desc": c.get("study_desc"),
        "n_positive": sum(1 for f in fs if f.get("status") == "positive"),
    }


def main():
    cases = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else CASES
    idx_path = cases / "index.json"
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        idx = {}
    listed = idx.get("cases") or []
    seen = set()
    for e in listed:
        cid = str(e.get("case_id", ""))
        seen.add(cid)
        d = cases / cid
        ok = (d / "case.json").is_file() and (d / "ct.nii.gz").is_file()
        if ok:
            e.pop("missing", None)
        else:
            e["missing"] = True
        if cid.startswith("_"):
            e["is_mock"] = True
    added = 0
    for d in sorted(p for p in cases.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if d.name in seen or not ((d / "case.json").is_file() and (d / "ct.nii.gz").is_file()):
            continue
        e = from_case_json(d)
        if e is None:
            continue
        e["case_id"] = d.name                     # folder name is what the browser fetches
        if d.name.startswith("_"):
            e["is_mock"] = True
        listed.append(e)
        added += 1
    idx["cases"] = listed
    idx["generated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = idx_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, idx_path)
    n_miss = sum(1 for e in listed if e.get("missing"))
    print(f"{idx_path.parent.name}/index.json：{len(listed)} 例（新增 {added}，資料不完整 {n_miss}）")


if __name__ == "__main__":
    main()
