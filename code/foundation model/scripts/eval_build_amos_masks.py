#!/usr/bin/env python
"""AMOS22（CT，train/val 有標註者）標註 -> 與 .fmc 影像同格點的 int16 .fmc（RAS、1.5 mm、最近鄰）。
test_locked（官方隱藏標註）不處理。輸出 <out-dir>/<case>.fmc；回報形狀不一致者並略過。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.data.cache import CacheVolume, cache_path, write_volume  # noqa: E402
from fm.data.preprocess import _nifti_raw, read_member_bytes  # noqa: E402
from fm.eval.seg import label_to_cache_grid  # noqa: E402


def one(args):
    case, lab_path, ct_path, out = args
    try:
        raw, slope, inter, aff = _nifti_raw(read_member_bytes(lab_path))
        if raw.ndim != 3:
            return case, "ndim"
        ras_arr = label_to_cache_grid(raw, aff)
        ct = CacheVolume(ct_path)
        if tuple(ras_arr.shape) != tuple(ct.shape):
            return case, f"shape_mismatch {ras_arr.shape} vs {ct.shape}"
        write_volume(out, ras_arr.astype(np.int16), {"case": case, "kind": "amos_labels"}, fill=0)
        return case, "ok"
    except Exception as e:  # noqa: BLE001
        return case, f"error:{type(e).__name__}:{e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="/mnt/shared/p01/Tony/fm_index/ALL.parquet")
    ap.add_argument("--cache-root", default="/mnt/shared/p01/Tony/fm_cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    df = pd.read_parquet(a.index)
    d = df[(df.dataset == "amos22") & df.split.isin(["train", "val"])]
    jobs, meta = [], []
    for _, r in d.iterrows():
        ls = json.loads(r.label_sources) if isinstance(r.label_sources, str) else list(r.label_sources)
        seg = [x for x in ls if x.get("kind") == "seg"]
        ct = cache_path(a.cache_root, "amos22", r.case_id)
        if not seg or not os.path.exists(ct) or r.orient_flag != "ok":
            continue
        jobs.append((r.case_id, seg[0]["path"], ct, os.path.join(a.out_dir, r.case_id + ".fmc")))
        meta.append({"case_id": r.case_id, "split": r.split, "ct": ct, "mask": jobs[-1][3]})
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"{len(jobs)} cases", flush=True)
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for case, st in ex.map(one, jobs):
            res[case] = st
            if st != "ok":
                print("FAIL", case, st, flush=True)
    ok = [m for m in meta if res.get(m["case_id"]) == "ok"]
    pd.DataFrame(ok).to_csv(os.path.join(a.out_dir, "amos_table.csv"), index=False)
    print(json.dumps({"ok": len(ok), "fail": len(meta) - len(ok), "train": sum(m["split"] == "train" for m in ok),
                      "val": sum(m["split"] == "val" for m in ok)}), flush=True)


if __name__ == "__main__":
    main()
