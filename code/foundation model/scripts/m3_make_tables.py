#!/usr/bin/env python
"""M3 sanity 資料表：AMOS22（沿用 eval_build_amos_masks 已產生的原生 id mask）+ TotalSegmentator v2 小子集（每例 117 個
per-class nii.gz 合成單一原生 id .fmc，id = labels.py 中的順序）。輸出 <out-dir>/seg_train.csv、seg_val.csv。
mask 與快取影像不同形狀者剔除並回報。val 只取官方 val split；test/test_locked 不處理。
  python scripts/m3_make_tables.py --amos-table <.../amos_table.csv> --out-dir <dir> --ts-train 120 --ts-val 12
注意：此腳本在 Mac 上無法對實檔測試（資料在 taipei1），合成邏輯由 tests/test_seg_align.py 覆蓋。
"""
from __future__ import annotations

import argparse
import hashlib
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
from fm.seg.align import compose_binary_masks  # noqa: E402
from fm.seg.labels import DATASETS  # noqa: E402

TS_IDS = {l["name"]: l["id"] for l in DATASETS["totalsegmentator_v2"]["labels"]}


def ts_one(args):
    case, seg_dir, ct_path, out = args
    try:
        ct = CacheVolume(ct_path)
        masks = {}
        for name in TS_IDS:
            try:
                raw, _, _, aff = _nifti_raw(read_member_bytes(f"{seg_dir}/{name}.nii.gz"))
            except Exception:  # noqa: BLE001  某些類在該例不存在（檔缺）
                continue
            m = label_to_cache_grid((raw > 0).astype(np.uint8), aff)
            if tuple(m.shape) != tuple(ct.shape):
                return case, f"shape_mismatch {name} {m.shape} vs {ct.shape}"
            masks[name] = m
        if not masks:
            return case, "no_masks"
        vol = compose_binary_masks(masks, TS_IDS)
        write_volume(out, vol, {"case": case, "kind": "ts_v2_native_ids"}, fill=0)
        return case, "ok"
    except Exception as e:  # noqa: BLE001
        return case, f"error:{type(e).__name__}:{e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amos-table", required=True)
    ap.add_argument("--index", default="/mnt/shared/p01/Tony/fm_index/ALL.parquet")
    ap.add_argument("--cache-root", default="/mnt/shared/p01/Tony/fm_cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ts-train", type=int, default=120)
    ap.add_argument("--ts-val", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "ts_masks"), exist_ok=True)
    tr, va = [], []
    at = pd.read_csv(a.amos_table)
    for _, r in at.iterrows():
        row = {"uid": f"amos22/{r.case_id}", "dataset": "amos22", "label_set": "amos22", "ct": r.ct, "mask": r["mask"], "split": r.split}
        (tr if r.split == "train" else va).append(row)
    df = pd.read_parquet(a.index)
    d = df[(df.dataset == "totalsegmentator_v2") & df.split.isin(["train", "val"]) & (df.orient_flag == "ok")].copy()
    d["h"] = d.case_id.map(lambda c: hashlib.md5(c.encode()).hexdigest())
    jobs, meta = [], []
    for split, n in (("train", a.ts_train), ("val", a.ts_val)):
        for _, r in d[d.split == split].sort_values("h").iterrows():
            if sum(m["split"] == split for m in meta) >= n:
                break
            ls = json.loads(r.label_sources) if isinstance(r.label_sources, str) else list(r.label_sources)
            seg = [x for x in ls if x.get("kind") == "seg"]
            ct = cache_path(a.cache_root, "totalsegmentator_v2", r.case_id)
            if not seg or not os.path.exists(ct):
                continue
            out = os.path.join(a.out_dir, "ts_masks", r.case_id + ".fmc")
            jobs.append((r.case_id, seg[0]["path"], ct, out))
            meta.append({"uid": f"totalsegmentator_v2/{r.case_id}", "dataset": "totalsegmentator_v2",
                         "label_set": "totalsegmentator_v2", "ct": ct, "mask": out, "split": split, "case_id": r.case_id})
    print(f"TS jobs: {len(jobs)}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(ts_one, jobs))
    bad = {k: v for k, v in res.items() if v != "ok"}
    for k, v in bad.items():
        print("FAIL", k, v, flush=True)
    for m in meta:
        if res.get(m["case_id"]) == "ok":
            (tr if m["split"] == "train" else va).append({k: v for k, v in m.items() if k != "case_id"})
    pd.DataFrame(tr).to_csv(os.path.join(a.out_dir, "seg_train.csv"), index=False)
    pd.DataFrame(va).to_csv(os.path.join(a.out_dir, "seg_val.csv"), index=False)
    print(json.dumps({"train": len(tr), "val": len(va), "ts_fail": len(bad)}))


if __name__ == "__main__":
    main()
