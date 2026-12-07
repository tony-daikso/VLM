#!/usr/bin/env python3
"""S1a (GPU): TotalSegmentator --fast (Dataset297, 3 mm) + prep + patches from the SIMULATED 5 mm volume vol5/<id>.npz.

= mw_exp/src/worker.py `--engine nnunet` path with ONE change: the CT is read with a5_prep.load_vol5() instead of nib.load(); the inbox
protocol is replaced by an id list (shard of ids_trval.txt).  resample_ct / seg_nnunet / with_oom_retry / finalize /
units_from_labels are IMPORTED from mw_exp/src (worker.py, patches.py), not copied, so the segmentation and prep are the same code as
the old Merlin pipeline.  Do NOT use the TotalSegmentator python-API path of CT-RATE a5_gpu.py: it saves the mask on the INPUT (5 mm)
grid, and the region-crop scripts (ru_crop / nu_crop / no_crop / rlq_crop, one()) skip every case whose mask shape != prep shape.
Here the mask is stored on the same 3 mm grid as prep (img_r.affine), exactly as worker.py does, and prep / masks / patches are KEPT
(S2a crops and S3 measurements read them).

Outputs under --out (ts5/):  masks/<id>.nii.gz (uint8, 3 mm grid) | prep/<id>.npz | patches/<id>.json (done marker, written last)
Failures: <out>/failed_s1a.jsonl.  Per-case timing: <out>/s1a_time_<tag>.csv.   Resumable: patches/<id>.json exists -> skip.
Only ids that are train/val in --split-csv are accepted (test is never opened).

env: M5_MWSRC (dir with common.py, patches.py, encoder.py, windowing.py, worker.py), M5_A5SRC (dir with a5_prep.py)
usage: worker5.py --config config_5mm_merlin.yaml --vol5 vol5 --out ts5 --ids-file ids.txt --split-csv split_trval.csv [--shard i/N] [--tag t]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np


def load_ids(ids_file, split_csv, shard_spec=None):
    ids = [l.strip() for l in open(ids_file) if l.strip()]
    if split_csv:
        import csv
        so = {}
        for r in csv.DictReader(open(split_csv)):
            so[r.get("study_id") or r.get("id")] = r["split"]
        bad = [i for i in ids if so.get(i) not in ("train", "val")]
        if bad:
            raise SystemExit(f"{len(bad)} ids are not train/val in {split_csv}: {bad[:3]}")
    if shard_spec:
        i, n = map(int, shard_spec.split("/"))
        ids = ids[i::n]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vol5", required=True, help="dir with <id>.npz (a5_prep_merlin output)")
    ap.add_argument("--out", required=True, help="ts5 dir (masks / prep / patches are created inside)")
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--split-csv", default="", help="split_trval.csv (study_id, split); ids must be train/val")
    ap.add_argument("--shard", default=None, help="i/N applied to the ids file (ids[i::N]); omit when the file is already a shard")
    ap.add_argument("--tag", default="s0")
    ap.add_argument("--max-cases", type=int, default=0)
    a = ap.parse_args()

    sys.path.insert(0, os.environ["M5_MWSRC"])
    sys.path.insert(0, os.environ["M5_A5SRC"])
    import nibabel as nib
    import torch
    import a5_prep as A5
    from common import load_cfg, read_plans
    from encoder import NnUNetEncoder
    from patches import finalize, label_lookup, resample_ct, units_from_labels
    from worker import seg_nnunet, with_oom_retry

    cfg = load_cfg(a.config)
    cfg["out"] = Path(a.out)
    for sub in ("masks", "prep", "patches"):
        (cfg["out"] / sub).mkdir(parents=True, exist_ok=True)
    ids = load_ids(a.ids_file, a.split_csv, a.shard)
    todo = [i for i in ids if not (cfg["out"] / "patches" / f"{i}.json").exists()]
    if a.max_cases:
        todo = todo[:a.max_cases]
    torch.set_num_threads(2)
    enc = NnUNetEncoder(cfg["ts_model_dir"], device=cfg["device"])
    plans, lookup = read_plans(cfg), label_lookup(cfg)
    host = socket.gethostname()
    print(f"{host} s1a {a.tag}: {len(ids)} ids, {len(todo)} to do", flush=True)
    tlog = cfg["out"] / f"s1a_time_{a.tag}.csv"
    new = not tlog.exists()
    t00, n_ok = time.time(), 0
    with open(tlog, "a") as tf:
        if new:
            tf.write("id,read_s,seg_s,total_s,shape5,shape3\n")
        for k, cid in enumerate(todo):
            t = time.time()
            try:
                img = A5.load_vol5(Path(a.vol5) / f"{cid}.npz")
                z = float(img.header.get_zooms()[2])
                assert abs(z - 5.0) < 0.05, f"{cid}: z spacing {z} mm, expected 5.0 (vol5 is not a 5 mm volume)"
                t_read = time.time() - t
                img_r, hu = resample_ct(img, plans)
                lab = with_oom_retry(lambda: seg_nnunet(enc, hu))
                assert lab.shape == hu.shape, (lab.shape, hu.shape)   # mask and prep share the 3 mm grid (crop scripts require it)
                mk = cfg["out"] / "masks"
                tmp = mk / f".{cid}.tmp.nii.gz"
                nib.save(nib.Nifti1Image(lab.transpose(2, 1, 0), img_r.affine), str(tmp))
                os.replace(tmp, mk / f"{cid}.nii.gz")
                t_seg = time.time() - t - t_read
                finalize(cfg, cid, hu, units_from_labels(cfg, lab, lookup), img_r.affine, False, plans)
                n_ok += 1
                tf.write(f"{cid},{t_read:.2f},{t_seg:.2f},{time.time() - t:.2f},{'x'.join(map(str, img.shape))},"
                         f"{'x'.join(map(str, hu.shape))}\n")
                tf.flush()
                torch.cuda.empty_cache()
                if k % 20 == 0 or k < 3:
                    print(f"[{k + 1}/{len(todo)}] {cid} read {t_read:.1f}s seg {t_seg:.1f}s total {time.time() - t:.1f}s "
                          f"avg {(time.time() - t00) / (k + 1):.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                with open(cfg["out"] / "failed_s1a.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "host": host, "tag": a.tag, "err": repr(e)[:500]}) + "\n")
                print(f"{cid} FAILED {e!r}", flush=True)
                torch.cuda.empty_cache()
    print(f"S1A_DONE {a.tag}: {n_ok}/{len(todo)} ok in {time.time() - t00:.0f}s", flush=True)


if __name__ == "__main__":
    main()
