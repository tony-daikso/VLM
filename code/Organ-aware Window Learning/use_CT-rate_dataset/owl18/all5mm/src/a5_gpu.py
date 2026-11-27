#!/usr/bin/env python3
"""all5mm step 2 (nano5 GPU): 5 mm-sim volume -> TotalSegmentator total fast mask -> RADAR+ embeddings -> OWL18 embeddings.

One process = one shard (--shard i/n) on one GPU; several processes share a GPU.  Per case, UNCHANGED code paths:
  input  vol5/<id>.npz (a5_prep: 5 mm slabs, native in-plane, canonical RAS)           [--thin: raw CT-RATE .nii.gz, as stored]
  1. TS   : totalsegmentator(nii float32, None, ml=True, fast=True, device=gpu)  = scripts/run_ctrate.py step 2
            -> out/masks/<id>.nii.gz (uint8, on the input grid)
  2. RADAR: run_ctrate.to_radar_orientation -> build_lut mapping -> radar_on_merlin Extractor.run (RADAR+ Merlin ckpt, amp)
            -> out/radar/<id>.npz (same keys as ctrate_radar/embeddings)                  = run_ctrate.py step 3
  3. OWL  : owl18 patches.process(img, msk) (TS change_spacing to the TS297 3 mm grid, units, tiles) -> extract.embed_case
            (frozen TS297 encoder, 4 windows, stages 1-3 mask pooling) -> out/owl/emb/<window>/<id>.npz = owl18 run_full.py
Streaming: cases are taken as soon as vol5/<id>.npz has arrived (relay); the process exits when every id of its shard is
done/failed, or after --max-idle s without new input once <root>/logs/TRANSFER_DONE exists (or --max-idle-hard s).
Per-case timings -> logs/gpu_<tag>.csv; failures -> logs/failed_<tag>.jsonl.  Only train/dev ids (split csv).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

R = Path(os.environ.get("A5_ROOT", "/work/james128333/Tony/all5mm"))
sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "code" / "RADAR_ON_MERLIN"))
sys.path.insert(0, str(R / "code" / "ctrate_scripts"))
sys.path.insert(0, str(R / "code" / "owl18" / "src"))


def say(m):
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default=str(R / "out"))
    ap.add_argument("--in-dir", default=str(R / "vol5"))
    ap.add_argument("--thin", action="store_true", help="input = raw CT-RATE .nii.gz in --in-dir (reproduction check only)")
    ap.add_argument("--owl-config", default=str(R / "code" / "owl18" / "config" / "config_5mm.yaml"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-idle", type=int, default=900)
    ap.add_argument("--max-idle-hard", type=int, default=6 * 3600)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ts-api", action="store_true", help="stock TS nnUNetv2_predict (default: ts_lean in-process predictor)")
    ap.add_argument("--stop-file", default=str(R / "STOP"), help="stop cleanly (between cases) once this file exists")
    ap.add_argument("--delete-input", action="store_true", help="delete the input file after a case is fully done (5 mm only)")
    a = ap.parse_args()

    import nibabel as nib
    import pandas as pd
    import torch
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator
    if not a.ts_api:
        import ts_lean
        ts_lean.install()
    from radar_on_merlin.extractor import Extractor, SkipCase
    from radar_on_merlin.organs import build_lut
    from radar_on_merlin.pipeline import ts_device_for
    from run_ctrate import to_radar_orientation
    from common import load_cfg, read_plans, unit_names
    from patches import label_lookup, process
    from extract import emb_path, embed_case, window_key
    from encoder import build_encoder
    import a5_prep

    out = Path(a.out)
    for d in ("masks", "radar", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(R / "lists" / "split_traindev.csv", usecols=["volume", "split"])
    ok_ids = set(sp.volume[sp.split.isin(["train", "dev"])])
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert all(i in ok_ids for i in ids), "non train/dev id"
    i_, n_ = map(int, a.shard.split("/"))
    ids = ids[i_::n_]
    if a.limit:
        ids = ids[:a.limit]

    cfg = load_cfg(a.owl_config)
    cfg["out"] = out / "owl"
    for sub in ("prep", "patches", "emb", "qc", "results"):
        (cfg["out"] / sub).mkdir(parents=True, exist_ok=True)
    plans, lookup = read_plans(cfg), label_lookup(cfg)
    wins = [(window_key(nm, w), w) for nm, w in cfg["windows"].items()]
    for k, _ in wins:
        (cfg["out"] / "emb" / k).mkdir(parents=True, exist_ok=True)
    ul = unit_names(cfg)
    torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", False))
    enc = build_encoder(cfg)
    ext = Extractor(str(R / "code" / "RADAR_ON_MERLIN" / "ckpt" / "radar_plus_merlin_image_only.pth"), device="cuda",
                    mask_source="totalseg", amp=True)
    ts_device = ts_device_for(ext.device)
    lut = build_lut(dict(class_map["total"]))
    import importlib.metadata
    case_meta = {"mask_source": "totalseg", "amp": ext.amp, "ts_version": importlib.metadata.version("TotalSegmentator"),
                 "ts_fast": True, "ckpt": "radar_plus_merlin_image_only.pth", "hu_window": np.array(ext.hu_window),
                 "radar_axcodes": "LAS", "input": "thin (repro check)" if a.thin else
                 f"5mm-sim (a5_prep) inplane_bin<{a5_prep.BIN_BELOW_MM}mm={os.environ.get('A5_INPLANE_BIN', '1')}"}

    def inp(cid):
        if a.thin:
            return Path(a.in_dir) / f"{cid}.nii.gz"
        p = Path(a.in_dir) / f"{cid}.npz"
        return p if p.exists() else Path(a.in_dir) / f"{cid}.nii.gz"      # legacy a5_prep output

    def done(cid):
        return (out / "radar" / f"{cid}.npz").exists() and all(emb_path(cfg, k, cid).exists() for k, _ in wins)

    failed = set()
    logf = out / "logs" / f"gpu_{a.tag}.csv"
    new = not logf.exists()
    fh = open(logf, "a", newline="")
    wr = csv.writer(fh)
    if new:
        wr.writerow(["id", "load_s", "ts_s", "radar_s", "owl_prep_s", "owl_emb_s", "total_s", "shape", "n_organs", "finished"])
    say(f"a5_gpu shard {a.shard}: {len(ids)} ids, thin={a.thin}, out={out}")
    t_last, n_ok = time.time(), 0
    stopped = False
    while not stopped:
        todo = [c for c in ids if c not in failed and not done(c)]
        if not todo:
            break
        ready = [c for c in todo if inp(c).exists() or (not a.thin and (Path(a.in_dir) / f"{c}.nii.gz").exists())]
        if not ready:
            idle = time.time() - t_last
            tdone = (R / "logs" / "TRANSFER_DONE").exists() or all((R / "logs" / f"TRANSFER_DONE_{t}").exists() for t in ("ct", "spark"))
            if (tdone and idle > a.max_idle) or idle > a.max_idle_hard:
                say(f"stop: {len(todo)} ids without input after {idle:.0f} s idle")
                break
            time.sleep(20)
            continue
        for cid in ready:
            if Path(a.stop_file).exists():
                say(f"stop file {a.stop_file}")
                stopped = True
                break
            t0 = time.time()
            tm = {}
            try:
                t = time.time()
                img = nib.load(str(inp(cid))) if a.thin else a5_prep.load_vol5(inp(cid))
                nii = nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine, img.header)
                tm["load_s"] = time.time() - t
                t = time.time()
                mpath = out / "masks" / f"{cid}.nii.gz"
                if mpath.exists():
                    ts = np.asarray(nib.load(str(mpath)).dataobj).astype(np.uint8)
                else:
                    seg = totalsegmentator(nii, None, ml=True, fast=True, device=ts_device, quiet=True)
                    ts = np.asarray(seg.dataobj).astype(np.uint8)
                    mn = nib.Nifti1Image(ts, nii.affine)
                    mn.set_data_dtype(np.uint8)
                    tmp = out / "masks" / f".{cid}.tmp.nii.gz"
                    nib.save(mn, str(tmp))
                    os.replace(tmp, mpath)
                tm["ts_s"] = time.time() - t
                t = time.time()
                if not (out / "radar" / f"{cid}.npz").exists():
                    image, spacing, tsr, src_codes = to_radar_orientation(nii, ts)
                    mask = lut[np.clip(tsr, 0, len(lut) - 1)]
                    o = ext.run(image, spacing, mask)
                    o["spacing"] = np.array(spacing, dtype=np.float32)
                    o["source_axcodes"] = np.array(src_codes)
                    for k, v in case_meta.items():
                        o[k] = np.array(v)
                    tmp = out / "radar" / f".{cid}.tmp.npz"
                    np.savez_compressed(tmp, **o)
                    os.replace(tmp, out / "radar" / f"{cid}.npz")
                    tm["n_organs"] = int(o["organ_present"].sum())
                    del image, mask, o
                tm["radar_s"] = time.time() - t
                t = time.time()
                msk_img = nib.Nifti1Image(ts, nii.affine)
                process(cfg, cid, plans, lookup, img=nib.Nifti1Image(np.asarray(img.dataobj), img.affine), msk=msk_img)
                tm["owl_prep_s"] = time.time() - t
                t = time.time()
                res = embed_case(cfg, enc, cid, wins, ul)
                for wk, arrs in res.items():
                    if not np.all(np.isfinite(arrs["emb"])):
                        raise ValueError(f"non-finite OWL embedding {wk}")
                for wk, arrs in res.items():
                    tmp = emb_path(cfg, wk, cid).with_suffix(".tmp.npz")
                    np.savez(tmp, **arrs)
                    tmp.rename(emb_path(cfg, wk, cid))
                (cfg["out"] / "prep" / f"{cid}.npz").unlink(missing_ok=True)
                tm["owl_emb_s"] = time.time() - t
                if a.delete_input and not a.thin and done(cid):
                    inp(cid).unlink(missing_ok=True)
                n_ok += 1
                wr.writerow([cid] + [f"{tm.get(k, 0):.2f}" for k in ("load_s", "ts_s", "radar_s", "owl_prep_s", "owl_emb_s")]
                            + [f"{time.time() - t0:.2f}", "x".join(map(str, img.shape)), tm.get("n_organs", -1),
                               f"{dt.datetime.now():%F %T}"])
                fh.flush()
            except SkipCase as e:
                failed.add(cid)
                with open(out / "logs" / f"failed_{a.tag}.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "err": f"skipped: {e}"}) + "\n")
            except Exception as e:  # noqa: BLE001
                failed.add(cid)
                with open(out / "logs" / f"failed_{a.tag}.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "err": repr(e)[:300], "tb": traceback.format_exc()[-800:]}) + "\n")
                say(f"FAILED {cid}: {repr(e)[:200]}")
                if "out of memory" in repr(e):
                    torch.cuda.empty_cache()
            t_last = time.time()
            if n_ok % 25 == 0 and n_ok:
                say(f"ok {n_ok}, failed {len(failed)}, left {len([c for c in ids if c not in failed and not done(c)])}")
    say(f"finished shard {a.shard}: ok {n_ok}, failed {len(failed)}")
    (out / "logs" / f"SHARD_DONE_{a.tag}").write_text(json.dumps({"ok": n_ok, "failed": sorted(failed)}))


if __name__ == "__main__":
    main()
