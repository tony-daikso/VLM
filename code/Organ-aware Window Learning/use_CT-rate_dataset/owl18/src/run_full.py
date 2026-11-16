"""CT-RATE full extraction driver: existing TS masks -> prep -> patches -> 4 windows -> 448-d embeddings.

Uses the unmodified Merlin functions (patches.process, extract.embed_case); only the orchestration is new:
  * CT files sit on one exFAT-fuse HDD: parallel readers thrash it (pilot: 4 procs = no faster than 1). So N CPU
    workers share ONE disk lock: a worker reads the whole .nii.gz sequentially under the lock, then gunzips /
    resamples / regrids / saves prep outside the lock.
  * the main process owns the GPU: embeds each finished case (all windows), writes emb/<window>/<id>.npz exactly
    like extract.py, then deletes prep/<id>.npz (--keep-prep to keep). patches/<id>.json is kept (small).
  * resumable: a case with every window file present is skipped. A failing case is logged to
    logs/failed_full.jsonl (id, stage, error) and the run goes on; it is retried on the next start.
  * stop cleanly: touch <out>/STOP_FULL.  Done marker: <out>/logs/FULL_DONE.json (only when not stopped).
Only split.csv (volume, split) is read; no labels. Splits other than train / dev are refused.

usage: python src/run_full.py --config config/config_full.yaml --splits train,dev --workers 3
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import io
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
_G = {}


def ct_path(vol: str) -> Path:
    sp, n, s, _ = vol.split("_")  # train_1_a_1
    return CT / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def _init(cfg_path, out, lock):
    from common import load_cfg, read_plans
    from patches import label_lookup
    cfg = load_cfg(cfg_path)
    cfg["out"] = Path(out)
    _G.update(cfg=cfg, plans=read_plans(cfg), lookup=label_lookup(cfg), lock=lock)


def _prep(cid):
    """CPU stage for one case. Returns (cid, error or None, timings)."""
    import nibabel as nib
    from patches import process
    cfg, tm = _G["cfg"], {}
    try:
        if (cfg["out"] / "STOP_FULL").exists():
            return cid, "STOP", tm
        if (cfg["out"] / "patches" / f"{cid}.json").exists() and (cfg["out"] / "prep" / f"{cid}.npz").exists():
            return cid, None, {"reused_prep": 1}
        p = ct_path(cid)
        if not (cfg["out"] / "masks" / f"{cid}.nii.gz").exists():
            raise FileNotFoundError(f"mask missing for {cid}")
        t = time.time()
        with _G["lock"]:
            tm["lock_wait_s"] = time.time() - t
            t = time.time()
            with open(p, "rb") as fh:
                raw = fh.read()
            tm["disk_read_s"] = time.time() - t
        tm["ct_mb"] = len(raw) / 2**20
        t = time.time()
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
        del raw
        zooms = np.array(img.header.get_zooms()[:3], dtype=float)
        if img.ndim != 3 or not np.all(np.isfinite(zooms)) or np.any(zooms <= 0) or not np.all(np.isfinite(img.affine)):
            raise ValueError(f"bad geometry: shape={img.shape} zooms={zooms.tolist()}")
        ext = np.array(img.shape) * zooms
        if np.any(ext > 3000):
            raise ValueError(f"implausible extent mm {ext.tolist()}")
        process(cfg, cid, _G["plans"], _G["lookup"], img=img)
        tm["cpu_s"] = time.time() - t
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        return cid, repr(e)[:500], tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="override output_dir")
    ap.add_argument("--splits", default=None, help="comma list from split.csv: train,dev")
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--keep-prep", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)
    a = ap.parse_args()

    import pandas as pd
    import torch
    from common import load_cfg, unit_names
    from extract import emb_path, embed_case, window_key
    cfg = load_cfg(a.config)
    if a.out:
        cfg["out"] = Path(a.out)
    out = cfg["out"] = cfg["out"].resolve()
    for sub in ("prep", "patches", "emb", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    assert (out / "masks" / "class_map.json").exists(), f"{out}/masks must be a symlink to the TS mask folder"
    sp = pd.read_csv(cfg["split_file"], usecols=["volume", "split"])
    split_of = dict(zip(sp.volume, sp.split))
    if a.ids_file:
        ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    else:
        want = a.splits.split(",")
        ids = sorted(sp.volume[sp.split.isin(want)])
    bad = [i for i in ids if split_of.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids are not train/dev (e.g. {bad[:3]}): refused"
    wins = [(window_key(n, w), w) for n, w in cfg["windows"].items()]
    for k, _ in wins:
        (out / "emb" / k).mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not all(emb_path(cfg, k, i).exists() for k, _ in wins)]
    n_all, n_skip = len(ids), len(ids) - len(todo)

    def say(msg):
        print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)

    say(f"run_full: {n_all} ids, {n_skip} already done, {len(todo)} to do; workers={a.workers}; out={out}; windows={[k for k, _ in wins]}")
    (out / "logs" / "FULL_DONE.json").unlink(missing_ok=True)
    ctx = mp.get_context("spawn")
    lock = ctx.Lock()
    pool = ctx.Pool(a.workers, initializer=_init, initargs=(a.config, str(out), lock))
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", True))
    from encoder import build_encoder
    enc = build_encoder(cfg)
    ul = unit_names(cfg)
    failf = out / "logs" / "failed_full.jsonl"
    logf = out / "logs" / "full_log.csv"
    new = not logf.exists()
    n_ok = n_fail = 0
    stopped = False
    t0 = time.time()
    recent = []
    with open(logf, "a", newline="") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(["id", "ct_mb", "lock_wait_s", "disk_read_s", "cpu_s", "gpu_s", "peak_gpu_gib", "n_tiles", "n_fallback", "finished"])
        for cid, err, tm in pool.imap_unordered(_prep, todo):
            if err == "STOP":
                stopped = True
                continue
            stage = "prep"
            if err is None:
                stage = "embed"
                try:
                    torch.cuda.reset_peak_memory_stats()
                    t = time.time()
                    res = embed_case(cfg, enc, cid, wins, ul)
                    for wk, arrs in res.items():
                        e = arrs["emb"]
                        if not np.all(np.isfinite(e)):
                            raise ValueError(f"non-finite embedding in window {wk}")
                    for wk, arrs in res.items():
                        tmp = emb_path(cfg, wk, cid).with_suffix(".tmp.npz")
                        np.savez(tmp, **arrs)
                        tmp.rename(emb_path(cfg, wk, cid))
                    a0 = next(iter(res.values()))
                    wr.writerow([cid, f"{tm.get('ct_mb', 0):.1f}", f"{tm.get('lock_wait_s', 0):.2f}", f"{tm.get('disk_read_s', 0):.2f}",
                                 f"{tm.get('cpu_s', 0):.2f}", f"{time.time() - t:.2f}", f"{torch.cuda.max_memory_allocated() / 2**30:.2f}",
                                 int(a0["n_tiles"].sum()), int(a0["n_fallback"].sum()), f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"])
                    fh.flush()
                    n_ok += 1
                    if not a.keep_prep:
                        (out / "prep" / f"{cid}.npz").unlink(missing_ok=True)
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:500]
                    if "out of memory" in err:
                        torch.cuda.empty_cache()
            if err is not None:
                n_fail += 1
                with open(failf, "a") as ff:
                    ff.write(json.dumps({"id": cid, "stage": stage, "err": err, "time": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}) + "\n")
                (out / "prep" / f"{cid}.npz").unlink(missing_ok=True)
                say(f"FAILED {cid} [{stage}] {err}")
            recent.append(time.time())
            recent = recent[-200:]
            k = n_ok + n_fail
            if k % a.log_every == 0 or k == len(todo):
                el = time.time() - t0
                rate = (recent[-1] - recent[0]) / max(len(recent) - 1, 1) if len(recent) > 1 else el / k
                eta = dt.datetime.now() + dt.timedelta(seconds=rate * (len(todo) - k))
                say(f"done {n_skip + n_ok}/{n_all} (this run ok {n_ok}, failed {n_fail}, left {len(todo) - k}) "
                    f"{el / k:.2f} s/case overall, {rate:.2f} s/case last {len(recent)}; ETA {eta:%m-%d %H:%M}")
    pool.close()
    pool.join()
    el = time.time() - t0
    summary = dict(n_ids=n_all, done_before=n_skip, ok_this_run=n_ok, failed_this_run=n_fail, seconds=round(el),
                   finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}", stopped=stopped,
                   n_emb_per_window={k: len(list((out / "emb" / k).glob("*.npz"))) for k, _ in wins})
    say(f"finished: {summary}")
    if not stopped:
        (out / "logs" / "FULL_DONE.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
