"""Fine-grained lung-lobe tokens (pilot). Same CT read / TS 3 mm prep / TS masks / lobe patch / frozen Dataset297
encoder stages 1-3 / windowing as owl18 src/run_full.py; only the pooling differs.

Per lobe patch (112x112x128 @3 mm, nnU-Net z,y,x order) and per window, the patch is cut into a 14x14x16 grid of
8x8x8-voxel cells (24 mm cubes = one stage-3 voxel). For each cell with >=1 lobe voxel:
  mean_s  (s=1,2,3; 64/128/256 ch): lobe-fraction-weighted mean of the stage-s map inside the cell (same weights as
          extract.pool_stage: avg-pooled lobe mask), W_s = sum of those weights (so lobe mean = sum(mean_s*W_s)/sum(W_s)).
  max_s   (s=1,2; 64/128 ch): channel-wise max over stage-s voxels inside the cell with lobe fraction >= 0.5
          (cell without such voxel -> its mean_s).
  token = [mean1 | mean2 | mean3 | max1 | max2] = 640-d (fp16, NOT normalised; normalise at train time).
Also writes the lobe-level 448-d token computed exactly like extract.embed_case (sanity check vs emb/).
Output tokens/<window>/<id>.npz: tok [T,640] f16, W [T,3] f32, nvox [T] i16 (lobe voxels in cell, max 512),
  lobe [T] i8 (0..4), cell [T,3] i16 (global cell origin in voxels), lobe_emb [5,448] f16, lobe_present [5].
Only train/dev ids accepted. Reads CTs from the exFAT HDD under one lock (like run_full). prep deleted after use.

usage: python extract_fine.py --ids ids_train.txt,ids_dev.txt --workers 5
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

O = Path("/media/daikso/Tony/CT-rate/owl18")
P = O / "fine_lung_pilot"
sys.path.insert(0, str(O / "src"))
CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
CFG = P / "config_fine.yaml"
WINDOWS = {"lung": {"level": -600, "width": 1500}, "baseline": {"type": "baseline"}}
LOBES = 5          # first 5 units of organ_map_chest.yaml are the lobes
CELL = 8           # cell edge in 3 mm voxels = one stage-3 voxel
_G = {}


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    return CT / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def load():
    from common import load_cfg
    cfg = load_cfg(CFG)
    cfg["out"] = P / "work"
    return cfg


def _init(lock):
    from common import read_plans
    from patches import label_lookup
    cfg = load()
    _G.update(cfg=cfg, plans=read_plans(cfg), lookup=label_lookup(cfg), lock=lock)


def _prep(cid):
    import nibabel as nib
    from patches import process
    cfg, tm = _G["cfg"], {}
    try:
        if (P / "STOP").exists():
            return cid, "STOP", tm
        t = time.time()
        with _G["lock"]:
            tm["lock_wait_s"] = time.time() - t
            t = time.time()
            raw = open(ct_path(cid), "rb").read()
            tm["disk_read_s"] = time.time() - t
        t = time.time()
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
        del raw
        process(cfg, cid, _G["plans"], _G["lookup"], img=img)
        tm["cpu_s"] = time.time() - t
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        return cid, repr(e)[:500], tm


def embed_fine(cfg, enc, cid, tiles_per_batch=2):
    import torch
    import torch.nn.functional as F
    from extract import crop
    from windowing import apply_window
    prep = np.load(cfg["out"] / "prep" / f"{cid}.npz")
    hu, units = prep["hu"], prep["units"]
    info = json.loads((cfg["out"] / "patches" / f"{cid}.json").read_text())
    names = list(cfg["organ_map"].keys())[:LOBES]
    Pz = list(enc.patch_size)
    wins = list(WINDOWS.items())
    W = len(wins)
    jobs = [(k, t) for k, u in enumerate(names) if info["units"][u]["present"] for t in info["units"][u]["tiles"]]
    res = {wn: dict(tok=[], W=[], nvox=[], lobe=[], cell=[]) for wn, _ in wins}
    lobe_acc = {wn: {} for wn, _ in wins}
    lobe_w = np.zeros(LOBES)
    for i0 in range(0, len(jobs), tiles_per_batch):
        chunk = jobs[i0:i0 + tiles_per_batch]
        xs, ms = [], []
        for k, t in chunk:
            h = torch.from_numpy(crop(hu, t["start"], Pz, cfg["pad_hu"])).to(enc.device)
            ms.append(torch.from_numpy(crop(units, t["start"], Pz, 0) == k + 1).float().to(enc.device)[None, None])
            xs += [apply_window(h, w, enc.norm) for _, w in wins]
        x = torch.stack(xs)[:, None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            feats = enc.stage_features(x, upto=3)
        with torch.no_grad():
            for b, (k, t) in enumerate(chunk):
                m = ms[b]
                nv = F.avg_pool3d(m, CELL, CELL)[0, 0] * CELL ** 3                 # lobe voxels per cell
                sel = torch.nonzero(nv > 0.5)                                        # [T,3] cell idx
                means, Ws, maxs, lobe_vecs = [], [], [], []
                for s in (1, 2, 3):
                    fs = feats[s][b * W:(b + 1) * W].float()                         # [W,C,z,y,x]
                    f = 2 ** s
                    w = F.avg_pool3d(m, f, f)                                        # lobe fraction per stage voxel
                    r = CELL // f
                    Wc = F.avg_pool3d(w, r, r) * r ** 3 if r > 1 else w             # [1,1,14,14,16]
                    Sc = F.avg_pool3d(fs * w, r, r) * r ** 3 if r > 1 else fs * w   # [W,C,14,14,16]
                    mc = Sc / Wc.clamp_min(1e-6)
                    means.append(mc[:, :, sel[:, 0], sel[:, 1], sel[:, 2]])          # [W,C,T]
                    Ws.append(Wc[0, 0][sel[:, 0], sel[:, 1], sel[:, 2]])
                    lobe_vecs.append(F.normalize((fs * w).sum((2, 3, 4)) / w.sum(), dim=1))   # = pool_stage (no fallback)
                    if s < 3:
                        fm = fs.masked_fill(w < 0.5, float("-inf"))
                        mx = F.max_pool3d(fm, r, r)
                        mx = torch.where(torch.isfinite(mx), mx, mc)
                        maxs.append(mx[:, :, sel[:, 0], sel[:, 1], sel[:, 2]])
                tok = torch.cat(means + maxs, 1).permute(0, 2, 1)                    # [W,T,640]
                Wt = torch.stack(Ws, 1)                                              # [T,3]
                lv = torch.cat(lobe_vecs, 1)                                         # [W,448]
                cell = (sel * CELL + torch.tensor(t["start"], device=sel.device)).cpu().numpy().astype(np.int16)
                for j, (wn, _) in enumerate(wins):
                    rr = res[wn]
                    rr["tok"].append(tok[j].cpu().numpy().astype(np.float16))
                    rr["W"].append(Wt.cpu().numpy().astype(np.float32))
                    rr["nvox"].append(nv[sel[:, 0], sel[:, 1], sel[:, 2]].round().cpu().numpy().astype(np.int16))
                    rr["lobe"].append(np.full(len(sel), k, np.int8))
                    rr["cell"].append(cell)
                    lobe_acc[wn][k] = lobe_acc[wn].get(k, 0.0) + lv[j].cpu().numpy() * t["n_vox"]
                lobe_w[k] += t["n_vox"]
    out = {}
    for wn, _ in wins:
        rr = res[wn]
        le = np.zeros((LOBES, 448), np.float32)
        for k, a in lobe_acc[wn].items():
            le[k] = a / lobe_w[k]
        out[wn] = dict(tok=np.concatenate(rr["tok"]), W=np.concatenate(rr["W"]), nvox=np.concatenate(rr["nvox"]),
                       lobe=np.concatenate(rr["lobe"]), cell=np.concatenate(rr["cell"]),
                       lobe_emb=le.astype(np.float16), lobe_present=lobe_w > 0,
                       n_tiles=np.array([sum(1 for kk, _ in jobs if kk == k) for k in range(LOBES)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, help="comma list of id files (relative to fine_lung_pilot/)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="pilot")
    a = ap.parse_args()
    import pandas as pd
    import torch
    from encoder import build_encoder
    ids = []
    for f in a.ids.split(","):
        ids += [l.strip() for l in open(P / f) if l.strip()]
    sp = pd.read_csv(O / "split.csv", usecols=["volume", "split"])
    ok = set(sp.volume[sp.split.isin(["train", "dev"])])
    assert all(i in ok for i in ids), "non train/dev id refused"
    if a.limit:
        ids = ids[:a.limit]
    cfg = load()
    for sub in ("prep", "patches"):
        (cfg["out"] / sub).mkdir(parents=True, exist_ok=True)
    tdir = P / "tokens"
    for wn in WINDOWS:
        (tdir / wn).mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not all((tdir / wn / f"{i}.npz").exists() for wn in WINDOWS)]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"extract_fine: {len(ids)} ids, {len(ids) - len(todo)} done, {len(todo)} to do, workers={a.workers}")
    ctx = mp.get_context("spawn")
    lock = ctx.Lock()
    pool = ctx.Pool(a.workers, initializer=_init, initargs=(lock,))
    torch.backends.cudnn.benchmark = False
    enc = build_encoder(cfg)
    logf = P / "logs" / f"extract_{a.tag}.csv"
    new = not logf.exists()
    t0, n_ok, n_fail = time.time(), 0, 0
    with open(logf, "a", newline="") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(["id", "lock_wait_s", "disk_read_s", "cpu_s", "gpu_s", "peak_gpu_gib", "n_tok", "bytes", "finished"])
        for cid, err, tm in pool.imap_unordered(_prep, todo):
            if err == "STOP":
                continue
            if err is None:
                try:
                    torch.cuda.reset_peak_memory_stats()
                    t = time.time()
                    res = embed_fine(cfg, enc, cid)
                    gs = time.time() - t
                    nb = 0
                    for wn, arrs in res.items():
                        assert np.all(np.isfinite(arrs["tok"])), "non-finite"
                        p = tdir / wn / f"{cid}.npz"
                        tmp = p.with_suffix(".tmp.npz")
                        np.savez(tmp, **arrs)
                        tmp.rename(p)
                        nb += p.stat().st_size
                    wr.writerow([cid, f"{tm.get('lock_wait_s', 0):.2f}", f"{tm.get('disk_read_s', 0):.2f}", f"{tm.get('cpu_s', 0):.2f}",
                                 f"{gs:.2f}", f"{torch.cuda.max_memory_allocated() / 2**30:.2f}", len(res['lung']['tok']), nb,
                                 f"{dt.datetime.now():%H:%M:%S}"])
                    fh.flush()
                    n_ok += 1
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:500]
                    torch.cuda.empty_cache()
            (cfg["out"] / "prep" / f"{cid}.npz").unlink(missing_ok=True)
            if err is not None:
                n_fail += 1
                with open(P / "logs" / f"failed_{a.tag}.jsonl", "a") as ff:
                    ff.write(json.dumps({"id": cid, "err": err}) + "\n")
                say(f"FAILED {cid} {err}")
            k = n_ok + n_fail
            if k % 50 == 0 or k == len(todo):
                el = time.time() - t0
                say(f"{k}/{len(todo)} ok {n_ok} fail {n_fail}; {el / k:.2f} s/case; ETA {dt.datetime.now() + dt.timedelta(seconds=el / k * (len(todo) - k)):%H:%M}")
    pool.close()
    pool.join()
    say(f"DONE ok {n_ok} fail {n_fail} in {time.time() - t0:.0f}s")
    (P / "logs" / f"DONE_{a.tag}").write_text(f"ok {n_ok} fail {n_fail} sec {time.time() - t0:.0f}\n")


if __name__ == "__main__":
    main()
