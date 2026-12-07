#!/usr/bin/env python3
"""Merlin 5 mm RADAR+ embedding extraction (RADAR encoder only; TS masks reused from ts5/masks, resampled nearest to the vol5 grid).
Inputs: vol5/<id>.npz (5 mm sim), ts5/masks/<id>.nii.gz (3 mm grid).  Output: <out>/radar/<id>.npz, <out>/log.csv.  Whitelist = train/val only."""
import argparse, csv, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, nibabel as nib
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); T = Path("/mnt/home/tony.tu/Tony/ctrate_lo5mm/sealed_tl/code")
sys.path[:0] = [str(T / "RADAR_ON_MERLIN"), str(T / "ctrate_scripts"), str(M5 / "code/all5mm_src")]
ap = argparse.ArgumentParser()
ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--shard", default="0/1"); ap.add_argument("--workers", type=int, default=3)
a = ap.parse_args()
import torch
import a5_prep as A5
from totalsegmentator.map_to_binary import class_map
from radar_on_merlin.extractor import Extractor
from radar_on_merlin.organs import build_lut
from run_ctrate import to_radar_orientation
ok = {l.split(",")[0] for l in open(M5 / "lists/split_trval.csv").read().splitlines()[1:] if l.split(",")[2] in ("train", "val")}
ids = [l.strip() for l in open(a.ids) if l.strip()]
assert all(i in ok for i in ids), "non train/val id"
i_, n_ = map(int, a.shard.split("/")); ids = ids[i_::n_]
if a.limit: ids = ids[:a.limit]
out = Path(a.out); (out / "radar").mkdir(parents=True, exist_ok=True)
ids = [c for c in ids if not (out / "radar" / f"{c}.npz").exists()]

def mask_on_grid(m, img):
    """nearest resample of the 3 mm mask onto the vol5 grid (both axis-aligned RAS; asserted)."""
    for aff in (m.affine, img.affine):
        assert np.allclose(aff[:3, :3] - np.diag(np.diag(aff[:3, :3])), 0, atol=1e-4), "non-diagonal affine"
    ix = []
    for ax in range(3):
        pos = img.affine[ax, 3] + img.affine[ax, ax] * np.arange(img.shape[ax])
        j = np.rint((pos - m.affine[ax, 3]) / m.affine[ax, ax]).astype(int)
        ix.append((j, (j >= 0) & (j < m.shape[ax])))
    md = np.asarray(m.dataobj)
    out_ = np.zeros(img.shape, np.uint8)
    inside = np.ix_(ix[0][1], ix[1][1], ix[2][1])
    sub = md[np.ix_(np.clip(ix[0][0], 0, m.shape[0]-1), np.clip(ix[1][0], 0, m.shape[1]-1), np.clip(ix[2][0], 0, m.shape[2]-1))]
    keep = ix[0][1][:, None, None] & ix[1][1][None, :, None] & ix[2][1][None, None, :]
    out_[keep] = sub[keep]
    return out_, float(keep.mean())

def load(c):
    t = time.time()
    img = A5.load_vol5(M5 / "vol5" / f"{c}.npz")
    nii = nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine, img.header)
    m = nib.load(str(M5 / "ts5/masks" / f"{c}.nii.gz"))
    ts, cover = mask_on_grid(m, nii)
    return c, nii, ts, cover, time.time() - t

ext = Extractor(str(T / "RADAR_ON_MERLIN/ckpt/radar_plus_merlin_image_only.pth"), device="cuda", mask_source="totalseg", amp=True)
lut = build_lut(dict(class_map["total"]))
fh = open(out / "log.csv", "a", newline=""); wr = csv.writer(fh)
if fh.tell() == 0: wr.writerow(["id", "load_s", "radar_s", "total_s", "shape", "spacing", "n_organs", "mask_cover", "mask_vox"])
t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    futs = [ex.submit(load, c) for c in ids[:a.workers + 1]]; nxt = a.workers + 1
    for k, c in enumerate(ids):
        _, nii, ts, cover, ld = futs[k].result(); futs[k] = None
        if nxt < len(ids): futs.append(ex.submit(load, ids[nxt])); nxt += 1
        t = time.time()
        image, spacing, tsr, ax = to_radar_orientation(nii, ts)
        mask = lut[np.clip(tsr, 0, len(lut) - 1)]
        o = ext.run(image, spacing, mask)
        torch.cuda.synchronize()
        o["spacing"] = np.array(spacing, np.float32)
        tmp = out / "radar" / f".{c}.tmp.npz"; np.savez_compressed(tmp, **o); os.replace(tmp, out / "radar" / f"{c}.npz")
        rs = time.time() - t
        wr.writerow([c, f"{ld:.2f}", f"{rs:.2f}", f"{ld + rs:.2f}", "x".join(map(str, nii.shape)), "x".join(f"{s:.2f}" for s in spacing),
                     int(o["organ_present"].sum()), f"{cover:.4f}", int((ts > 0).sum())]); fh.flush()
print(f"done {len(ids)} cases in {time.time()-t0:.0f}s", flush=True)
