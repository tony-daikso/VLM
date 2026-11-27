"""CT-RATE fine-tune planning: cache-format test on <= 20 train scans (no labels read, train split only).

For each id: read the raw .nii.gz ONCE from the exFAT HDD (single reader, sequential) and keep a copy in raw20/ so
later tests never touch CTDATA again; then gunzip -> canonical (RAS) -> (z,y,x) and build the candidate caches:
  A  full chest (body bbox) 3 mm iso             int16 HU
  B  full chest (body bbox) 1.5 mm iso           int16 HU
  C  lung crop (TS lobes 10-14 bbox + 10 mm) 1.5 mm iso  int16 HU
  D  full chest 1x1x3 mm (z=3)  (CT-FM native)   int16 HU
  E  full chest 1x1x5 mm (z=5)  (RADAR native)   int16 HU
  M3 TS mask on the A grid (3 mm, nearest)       uint8
  A_w3 / C_w3: A / C as 3-window uint8 (lung -600/1500, mediastinal 40/400, bone 400/1800)
Each array is encoded as raw .npy, np.savez_compressed (zlib) and blosc2 (zstd clevel 5 + shuffle); sizes and
encode / decode times are logged. One blosc2 file per variant is written to samples/ for the GPU tests.
usage: python cache_test.py ids20.txt
"""
import csv, gzip, io, json, sys, time
from pathlib import Path

import blosc2
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

torch.set_num_threads(2)
CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
MASKS = Path("/media/daikso/Tony/A6000/ctrate_radar/masks")
OUT = Path("/media/daikso/Tony/CT-rate/owl18/finetune_plan")
RAW, SMP = OUT / "raw20", OUT / "samples"
RAW.mkdir(parents=True, exist_ok=True); SMP.mkdir(parents=True, exist_ok=True)
SPLIT = OUT.parent / "split.csv"
WIN = [(-600, 1500), (40, 400), (400, 1800)]


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    return CT / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def to_zyx(img):
    can = nib.as_closest_canonical(img)
    a = np.asarray(can.dataobj)
    z = np.array(can.header.get_zooms()[:3], float)  # x,y,z
    return np.ascontiguousarray(a.transpose(2, 1, 0)), z[::-1].copy()  # (z,y,x), spacing (sz,sy,sx)


def resample(arr, sp, box, tgt, mode):
    """crop box=(z0,z1,y0,y1,x0,x1) in voxels, resample to target spacing tgt (z,y,x) with torch."""
    z0, z1, y0, y1, x0, x1 = box
    a = arr[z0:z1, y0:y1, x0:x1]
    size = [max(1, int(round(n * s / t))) for n, s, t in zip(a.shape, sp, tgt)]
    t = torch.from_numpy(np.ascontiguousarray(a)).float()[None, None]
    if mode == "nearest":
        o = F.interpolate(t, size=size, mode="nearest")
    else:
        o = F.interpolate(t, size=size, mode="trilinear", align_corners=False)
    return o[0, 0].numpy()


def bbox(m, margin_vox, shape):
    idx = np.where(m)
    out = []
    for d, (lo, hi) in enumerate(zip([i.min() for i in idx], [i.max() for i in idx])):
        out += [max(0, lo - margin_vox[d]), min(shape[d], hi + 1 + margin_vox[d])]
    return tuple(int(v) for v in out)


def enc_all(a):
    r = {}
    t = time.time(); b = io.BytesIO(); np.save(b, a); raw = b.getvalue(); r["npy_mb"] = len(raw) / 2**20
    t = time.time(); b = io.BytesIO(); np.savez_compressed(b, a=a); z = b.getvalue(); r["zlib_enc_s"] = time.time() - t; r["zlib_mb"] = len(z) / 2**20
    t = time.time(); np.load(io.BytesIO(z))["a"]; r["zlib_dec_s"] = time.time() - t
    cp = {"codec": blosc2.Codec.ZSTD, "clevel": 5, "filters": [blosc2.Filter.SHUFFLE], "nthreads": 2}
    t = time.time(); bz = blosc2.pack_array2(a, cparams=cp); r["blosc_enc_s"] = time.time() - t; r["blosc_mb"] = len(bz) / 2**20
    t = time.time(); x = blosc2.unpack_array2(bz); r["blosc_dec_s"] = time.time() - t
    assert np.array_equal(x, a)
    return r, bz


def main():
    ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    assert len(ids) <= 20, "at most 20 cases"
    split = {}
    for row in csv.DictReader(open(SPLIT)):
        split[row["volume"]] = row["split"]
    assert all(split.get(i) == "train" for i in ids), "train ids only"
    logf = OUT / "logs" / "cache_test.csv"; logf.parent.mkdir(exist_ok=True)
    rows = []
    for k, cid in enumerate(ids):
        rec = {"id": cid}
        rp = RAW / f"{cid}.nii.gz"
        t = time.time()
        if rp.exists():
            raw = rp.read_bytes(); rec["hdd_read_s"] = float("nan"); rec["from"] = "raw20"
        else:
            with open(ct_path(cid), "rb") as fh:
                raw = fh.read()
            rec["hdd_read_s"] = time.time() - t; rec["from"] = "CTDATA"
            rp.write_bytes(raw)
        rec["ct_mb"] = len(raw) / 2**20
        t = time.time(); img = nib.Nifti1Image.from_bytes(gzip.decompress(raw)); del raw
        rec["gunzip_s"] = time.time() - t
        t = time.time(); arr, sp = to_zyx(img); arr = arr.astype(np.float32)
        rec["canon_s"] = time.time() - t
        rec["orig_shape"] = "x".join(map(str, arr.shape)); rec["orig_sp"] = "x".join(f"{v:.2f}" for v in sp)
        rec["orig_mvox"] = arr.size / 1e6
        mimg = nib.load(MASKS / f"{cid}.nii.gz")
        msk, msp = to_zyx(mimg)
        rec["mask_shape"] = "x".join(map(str, msk.shape)); rec["mask_sp"] = "x".join(f"{v:.2f}" for v in msp)
        rec["mask_regrid"] = int(msk.shape != arr.shape)
        if msk.shape != arr.shape:  # mask on its own grid (same FOV): bring it to the CT grid (nearest)
            msk = F.interpolate(torch.from_numpy(msk.astype(np.float32))[None, None], size=arr.shape, mode="nearest")[0, 0].numpy()
        msk = msk.astype(np.uint8)
        # body bbox: HU > -500, largest component, on a 4x-downsampled grid
        t = time.time()
        ds = arr[::2, ::4, ::4] > -500
        ds = ndimage.binary_opening(ds, iterations=2)
        lab, n = ndimage.label(ds)
        if n:
            big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
            bb = bbox(lab == big, (1, 2, 2), ds.shape)
            body = (bb[0] * 2, min(arr.shape[0], bb[1] * 2), bb[2] * 4, min(arr.shape[1], bb[3] * 4), bb[4] * 4, min(arr.shape[2], bb[5] * 4))
        else:
            body = (0, arr.shape[0], 0, arr.shape[1], 0, arr.shape[2])
        lung = np.isin(msk, [10, 11, 12, 13, 14])
        mg = [int(round(10 / s)) for s in sp]
        lbox = bbox(lung, mg, arr.shape) if lung.any() else body
        rec["bbox_s"] = time.time() - t
        rec["body_mm"] = "x".join(f"{(body[2*d+1]-body[2*d])*sp[d]:.0f}" for d in range(3))
        rec["lung_mm"] = "x".join(f"{(lbox[2*d+1]-lbox[2*d])*sp[d]:.0f}" for d in range(3))
        V = {"A": (body, (3, 3, 3)), "B": (body, (1.5, 1.5, 1.5)), "C": (lbox, (1.5, 1.5, 1.5)),
             "D": (body, (3, 1, 1)), "E": (body, (5, 1, 1))}
        for name, (box, tg) in V.items():
            t = time.time()
            v = np.clip(np.round(resample(arr, sp, box, tg, "linear")), -1024, 3071).astype(np.int16)
            rec[f"{name}_resample_s"] = time.time() - t
            rec[f"{name}_shape"] = "x".join(map(str, v.shape)); rec[f"{name}_mvox"] = v.size / 1e6
            r, bz = enc_all(v)
            rec.update({f"{name}_{kk}": vv for kk, vv in r.items()})
            if k < 3 or name in ("A", "C"):
                (SMP / f"{cid}_{name}.b2").write_bytes(bz)
            if name in ("A", "C"):
                vf = v.astype(np.float32)
                w3 = np.stack([np.clip((vf - (L - W / 2)) / W * 255, 0, 255) for L, W in WIN]).astype(np.uint8)
                r, _ = enc_all(w3)
                rec.update({f"{name}w3_{kk}": vv for kk, vv in r.items()})
        t = time.time()
        m3 = resample(msk, sp, body, (3, 3, 3), "nearest").astype(np.uint8)
        rec["M3_resample_s"] = time.time() - t
        r, bz = enc_all(m3); rec.update({f"M3_{kk}": vv for kk, vv in r.items()})
        (SMP / f"{cid}_M3.b2").write_bytes(bz)
        rows.append(rec)
        print(json.dumps({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in rec.items()
                          if kk in ("id", "from", "ct_mb", "hdd_read_s", "gunzip_s", "orig_shape", "orig_sp", "body_mm", "lung_mm",
                                    "A_shape", "B_shape", "C_shape", "A_blosc_mb", "B_blosc_mb", "C_blosc_mb", "D_blosc_mb", "B_resample_s")}), flush=True)
        keys = list(dict.fromkeys(kk for r_ in rows for kk in r_))
        with open(logf, "w", newline="") as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    print("DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
