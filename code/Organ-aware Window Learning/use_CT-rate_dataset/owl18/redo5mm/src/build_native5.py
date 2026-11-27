"""5 mm redo, base layer input: simulated 5 mm volumes from the NATIVE CT-RATE volumes (one HDD pass, CT-rate CPU).

Method (project-wide, = det5mm / nodule_enc / fibrosis_mil): z only, in-plane untouched by the simulation:
  native canonical RAS volume -> det5mm `ne_stage2_copy.thick_slab(x, sp=native z spacing, T=5.0)` (its slab step, copied line for line in slab_only): linear upsample in z to 0.5 mm,
  contiguous non-overlapping 5 mm boxcar slabs (slice spacing = slice thickness = 5 mm).  The 5 mm SLABS are stored (z spacing 5 mm).
  Storage only: body-bbox crop (ft_cache meta body_box_vox, same canonical grid) and in-plane bilinear resample to 1.0 x 1.0 mm
  (= RADAR REF_SPACING in-plane; OWL resamples to 3 mm anyway), int16.
  Mask: the existing TotalSegmentator total mask (thin images; RADAR run, A6000/ctrate_radar/masks) taken at the slab-centre native
  slice (as fibrosis_mil), in-plane nearest to the same 1 mm grid, uint8.  Affine of the stored grid in meta (canonical RAS).
HDD discipline = build_cache.py: reads of /media/daikso/CTDATA under the shared fcntl lock owl18/hdd.lock (+ a pool lock).
Output owl18/redo5mm/native5/{img,msk}/<id>.b2 (blosc2 zstd), meta/<id>.json (done marker, written last).
train / dev only (split.csv); test_locked refused.  No labels read.  Stop: touch native5/STOP.
usage: python build_native5.py [--workers 8] [--limit N] [--ids-file f]"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse, csv, fcntl, gzip, json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/det5mm/src")
CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
MASKS = Path("/media/daikso/Tony/A6000/ctrate_radar/masks")
FT_META = Path(os.environ.get("FT_META", "/media/daikso/Tony/CT-rate/owl18/ft_cache/meta"))
OUT = Path(os.environ.get("NATIVE5", "/media/daikso/Tony/CT-rate/owl18/redo5mm/native5"))
SPLIT = os.environ.get("SPLIT_CSV", "/media/daikso/Tony/CT-rate/owl18/split.csv")
HDD_LOCK = "/media/daikso/Tony/CT-rate/owl18/hdd.lock"
# REMOTE=user@host: run on another machine (Spark) and stream the native CT / mask over ssh from the CT-rate host;
# the CT read still holds the CT-rate hdd.lock (flock on the CT-rate side) - same HDD discipline as local readers.
REMOTE = os.environ.get("REMOTE", "")
T5, INP = 5.0, 1.0
_G = {}


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    return CT / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def pack(a):
    import blosc2
    return blosc2.pack_array2(np.ascontiguousarray(a), cparams={"codec": blosc2.Codec.ZSTD, "clevel": 5, "filters": [blosc2.Filter.SHUFFLE], "nthreads": 1})


def wr(p, b):
    tmp = p.with_suffix(p.suffix + ".tmp"); tmp.write_bytes(b) if isinstance(b, bytes) else tmp.write_text(b); os.replace(tmp, p)


def slab_only(x, sp, T=5.0, fine=0.5):
    """the slab part of det5mm ne_stage2_copy.thick_slab, line for line (the zoom back to the source grid is not needed here)."""
    import torch
    import torch.nn.functional as F
    n = x.shape[0]
    k = int(round(T / fine))
    nf = int(round(n * sp / fine))
    t = torch.from_numpy(x.astype(np.float32))
    Y, X = t.shape[1:]
    f = F.interpolate(t.permute(1, 2, 0).reshape(1, Y * X, n), size=nf, mode="linear", align_corners=False)[0]
    f = f.reshape(Y, X, nf).permute(2, 0, 1)
    ns = int(np.ceil(nf / k))
    if ns * k > nf:      # edge-replicate the last partial slab
        f = torch.cat([f, f[-1:].expand(ns * k - nf, *f.shape[1:])], 0)
    return f.reshape(ns, k, *f.shape[1:]).mean(1).numpy()


def slab_fast(x, sp, T=5.0):
    """exactly slab_only (a linear operator along z): its matrix W (ns x n) is built by slab_only on an identity, then W @ x."""
    n = x.shape[0]
    W = slab_only(np.eye(n, dtype=np.float32)[:, None, :], sp, T)[:, 0, :]        # (ns, n): slab j = sum_i W[j, i] x[i]
    return (W @ x.reshape(n, -1).astype(np.float32)).reshape(W.shape[0], *x.shape[1:])


def _init(lock):
    import torch
    torch.set_num_threads(1); os.environ["OMP_NUM_THREADS"] = "1"
    os.nice(10)
    _G["lock"] = lock


def one(cid):
    import nibabel as nib, torch, torch.nn.functional as F
    tm = {}
    try:
        if (OUT / "STOP").exists():
            return cid, "STOP", tm
        if (OUT / "meta" / f"{cid}.json").exists():
            return cid, None, {"skip": 1}
        meta_ft = json.loads((FT_META / f"{cid}.json").read_text())
        t = time.time()
        with _G["lock"]:
            if REMOTE:
                import subprocess
                tm["lock_wait_s"] = time.time() - t; t = time.time()
                raw = subprocess.run(["ssh", "-o", "BatchMode=yes", REMOTE, f"flock {HDD_LOCK} cat {ct_path(cid)}"], capture_output=True, check=True).stdout
                tm["disk_s"] = time.time() - t
            else:
                with open(HDD_LOCK, "a") as lf:
                    fcntl.flock(lf, fcntl.LOCK_EX)
                    try:
                        tm["lock_wait_s"] = time.time() - t; t = time.time()
                        raw = ct_path(cid).read_bytes()
                        tm["disk_s"] = time.time() - t
                    finally:
                        fcntl.flock(lf, fcntl.LOCK_UN)
        if REMOTE:
            import subprocess, io
            mraw = subprocess.run(["ssh", "-o", "BatchMode=yes", REMOTE, f"cat {MASKS / (cid + '.nii.gz')}"], capture_output=True, check=True).stdout
            msk = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(mraw))); del mraw
        else:
            msk = nib.as_closest_canonical(nib.load(MASKS / f"{cid}.nii.gz"))
        t = time.time()
        img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(raw))); del raw
        A = np.asarray(img.dataobj).astype(np.float32).transpose(2, 1, 0)       # (z, y, x) canonical
        Mk = np.asarray(msk.dataobj).astype(np.uint8).transpose(2, 1, 0)
        if Mk.shape != A.shape:
            raise ValueError(f"mask grid {Mk.shape} != ct {A.shape}")
        sx, sy, sz = [float(v) for v in img.header.get_zooms()[:3]]
        z0, z1, y0, y1, x0, x1 = meta_ft["body_box_vox"]
        if [round(v, 3) for v in (sz, sy, sx)] != [round(v, 3) for v in meta_ft["orig_spacing_zyx"]]:
            raise ValueError("spacing differs from ft_cache meta")
        A = A[z0:z1, y0:y1, x0:x1]; Mk = Mk[z0:z1, y0:y1, x0:x1]
        tm["load_s"] = time.time() - t; t = time.time()
        slab = slab_fast(A, sz, T5)                                            # (ns, Y, X) 5 mm slabs (= thick_slab's slab)
        ns = slab.shape[0]
        zc_mm = np.arange(ns) * T5 + T5 / 2 - sz / 2                          # slab centre, mm from first native slice centre
        zi = np.clip(np.rint(zc_mm / sz).astype(int), 0, A.shape[0] - 1)
        Mz = Mk[zi]
        Y1, X1 = int(round(A.shape[1] * sy / INP)), int(round(A.shape[2] * sx / INP))
        s = F.interpolate(torch.from_numpy(slab)[:, None], size=(Y1, X1), mode="bilinear", align_corners=False)[:, 0].numpy()
        I5 = np.clip(np.rint(s), -1024, 3071).astype(np.int16)
        m = F.interpolate(torch.from_numpy(Mz.astype(np.float32))[:, None], size=(Y1, X1), mode="nearest")[:, 0].numpy().astype(np.uint8)
        tm["sim_s"] = time.time() - t; t = time.time()
        fy, fx, fz = A.shape[1] / Y1, A.shape[2] / X1, T5 / sz
        S = np.array([[fx, 0, 0, x0 + 0.5 * fx - 0.5], [0, fy, 0, y0 + 0.5 * fy - 0.5], [0, 0, fz, z0 + (T5 / 2 - sz / 2) / sz], [0, 0, 0, 1.0]])
        aff = img.affine @ S                                                   # stored (x, y, z) voxel -> RAS mm
        wr(OUT / "img" / f"{cid}.b2", pack(I5)); wr(OUT / "msk" / f"{cid}.b2", pack(m))
        tm["write_s"] = time.time() - t
        meta = {"id": cid, "shape_zyx": list(I5.shape), "spacing_zyx": [T5, INP, INP], "affine_xyz_ras": aff.tolist(),
                "native_spacing_zyx": [sz, sy, sx], "body_box_vox": [z0, z1, y0, y1, x0, x1], "n_slabs": ns,
                "method": "det5mm ne_stage2_copy.thick_slab T=5.0 on native z (canonical RAS); slabs stored; in-plane bilinear -> 1.0 mm; "
                          "TS mask at slab-centre native slice, nearest", "timings": {k: round(v, 2) for k, v in tm.items()},
                "built": time.strftime("%F %T")}
        wr(OUT / "meta" / f"{cid}.json", json.dumps(meta))
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        return cid, repr(e)[:400], tm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids-file", default="")
    a = ap.parse_args()
    for d in ("img", "msk", "meta", "logs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    sp = {r["volume"]: r["split"] for r in csv.DictReader(open(SPLIT))}
    ids = [l.strip() for l in open(a.ids_file)] if a.ids_file else sorted(p.stem for p in FT_META.glob("*.json"))
    bad = [i for i in ids if sp.get(i) not in ("train", "dev")]
    assert not bad, f"refused: {bad[:3]}"
    todo = [i for i in ids if not (OUT / "meta" / f"{i}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(time.strftime("%F %T"), f"{len(ids)} ids, {len(todo)} todo, workers {a.workers}", flush=True)
    ctx = mp.get_context("spawn"); lock = ctx.Lock()
    t0 = time.time(); n = nf = 0
    with ctx.Pool(a.workers, initializer=_init, initargs=(lock,), maxtasksperchild=100) as pool, open(OUT / "logs" / "build.csv", "a") as fh:
        for cid, err, tm in pool.imap_unordered(one, todo):
            if err == "STOP":
                continue
            if err:
                nf += 1
                with open(OUT / "logs" / "failed.jsonl", "a") as ff:
                    ff.write(json.dumps({"id": cid, "err": err}) + "\n")
            else:
                n += 1; fh.write(cid + "," + json.dumps(tm) + "\n")
            k = n + nf
            if k % 200 == 0 or k == len(todo):
                fh.flush(); el = time.time() - t0
                print(time.strftime("%F %T"), f"{k}/{len(todo)} ok {n} fail {nf}  {el / k:.2f} s/case  ETA {(len(todo) - k) * el / k / 3600:.1f} h", flush=True)
    print(time.strftime("%F %T"), "finished", n, nf, flush=True)


if __name__ == "__main__":
    main()
