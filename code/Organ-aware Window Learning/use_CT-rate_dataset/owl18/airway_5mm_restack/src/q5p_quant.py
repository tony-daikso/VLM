"""airway_5mm_restack step 2 (CPU only): airway_stats + densitometry recomputed with the 5 mm TotalSegmentator masks
(all5mm/features/masks = TS total run on the 5 mm slab volume all5mm/vol5) instead of the thin-slice TS masks.

Unchanged: the Dataset117 5 mm segmentation seg5/<id>.b2 (airway_emb_5mm, VS grid 0.703x0.703x1.0, canonical crop).
Per case:
  1. crop geometry of seg5 re-derived from the thin TS mask exactly as ae5_prep (lungs + 10 mm, as_closest_canonical,
     VS shape = round(shape * zooms / VS)); asserted equal to seg5.shape.  (The thin mask is used ONLY for this box.)
  2. lobes 5 mm: 5 mm TS mask (labels 10..14) sampled nearest at the native canonical crop voxel centres (world coords),
     then exactly ae5_prep: nearest F.interpolate -> VS (lobev), TS change_spacing 1.5 mm order 0 (lobe15).
  3. HU 5 mm: vol5 slab volume (a5_prep.load_vol5) trilinear-sampled at the VS voxel world coords (ring / wall HU).
  4. densitometry (ae5_prep copy = extract_nod) directly on vol5 + 5 mm lobes (the 5 mm slab grid).
  5. airway_stats (ae5_quant copy, verbatim) with (seg5, lobev5, xv5, lobe15_5).
  --check: also airway_stats with the THIN lobes through the same code path -> must equal airway_emb_5mm quant5mm/<id>.json for
           every non-HU a_* feature (validates the re-derived geometry).
Output work/quant5p/<id>.json {"a": ..., "d": ..., "geom": ..., ["a_thin_check": ...]}.  --collect -> work/quant5p_raw.pkl.
usage: python -B q5p_quant.py --ids-file F [--workers 6] [--check-ids F] [--collect]"""
import argparse
import datetime as dt
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("Q5P_ROOT", "/media/daikso/Tony/CT-rate/owl18/airway_5mm_restack"))
SEG5 = Path(os.environ.get("Q5P_SEG5", "/media/daikso/Tony/CT-rate/owl18/airway_emb_5mm/seg5"))
TMASK = Path(os.environ.get("Q5P_TMASK", "/media/daikso/Tony/CT-rate/owl18/masks"))
M5 = Path(os.environ.get("Q5P_M5", "/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks"))
VOL5 = [Path(p) for p in os.environ.get("Q5P_VOL5", "/media/daikso/Tony/CT-rate/owl18/all5mm/vol5").split(":")]
Q5REF = Path(os.environ.get("Q5P_Q5REF", "/media/daikso/Tony/CT-rate/owl18/airway_emb_5mm/quant5mm"))
SRC = os.environ.get("Q5P_SRC", "/media/daikso/Tony/CT-rate/owl18/airway_5mm_restack/src")
sys.path.insert(0, SRC)
from q5p_copied import airway_stats, densitometry, load_vol5  # noqa: E402  (verbatim copies, see q5p_copied.py)

VS = (0.703125, 0.703125, 1.0)
HU_FEATS = {"ring1_hu", "ring2_hu", "ring1_p75", "wall_hu"}
_G = {}


def unpack(b):
    import blosc2
    return blosc2.unpack_array2(b)


def geom_from_thin(cid):
    """= ae5_prep crop: returns (canonical crop affine, canonical crop shape, thin lobes on the crop (1..5), zooms)."""
    import nibabel as nib
    from totalsegmentator.alignment import as_closest_canonical
    msk = nib.load(str(TMASK / f"{cid}.nii.gz"))
    lab = np.asanyarray(msk.dataobj).astype(np.uint8)
    zooms = np.array(msk.header.get_zooms()[:3], float)
    lung = (lab >= 10) & (lab <= 14)
    addon = (np.array([10, 10, 10]) / zooms).astype(int)
    nz = np.nonzero(lung)
    bbox = [[max(0, int(w.min()) - a_), min(n_, int(w.max()) + 1 + a_)] for w, a_, n_ in zip(nz, addon, lung.shape)]
    sl = tuple(slice(a_, b_) for a_, b_ in bbox)
    aff = np.copy(msk.affine)
    aff[:3, 3] = np.dot(msk.affine, np.array([bbox[0][0], bbox[1][0], bbox[2][0], 1]))[:3]
    lob_c = as_closest_canonical(nib.Nifti1Image(np.where(lung[sl], lab[sl] - 9, 0).astype(np.uint8), aff))
    return lob_c, bbox


def axis_index(aff_src, n_src, aff_dst):
    """per-axis float index in the dst grid of the src grid voxel centres (both canonical, axis-aligned)."""
    for A in (aff_src, aff_dst):
        off = A[:3, :3] - np.diag(np.diag(A[:3, :3]))
        assert np.abs(off).max() < 1e-3, "non axis-aligned affine"
    out = []
    for k in range(3):
        w = aff_src[k, 3] + aff_src[k, k] * np.arange(n_src[k])
        out.append((w - aff_dst[k, 3]) / aff_dst[k, k])
    return out


def sample_nearest(vol, idx):
    ii = [np.rint(x).astype(int) for x in idx]
    inside = [(x >= 0) & (x < n) for x, n in zip(ii, vol.shape)]
    ii = [np.clip(x, 0, n - 1) for x, n in zip(ii, vol.shape)]
    out = vol[np.ix_(*ii)]
    out = out * (inside[0][:, None, None] & inside[1][None, :, None] & inside[2][None, None, :])
    return out


def sample_general(vol, aff_vol, aff_src, shape_src, order):
    """fallback for oblique affines: vol sampled at the voxel centres of the (aff_src, shape_src) grid, slice by slice
    (scipy map_coordinates, order 0 = nearest / 1 = trilinear; outside = 0 for order 0, edge for order 1)."""
    from scipy import ndimage as ndi
    M = np.linalg.inv(aff_vol) @ aff_src
    ii, jj = np.meshgrid(np.arange(shape_src[0]), np.arange(shape_src[1]), indexing="ij")
    out = np.zeros(shape_src, np.float32)
    vf = vol.astype(np.float32)
    for k in range(shape_src[2]):
        c = M[:3, 0, None, None] * ii + M[:3, 1, None, None] * jj + M[:3, 2, None, None] * k + M[:3, 3, None, None]
        out[:, :, k] = ndi.map_coordinates(vf, c, order=order, mode="constant" if order == 0 else "nearest", cval=0)
    return out


def is_axis_aligned(*affs):
    return all(np.abs(A[:3, :3] - np.diag(np.diag(A[:3, :3]))).max() < 1e-3 for A in affs)


def lerp_axis(a, pos, axis):
    n = a.shape[axis]
    pos = np.clip(pos, 0, n - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0).astype(np.float32)
    shp = [1, 1, 1]; shp[axis] = -1
    w = w.reshape(shp)
    return np.take(a, i0, axis) * (1 - w) + np.take(a, i1, axis) * w


def lobes_to_vs(lb, shp):
    """= ae5_prep.resample_vs lobe branch (torch nearest)."""
    import torch
    import torch.nn.functional as F
    if tuple(shp) == tuple(lb.shape):
        return lb
    with torch.no_grad():
        return F.interpolate(torch.from_numpy(lb).float()[None, None], size=tuple(shp), mode="nearest")[0, 0].byte().numpy()


def one(cid):
    import nibabel as nib
    from totalsegmentator.resampling import change_spacing
    out = ROOT / "work" / "quant5p" / f"{cid}.json"
    if out.exists():
        return cid, None, 0.0
    t = time.time()
    try:
        lob_c, bbox = geom_from_thin(cid)
        aff_c = lob_c.affine
        sh_c = lob_c.shape
        zc = np.array(lob_c.header.get_zooms()[:3], float)
        shp = tuple(int(round(s * a / b)) for s, a, b in zip(sh_c, zc, VS))
        segv = unpack((SEG5 / f"{cid}.b2").read_bytes())
        assert tuple(segv.shape) == shp, ("geometry mismatch", segv.shape, shp)
        # ---- 5 mm TS lobes on the native canonical crop, then the ae5_prep path
        m5 = nib.load(str(M5 / f"{cid}.nii.gz"))
        lab5 = np.asanyarray(m5.dataobj).astype(np.uint8)
        lob5 = np.where((lab5 >= 10) & (lab5 <= 14), lab5 - 9, 0).astype(np.uint8)
        oblique = not is_axis_aligned(aff_c, m5.affine)
        if oblique:
            lb5_c = np.rint(sample_general(lob5, m5.affine, aff_c, sh_c, 0)).astype(np.uint8)
        else:
            lb5_c = sample_nearest(lob5, axis_index(aff_c, sh_c, m5.affine)).astype(np.uint8)
        lobev5 = lobes_to_vs(lb5_c, shp)
        lobe15_5 = np.asarray(change_spacing(nib.Nifti1Image(lb5_c, aff_c), [1.5, 1.5, 1.5], order=0, dtype=np.uint8, nr_cpus=1).dataobj).astype(np.uint8)
        # ---- 5 mm HU (slab volume) at the VS voxel world coordinates (align_corners=True grid of the crop)
        vp = [p for p in (d / f"{cid}.npz" for d in VOL5) if p.exists()] + [p for p in (d / f"{cid}.nii.gz" for d in VOL5) if p.exists()]
        assert vp, "no vol5"
        im5 = load_vol5(vp[0])
        assert np.allclose(im5.affine[:3, :3], m5.affine[:3, :3], atol=1e-3) and np.allclose(im5.affine[:3, 3], m5.affine[:3, 3], atol=1e-2) \
            and im5.shape == m5.shape, "vol5 / 5 mm mask grid mismatch"
        h5 = np.asarray(im5.dataobj).astype(np.float32)
        aff_vs = np.array(aff_c, float).copy()
        for k in range(3):
            aff_vs[k, k] = aff_c[k, k] * (sh_c[k] - 1) / max(shp[k] - 1, 1)
        if oblique:
            x = sample_general(h5, im5.affine, aff_vs, shp, 1)
        else:
            idx = axis_index(aff_vs, shp, im5.affine)
            x = h5
            for k in range(3):
                x = lerp_axis(x, idx[k], k)
        xv5 = np.clip(np.rint(x), -32768, 32767).astype(np.int16)
        del x, h5
        a = airway_stats(segv, lobev5, xv5, lobe15_5, VS)
        # ---- densitometry on the 5 mm slab grid with the 5 mm lobes
        dens = densitometry(np.asarray(im5.dataobj).astype(np.int16), np.where(lob5 > 0, lob5 + 9, 0).astype(np.uint8), im5.affine,
                            np.array(im5.header.get_zooms()[:3], float))
        rec = {"a": a, "d": dens, "geom": {"bbox": bbox, "crop_shape": list(sh_c), "vs_shape": list(shp), "vol5": str(vp[0]), "oblique": bool(oblique),
                                           "lung_vox_thin_crop": int((lob_c.get_fdata() > 0).sum()), "lung_vox_5mm_crop": int((lb5_c > 0).sum()),
                                           "lobe_agree_crop": float((np.asarray(lob_c.dataobj) == lb5_c)[(np.asarray(lob_c.dataobj) > 0) | (lb5_c > 0)].mean())}}
        if cid in _G["check"]:
            lbt = np.asarray(lob_c.dataobj).astype(np.uint8)
            lobev_t = lobes_to_vs(lbt, shp)
            lobe15_t = np.asarray(change_spacing(lob_c, [1.5, 1.5, 1.5], order=0, dtype=np.uint8, nr_cpus=1).dataobj).astype(np.uint8)
            rec["a_thin_check"] = airway_stats(segv, lobev_t, xv5, lobe15_t, VS)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        os.replace(tmp, out)
        return cid, None, time.time() - t
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-400:])[:900], 0.0


def _init(check):
    os.nice(10)
    import torch
    torch.set_num_threads(1)
    _G["check"] = check


REG = ["lung", "left", "right", "upper", "lower", "LUL", "LLL", "RUL", "RML", "RLL", "zlow", "zmid", "zup",
       "L_zlow", "L_zmid", "L_zup", "R_zlow", "R_zmid", "R_zup"]
ST = ["vol_ml", "mean", "sd", "laa950", "laa856", "haa", "dense250", "p15", "p50", "p85", "p95"]


def collect(ids):
    import pandas as pd
    rows, chk = [], []
    for i in ids:
        p = ROOT / "work" / "quant5p" / f"{i}.json"
        if not p.exists():
            continue
        q = json.loads(p.read_text())
        r = {"id": i}
        for g in REG:
            for s in ST:
                r[f"d_{g}_{s}"] = q["d"].get(g, {}).get(s, np.nan)
        for k, v in q["a"].items():
            r["a_" + k] = v
        r.update({"g_" + k: v for k, v in q["geom"].items() if k in ("lung_vox_thin_crop", "lung_vox_5mm_crop", "lobe_agree_crop")})
        rows.append(r)
        if "a_thin_check" in q:
            ref = json.loads((Q5REF / f"{i}.json").read_text())["a"]
            for k, v in q["a_thin_check"].items():
                if k in HU_FEATS:
                    continue
                chk.append({"id": i, "feat": k, "recomputed": v, "airway_emb_5mm": ref.get(k, np.nan)})
    Q = pd.DataFrame(rows).set_index("id")
    Q.to_pickle(ROOT / "work" / "quant5p_raw.pkl")
    print("collected", Q.shape)
    if chk:
        C = pd.DataFrame(chk)
        C["absdiff"] = (C.recomputed - C.airway_emb_5mm).abs()
        C.to_csv(ROOT / "results" / "q5p_geometry_check.csv", index=False)
        print("geometry check (thin lobes through this code vs airway_emb_5mm quant5mm, non-HU a_*):",
              len(C), "values;", int((C.absdiff > 1e-6).sum()), "differ; max |diff|", C.absdiff.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--check-ids", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    if a.collect:
        return collect(ids)
    (ROOT / "work" / "quant5p").mkdir(parents=True, exist_ok=True)
    check = set(l.strip() for l in open(a.check_ids) if l.strip()) if a.check_ids else set()
    todo = [i for i in ids if not (ROOT / "work" / "quant5p" / f"{i}.json").exists()]
    say = lambda m: print(f"[{dt.datetime.now():%F %T}] {m}", flush=True)
    say(f"{len(ids)} ids, {len(todo)} to do, workers {a.workers}, check {len(check)}")
    t0, ok, bad = time.time(), 0, 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(check,), maxtasksperchild=30) as pool:
        for k, (cid, err, s) in enumerate(pool.imap_unordered(one, todo), 1):
            if err:
                bad += 1
                with open(ROOT / "logs" / "q5p_failed.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "err": err}) + "\n")
                say(f"FAILED {cid} {err[:300]}")
            else:
                ok += 1
            if k % 50 == 0 or k == len(todo) or k <= 3:
                say(f"{k}/{len(todo)} ok {ok} fail {bad}; {(time.time() - t0) / k:.2f} s/case wall; last {s:.1f}s")
    say(f"finished ok {ok} fail {bad} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
