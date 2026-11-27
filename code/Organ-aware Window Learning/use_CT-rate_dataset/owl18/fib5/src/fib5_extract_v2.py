#!/usr/bin/env python3
"""fib5 — 5 mm-compliant re-do of the fibrosis_mil full_c1 patch cache (CPU only; CT-rate + Spark).

Copied from fibrosis_mil/src/fm_extract.py (old file untouched) and changed ONLY where the old code touched thin slices:
  old fm_extract.py L104-105 read the raw thin CT (CTDATA) and the THIN TotalSegmentator mask owl18/masks/<vol>.nii.gz;
  L111-123 lung bbox crop from the thin mask; L127-128 slab grid anchored on the thin-mask lung z-range; L134-135 lobe labels
  taken from the thin mask at the slab-centre native slice; L146-159 subpleural band (EDT) + candidate patch centres from
  those thin lobe labels.
New (this file):
  image  = all5mm vol5/<vol>.npz via a5_prep.load_vol5 (the project-standard simulated 5 mm volume; canonical RAS, Z = 5 mm
           slabs, in-plane native or 2x2-binned when the native pixel < 0.6 mm).  Nothing else of the raw CT is read.
  mask   = TotalSegmentator `total` run ON THE 5 mm IMAGE (all5mm features/masks, Spark copy nod5/masks5), lobes 10-14,
           asserted to be on exactly the load_vol5 grid (same shape, affine allclose).
  crop   = lung bbox of the 5 mm mask (+40 mm in-plane, +1 slab in z for the neighbour channels).
  slabs  = the vol5 slabs themselves (no re-simulation); channels = slabs k-1, k, k+1 (15 mm context, as before).
  in-plane: resampled to 0.70 mm exactly as before (image linear, lobe labels nearest) -> a 96 px patch is still 67.2 mm, i.e.
           the PHYSICAL patch size is kept although the vol5 pixel is 0.6-1.2 mm (binned cases are up-sampled, nothing invented
           beyond linear interpolation).
  band / grid / weights / 192 instances / seed / HU window [-1024, 200] -> uint8: unchanged (fixed constants, no data stats).
Compliance guard: a sys.addaudithook records EVERY file the process (and each worker) opens; opening anything under CTDATA,
owl18/masks/, ft_cache, crop_int16, fibrosis_mil*/, *valid_fixed*, *test_locked* raises immediately; the set of data
directories opened is written to logs/opened_dirs_<host>.json.
stages: extract <ids_file> <workers> | pilot <ids_file> (8 cases + overlay PNGs)
test_locked / official valid are never opened (cohort = labels_fib3_v1 train/dev rows only)."""
import json
import os
import socket
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("FIB5_ROOT", "/media/daikso/Tony/CT-rate/owl18/fib5"))
VOL5 = Path(os.environ.get("FIB5_VOL5", "/media/daikso/Tony/CT-rate/owl18/all5mm/vol5"))
MASK = Path(os.environ.get("FIB5_MASK", "/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks"))
A5SRC = os.environ.get("FIB5_A5SRC", "/media/daikso/Tony/CT-rate/owl18/all5mm/src")
WK = ROOT / "work"
NI, PS, SP = 192, 96, 0.70
HU0, HU1 = -1024.0, 200.0
BAND_MM, GRID_MM = 20.0, 12.0
W_UPPER, W_APEX = 2.0, 1.5
FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "/fibrosis_mil", "valid_fixed", "test_locked", "/masks_thin")
OPENED = set()


def _audit(ev, args):
    if ev != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = os.fsdecode(args[0]) if not isinstance(args[0], os.PathLike) else os.fspath(args[0])
    if not isinstance(p, str):
        return
    for f in FORBID:
        if f in p:
            raise PermissionError(f"fib5 guard: forbidden path opened: {p}")
    if p.startswith("/") and not p.startswith(("/proc", "/sys", "/dev", "/usr", "/etc", "/lib", "/tmp")) and "site-packages" not in p \
            and "/envs/" not in p and "radar_env" not in p and ".cache" not in p:
        OPENED.add(os.path.dirname(p))


sys.addaudithook(_audit)
sys.path.insert(0, A5SRC)
from a5_prep import load_vol5  # noqa: E402


def init():
    os.nice(10)
    os.environ["OMP_NUM_THREADS"] = "1"


def vol5_path(vol):
    p = VOL5 / f"{vol}.npz"
    return p if p.exists() else VOL5 / f"{vol}.nii.gz"      # legacy vol5 files (load_vol5 handles both)


def load_case(vol):
    import nibabel as nib
    img = load_vol5(vol5_path(vol))
    m = nib.load(str(MASK / f"{vol}.nii.gz"))
    h = np.asarray(img.dataobj)
    lab = np.asarray(m.dataobj).astype(np.uint8)
    assert lab.shape == h.shape, ("mask/vol5 shape", lab.shape, h.shape)
    assert np.allclose(m.affine, img.affine, atol=1e-3), ("mask/vol5 affine", m.affine.tolist(), img.affine.tolist())
    aff = np.asarray(img.affine, float)
    px = np.sqrt((aff[:3, :3] ** 2).sum(0))
    assert abs(px[2] - 5.0) < 1e-3, ("not a 5 mm slab grid", px.tolist())
    return h, lab, aff, px


def one(vol, keep_debug=False):
    from scipy import ndimage as ndi
    t0 = time.time()
    fp, fm = WK / "patches" / f"{vol}.npy", WK / "meta" / f"{vol}.npz"
    if fp.exists() and fm.exists() and not keep_debug:
        return vol, "skip", 0.0, sorted(OPENED)
    if (ROOT / "logs/STOP_extract").exists():
        return vol, "STOP", 0.0, sorted(OPENED)
    try:
        h, lab, aff, px = load_case(vol)
        lab[(lab < 10) | (lab > 14)] = 0
        if not lab.any():
            raise ValueError("no lung in 5 mm TS mask")
        lo, hi = [], []
        for ax in range(3):
            a = np.nonzero(lab.any(axis=tuple(i for i in range(3) if i != ax)))[0]
            lo.append(int(a[0])); hi.append(int(a[-1]))
        mxy = [int(np.ceil(40 / px[i])) for i in range(2)]
        xs = slice(max(lo[0] - mxy[0], 0), min(hi[0] + mxy[0] + 1, h.shape[0]))
        ys = slice(max(lo[1] - mxy[1], 0), min(hi[1] + mxy[1] + 1, h.shape[1]))
        zidx = np.arange(lo[2] - 1, hi[2] + 2)                       # lung slabs + 1 neighbour each side
        zin = (zidx >= 0) & (zidx < h.shape[2])
        S = len(zidx)
        slabs = np.full((S, xs.stop - xs.start, ys.stop - ys.start), HU0, np.float32)
        lsl = np.zeros(slabs.shape, np.uint8)
        slabs[zin] = np.moveaxis(h[xs, ys][:, :, zidx[zin]].astype(np.float32), 2, 0)
        lsl[zin] = np.moveaxis(lab[xs, ys][:, :, zidx[zin]], 2, 0)
        lsl[0] = 0; lsl[-1] = 0                                       # padding / neighbour-only slabs are not candidates
        del h, lab
        f = (px[0] / SP, px[1] / SP)
        X1, Y1 = int(round(slabs.shape[1] * f[0])), int(round(slabs.shape[2] * f[1]))
        zf_ = (X1 / slabs.shape[1], Y1 / slabs.shape[2])
        R = np.empty((S, X1, Y1), np.float32); Lb = np.empty((S, X1, Y1), np.uint8)
        for s in range(S):
            R[s] = ndi.zoom(slabs[s], zf_, order=1, grid_mode=True, mode="nearest")
            Lb[s] = ndi.zoom(lsl[s], zf_, order=0, grid_mode=True, mode="nearest")
        del slabs, lsl
        g = max(int(round(GRID_MM / SP)), 1)
        lungz = [s for s in range(1, S - 1) if Lb[s].any()]
        zs0, zs1 = min(lungz), max(lungz)
        cand = []
        for s in lungz:
            lung = Lb[s] > 0
            d = ndi.distance_transform_edt(lung) * SP
            band = lung & (d <= BAND_MM)
            band[(np.arange(X1) % g != 0), :] = False
            band[:, (np.arange(Y1) % g != 0)] = False
            xx, yy = np.nonzero(band)
            zf = (s - zs0) / max(zs1 - zs0, 1)
            for x, y in zip(xx, yy):
                cand.append((s, x, y, Lb[s, x, y], d[x, y], zf))
        cand = np.array(cand, np.float64)
        if len(cand) == 0:
            raise ValueError("no candidate centres")
        lobe = cand[:, 3].astype(int); zf = cand[:, 5]
        apex = zf >= 0.75
        w = np.where(np.isin(lobe, [10, 12]), W_UPPER, 1.0) * np.where(apex, W_APEX, 1.0)
        rng = np.random.default_rng(zlib.crc32(vol.encode()))
        nc = len(cand)
        if nc >= NI:
            pick = rng.choice(nc, NI, replace=False, p=w / w.sum())
        else:
            pick = np.r_[np.arange(nc), rng.choice(nc, NI - nc, replace=True, p=w / w.sum())]
        pick = pick[np.lexsort((cand[pick, 2], cand[pick, 1], cand[pick, 0]))]
        # in-code check: every chosen centre is inside the 5 mm lung mask and within the subpleural band
        cs, cx, cy = cand[pick, 0].astype(int), cand[pick, 1].astype(int), cand[pick, 2].astype(int)
        assert (Lb[cs, cx, cy] > 0).all() and (cand[pick, 4] <= BAND_MM).all()
        hh = PS // 2
        Rp = np.pad(R, ((0, 0), (hh, hh), (hh, hh)), constant_values=HU0)
        out = np.empty((NI, 3, PS, PS), np.uint8)
        for i, j in enumerate(pick):
            s, x, y = int(cand[j, 0]), int(cand[j, 1]), int(cand[j, 2])
            p = Rp[s - 1:s + 2, x:x + PS, y:y + PS]
            out[i] = (np.clip((p - HU0) * (255.0 / (HU1 - HU0)), 0, 255) + 0.5).astype(np.uint8)
        # centres back to vol5 voxel indices (for overlays / audit)
        vx = xs.start + (cx + 0.5) / zf_[0] - 0.5
        vy = ys.start + (cy + 0.5) / zf_[1] - 0.5
        vz = zidx[cs]
        np.save(str(fp) + ".tmp.npy", out); os.replace(str(fp) + ".tmp.npy", fp)
        np.savez(str(fm) + ".tmp.npz", slab=cs.astype(np.int16), cx=cx.astype(np.int16), cy=cy.astype(np.int16),
                 lobe=lobe[pick].astype(np.uint8), dist_mm=cand[pick, 4].astype(np.float32), z_frac=zf[pick].astype(np.float32),
                 apex=apex[pick], n_cand=nc, n_slab=len(lungz), px_vol5=px, shape_rs=np.array([S, X1, Y1]),
                 vox_x=vx.astype(np.float32), vox_y=vy.astype(np.float32), vox_z=vz.astype(np.int16),
                 crop=np.array([xs.start, xs.stop, ys.start, ys.stop, zidx[0], zidx[-1]]),
                 lobe_cand_counts=np.bincount(lobe, minlength=15)[10:15],
                 src=json.dumps(dict(vol5=str(vol5_path(vol)), mask=str(MASK / f"{vol}.nii.gz"))))
        os.replace(str(fm) + ".tmp.npz", fm)
        return vol, "ok", time.time() - t0, sorted(OPENED)
    except Exception as e:  # noqa: BLE001
        if isinstance(e, PermissionError):
            raise
        return vol, f"fail {type(e).__name__}: {e}", time.time() - t0, sorted(OPENED)


def stage_extract(ids_file, nw):
    ids = [l.strip() for l in open(ids_file) if l.strip()]
    host = socket.gethostname()
    log = open(ROOT / f"logs/extract_progress_{host}.txt", "a")
    t = time.time(); k = 0; fails = []; ts = []; dirs = set()
    with Pool(nw, initializer=init, maxtasksperchild=50) as p:
        for r in p.imap_unordered(one, ids, chunksize=2):
            k += 1; dirs.update(r[3])
            if r[1] == "ok":
                ts.append(r[2])
            elif r[1] not in ("skip", "STOP"):
                fails.append(r[:2])
            if k % 100 == 0 or k == len(ids):
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} {k}/{len(ids)} ok {len(ts)} fails {len(fails)} wall "
                          f"{(time.time() - t) / k:.2f} s/case last={r[:3]}\n"); log.flush()
    dirs.update(OPENED)
    data_dirs = sorted({d for d in dirs if not d.startswith(str(WK))})
    J = dict(host=host, ids_file=ids_file, n=len(ids), n_ok=len(ts), fails=fails, sec=round(time.time() - t), workers=nw,
             case_sec_mean=float(np.mean(ts)) if ts else None, data_dirs_opened=data_dirs, forbidden_patterns=FORBID)
    json.dump(J, open(ROOT / f"logs/extract_{host}_{Path(ids_file).stem}.done", "w"), indent=1, ensure_ascii=False)
    json.dump(data_dirs, open(ROOT / f"logs/opened_dirs_{host}.json", "w"), indent=1)
    print(json.dumps({k_: v for k_, v in J.items() if k_ != "fails"}, ensure_ascii=False), "fails:", fails[:20])


def stage_pilot(ids_file, n=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    ids = [l.strip() for l in open(ids_file) if l.strip()]
    ids = ids[::max(len(ids) // n, 1)][:n]
    (ROOT / "figs/pilot").mkdir(parents=True, exist_ok=True)
    rows = []
    for vol in ids:
        r = one(vol, keep_debug=True)
        print(r[:3], flush=True)
        if r[1] != "ok":
            rows.append(dict(volume=vol, status=r[1])); continue
        m = np.load(WK / "meta" / f"{vol}.npz")
        h, lab, aff, px = load_case(vol)
        lung = (lab >= 10) & (lab <= 14)
        vx, vy, vz = m["vox_x"], m["vox_y"], m["vox_z"]
        ix, iy = np.clip(np.rint(vx).astype(int), 0, h.shape[0] - 1), np.clip(np.rint(vy).astype(int), 0, h.shape[1] - 1)
        inside = lung[ix, iy, vz]
        # distance to the lung surface measured independently on the native vol5 grid (mm)
        from scipy import ndimage as ndi
        dmm = np.array([ndi.distance_transform_edt(lung[:, :, z], sampling=px[:2])[a, b] for a, b, z in zip(ix, iy, vz)])
        rows.append(dict(volume=vol, status="ok", px_vol5=round(float(px[0]), 3), n_cand=int(m["n_cand"]), frac_inside_lung5=float(inside.mean()),
                         dist_mm_median=float(np.median(dmm)), dist_mm_max=float(dmm.max()), frac_dist_le_20mm=float((dmm <= 20.5).mean()),
                         patch_mm=PS * SP, patch_px_on_vol5=round(PS * SP / float(px[0]), 1)))
        zs = np.bincount(vz, minlength=h.shape[2])
        show = [int(np.argmax(zs)), int(np.percentile(vz, 85))]
        fig, axs = plt.subplots(1, 2, figsize=(12, 6.2))
        for ax, z in zip(axs, show):
            ax.imshow(np.clip(h[:, :, z].T, -1350, 150), cmap="gray", origin="lower")
            ax.contour(lung[:, :, z].T.astype(float), [0.5], colors="lime", linewidths=0.7, origin="lower")
            sel = vz == z
            half = PS * SP / 2 / px[0]
            for a, b in zip(vx[sel], vy[sel]):
                ax.add_patch(Rectangle((a - half, b - half), 2 * half, 2 * half, fill=False, ec="yellow", lw=0.4, alpha=0.6))
            ax.plot(vx[sel], vy[sel], "r.", ms=4)
            ax.set_title(f"{vol} slab {z} (5 mm) px {px[0]:.2f} mm: {sel.sum()} centres, boxes = 67.2 mm", fontsize=8)
            ax.axis("off")
        fig.suptitle("fib5 pilot: vol5 + 5 mm TS lung contour (green) + MIL patch centres (red) / 96 px@0.70 mm boxes (yellow)", fontsize=9)
        fig.tight_layout(); fig.savefig(ROOT / f"figs/pilot/{vol}.png", dpi=90); plt.close(fig)
        fig, axs = plt.subplots(2, 8, figsize=(16, 4.4))
        P = np.load(WK / "patches" / f"{vol}.npy")
        for i, ax in enumerate(axs.ravel()):
            ax.imshow(P[i * (NI // 16), 1], cmap="gray", vmin=0, vmax=255); ax.axis("off")
        fig.suptitle(f"{vol}: 16 of 192 patches (centre channel, HU -1024..200)", fontsize=9)
        fig.tight_layout(); fig.savefig(ROOT / f"figs/pilot/{vol}_patches.png", dpi=80); plt.close(fig)
    import pandas as pd
    D = pd.DataFrame(rows); D.to_csv(ROOT / "tables/pilot_check.csv", index=False)
    print(D.to_string())
    json.dump(sorted(OPENED), open(ROOT / f"logs/opened_dirs_pilot_{socket.gethostname()}.json", "w"), indent=1)
    print("opened data dirs:", sorted(OPENED))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "extract":
        stage_extract(sys.argv[2], int(sys.argv[3]))
    elif st == "pilot":
        stage_pilot(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
