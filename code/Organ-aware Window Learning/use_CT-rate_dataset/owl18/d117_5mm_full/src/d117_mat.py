"""d117_5mm_ft: materialise model-grid arrays from the COMPACT stage (stage_c/<id>.npz), used identically on Spark (CPU) and
nano5 (GPU for the trilinear resampling).

5 mm input (s5) = det5mm thick_slab (ae5_prep copy, verbatim) split in two halves:
   slab half  (Spark): 0.5 mm linear upsample along z -> contiguous 5.0 mm boxcar slabs (phase 0 = crop start) -> rint to int16
              (= a real 5 mm reconstruction stores integer HU slabs); shipped as slab5 (X, Y, ns)
   back half  (materialise): scipy.ndimage.zoom(order 1, mode nearest, grid_mode=True) of the slabs back to the native z grid,
              rint  (identical code to thick_slab; the only difference vs ae5 is the integer rounding of the slabs, <= 1 HU)
   then resample_vs (= ae_prep / ae5_prep resample_vs: torch trilinear align_corners=True to 0.703125 x 0.703125 x 1.0, round).
p5 (training only) = det5mm s2_build.slab_sim (verbatim copy in d117_prep.py) with T = 5.0 mm EXACTLY and a random slab phase in
   {0.5, 1.0, ..., 4.5} mm (seed crc32(id + "p5")), on the native thin crop, then resample_vs.  NO other slab thickness is used.
Shipping grid: the thin crop is first resampled IN-PLANE ONLY to 0.703125 mm (inplane_vs, int16) on Spark; all z operations
   (slabs, back-projection, z resampling) are done on that grid.  Every z/in-plane operation is separable and linear, so this
   equals the ae5 order up to integer rounding (<= ~1 HU); it cuts the shipped size for 0.3-0.6 mm in-plane scans.
thin (teacher input only) = resample_vs of the in-plane-resampled thin crop.  lobe = nearest resample of the 5 mm-TS lobe crop."""
import json
import zlib

import numpy as np

VS = (0.703125, 0.703125, 1.0)


def unpack(b):
    import blosc2
    return blosc2.unpack_array2(np.asarray(b).tobytes())


def slab_from_thin(h, sp):
    """h (X, Y, Z) int16 native canonical crop -> slab5 (X, Y, ns) int16."""
    from ae5_prep import thick_slab
    _, slab = thick_slab(np.ascontiguousarray(h.transpose(2, 1, 0)), float(sp), 5.0, 0.5)
    return np.clip(np.rint(slab), -32768, 32767).astype(np.int16).transpose(2, 1, 0).copy()


def inplane_vs(h, zc):
    """in-plane only part of resample_vs (torch trilinear align_corners=True with the z size unchanged = bilinear in-plane,
    exact identity along z), rounded to int16.  Trilinear interpolation is separable, so inplane_vs followed by resample_vs
    with zc_ip = (VS0, VS1, zc2) equals resample_vs(h, zc) up to this one intermediate rounding (<= 1 HU)."""
    import torch
    import torch.nn.functional as F
    shp = (int(round(h.shape[0] * zc[0] / VS[0])), int(round(h.shape[1] * zc[1] / VS[1])), h.shape[2])
    if shp == tuple(h.shape):
        return h
    with torch.no_grad():
        x = F.interpolate(torch.from_numpy(np.ascontiguousarray(h)).float()[None, None], size=shp, mode="trilinear",
                          align_corners=True)[0, 0]
        return x.round_().clamp_(-32768, 32767).short().numpy()


def back_from_slab(slab5, n, sp, T=5.0):
    """= second half of thick_slab applied to the integer slabs -> (X, Y, n) int16 on the native z grid."""
    from scipy import ndimage as ndi
    s = np.ascontiguousarray(slab5.transpose(2, 1, 0)).astype(np.float32)
    ns = s.shape[0]
    nb = int(round(ns * T / sp))
    back = ndi.zoom(s, (nb / ns, 1, 1), order=1, mode="nearest", grid_mode=True)
    if back.shape[0] < n:
        back = np.concatenate([back, np.repeat(back[-1:], n - back.shape[0], 0)], 0)
    return np.clip(np.rint(back[:n]), -32768, 32767).astype(np.int16).transpose(2, 1, 0).copy()


def resample_vs(h, lb, zc, device="cpu"):
    """= ae_prep.resample_vs (torch trilinear align_corners=True; lobes nearest), optionally on cuda."""
    import torch
    import torch.nn.functional as F
    shp = tuple(int(round(s * a / b)) for s, a, b in zip(h.shape, zc, VS))
    if shp == tuple(h.shape):
        return h, lb
    with torch.no_grad():
        x = F.interpolate(torch.from_numpy(np.ascontiguousarray(h)).to(device).float()[None, None], size=shp, mode="trilinear",
                          align_corners=True)[0, 0]
        h2 = x.round_().clamp_(-32768, 32767).short().cpu().numpy()
        del x
        l2 = None
        if lb is not None:
            l2 = F.interpolate(torch.from_numpy(np.ascontiguousarray(lb)).to(device).float()[None, None], size=shp,
                               mode="nearest")[0, 0].byte().cpu().numpy()
    return h2, l2


def lobe_vs(lb, zc):
    import torch
    import torch.nn.functional as F
    shp = tuple(int(round(s * a / b)) for s, a, b in zip(lb.shape, zc, VS))
    if shp == tuple(lb.shape):
        return lb
    with torch.no_grad():
        return F.interpolate(torch.from_numpy(np.ascontiguousarray(lb)).float()[None, None], size=shp, mode="nearest")[0, 0].byte().numpy()


def p5_phase(cid):
    rng = np.random.default_rng(zlib.crc32((cid + "p5").encode()))
    return float(rng.integers(1, 10)) * 0.5


def mat(z, cid, want=("s5",), device="cpu"):
    """z = np.load(stage_c npz). want subset of s5 / p5 / thin / lobe -> dict of VS arrays (X, Y, Z) + meta."""
    from d117_prep import slab_sim
    zc = np.asarray(z["zc"], float)                  # native crop zooms (lobe crop lb is on this grid)
    zi = np.asarray(z["zc_ip"], float)               # (VS0, VS1, native z): grid of slab5 / hip
    n = int(z["shape_native"][2])
    out = {"sim": json.loads(str(z["sim"]))}
    if "s5" in want:
        out["s5"], _ = resample_vs(back_from_slab(unpack(z["slab5"]), n, zc[2]), None, zi, device)
    if "lobe" in want or "thin" in want or "p5" in want:
        lb = unpack(z["lb"])
        if "lobe" in want:
            out["lobe"] = lobe_vs(lb, zc)
    if "thin" in want or "p5" in want:
        h = unpack(z["hip"])
        if "thin" in want:
            out["thin"], _ = resample_vs(h, None, zi, device)
        if "p5" in want:
            ph = p5_phase(cid)
            x = slab_sim(np.ascontiguousarray(h.transpose(2, 1, 0)), 5.0, ph, sp=float(zc[2]))
            out["p5"], _ = resample_vs(np.clip(x, -32768, 32767).astype(np.int16).transpose(2, 1, 0).copy(), None, zi, device)
            out["p5_phase"] = ph
    return out
