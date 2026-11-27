"""nod5 / det5mm_ft step 2 (CT-rate CPU, one pass per case): thin answer -> C5 grid -> nnU-Net preprocessed case.
Copied from det5mm/src/s2_build.py (old file untouched) and changed:
  * INPUT  = C5 (A group's 5 mm image cropped with the 5 mm lung mask, nod5/ft_cache5) as is. The old input
             x5 = thick_slab(C) (5 mm simulated on the THIN-mask crop) and the random-thickness copy _rT are removed:
             one input per case (<id>_c5), so the number of training inputs halves (old 2 per case: _s5 + _rT).
  * ANSWER = det5mm labels15 (Dataset913 on the thin 1.5 mm crop C, reused, not recomputed), cleaned exactly as before
             ON THE OLD C GRID (thresholds .3/.7/.5, extrapulmonary test with the THIN lobe mask MC dilated 2 voxels,
             in-lung share .5, consolidation eqd 30 mm / sphericity .6). Using thin MC here is part of producing the
             answer (the target) = the stated exception; nothing thin enters the input, the crop box or the sampling range.
             The cleaned answer is moved to the C5 grid in WORLD coordinates (old C affine from b1_oldC_affine.py, C5
             affine from A's meta) as soft maps, then thresholded on the C5 grid:
               Pc  = P(nodule) with extrapulmonary components set to 0      -> trilinear
               L   = TS lung (0/1)                                            -> trilinear, >= .5
               I   = consolidation-like components (forced ignore, 0/1)      -> trilinear, >= .5
               label = 1 where L, 2 where Pc > .7, 3 where .3 <= Pc <= .7 or I   (same rule as clean_label)
             Rescue: a thin nodule core (P > .7 component) whose peak falls below .7 after the trilinear transfer (1-2
             voxel objects) gets its nearest-neighbour footprint set to 2 (so resampling never turns a nodule into ignore).
             Voxels of C5 outside the old C box (no thin answer there; old box = thin lobes + 10 mm) -> 3 (ignore): no answer
             there, so the model is not told "no nodule" (coordinator decision 11-23).
             Why linear-then-threshold rather than nearest: the answer is a smooth probability; resampling it and
             thresholding afterwards places the .3/.5/.7 iso-surfaces with sub-voxel accuracy (no half-voxel jitter /
             staircase, small nodules are not dropped or fattened by a nearest pick). Same idea as nnU-Net resampling
             probabilities (order 1) before argmax.
  * PREPROCESSING on CPU (no GPU job does CPU work): = DefaultPreprocessor.run_case_npy with the moved Dataset913
             plans (crop_to_nonzero, CTNormalization with the 913 intensity properties, resample to 1.25 x 0.742 x 0.742,
             foreground locations incl. the ignore rule) with the resampling done as exact per-axis skimage matrices in
             torch float64 on the CPU (same math as the old GPU path; --check compares to the CPU preprocessor).
             Input spacing = from the C5 affine.
Outputs: <FT>/labels_c5/<id>.npz (lab uint8 on C5 grid), <PRE>/nnUNetPlans_3d_fullres/<id>_c5.{b2nd,_seg.b2nd,pkl},
         logs/build_<tag>.jsonl, logs/DONE_build_<tag>.json. Resumable (pkl written last). STOP file honoured.
Two-stage use (transfer-light plan): CT-rate  --labels-only  -> labels_c5/<id>.npz (~0.1 MB/case, thin answer never leaves
  as anything but the target);  nano5b GPU job  --pp-only  (NOD5_PP_DEVICE=cuda) -> preprocessed cases from A's C5 copy on
  nano5b + labels_c5 (resampling on the H100, CPU workers for crop / normalise / locations / save).
usage: python s2_build_c5.py --ids-file lists/batch1_5k_ids.txt --workers 10 [--limit N] [--check] [--labels-only | --pp-only]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

O = Path(os.environ.get("NOD5_O", "/media/daikso/Tony/CT-rate/owl18"))
FT = Path(os.environ.get("NOD5_FT", str(O / "nod5/det5mm_ft")))
# C5 sources: A's CT-rate half (nod5/ft_cache5) + A's Spark half copied unchanged to det5mm_ft/c5_spark (C/, meta/)
C5DIRS = [Path(p) for p in os.environ.get("NOD5_C5", f"{O / 'nod5/ft_cache5'}:{O / 'nod5/det5mm_ft/c5_spark'}").split(":")]
C5DIR = C5DIRS[0]


def c5dir(cid):
    for d in C5DIRS:
        if (d / "meta" / f"{cid}.json").exists():
            return d
    return None
OLDC = Path(os.environ.get("NE_CACHE", str(O / "ft_cache")))          # thin C cache: only MC (answer cleaning) + meta
LAB = Path(os.environ.get("D5_LABELS", str(O / "det5mm/labels15")))
DS = os.environ.get("NOD5_DS", "Dataset952_CTRATE5mmC5Nod")
PL, CFG = "nnUNetResEncUNetLPlans", "3d_fullres"
PRE = Path(os.environ.get("nnUNet_preprocessed", str(FT / "nnUNet_preprocessed"))) / DS
TAG = "c5"
RS = 1.5                                                               # old C grid spacing (cleaning geometry)
P = dict(LO=0.3, HI=0.7, CORE=0.5, DIL=int(os.environ.get("D5_DIL", "2")), INLUNG=float(os.environ.get("D5_INLUNG", "0.5")),
         EQD_T=float(os.environ.get("D5_EQD_T", "30")), SPH_T=float(os.environ.get("D5_SPH_T", "0.6")))
DEV = os.environ.get("NOD5_PP_DEVICE", "cpu")
_G = {}


def unpack(p):
    import blosc2
    return blosc2.unpack_array2(Path(p).read_bytes())


# ------------------------------------------------------------------ geometry
@lru_cache(maxsize=1)
def _oldC_aff():
    return json.load(open(FT / "oldC_affine.json"))


def oldC_M(cid):
    return np.array(_oldC_aff()[cid]["M_zyx"], float)


def load_c5(cid):
    """-> (C5 int16 (z,y,x), M5 4x4 C5 index (z,y,x) -> world RAS mm, spacing_zyx). Adapter for A group's ft_cache5."""
    d = c5dir(cid)
    meta = json.load(open(d / "meta" / f"{cid}.json"))
    assert meta.get("already_5mm", meta.get("mock", False)), f"{cid}: C5 meta lacks already_5mm"
    x = unpack(d / "C" / f"{cid}.b2")                  # ft_cache5 keeps the ft_cache layout: C/<id>.b2 = C5
    M5 = c5_affine_from_meta(meta)
    sp = np.sqrt((M5[:3, :3] ** 2).sum(0))
    return x, M5, sp, meta


def c5_affine_from_meta(meta):
    for k in ("C_affine_zyx", "C5_affine_zyx"):          # build_cache5.py: C_affine_zyx maps C's own (z,y,x) index -> world RAS
        if k in meta:
            return np.array(meta[k], float)
    raise KeyError(f"no zyx affine key in C5 meta (keys {sorted(meta)})")


def resample_to(src, T, out_shape, order=1):
    """src on grid G0; T (4x4) maps target index -> G0 index; trilinear (order 1), edge = nearest."""
    from scipy import ndimage as ndi
    return ndi.affine_transform(src.astype(np.float32), T[:3, :3], offset=T[:3, 3], output_shape=tuple(out_shape), order=order,
                                mode="nearest", prefilter=False)


def inside_mask(src_shape, T, out_shape):
    """True where the target voxel centre maps inside the source grid [-.5, n-.5] (axis-aligned or not)."""
    k, j, i = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in out_shape], indexing="ij", sparse=True)
    m = np.ones(tuple(out_shape), bool)
    for d in range(3):
        c = T[d, 0] * k + T[d, 1] * j + T[d, 2] * i + T[d, 3]
        m &= (c >= -0.5) & (c <= src_shape[d] - 0.5)
    return m


# ------------------------------------------------------------------ step 2: cleaning (old grid) -> soft maps
def sphericity(core):
    from skimage import measure
    m = np.pad(core.astype(np.float32), 1)
    v = float(core.sum()) * RS ** 3
    if core.sum() < 8:
        return float("nan")
    verts, faces, _, _ = measure.marching_cubes(m, 0.5, spacing=(RS, RS, RS))
    a = measure.mesh_surface_area(verts, faces)
    return float(np.pi ** (1 / 3) * (6 * v) ** (2 / 3) / a)


def clean_soft(pnod, lung, lobe, p=P):
    """= det5mm clean_label decisions, returned as soft maps on the old C grid:
    Pc float32 (P with extrapulmonary components zeroed), ign uint8 (consolidation-like components), component rows."""
    from scipy import ndimage as ndi
    pf = pnod.astype(np.float32)
    pc = pf.copy()
    ign = np.zeros(pf.shape, np.uint8)
    cc, n = ndi.label(pf >= p["LO"], structure=np.ones((3, 3, 3), bool))
    rows = []
    if n == 0:
        return pc, ign, rows, np.zeros(pf.shape, np.int32), 0
    sls = ndi.find_objects(cc)
    st = ndi.generate_binary_structure(3, 1)
    for j, s in enumerate(sls):
        sp = tuple(slice(max(a.start - p["DIL"] - 1, 0), a.stop + p["DIL"] + 1) for a in s)
        comp = cc[sp] == (j + 1)
        core = comp & (pf[sp] > p["CORE"])
        nc = int(core.sum())
        lobe_d = ndi.binary_dilation(lobe[sp] > 0, st, iterations=p["DIL"])
        inl = float((core & lobe_d).sum() / nc) if nc else float((comp & lobe_d).sum() / comp.sum())
        eqd = (6 * nc * RS ** 3 / np.pi) ** (1 / 3) if nc else 0.0
        sph = sphericity(core) if eqd > 15 else float("nan")
        if inl < p["INLUNG"]:
            cat = "extrapulmonary"
            pc[sp][comp] = 0.0
        elif eqd > p["EQD_T"] and not (sph >= p["SPH_T"]):
            cat = "consolidation_ignore"
            ign[sp][comp] = 1
        elif nc == 0:
            cat = "band_only"
        else:
            cat = "keep"
        com_idx = [float(np.mean(ix)) + a.start for ix, a in zip(np.nonzero(core if nc else comp), sp)]
        rows.append(dict(n_core=nc, n_comp=int(comp.sum()), eqd=round(eqd, 2), sph=None if np.isnan(sph) else round(sph, 3),
                         inlung=round(inl, 3), pmax=round(float(pf[sp][comp].max()), 3), com_idx_oldC=[round(c, 2) for c in com_idx], cat=cat))
    hi_id, n_hi = ndi.label((pc > p["HI"]) & (ign == 0), structure=np.ones((3, 3, 3), bool))
    return pc, ign, rows, hi_id.astype(np.int32), int(n_hi)


def label_on_c5(cid, c5_shape, M5):
    """thin answer (labels15) -> cleaned -> C5 grid. Returns lab uint8, rows, info."""
    z = np.load(LAB / f"{cid}.npz")
    MC = unpack(OLDC / "MC" / f"{cid}.b2")
    assert z["pnod"].shape == MC.shape, (z["pnod"].shape, MC.shape)
    pc, ign, rows, hi_id, n_hi = clean_soft(z["pnod"], z["lung"], MC)
    T = np.linalg.inv(oldC_M(cid)) @ M5                      # C5 index -> old C index
    Pc5 = resample_to(pc, T, c5_shape)
    L5 = resample_to(z["lung"], T, c5_shape)
    I5 = resample_to(ign, T, c5_shape)
    ins = inside_mask(MC.shape, T, c5_shape)
    lab = np.where(L5 >= 0.5, 1, 0).astype(np.uint8)
    lab[Pc5 > P["HI"]] = 2
    lab[(Pc5 >= P["LO"]) & (Pc5 <= P["HI"])] = 3
    lab[I5 >= 0.5] = 3
    # rescue: a nodule core (P > .7 component on the thin grid) whose peak is attenuated below .7 by the trilinear transfer
    # (objects of 1-2 voxels) is not allowed to turn into ignore: its nearest-neighbour footprint on C5 is set to 2.
    from scipy import ndimage as ndi
    idn = ndi.affine_transform(hi_id, T[:3, :3], offset=T[:3, 3], output_shape=tuple(c5_shape), order=0, mode="constant", cval=0,
                               output=np.int32)
    idn[~ins] = 0
    present = set(np.unique(idn[idn > 0]).tolist())
    covered = set(np.unique(idn[(idn > 0) & (lab == 2)]).tolist())
    rescue = sorted(present - covered)
    if rescue:
        lab[np.isin(idn, rescue)] = 2
    lab[~ins] = 3                                              # outside the old C box: no answer -> ignore
    info = dict(n_core_comps_thin=n_hi, n_core_comps_on_c5=len(present), n_rescued=len(rescue),
                frac_c5_outside_oldC=round(float(1 - ins.mean()), 4), frac_ignore_outside=round(float(1 - ins.mean()), 4),
                frac_ignore_total=round(float((lab == 3).mean()), 4), T_diag=np.diag(T)[:3].round(4).tolist(),
                T_offdiag_max=float(np.abs(T[:3, :3] - np.diag(np.diag(T)[:3])).max()), T_off=T[:3, 3].round(3).tolist(),
                nvox={k: int((lab == k).sum()) for k in (1, 2, 3)})
    return lab, rows, info, T


# ------------------------------------------------------------------ step 4: resampling = skimage.resize per axis (torch, CPU)
@lru_cache(maxsize=256)
def _axis_mat(n_in, n_out, order):
    import torch
    from skimage.transform import resize
    A = resize(np.eye(n_in), (n_out, n_in), order=order, mode="edge", anti_aliasing=False, clip=False)
    return torch.from_numpy(np.ascontiguousarray(A)).to(DEV)


def _apply(vol, new_shape, order):
    import torch
    a, b, c = (_axis_mat(int(i), int(o), order) for i, o in zip(vol.shape, new_shape))
    out = torch.einsum("az,zyx->ayx", a, vol)
    out = torch.einsum("by,ayx->abx", b, out)
    return torch.einsum("cx,abx->abc", c, out)


def resize_data(x, new_shape):
    import torch
    v = torch.from_numpy(x.astype(np.float64)).to(DEV)
    out = _apply(v, new_shape, 3).clamp_(float(x.min()), float(x.max()))
    return out.float().cpu().numpy()


def resize_seg(s, new_shape):
    """per-label order-1 indicator resize (clip [0,1]) + argmax; ties -> nearest-neighbour label if tied, else lowest
    (= nnU-Net resample_data_or_seg is_seg order 1)."""
    import torch
    labels = np.unique(s)
    sv = torch.from_numpy(s.astype(np.float64)).to(DEV)
    best = None
    cache = {}
    for c in labels:
        sc = _apply((sv == float(c)).double(), new_shape, 1).clamp_(0, 1)
        cache[c] = sc                                          # reused in the tie pass (was recomputed: ~2x seg time)
        if best is None:
            best, arg, tie = sc, torch.full(sc.shape, float(c), dtype=torch.float64, device=DEV), torch.zeros(sc.shape, dtype=torch.bool, device=DEV)
            continue
        gt = sc > best
        eq = sc == best
        tie = (tie & ~gt) | eq
        arg = torch.where(gt, torch.full_like(arg, float(c)), arg)
        best = torch.maximum(best, sc)
    out = arg
    if tie.any() and len(labels) > 1:
        nn_ = _apply(sv, new_shape, 0)
        ok = torch.zeros_like(tie)
        for c in labels:
            ok |= (nn_ == float(c)) & (cache[c] == best)
        out = torch.where(tie & ok, nn_, arg)
    return out.round().to(torch.int16).cpu().numpy()


def _init():
    os.nice(10)
    import blosc2
    import torch
    torch.set_num_threads(int(os.environ.get("NOD5_TORCH_THREADS", "1")))
    blosc2.set_nthreads(1)
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    pm = PlansManager(str(PRE / f"{PL}.json"))
    cm = pm.get_configuration(CFG)
    dj = json.load(open(PRE / "dataset.json"))
    _G.update(pm=pm, cm=cm, dj=dj, pp=DefaultPreprocessor(verbose=False), out=PRE / cm.data_identifier, lm=pm.get_label_manager(dj))


def fast_locations(seg, classes, seed=1234, n_min=10000, cover=0.01):
    """= DefaultPreprocessor._sample_foreground_locations contract, flatnonzero per class (see det5mm s2_build)."""
    rs = np.random.RandomState(seed)
    flat = seg.reshape(-1)
    out = {}
    for c in classes:
        k = tuple(int(x) for x in c) if isinstance(c, (tuple, list)) else int(c)
        m = np.isin(flat, np.array(k if isinstance(k, tuple) else [k], dtype=flat.dtype))
        idx = np.flatnonzero(m)
        if idx.size == 0:
            out[k] = []
            continue
        n = max(min(n_min, idx.size), int(np.ceil(idx.size * cover)))
        sel = np.sort(idx[rs.choice(idx.size, n, replace=False)])
        out[k] = np.stack(np.unravel_index(sel, seg.shape), 1).astype(np.int64)
    return out


def preprocess(x, lab, spacing):
    """= DefaultPreprocessor.run_case_npy(data, seg, {'spacing': spacing}) with matrix resampling."""
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape
    pm, cm, pp, lm = _G["pm"], _G["cm"], _G["pp"], _G["lm"]
    sp = [float(s) for s in spacing]
    data = x[None].astype(np.float32)
    seg = lab[None].astype(np.int16)
    props = {"spacing": sp, "shape_before_cropping": data.shape[1:]}
    data, seg, bbox = crop_to_nonzero(data, seg)
    props["bbox_used_for_cropping"] = bbox
    props["shape_after_cropping_and_before_resampling"] = data.shape[1:]
    new_shape = compute_new_shape(data.shape[1:], sp, cm.spacing)
    data = pp._normalize(data, seg, cm, pm.foreground_intensity_properties_per_channel)
    d = resize_data(data[0], new_shape)[None]
    s = resize_seg(seg[0], new_shape)[None]
    collect = list(lm.foreground_regions if lm.has_regions else lm.foreground_labels)
    if lm.has_ignore_label:
        collect.append([-1] + lm.all_labels)
    props["class_locations"] = fast_locations(s, collect)
    return d.astype(np.float32), s.astype(np.int16), props


def save_case(d, s, props, trunc):
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2, comp_blosc2_params
    ps = tuple(_G["cm"].patch_size)
    bd, cd = comp_blosc2_params(d.shape, ps, d.itemsize)
    bs, cs = comp_blosc2_params(s.shape, ps, s.itemsize)
    tmpd = trunc.parent / ".tmp"
    tmpd.mkdir(exist_ok=True)
    nnUNetDatasetBlosc2.save_case(d, s, props, str(tmpd / trunc.name), chunks=cd, blocks=bd, chunks_seg=cs, blocks_seg=bs)
    for suf in (".b2nd", "_seg.b2nd", ".pkl"):
        os.replace(tmpd / f"{trunc.name}{suf}", trunc.parent / f"{trunc.name}{suf}")


def one(job):
    cid, labels_only = job
    t0 = time.time()
    try:
        if (FT / "STOP").exists():
            return cid, "STOP", {}
        x, M5, sp, _ = load_c5(cid)
        lf = FT / "labels_c5" / f"{cid}.npz"
        if lf.exists():
            lab = np.load(lf)["lab"]
            rows, info = None, json.loads(str(np.load(lf)["info"]))
        else:
            lab, rows, info, _ = label_on_c5(cid, x.shape, M5)
            tmp = lf.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, lab=lab, info=json.dumps(info), rows=json.dumps(rows))
            os.replace(tmp, lf)
        assert lab.shape == x.shape, (lab.shape, x.shape)
        t1 = time.time()
        if not labels_only:
            trunc = _G["out"] / f"{cid}_{TAG}"
            if not (_G["out"] / f"{cid}_{TAG}.pkl").exists():
                d, s, props = preprocess(np.clip(x, -32768, 32767), lab, sp)
                props.update(nod5=dict(source=cid, input="C5 (5 mm, 5 mm-mask crop)", c5_dir=str(c5dir(cid)), spacing_c5=[round(float(v), 4) for v in sp]))
                save_case(d, s, props, trunc)
        return cid, None, dict(id=cid, shape_c5=list(x.shape), spacing_c5=[round(float(v), 4) for v in sp], comps=rows, **info,
                               label_s=round(t1 - t0, 2), pp_save_s=round(time.time() - t1, 2))
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-800:])[:1500], {}


def check(ids):
    """matrix path vs CPU DefaultPreprocessor.run_case_npy on the same (C5, label)."""
    _init()
    for cid in ids:
        x, M5, sp, _ = load_c5(cid)
        lab, rows, info, _ = label_on_c5(cid, x.shape, M5)
        t = time.time()
        d, s, p = preprocess(x, lab, sp)
        tg = time.time() - t
        t = time.time()
        d2, s2, p2 = _G["pp"].run_case_npy(x[None].astype(np.float32), lab[None].astype(np.int16), {"spacing": [float(v) for v in sp]},
                                           _G["pm"], _G["cm"], _G["dj"])
        tc = time.time() - t
        r = dict(id=cid, shape=list(d.shape), same_shape=d.shape == d2.shape, max_abs=float(np.abs(d - d2).max()),
                 rel_to_range=float(np.abs(d - d2).max() / float(d2.max() - d2.min())), seg_agree=float((s == s2).mean()),
                 seg_n_diff=int((s != s2).sum()), labels=np.unique(s2).tolist(),
                 locs_same_keys=sorted(map(str, p["class_locations"])) == sorted(map(str, p2["class_locations"])),
                 matrix_s=round(tg, 2), cpu_default_s=round(tc, 2), info=info)
        print(json.dumps(r), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="b1")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--labels-only", action="store_true")
    ap.add_argument("--pp-only", action="store_true", help="labels_c5 must exist (made on CT-rate); no labels15 / old C needed")
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert all(i.startswith("train_") for i in ids), "training data: train_* only"
    if a.limit:
        ids = ids[:a.limit]
    if a.check:
        check(ids)
        return
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    _init()
    out = _G["out"]
    out.mkdir(parents=True, exist_ok=True)
    (FT / "labels_c5").mkdir(exist_ok=True)
    (FT / "logs").mkdir(exist_ok=True)
    if a.labels_only:
        done = lambda i: (FT / "labels_c5" / f"{i}.npz").exists()
    else:
        done = lambda i: (out / f"{i}_{TAG}.pkl").exists()
    if a.pp_only:
        have = lambda i: (FT / "labels_c5" / f"{i}.npz").exists() and c5dir(i) is not None
    else:
        affk = set(json.load(open(FT / "oldC_affine.json")))       # old C affine (b1_oldC_affine.py) must exist
        have = lambda i: (LAB / f"{i}.npz").exists() and c5dir(i) is not None and i in affk
    todo = [i for i in ids if not done(i) and have(i)]
    say(f"build {len(ids)} ids, {len(todo)} to do (missing labels15 / C5 / old affine: {sum(not have(i) for i in ids)}), params {P}, out {out}, "
        f"labels_only={a.labels_only}")
    logf = open(FT / "logs" / f"build_{a.tag}.jsonl", "a")
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_init, maxtasksperchild=100)
    t0, n, fails = time.time(), 0, []
    for cid, err, info in pool.imap_unordered(one, [(i, a.labels_only) for i in todo], chunksize=1):
        if err == "STOP":
            continue
        if err:
            fails.append(cid)
            say(f"FAILED {cid} {err[:600]}")
            continue
        n += 1
        logf.write(json.dumps(info) + "\n")
        if n % 100 == 0 or n <= 3:
            logf.flush()
            r = (time.time() - t0) / n
            say(f"built {n}/{len(todo)}; {r:.2f} s/case; ETA {dt.datetime.now() + dt.timedelta(seconds=r * (len(todo) - n)):%m-%d %H:%M}")
    pool.close(); pool.join()
    if fails and not (FT / "STOP").exists():                  # e.g. GPU OOM with several workers on one card: retry serially
        say(f"retrying {len(fails)} failed ids serially in the main process")
        retry, fails = fails, []
        for cid in retry:
            cid, err, info = one((cid, a.labels_only))
            if err:
                fails.append(cid)
                say(f"FAILED again {cid} {err[:600]}")
            else:
                n += 1
                logf.write(json.dumps(info) + "\n")
    logf.close()
    s = dict(tag=a.tag, n_ids=len(ids), built=n, failed=fails, n_done=sum(done(i) for i in ids), seconds=round(time.time() - t0), params=P,
             labels_only=a.labels_only, finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    say(f"finished {s}")
    if s["n_done"] == len(ids) and not (FT / "STOP").exists():
        (FT / "logs" / f"DONE_build_{a.tag}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
