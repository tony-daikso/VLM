"""det5mm steps 2-4 (nano5, one pass per case): answer cleaning -> 5 mm simulations -> nnU-Net preprocessed case files.

Per case (train only, batch1_5k):
  input : ft_cache C (1.5 mm iso lung crop, int16 HU), MC (TS lobes), labels15/<id>.npz (thin Dataset913 answer: pnod, lung)
  step 2  cleaned label on the C grid (0 bg, 1 lung, 2 lung_nodule, 3 ignore)
          - 2 where P(nodule) > .7, 3 (ignore) where .3 <= P <= .7, else 1 if TS lung (argmax bg/lung) else 0
          - components = 26-connected regions of P >= .3; per component the core = P > .5 (= the old mask definition)
          - extrapulmonary: share of core voxels inside the TS lobe mask (MC > 0) dilated by DIL voxels < INLUNG
              -> whole component -> background (1 if TS lung there else 0): not a lung nodule
          - consolidation-like: core equivalent diameter > EQD_T mm and sphericity < SPH_T -> whole component ignore
            (sphericity = pi^(1/3) (6V)^(2/3) / A, A = marching-cubes surface of the core, 1.5 mm voxels)
          - components without core (band only) stay ignore (in lung) / background (extrapulmonary)
  step 3  two inputs, both z-only boxcar slabs back to the 1.5 mm C grid (in-plane untouched):
          _s5 : standard 5 mm = ne_stage2_copy.thick_slab(C, 1.5, 5.0) (identical to the inference input)
          _rT : random thickness T in {3.0, 3.5, ..., 7.0} mm and random slab phase (multiple of 0.5 mm in [0, T)),
                per-case seed crc32(id); same construction (0.5 mm linear upsample, boxcar mean of T/0.5 sub-slices,
                back to 1.5 mm by linear interpolation at the voxel centres, edge = nearest)
  step 4  = DefaultPreprocessor.run_case_npy with the moved Dataset913 plans (crop_to_nonzero, CTNormalization with the
          913 intensity properties, resample 1.5 mm -> 1.25 x 0.742 x 0.742, foreground location sampling incl. the
          ignore-label rule) except that the resampling runs on the GPU: skimage.resize (order 3 data / order 1
          per-label indicators + argmax for seg, mode edge, no anti-aliasing, clip) is separable, so each axis is an
          exact (n_out x n_in) matrix built by skimage itself on an identity matrix; applied in float64 on cuda.
          Equivalence vs the CPU preprocessor checked by --check (max |diff| and seg agreement).
          Saved like run_case_save (blosc2 b2nd, float32 data, int16 seg, comp_blosc2_params chunks) -> <PRE>/nnUNetPlans_3d_fullres
Outputs: logs/build_<tag>.jsonl per case (T, phase, components before/after with category), DONE_build_<tag>.json.
Resumable: a case is done when both .pkl exist (pkl written last). STOP file honoured.
usage: python s2_build.py --ids-file lists/batch1_5k_ids.txt --workers 11 [--limit N] [--check]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from functools import lru_cache
from pathlib import Path

W = Path("/work/james128333/Tony")
D = Path(os.environ.get("DET5", str(W / "det5mm")))
os.environ.setdefault("NE_OUT", str(D))
os.environ.setdefault("NE_CACHE", str(W / "ctrate_ft/ft_cache"))
os.environ.setdefault("NE_SPLIT", "/nonexistent")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

DS, PL, CFG = "Dataset951_CTRATE5mmNod", "nnUNetResEncUNetLPlans", "3d_fullres"
PRE = Path(os.environ.get("nnUNet_preprocessed", str(D / "nnUNet_preprocessed"))) / DS
LAB = Path(os.environ.get("D5_LABELS", str(D / "labels15")))
RS = 1.5
P = dict(LO=0.3, HI=0.7, CORE=0.5, DIL=int(os.environ.get("D5_DIL", "2")), INLUNG=float(os.environ.get("D5_INLUNG", "0.5")),
         EQD_T=float(os.environ.get("D5_EQD_T", "30")),
         SPH_T=float(os.environ.get("D5_SPH_T", "0.6")))
T_CHOICES = np.arange(3.0, 7.01, 0.5)
_G = {}


# ------------------------------------------------------------------ step 2: cleaning
def sphericity(core):
    from skimage import measure
    m = np.pad(core.astype(np.float32), 1)
    v = float(core.sum()) * RS ** 3
    if core.sum() < 8:
        return float("nan")
    verts, faces, _, _ = measure.marching_cubes(m, 0.5, spacing=(RS, RS, RS))
    a = measure.mesh_surface_area(verts, faces)
    return float(np.pi ** (1 / 3) * (6 * v) ** (2 / 3) / a)


def clean_label(pnod, lung, lobe, p=P):
    """-> (label uint8 on the C grid, component rows)"""
    from scipy import ndimage as ndi
    pf = pnod.astype(np.float32)
    lab = np.where(lung > 0, 1, 0).astype(np.uint8)
    lab[pf > p["HI"]] = 2
    lab[(pf >= p["LO"]) & (pf <= p["HI"])] = 3
    cc, n = ndi.label(pf >= p["LO"], structure=np.ones((3, 3, 3), bool))
    rows = []
    if n == 0:
        return lab, rows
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
        ext = [(a.stop - a.start) * RS for a in s]
        if inl < p["INLUNG"]:
            cat = "extrapulmonary"
            sub = np.where(lung[sp] > 0, 1, 0).astype(np.uint8)
            lab[sp][comp] = sub[comp]
        elif eqd > p["EQD_T"] and not (sph >= p["SPH_T"]):
            cat = "consolidation_ignore"
            lab[sp][comp] = 3
        elif nc == 0:
            cat = "band_only"
        else:
            cat = "keep"
        com = [float(np.mean(ix)) * RS + a.start * RS for ix, a in zip(np.nonzero(comp), sp)]
        rows.append(dict(n_core=nc, n_comp=int(comp.sum()), eqd=round(eqd, 2), sph=None if np.isnan(sph) else round(sph, 3),
                         inlung=round(inl, 3), ext=[round(e, 1) for e in ext], pmax=round(float(pf[sp][comp].max()), 3),
                         com_mm=[round(c, 1) for c in com], cat=cat))
    return lab, rows


# ------------------------------------------------------------------ step 3: thickness simulation
def slab_sim(x, T, phase, sp=RS, fine=0.5):
    """z-only boxcar slabs of thickness T (spacing = T) starting at -phase mm, back to x's grid (linear at voxel centres)."""
    import torch
    import torch.nn.functional as F
    n = x.shape[0]
    k = int(round(T / fine))
    m = int(round(phase / fine)) % k
    nf = int(round(n * sp / fine))
    t = torch.from_numpy(x.astype(np.float32))
    Y, X = t.shape[1:]
    f = F.interpolate(t.permute(1, 2, 0).reshape(1, Y * X, n), size=nf, mode="linear", align_corners=False)[0]
    f = f.reshape(Y, X, nf).permute(2, 0, 1)
    f = torch.cat([f[:1].expand(m, *f.shape[1:]), f], 0)
    ns = int(np.ceil(f.shape[0] / k))
    if ns * k > f.shape[0]:
        f = torch.cat([f, f[-1:].expand(ns * k - f.shape[0], *f.shape[1:])], 0)
    slab = f.reshape(ns, k, *f.shape[1:]).mean(1)                       # (ns, Y, X)
    cen = ((np.arange(ns) * k - m) + k / 2.0) * fine                     # slab centres, mm from the volume start
    tz = (np.arange(n) + 0.5) * sp
    pos = np.clip(np.interp(tz, cen, np.arange(ns)), 0, ns - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, ns - 1)
    w = torch.from_numpy((pos - i0).astype(np.float32))[:, None, None]
    back = slab[i0] * (1 - w) + slab[i1] * w
    return np.rint(back.numpy()).astype(np.int32)


# ------------------------------------------------------------------ step 4: GPU resampling = skimage.resize per axis
@lru_cache(maxsize=256)
def _axis_mat(n_in, n_out, order):
    import torch
    from skimage.transform import resize
    A = resize(np.eye(n_in), (n_out, n_in), order=order, mode="edge", anti_aliasing=False, clip=False)
    return torch.from_numpy(np.ascontiguousarray(A)).cuda()


def _apply(vol, new_shape, order):
    import torch
    a, b, c = (_axis_mat(int(i), int(o), order) for i, o in zip(vol.shape, new_shape))
    out = torch.einsum("az,zyx->ayx", a, vol)
    out = torch.einsum("by,ayx->abx", b, out)
    return torch.einsum("cx,abx->abc", c, out)


def gpu_resize_data(x, new_shape):
    import torch
    v = torch.from_numpy(x.astype(np.float64)).cuda()
    out = _apply(v, new_shape, 3).clamp_(float(x.min()), float(x.max()))
    return out.float().cpu().numpy()


def gpu_resize_seg(s, new_shape):
    """per-label order-1 indicator resize (clip [0,1]) + argmax; ties -> nearest-neighbour label if tied, else lowest."""
    import torch
    labels = np.unique(s)
    sv = torch.from_numpy(s.astype(np.float64)).cuda()
    best = None
    for c in labels:
        sc = _apply((sv == float(c)).double(), new_shape, 1).clamp_(0, 1)
        if best is None:
            best, arg, tie = sc, torch.full(sc.shape, float(c), dtype=torch.float64, device="cuda"), torch.zeros(sc.shape, dtype=torch.bool, device="cuda")
            continue
        gt = sc > best
        eq = sc == best
        tie = (tie & ~gt) | eq
        arg = torch.where(gt, torch.full_like(arg, float(c)), arg)
        best = torch.maximum(best, sc)
    out = arg
    if tie.any() and len(labels) > 1:
        nn_ = _apply(sv, new_shape, 0)
        # nearest label wins where it is among the tied labels (its indicator equals the top score)
        ok = torch.zeros_like(tie)
        for c in labels:
            ind = _apply((sv == float(c)).double(), new_shape, 1).clamp_(0, 1)
            ok |= (nn_ == float(c)) & (ind == best)
        out = torch.where(tie & ok, nn_, arg)
    return out.round().to(torch.int16).cpu().numpy()


def _init(ids_dummy=None):
    os.nice(5)
    import blosc2
    import torch
    torch.set_num_threads(1)
    blosc2.set_nthreads(1)
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    pm = PlansManager(str(PRE / f"{PL}.json"))
    cm = pm.get_configuration(CFG)
    dj = json.load(open(PRE / "dataset.json"))
    _G.update(pm=pm, cm=cm, dj=dj, pp=DefaultPreprocessor(verbose=False), out=PRE / cm.data_identifier, lm=pm.get_label_manager(dj))


def fast_locations(seg, classes, seed=1234, n_min=10000, cover=0.01):
    """same contract as DefaultPreprocessor._sample_foreground_locations (keys int label / tuple region, values (k, 4)
    coordinates incl. the channel axis, k = max(min(10000, n), ceil(1% n)) drawn without replacement) but via flatnonzero
    per class instead of argwhere over the whole volume (2.6-7.5 s -> ~0.3 s per case on 26 M voxels)."""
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


def preprocess_gpu(x15, lab15):
    """= DefaultPreprocessor.run_case_npy(data, seg, {'spacing': [1.5]*3}) with GPU resampling."""
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape
    pm, cm, pp, lm = _G["pm"], _G["cm"], _G["pp"], _G["lm"]
    tm = _G.setdefault("tm", {})
    t = time.time()
    data = x15[None].astype(np.float32)
    seg = lab15[None].astype(np.int16)
    props = {"spacing": [RS] * 3, "shape_before_cropping": data.shape[1:]}
    data, seg, bbox = crop_to_nonzero(data, seg)
    props["bbox_used_for_cropping"] = bbox
    props["shape_after_cropping_and_before_resampling"] = data.shape[1:]
    new_shape = compute_new_shape(data.shape[1:], [RS] * 3, cm.spacing)
    data = pp._normalize(data, seg, cm, pm.foreground_intensity_properties_per_channel)
    tm["crop_norm"] = tm.get("crop_norm", 0) + time.time() - t; t = time.time()
    d = gpu_resize_data(data[0], new_shape)[None]
    tm["rs_data"] = tm.get("rs_data", 0) + time.time() - t; t = time.time()
    s = gpu_resize_seg(seg[0], new_shape)[None]
    tm["rs_seg"] = tm.get("rs_seg", 0) + time.time() - t; t = time.time()
    collect = list(lm.foreground_regions if lm.has_regions else lm.foreground_labels)
    if lm.has_ignore_label:
        collect.append([-1] + lm.all_labels)
    props["class_locations"] = fast_locations(s, collect)
    tm["locs"] = tm.get("locs", 0) + time.time() - t
    return d.astype(np.float32), s.astype(np.int16), props


def save_case(d, s, props, trunc):
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2, comp_blosc2_params
    ps = tuple(_G["cm"].patch_size)
    bd, cd = comp_blosc2_params(d.shape, ps, d.itemsize)
    bs, cs = comp_blosc2_params(s.shape, ps, s.itemsize)
    t = time.time()
    tmpd = trunc.parent / ".tmp"
    tmpd.mkdir(exist_ok=True)
    nnUNetDatasetBlosc2.save_case(d, s, props, str(tmpd / trunc.name), chunks=cd, blocks=bd, chunks_seg=cs, blocks_seg=bs)
    for suf in (".b2nd", "_seg.b2nd", ".pkl"):
        os.replace(tmpd / f"{trunc.name}{suf}", trunc.parent / f"{trunc.name}{suf}")
    _G["tm"]["save"] = _G["tm"].get("save", 0) + time.time() - t


def one(cid):
    import ne_stage2_copy as NE
    t0 = time.time()
    try:
        if (D / "STOP").exists():
            return cid, "STOP", {}
        out = _G["out"]
        C = NE.unpack(NE.CACHE / "C" / f"{cid}.b2")
        MC = NE.unpack(NE.CACHE / "MC" / f"{cid}.b2")
        z = np.load(LAB / f"{cid}.npz")
        assert z["pnod"].shape == C.shape == MC.shape, (z["pnod"].shape, C.shape, MC.shape)
        lab, rows = clean_label(z["pnod"], z["lung"], MC)
        _G["tm"] = {}
        t1 = time.time()
        rng = np.random.default_rng(zlib.crc32(cid.encode()))
        T = float(rng.choice(T_CHOICES))
        phase = float(rng.integers(int(round(T / 0.5)))) * 0.5
        x5 = np.clip(NE.thick_slab(C, RS, 5.0)[0], -32768, 32767)
        xr = np.clip(slab_sim(C, T, phase), -32768, 32767)
        t2 = time.time()
        for tag, x in (("s5", x5), ("rT", xr)):
            trunc = out / f"{cid}_{tag}"
            if (out / f"{cid}_{tag}.pkl").exists():
                continue
            d, s, props = preprocess_gpu(x, lab)
            props.update(d5=dict(source=cid, sim=tag, T=5.0 if tag == "s5" else T, phase=0.0 if tag == "s5" else phase))
            save_case(d, s, props, trunc)
        nv = {k: int((lab == k).sum()) for k in (1, 2, 3)}
        return cid, None, dict(id=cid, T=T, phase=phase, comps=rows, nvox=nv, clean_s=round(t1 - t0, 2), sim_s=round(t2 - t1, 2),
                               pp_save_s=round(time.time() - t2, 2),
                               tm={k: round(v, 2) for k, v in _G["tm"].items()})
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-600:])[:1200], {}


def check(ids):
    """GPU path vs CPU DefaultPreprocessor.run_case_npy on the same (x5, cleaned label)."""
    import ne_stage2_copy as NE
    _init()
    res = []
    for cid in ids:
        C = NE.unpack(NE.CACHE / "C" / f"{cid}.b2")
        MC = NE.unpack(NE.CACHE / "MC" / f"{cid}.b2")
        z = np.load(LAB / f"{cid}.npz")
        lab, rows = clean_label(z["pnod"], z["lung"], MC)
        x5 = np.clip(NE.thick_slab(C, RS, 5.0)[0], -32768, 32767)
        t = time.time()
        d, s, p = preprocess_gpu(x5, lab)
        tg = time.time() - t
        t = time.time()
        d2, s2, p2 = _G["pp"].run_case_npy(x5[None].astype(np.float32), lab[None].astype(np.int16), {"spacing": [RS] * 3},
                                           _G["pm"], _G["cm"], _G["dj"])
        tc = time.time() - t
        rng_ = float(d2.max() - d2.min())
        sim0 = slab_sim(C, 5.0, 0.0)
        res.append(dict(id=cid, shape=list(d.shape), same_shape=d.shape == d2.shape, max_abs=float(np.abs(d - d2).max()),
                        rel_to_range=float(np.abs(d - d2).max() / rng_), seg_agree=float((s == s2).mean()),
                        seg_n_diff=int((s != s2).sum()), labels=np.unique(s2).tolist(),
                        locs_same_keys=sorted(map(str, p["class_locations"])) == sorted(map(str, p2["class_locations"])),
                        gpu_s=round(tg, 2), cpu_s=round(tc, 2),
                        slab_sim_vs_thick_slab_maxHU=int(np.abs(sim0 - NE.thick_slab(C, RS, 5.0)[0]).max()),
                        slab_sim_vs_thick_slab_meanHU=float(np.abs(sim0 - NE.thick_slab(C, RS, 5.0)[0]).mean()),
                        comps=[(r["cat"], r["eqd"], r["sph"], r["inlung"]) for r in rows]))
        print(json.dumps(res[-1]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="b1")
    ap.add_argument("--check", action="store_true")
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
    done = lambda i: (out / f"{i}_s5.pkl").exists() and (out / f"{i}_rT.pkl").exists()
    todo = [i for i in ids if not done(i) and (LAB / f"{i}.npz").exists()]
    say(f"build {len(ids)} ids, {len(todo)} to do (missing labels: {sum(not (LAB / f'{i}.npz').exists() for i in ids)}), params {P}, out {out}")
    (D / "logs").mkdir(exist_ok=True)
    logf = open(D / "logs" / f"build_{a.tag}.jsonl", "a")
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_init)
    t0, n, fails = time.time(), 0, []
    for cid, err, info in pool.imap_unordered(one, todo, chunksize=1):
        if err == "STOP":
            continue
        if err:
            fails.append(cid)
            say(f"FAILED {cid} {err[:500]}")
            continue
        n += 1
        logf.write(json.dumps(info) + "\n")
        if n % 100 == 0 or n <= 3:
            logf.flush()
            r = (time.time() - t0) / n
            say(f"built {n}/{len(todo)}; {r:.2f} s/case; ETA {dt.datetime.now() + dt.timedelta(seconds=r * (len(todo) - n)):%m-%d %H:%M}")
    pool.close(); pool.join(); logf.close()
    s = dict(tag=a.tag, n_ids=len(ids), built=n, failed=fails, n_done=sum(done(i) for i in ids), seconds=round(time.time() - t0), params=P,
             finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    say(f"finished {s}")
    if s["n_done"] == len(ids) and not (D / "STOP").exists():
        (D / "logs" / f"DONE_build_{a.tag}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
