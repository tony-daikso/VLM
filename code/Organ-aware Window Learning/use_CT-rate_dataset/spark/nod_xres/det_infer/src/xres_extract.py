# [nod_xres det_infer copy of nod5/src/n5_extract.py for the THIN-input cells of the cross-resolution comparison (user 11-26:
# thin-slice allowed ONLY for this comparison). Changes: input = old thin cache owl18/ft_cache (C/MC, 1.5 mm iso crop of the
# thin volume, thin TS lung mask); the 5 mm guard is inverted (meta must NOT say already_5mm, --thick must be 0 = native thin);
# provenance n5_prov has already_5mm false, input "thin"; outputs go to XR feats_thin. Everything else unchanged.]
"""[nod5 copy of det5mm/src/nenc_extract_d5.py (md5 5980ed9f1c513fc20aab13f19b74282d). Changes (C group, 2026-11-23):
  * input = nod5 5 mm cache (C5 / MC5, A group, built from the 5 mm volumes + 5 mm TS masks; NE_CACHE, default
    /work/u3254574/Tony/nod5/ft_cache5).  GUARD: every case's meta/<id>.json must say already_5mm: true, and then
    --thick must be 0 (a 2nd boxcar on a 5 mm volume is an error); a cache without already_5mm: true is refused outright
    (it would be thin-slice input).  --thick default is 0 here.  No thin-slice data can enter.
  * output = NE_OUT/<tag>/cases/<id>.npz (NE_OUT default /work/u3254574/Tony/nod5/feats), logs in NE_OUT/<tag>/logs
    (--shard names the per-GPU log / DONE files), STOP file = NE_OUT/<tag>/STOP.
  * provenance: every npz gets key n5_prov (json: tag, detector folder, checkpoint md5, cache dir, thick, already_5mm,
    code md5, time).  The nod5 downstream (n5_cls.py) refuses features without the expected n5_prov.
  * features / hooks / candidates / format otherwise unchanged (D5_GPU_PP=1 = GPU resampling).]
[det5mm header:] [det5mm copy of nodule_enc/src/nenc_extract.py (md5 be36439556a949cf5250d5c6e310409b); only change: D5_GPU_PP=1 runs the
nnU-Net resampling of _prep on the GPU (d5_gpu_pp.run_case_npy_gpu, bit-identical up to ~1e-9), so the extraction is GPU-bound
instead of CPU-bound. Everything else (thick_slab, Enc, hooks, candidates, components, output format) is unchanged.]
方法一 階段 2：TS lung_nodules (Dataset913) as a nodule-aware encoder — detector stats + intermediate features.

Input: ft_cache C/<id>.b2 (TS lobe bbox + 10 mm lung crop, canonical RAS -> (z,y,x), 1.5 mm iso, int16 HU clipped to
[-1024, 3071]) + MC/<id>.b2 (lobes 1..5 = LUL LLL RUL RML RLL on the same grid). No CTDATA read.
  --thick 5 : simulate a 5 mm reconstruction along z only (in-plane untouched): C -> linear upsample in z to 0.5 mm ->
              contiguous 5 mm boxcar slabs (slice spacing 5 mm = slice thickness 5 mm) -> back to 1.5 mm in z the way TS
              change_spacing does it (scipy zoom, order 1; grid_mode for centre alignment), cropped to the C grid.
  --thick 0 : C as is (control: = native-input pipeline except the cache's crop / resampling details).
Then nnU-Net DefaultPreprocessor.run_case_npy at spacing 1.5 (CTNorm + order-3 resample to the plan spacing
1.25 x 0.742 x 0.742) on CPU = the TS lung_nodules input; custom sliding window on GPU = nnU-Net's (patch 128x192x192,
step 0.5, gaussian, NO mirroring / TTA, fold 0, autocast) with forward hooks on
  dec  decoder.stages[-1] (32 ch, full plan resolution)  s4 encoder.stages[2] (128 ch, stride 4)
  s8   encoder.stages[3] (256 ch, stride 8)              bn encoder.stages[5] (320 ch, stride 32, bottleneck)
gaussian-blended across tiles (coarse grids: tile placed at round(start / stride), weights = pooled gaussian).
Per case (cases<tag>/<id>.npz, features float16):
  detector stats exactly as nodule_feats (logits -> 1.5 mm grid trilinear -> softmax; components of argmax==nodule and
  of p>=.3, COMP_COLS) -> comps, comps_p03, extra
  candidates: connected components (26-conn) of p_nodule > .5 on the plan grid, top 5 by max prob:
     cand_dec_mean / cand_dec_max (5,32), cand_s4 / cand_s8 / cand_bn (5,C) at the component centre of mass,
     cand_geo (5, GEO_COLS) size / prob / position; cand_n = number of components
  lung level (lung = TS lobes): bn and s8 per-channel max / top-k mean / mean over lung cells (lung fraction > .25),
     s8 nodule-prob-weighted mean (weights = max-pooled p_nodule)
Resumable (case done = npz exists), failures -> logs/failed_<tag>.jsonl, STOP file, DONE_<tag>.json.
Only train / dev ids are accepted (split.csv when available); test_locked is never touched.
usage: python nenc_extract.py --ids-file ids.txt --tag t5 --thick 5 [--workers 6] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("NE_OUT", "/work/u3254574/Tony/nod5/feats"))
CACHE = Path(os.environ.get("NE_CACHE", "/work/u3254574/Tony/nod5/ft_cache5"))
SPLIT = Path(os.environ.get("NE_SPLIT", "/work/u3254574/Tony/nod5/lists/split_traindev_min.csv"))
TASK = Path(os.environ.get("NE_TASK", str(Path.home() / ".totalsegmentator/nnunet/results/Dataset913_lung_nodules/"
                                                         "nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres")))
RS = 1.5
COMP_COLS = ["k", "vol_mm3", "eqd_mm", "pmax", "pmean", "hu_mean", "hu_max", "lobe", "ext_max_mm", "cx", "cy", "cz"]
GEO_COLS = ["n_vox", "vol_mm3", "eqd_mm", "ext_z_mm", "ext_y_mm", "ext_x_mm", "pmax", "pmean", "rel_z", "rel_y", "rel_x", "lobe"]
HOOKS = {"s4": ("encoder", 2, 4), "s8": ("encoder", 3, 8), "bn": ("encoder", 5, 32)}
NCAND = 5
DEC_GPU_GIB = float(os.environ.get("NE_DEC_GPU_GIB", "3.2"))
_G = {}


def unpack(p):
    import blosc2
    return blosc2.unpack_array2(Path(p).read_bytes())


class Not5mm(RuntimeError):
    pass


def check_5mm(cid, thick):
    """nod_xres: the cache case must be the THIN cache (meta without already_5mm) and thick must be 0 (native thin input)."""
    mp_ = CACHE / "meta" / f"{cid}.json"
    if not mp_.exists():
        raise Not5mm(f"{cid}: no cache meta {mp_}")
    m = json.loads(mp_.read_text())
    if m.get("already_5mm") is True:
        raise Not5mm(f"{cid}: meta already_5mm true -> this is a 5 mm cache, not the thin cache")
    if thick > 0:
        raise Not5mm(f"{cid}: --thick {thick} > 0 refused (thin cells use native thin input)")
    return m


def thick_slab(x, sp=RS, T=5.0, fine=0.5):
    """x (z,y,x) at sp mm -> 5 mm boxcar slabs (spacing = thickness = T) -> back to sp (scipy zoom order 1) on x's grid."""
    import torch
    import torch.nn.functional as F
    from scipy import ndimage as ndi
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
    slab = f.reshape(ns, k, *f.shape[1:]).mean(1).numpy()
    nb = int(round(ns * T / sp))
    back = ndi.zoom(slab, (nb / ns, 1, 1), order=1, mode="nearest", grid_mode=True)
    if back.shape[0] < n:
        back = np.concatenate([back, np.repeat(back[-1:], n - back.shape[0], 0)], 0)
    return np.rint(back[:n]).astype(np.int32), slab


# ------------------------------------------------------------------ CPU prep
def _init_prep(thick, stopf):
    os.nice(5)
    import torch
    torch.set_num_threads(1)
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    pm = PlansManager(str(TASK / "plans.json"))
    _G.update(thick=thick, stopf=Path(stopf), pm=pm, cm=pm.get_configuration("3d_fullres"), dj=json.load(open(TASK / "dataset.json")),
              pp=DefaultPreprocessor(verbose=False))


def _prep(cid):
    tm = {}
    try:
        if _G["stopf"].exists():
            return cid, "STOP", None, tm
        check_5mm(cid, _G["thick"])      # nod5 guard (raises -> case fails, never silently thin)
        t = time.time()
        C = unpack(CACHE / "C" / f"{cid}.b2")
        MC = unpack(CACHE / "MC" / f"{cid}.b2").astype(np.uint8)
        tm["load_s"] = time.time() - t
        t = time.time()
        assert _G["thick"] == 0
        x15 = C.astype(np.int32)        # nod5: C5 already is the 5 mm volume (no thick_slab)
        tm["thick_s"] = time.time() - t
        t = time.time()
        if os.environ.get("D5_GPU_PP", "1") == "1":
            import d5_gpu_pp as GP
            data, props = GP.run_case_npy_gpu(x15, _G["pm"], _G["cm"], _G["pp"])
        else:
            data, _, props = _G["pp"].run_case_npy(np.ascontiguousarray(x15[None].astype(np.float32)), None, {"spacing": [RS] * 3},
                                                   _G["pm"], _G["cm"], _G["dj"])
        tm["pp_s"] = time.time() - t
        out = dict(pp=data.astype(np.float32), props=dict(bbox=props["bbox_used_for_cropping"], shape_bc=props["shape_before_cropping"],
                   shape_ac=props["shape_after_cropping_and_before_resampling"]), x15=x15.astype(np.int16), lobe15=MC)
        return cid, None, out, tm
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-400:])[:900], None, tm


# ------------------------------------------------------------------ GPU encoder
class Enc:
    def __init__(self, step=0.5):
        import torch
        import totalsegmentator.nnunet  # noqa: F401  (TS custom trainers)
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        fb = os.environ.get("N5_TRAINER_FALLBACK", "")
        if fb:      # nod5: custom training class (e.g. nnUNetTrainer_D5FT) not importable at inference -> build the network
            import nnunetv2.inference.predict_from_raw_data as PR     # with fb's builder (= det5mm extract_main.sbatch,
            _orig = PR.recursive_find_trainer_class_by_name           # which rewrote trainer_name to this class)

            def _find(name, _o=_orig, _fb=fb):
                try:
                    c = _o(name)
                except Exception:  # noqa: BLE001
                    c = None
                if c is None:
                    print(f"[n5] trainer {name} not importable -> network builder of {_fb}", flush=True)
                    c = _o(_fb)
                return c
            PR.recursive_find_trainer_class_by_name = _find
        self.p = nnUNetPredictor(tile_step_size=step, use_gaussian=True, use_mirroring=False, perform_everything_on_device=True,
                                 device=torch.device("cuda"), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        self.p.initialize_from_trained_model_folder(str(TASK), use_folds=[0], checkpoint_name="checkpoint_final.pth")
        self.net = self.p.network.to("cuda").eval()
        self.ps = [int(v) for v in self.p.configuration_manager.patch_size]
        self.spacing = [float(v) for v in self.p.configuration_manager.spacing]
        self.h = {}
        mods = {"dec": self.net.decoder.stages[-1]}
        for k, (part, i, _) in HOOKS.items():
            mods[k] = getattr(self.net, part).stages[i]
        for k, m in mods.items():
            m.register_forward_hook(lambda mod, inp, out, k=k: self.h.__setitem__(k, out))

    def __call__(self, data_np):
        """data (1,Z,Y,X) preprocessed -> logits (3,Z,Y,X) fp16, dec (32,Z,Y,X) fp16, coarse {k: (C,z,y,x) fp32}, pad_lo."""
        import torch
        import torch.nn.functional as F
        from acvl_utils.cropping_and_padding.padding import pad_nd_image
        from nnunetv2.inference.sliding_window_prediction import compute_gaussian
        with torch.inference_mode():
            data = torch.from_numpy(data_np)
            data, rev = pad_nd_image(data, self.ps, "constant", {"value": 0}, True, None)
            pad_lo = [int(s.start) for s in rev[1:]]
            S = tuple(data.shape[1:])
            sls = self.p._internal_get_sliding_window_slicers(S)
            data = data.cuda()
            g = compute_gaussian(tuple(self.ps), sigma_scale=1. / 8, value_scaling_factor=10, device=torch.device("cuda"))
            lg = torch.zeros((3, *S), dtype=torch.half, device="cuda")
            nw = torch.zeros(S, dtype=torch.half, device="cuda")
            dec = None
            co, cw, gp = {}, {}, {}
            for k, (_, _, st) in HOOKS.items():
                cs = tuple(int(np.ceil(s / st)) for s in S)
                cw[k] = torch.zeros(cs, device="cuda")
                gp[k] = F.avg_pool3d(g.float()[None, None], st)[0, 0]
            with torch.autocast("cuda", enabled=True):
                for sl in sls:
                    pr = self.net(data[sl][None])[0]
                    lg[sl] += (pr * g).half()
                    nw[sl[1:]] += g
                    d = self.h["dec"][0]
                    if dec is None:     # very large crops: decoder accumulator on CPU (rare; avoids OOM on the 10 GB 3080)
                        ddev = "cuda" if np.prod(S) * d.shape[0] * 2 / 2**30 <= DEC_GPU_GIB else "cpu"
                        dec = torch.zeros((d.shape[0], *S), dtype=torch.half, device=ddev)
                    dec[(slice(None),) + tuple(sl[1:])] += (d * g).half().to(dec.device)
                    for k, (_, _, st) in HOOKS.items():
                        f = self.h[k][0].float()
                        if k not in co:
                            co[k] = torch.zeros((f.shape[0], *cw[k].shape), device="cuda")
                        o = [int(round(s.start / st)) for s in sl[1:]]
                        e = [min(a + b, c) for a, b, c in zip(o, f.shape[1:], cw[k].shape)]
                        ln = [b - a for a, b in zip(o, e)]
                        co[k][(slice(None),) + tuple(slice(a, b) for a, b in zip(o, e))] += f[:, :ln[0], :ln[1], :ln[2]] * gp[k][:ln[0], :ln[1], :ln[2]]
                        cw[k][tuple(slice(a, b) for a, b in zip(o, e))] += gp[k][:ln[0], :ln[1], :ln[2]]
            lg = (lg.float() / nw.float()).half()
            dec /= nw.to(dec.device)
            for k in co:
                co[k] /= cw[k].clamp_min(1e-6)
            crop = tuple(rev[1:])
            return lg[(slice(None),) + crop], dec[(slice(None),) + crop], co, pad_lo


def stats_probs(lg, props):
    """plan-grid logits -> 1.5 mm grid (trilinear, = nodule_feats) -> softmax, uncropped (z,y,x)."""
    import torch
    import torch.nn.functional as F
    sac = tuple(int(v) for v in props["shape_ac"])
    x = lg.float()
    if tuple(x.shape[1:]) != sac:
        x = F.interpolate(x[None], size=sac, mode="trilinear", align_corners=False)[0]
    p = torch.softmax(x, 0)
    sbc = tuple(int(v) for v in props["shape_bc"])
    if sac != sbc:
        full = torch.zeros((p.shape[0], *sbc), device=p.device)
        full[0] = 1
        full[(slice(None),) + tuple(slice(int(a), int(b)) for a, b in props["bbox"])] = p
        p = full
    return p


def lung_plan(lobe15, props, shape_plan):
    """TS lobe mask (1.5 mm grid) -> plan grid (nearest) on the cropped region; returns uint8 lobe ids (cuda)."""
    import torch
    import torch.nn.functional as F
    sl = tuple(slice(int(a), int(b)) for a, b in props["bbox"])
    m = torch.from_numpy(np.ascontiguousarray(lobe15[sl])).cuda().float()
    return F.interpolate(m[None, None], size=tuple(shape_plan), mode="nearest")[0, 0].byte()


def candidates(lg, dec, co, pad_lo, lobe_p, spacing):
    import torch
    import torch.nn.functional as F
    from scipy import ndimage as ndi
    o = {}
    pn = torch.softmax(lg.float(), 0)[2]
    mg = pn > 0.5
    nzm = torch.nonzero(mg)
    if len(nzm):      # label only inside the bbox of p > .5 (fast); offsets added back below
        b0 = nzm.min(0).values.cpu().numpy()
        b1 = nzm.max(0).values.cpu().numpy() + 1
    else:
        b0 = b1 = np.zeros(3, int)
    BB = tuple(slice(int(a), int(b)) for a, b in zip(b0, b1))
    lab, n = ndi.label(mg[BB].cpu().numpy(), structure=np.ones((3, 3, 3), bool))
    o["cand_n"] = np.int32(n)
    sp = np.asarray(spacing, float)
    lung = lobe_p > 0
    nz = torch.nonzero(lung)
    lo = nz.min(0).values.cpu().numpy() if len(nz) else np.zeros(3)
    hi = nz.max(0).values.cpu().numpy() + 1 if len(nz) else np.array(lung.shape)
    D = {"dec_mean": dec.shape[0], "dec_max": dec.shape[0], **{k: co[k].shape[0] for k in HOOKS}}
    F_ = {k: np.zeros((NCAND, c), np.float32) for k, c in D.items()}
    geo = np.full((NCAND, len(GEO_COLS)), np.nan, np.float32)
    if n:
        pnc = pn[BB].cpu().numpy()
        idx = np.arange(1, n + 1)
        pmx = ndi.maximum(pnc, lab, idx)
        order = np.argsort(-pmx)[:NCAND]
        sls0 = ndi.find_objects(lab)
        for r, j in enumerate(order):
            s0 = sls0[j]
            mk = lab[s0] == (j + 1)
            pv = pnc[s0][mk]
            s = tuple(slice(a.start + int(o_), a.stop + int(o_)) for a, o_ in zip(s0, b0))
            com = np.array([a.start for a in s]) + np.array(ndi.center_of_mass(mk))
            mt = torch.from_numpy(mk).to(dec.device)
            dv = dec[(slice(None),) + s][:, mt].float()
            F_["dec_mean"][r], F_["dec_max"][r] = dv.mean(1).cpu().numpy(), dv.max(1).values.cpu().numpy()
            for k, (_, _, st) in HOOKS.items():
                ci = [min(int((c + p) // st), sh - 1) for c, p, sh in zip(com, pad_lo, co[k].shape[1:])]
                F_[k][r] = co[k][:, ci[0], ci[1], ci[2]].cpu().numpy()
            nv = int(mk.sum())
            ext = np.array([a.stop - a.start for a in s]) * sp
            rel = (com - lo) / np.maximum(hi - lo, 1)
            ic = tuple(int(np.clip(round(float(c)), 0, sh - 1)) for c, sh in zip(com, lobe_p.shape))
            lb = int(lobe_p[ic].item())
            if lb == 0:
                lv = lobe_p[s].cpu().numpy()[mk]
                lv = lv[lv > 0]
                lb = int(np.bincount(lv, minlength=6).argmax()) if lv.size else 0
            vol = nv * float(np.prod(sp))
            geo[r] = [nv, vol, (6 * vol / np.pi) ** (1 / 3), *ext, float(pv.max()), float(pv.mean()), *rel, lb]
    for k, v in F_.items():
        o["cand_" + k] = v.astype(np.float16)
    o["cand_geo"] = geo
    # lung-level pooling on the coarse grids (cells with lung fraction > .25)
    def fit(a, shp):    # crop / zero-pad a pooled map to the coarse feature grid (the grid also covers the high-side padding)
        a = a[:shp[0], :shp[1], :shp[2]]
        return F.pad(a, (0, shp[2] - a.shape[2], 0, shp[1] - a.shape[1], 0, shp[0] - a.shape[0]))

    for k, kk in (("bn", 16), ("s8", 32)):
        st = HOOKS[k][2]
        f = co[k]
        L = F.pad(lung.float()[None, None], (pad_lo[2], 0, pad_lo[1], 0, pad_lo[0], 0))
        fr = fit(F.avg_pool3d(L, st, ceil_mode=True)[0, 0], f.shape[1:])
        sel = fr > 0.25
        if sel.sum() < 1:
            sel = fr >= fr.max()
        v = f[:, sel]                                   # (C, ncell)
        kk = min(kk, v.shape[1])
        o[f"lung_{k}_max"] = v.max(1).values.cpu().numpy().astype(np.float16)
        o[f"lung_{k}_topk"] = v.topk(kk, 1).values.mean(1).cpu().numpy().astype(np.float16)
        o[f"lung_{k}_mean"] = v.mean(1).cpu().numpy().astype(np.float16)
        o[f"lung_{k}_ncell"] = np.int32(v.shape[1])
        if k == "s8":
            P = F.pad(pn[None, None], (pad_lo[2], 0, pad_lo[1], 0, pad_lo[0], 0))
            pw = fit(F.max_pool3d(P, st, ceil_mode=True)[0, 0], f.shape[1:]) * sel
            w = pw.sum()
            o["lung_s8_pw"] = ((f * pw).sum((1, 2, 3)) / w.clamp_min(1e-6)).cpu().numpy().astype(np.float16)
            o["lung_s8_pw_w"] = np.float32(w.item())
    o["shape_plan"] = np.array(lung.shape)
    o["pad_lo"] = np.array(pad_lo)
    o["lung_bbox_plan"] = np.array([lo, hi])
    return o


# ------------------------------------------------------------------ CPU post (detector stats, = nodule_feats)
def components(seg_nod, prob, x15, lobe15):
    from scipy import ndimage as ndi
    lab, n = ndi.label(seg_nod, structure=np.ones((3, 3, 3), bool))
    rows = []
    if n == 0:
        return rows
    idx = np.arange(1, n + 1)
    one = np.ones(lab.shape, np.float32)
    nv = ndi.sum_labels(one, lab, idx)
    pmax, pmean = ndi.maximum(prob, lab, idx), ndi.mean(prob, lab, idx)
    xf = x15.astype(np.float32)
    hmean, hmax = ndi.mean(xf, lab, idx), ndi.maximum(xf, lab, idx)
    com = ndi.center_of_mass(one, lab, idx)
    sls = ndi.find_objects(lab)
    vv = RS ** 3
    for j in range(n):
        s = sls[j]
        s2 = tuple(slice(max(a.start - 2, 0), a.stop + 2) for a in s)
        sub2 = ndi.binary_dilation(lab[s2] == (j + 1), iterations=2)
        lv = lobe15[s2][sub2]
        lv = lv[lv > 0]
        lobe = int(np.bincount(lv, minlength=6).argmax()) if lv.size else 0
        ext = np.array([a.stop - a.start for a in s]) * RS
        rows.append([j, float(nv[j]) * vv, (6 * float(nv[j]) * vv / np.pi) ** (1 / 3), float(pmax[j]), float(pmean[j]),
                     float(hmean[j]), float(hmax[j]), lobe, float(ext.max()), *[float(c) * RS for c in com[j]]])
    return rows


def _init_post():
    os.nice(5)


def _post(job):
    cid, d, outdir, prov = job
    t = time.time()
    try:
        pnod = d["pnod"].astype(np.float32)
        rows = components(d["seg15"] == 2, pnod, d["x15"], d["lobe15"])
        rows3 = components(pnod >= 0.3, pnod, d["x15"], d["lobe15"])
        inl = d["lobe15"] > 0
        extra = dict(pmax_lung=float(pnod[inl].max()) if inl.any() else 0.0, pmax_all=float(pnod.max()),
                     psum=float(pnod.sum()), psum_lung=float(pnod[inl].sum()))
        res = dict(d["feat"])
        res.update(comps=np.array(rows, np.float32).reshape(-1, len(COMP_COLS)),
                   comps_p03=np.array(rows3, np.float32).reshape(-1, len(COMP_COLS)), comp_cols=np.array(COMP_COLS),
                   geo_cols=np.array(GEO_COLS), extra=json.dumps(extra), shape15=np.array(d["x15"].shape),
                   n5_prov=json.dumps(dict(prov, id=cid, extracted=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")))
        tmp = outdir / f"{cid}.tmp.npz"
        np.savez_compressed(tmp, **res)
        tmp.rename(outdir / f"{cid}.npz")
        return cid, None, time.time() - t, len(rows)
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-400:])[:900], time.time() - t, -1


# ------------------------------------------------------------------ main
def bounded(pool, ids_, k):
    """like imap_unordered(_prep) but with at most k prepared cases in flight (imap prefetches everything: when the GPU is
    slower than the CPU workers the prepared arrays pile up in the main process -> 47 GB RSS on CT-rate 11-16)."""
    it = iter(ids_)
    q = []
    for cid in it:
        q.append(pool.apply_async(_prep, (cid,)))
        if len(q) >= k:
            break
    while q:
        j = next((i for i, r in enumerate(q) if r.ready()), None)
        if j is None:
            q[0].wait(0.05)
            continue
        r = q.pop(j).get()
        nxt = next(it, None)
        if nxt is not None:
            q.append(pool.apply_async(_prep, (nxt,)))
        yield r


def md5_file(p, bs=1 << 24):
    import hashlib
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--tag", required=True, help="feature set name, e.g. d913_c5 / det5v2_c5 (output NE_OUT/<tag>/)")
    ap.add_argument("--shard", default="", help="per-process name for log / DONE files (e.g. g0); cases dir is shared")
    ap.add_argument("--thick", type=float, default=0.0, help="nod5: must be 0 (the C5 cache already is 5 mm)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--post-workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--step", type=float, default=0.5)
    a = ap.parse_args()
    import torch
    if a.thick != 0:
        raise SystemExit(f"nod5: --thick {a.thick} refused: the C5 cache is already 5 mm (meta already_5mm: true); use --thick 0")
    TOUT = OUT / a.tag
    outdir = TOUT / "cases"
    logd = TOUT / "logs"
    stopf = TOUT / "STOP"
    sh = f"{a.tag}{'_' + a.shard if a.shard else ''}"
    for p in (outdir, logd):
        p.mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert not any("test" in i or i.startswith("valid") for i in ids), "nod5: only train_* (train/dev) ids are allowed"
    if SPLIT.exists():
        import pandas as pd
        sp = pd.read_csv(SPLIT, usecols=["volume", "split"])
        so = dict(zip(sp.volume, sp.split))
        bad = [i for i in ids if so.get(i) not in ("train", "dev")]
        assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"
    else:
        assert all(i.startswith("train_") for i in ids), "without split.csv only train_* ids are accepted"
    # nod5 guard, before any GPU work: every id must have a 5 mm cache meta (already_5mm: true) and thick must be 0
    for i in ids:
        check_5mm(i, a.thick)
    ck = TASK / "fold_0" / "checkpoint_final.pth"
    prov = dict(tag=a.tag, task=str(TASK), ckpt_md5=md5_file(ck), cache=str(CACHE), thick=a.thick, already_5mm=False, input="thin",
                code="nod_xres/det_infer/src/xres_extract.py", code_md5=md5_file(Path(__file__).resolve()), d5_gpu_pp=os.environ.get("D5_GPU_PP", "1"))
    # resume safety: existing outputs must come from the same detector checkpoint and the same cache
    for i in ids:
        f = outdir / f"{i}.npz"
        if f.exists():
            with np.load(f) as z:
                pv = json.loads(str(z["n5_prov"])) if "n5_prov" in z.files else {}
            if pv.get("ckpt_md5") != prov["ckpt_md5"] or pv.get("cache") != prov["cache"] or pv.get("thick") != 0:
                raise SystemExit(f"nod5: {f} exists from another detector / cache ({pv.get('ckpt_md5')}, {pv.get('cache')}); "
                                 "use a new --tag")
    (logd / f"prov_{sh}.json").write_text(json.dumps(prov, indent=1))
    todo = [i for i in ids if not (outdir / f"{i}.npz").exists()]
    if a.limit:
        todo = todo[:a.limit]

    def say(m):
        print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)

    say(f"n5_extract: {len(ids)} ids, {len(todo)} to do, thick={a.thick}, workers={a.workers}+{a.post_workers}, out={outdir}")
    enc = Enc(a.step)
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(a.workers, initializer=_init_prep, initargs=(a.thick, str(stopf)))
    post = ctx.Pool(a.post_workers, initializer=_init_post)
    logf = logd / f"log_{sh}.csv"
    failf = logd / f"failed_{sh}.jsonl"
    new = not logf.exists()
    fh = open(logf, "a", newline="")
    wr = csv.writer(fh)
    if new:
        wr.writerow(["id", "load_s", "thick_s", "pp_s", "gpu_s", "cand_s", "post_s", "shape15", "shape_plan", "n_tiles", "peak_gib", "n_nod", "cand_n", "finished"])
    t0, n_ok, n_fail, recent, pend, tms = time.time(), 0, 0, [], [], {}
    failed = []

    def fail(cid, err):
        nonlocal n_fail
        n_fail += 1
        failed.append(cid)
        with open(failf, "a") as ff:
            ff.write(json.dumps({"id": cid, "err": err, "time": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}) + "\n")
        say(f"FAILED {cid} {err[:300]}")

    def drain(block=False):
        nonlocal n_ok
        while pend and (block or pend[0].ready() or len(pend) > 2 * a.post_workers):
            cid, err, ps, nn = pend.pop(0).get()
            tm = tms.pop(cid)
            if err:
                fail(cid, err)
            else:
                n_ok += 1
                wr.writerow([cid] + [f"{tm.get(k, 0):.2f}" for k in ("load_s", "thick_s", "pp_s", "gpu_s", "cand_s")] + [f"{ps:.2f}", tm.get("shape15"),
                            tm.get("shape_plan"), tm.get("n_tiles"), f"{tm.get('peak', 0):.2f}", nn, tm.get("cand_n"), f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"])
                fh.flush()
            recent.append(time.time())
            recent[:] = recent[-100:]
            k = n_ok + n_fail
            if k % 20 == 0 or k == len(todo) or k <= 3:
                rate = (recent[-1] - recent[0]) / max(len(recent) - 1, 1) if len(recent) > 1 else time.time() - t0
                eta = dt.datetime.now() + dt.timedelta(seconds=rate * (len(todo) - k))
                say(f"done {k}/{len(todo)} ok {n_ok} fail {n_fail}; {rate:.2f} s/case recent; ETA {eta:%m-%d %H:%M}")

    def one_pass(ids_):
        for cid, err, d, tm in bounded(pool, ids_, a.workers + 2):
            if err == "STOP":
                continue
            if err is not None:
                fail(cid, err)
                continue
            try:
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                lg, dec, co, pad_lo = enc(d["pp"])
                torch.cuda.synchronize()
                tm["gpu_s"] = time.time() - t
                t = time.time()
                p15 = stats_probs(lg, d["props"])
                seg15 = p15.argmax(0).byte().cpu().numpy()
                pnod = p15[2].half().cpu().numpy()
                del p15
                assert seg15.shape == d["x15"].shape, (seg15.shape, d["x15"].shape)
                lobe_p = lung_plan(d["lobe15"], d["props"], lg.shape[1:])
                feat = candidates(lg, dec, co, pad_lo, lobe_p, enc.spacing)
                del lg, dec, co, lobe_p
                tm["cand_s"] = time.time() - t
                tm["shape15"] = "x".join(map(str, seg15.shape))
                tm["shape_plan"] = "x".join(map(str, feat["shape_plan"]))
                tm["n_tiles"] = len(enc.p._internal_get_sliding_window_slicers(tuple(max(a_, b_) for a_, b_ in zip(feat["shape_plan"], enc.ps))))
                tm["peak"] = torch.cuda.max_memory_allocated() / 2**30
                tm["cand_n"] = int(feat["cand_n"])
                tms[cid] = tm
                job = dict(feat=feat, seg15=seg15, pnod=pnod, x15=d["x15"], lobe15=d["lobe15"])
                pend.append(post.apply_async(_post, ((cid, job, outdir, prov),)))
            except Exception as e:  # noqa: BLE001
                import traceback
                err = (repr(e) + traceback.format_exc()[-400:])[:900]
                torch.cuda.empty_cache()
                fail(cid, err)
            drain()
        drain(block=True)

    one_pass(todo)
    if failed and not stopf.exists():
        retry = list(dict.fromkeys(failed))
        say(f"retrying {len(retry)} failed ids once")
        failed.clear()
        n_fail -= len(retry)
        one_pass([i for i in retry if not (outdir / f"{i}.npz").exists()])
    pool.close(); post.close(); pool.join(); post.join()
    fh.close()
    s = dict(tag=a.tag, shard=a.shard, ckpt_md5=prov["ckpt_md5"], cache=str(CACHE), thick=a.thick, n=len(todo), ok=n_ok, failed=len(set(failed)), failed_ids=sorted(set(failed)),
             seconds=round(time.time() - t0), n_present=sum((outdir / f"{i}.npz").exists() for i in ids), n_ids=len(ids),
             finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    say(f"finished {s}")
    if not stopf.exists():
        (logd / f"DONE_{sh}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
