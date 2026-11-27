"""[d117_5mm_ft copy: + compact-stage loader (slab5 -> d117_mat.mat); the teacher variant ("thin" dirs) also gets 5 mm HU]
airway_emb_5mm step 2b (Spark CPU): explicit airway quant features on the Dataset117 segmentation of the SIMULATED 5 mm input.
airway_stats / _skel_stats / _outer_r / _cdt_mm copied VERBATIM from nodule_feats/src/extract_nod.py (the thin-slice quant), applied to
  segv  = seg5/<id>.b2 (ae5_extract argmax, canonical (X,Y,Z) on VS) ,  lobev = stage5 lobe (VS) ,  xv = stage5 hu (5 mm-sim, VS),
  lobe15 = stage5 lobe15 (1.5 mm, TS change_spacing order 0, as extract_nod),  zv = VS
plus the 5 mm-sim densitometry json from ae5_prep (d_* columns, same REG x ST as fibrosis_analysis/src/fa_quant.py).
--variant thin: same on stagethin / seg_thin (QC reference only).
Output quant<variant>/<id>.json  ({"a": airway_stats, "d": dens}); --collect -> quant<variant>_raw.pkl with quant_raw.pkl column names.
usage: python ae5_quant.py --variant 5mm [--workers 6] [--collect]"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

A = Path(os.environ.get("AE_ROOT", str(Path.home() / "Desktop/Tony/airway_emb_5mm")))
RS = 1.5
VS = (0.703125, 0.703125, 1.0)
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
REG = ["lung", "left", "right", "upper", "lower", "LUL", "LLL", "RUL", "RML", "RLL", "zlow", "zmid", "zup",
       "L_zlow", "L_zmid", "L_zup", "R_zlow", "R_zmid", "R_zup"]
ST = ["vol_ml", "mean", "sd", "laa950", "laa856", "haa", "dense250", "p15", "p50", "p85", "p95"]
_G = {}


# ------------------------------------------------------------------ VERBATIM from nodule_feats/src/extract_nod.py
def _cdt_mm(m, zv):
    """fast approximate EDT (mm): mean of chessboard and taxicab chamfer distances x geometric-mean voxel size
    (40x faster than scipy EDT; r=.89 with EDT at airway skeleton points)."""
    from scipy import ndimage as ndi
    c1 = ndi.distance_transform_cdt(m, metric="chessboard")
    c2 = ndi.distance_transform_cdt(m, metric="taxicab")
    return (c1 + c2) * (0.5 * float(np.prod(zv)) ** (1 / 3))


def _skel_stats(mask, zv):
    """skeleton of a boolean mask: coords (vox), neighbour count, EDT radius (mm) at skeleton."""
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    if mask.sum() < 20:
        return None
    nz = np.nonzero(mask)
    bb = tuple(slice(max(int(w.min()) - 1, 0), int(w.max()) + 2) for w in nz)
    m = mask[bb]
    sk = skeletonize(m).astype(bool)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant") - 1
    edt = _cdt_mm(m, zv)
    co = np.argwhere(sk)
    off = np.array([s.start for s in bb])
    return dict(co=co + off, nb=nb[sk], r=edt[sk], bb=bb, sk=sk, off=off)


def airway_stats(segv, lobev, xv, lobe15, zv):
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    vml = float(np.prod(zv)) / 1000
    lung = lobev > 0
    lum, wall, art, vein = segv == 1, segv == 2, segv == 3, segv == 4
    o = {}
    for m, nm in [(lum, "aw"), (wall, "awwall"), (art, "art"), (vein, "vein")]:
        o[f"{nm}_ml"] = float(m.sum()) * vml
        o[f"{nm}_inlung_ml"] = float((m & lung).sum()) * vml
    # distance to the lung surface on the 1.5 mm lobe grid, looked up for 0.7 mm voxels (same canonical crop, align_corners)
    d15 = ndi.distance_transform_edt(lobe15 > 0, sampling=(RS, RS, RS))
    scale = (np.array(lobe15.shape) - 1) / np.maximum(np.array(lobev.shape) - 1, 1)

    def dpl(co):
        j = np.clip(np.rint(co * scale).astype(int), 0, np.array(lobe15.shape) - 1)
        return d15[j[:, 0], j[:, 1], j[:, 2]]

    lv_co = np.argwhere(lung[::2, ::2, ::2]) * 2
    dl = dpl(lv_co)
    for mm in (10, 20, 30):
        o[f"shell{mm}_ml"] = float((dl <= mm).sum()) * vml * 8
    for m, nm in [(lum, "aw"), (wall, "awwall"), (art, "art")]:
        co = np.argwhere(m & lung)
        dd = dpl(co) if len(co) else np.zeros(0)
        for mm in (10, 20, 30):
            o[f"{nm}_shell{mm}_ml"] = float((dd <= mm).sum()) * vml
    for j, nm in enumerate(LOB, 1):
        m = lobev == j
        o[f"lobe_{nm}_ml"] = float(m.sum()) * vml
        o[f"aw_{nm}_ml"] = float((lum & m).sum()) * vml
        o[f"art_{nm}_ml"] = float((art & m).sum()) * vml
    # skeleton of intrapulmonary airway lumen and arteries
    sa = _skel_stats(lum & lung, zv)
    sr = _skel_stats(art & lung, zv)
    if sa is None:
        return o
    da = dpl(sa["co"])
    o["aw_skel_n"] = int(len(sa["co"]))
    br = sa["nb"] >= 3
    ep = sa["nb"] == 1
    # branch points: cluster adjacent branch voxels
    bm = np.zeros(sa["sk"].shape, bool)
    bm[tuple((sa["co"][br] - sa["off"]).T)] = True
    _, nbr = ndi.label(bm, structure=np.ones((3, 3, 3), bool))
    o["aw_branch_n"] = int(nbr)
    o["aw_end_n"] = int(ep.sum())
    for mm in (10, 20, 30):
        o[f"aw_skel_shell{mm}_n"] = int((da <= mm).sum())
        o[f"aw_end_shell{mm}_n"] = int((ep & (da <= mm)).sum())
        o[f"aw_branch_shell{mm}_n"] = int((br & (da <= mm)).sum())
    # lumen and outer (lumen + wall) radius along the airway skeleton
    ow = _outer_r(lum, wall, sa, zv)
    lr = sa["r"]
    dlum, dout = 2 * lr, 2 * ow
    wt = np.maximum(ow - lr, 0)
    for nm, sel in [("all", np.ones(len(lr), bool)), ("p30", da <= 30), ("p20", da <= 20)]:
        if sel.sum() >= 5:
            o[f"aw_dlum_med_{nm}"] = float(np.median(dlum[sel]))
            o[f"aw_dlum_p90_{nm}"] = float(np.percentile(dlum[sel], 90))
            o[f"aw_wt_med_{nm}"] = float(np.median(wt[sel]))
            o[f"aw_wt_p90_{nm}"] = float(np.percentile(wt[sel], 90))
            o[f"aw_wtr_med_{nm}"] = float(np.median(wt[sel] / np.maximum(dout[sel], 1e-3)))
    if sr is not None:
        o["art_skel_n"] = int(len(sr["co"]))
        tree = cKDTree(sr["co"] * np.array(zv))
        q = dlum >= 1.4
        if q.sum() >= 5:
            dist, ix = tree.query(sa["co"][q] * np.array(zv), distance_upper_bound=6.0)
            okk = np.isfinite(dist)
            if okk.sum() >= 5:
                dart = 2 * sr["r"][ix[okk]]
                bai = dlum[q][okk] / np.maximum(dart, 0.7)
                bao = dout[q][okk] / np.maximum(dart, 0.7)
                dq = da[q][okk]
                o["ba_n"] = int(okk.sum())
                for nm, sel in [("all", np.ones(len(bai), bool)), ("p30", dq <= 30)]:
                    if sel.sum() >= 5:
                        o[f"ba_in_med_{nm}"] = float(np.median(bai[sel]))
                        o[f"ba_in_p90_{nm}"] = float(np.percentile(bai[sel], 90))
                        o[f"ba_in_gt1_{nm}"] = float((bai[sel] > 1).mean())
                        o[f"ba_in_gt15_{nm}"] = float((bai[sel] > 1.5).mean())
                        o[f"ba_out_med_{nm}"] = float(np.median(bao[sel]))
                        o[f"ba_out_gt1_{nm}"] = float((bao[sel] > 1).mean())
                        o[f"ba_in_gt1_n_{nm}"] = int((bai[sel] > 1).sum())
    # peri-bronchial rings: 1st and 2nd voxel shell outside the lumen (in lung, excluding vessels)
    nz = np.nonzero(lum & lung)
    bb = tuple(slice(max(int(w.min()) - 3, 0), int(w.max()) + 4) for w in nz)
    L = (lum & lung)[bb]
    d1 = ndi.binary_dilation(L)
    d2 = ndi.binary_dilation(d1)
    excl = ~(art | vein)[bb] & lung[bb] & ~lum[bb]
    xb = xv[bb].astype(np.float32)
    r1, r2 = d1 & ~L & excl, d2 & ~d1 & excl
    if r1.sum() > 20 and r2.sum() > 20:
        o["ring1_hu"], o["ring2_hu"] = float(xb[r1].mean()), float(xb[r2].mean())
        o["ring1_p75"] = float(np.percentile(xb[r1], 75))
    wl = (wall & lung)[bb]
    if wl.sum() > 20:
        o["wall_hu"] = float(xb[wl].mean())
    return o


def _outer_r(lum, wall, sa, zv):
    from scipy import ndimage as ndi
    bb = sa["bb"]
    m = (lum | wall)[bb]
    edt = _cdt_mm(m, zv)
    c = sa["co"] - sa["off"]
    return edt[c[:, 0], c[:, 1], c[:, 2]]


# ------------------------------------------------------------------ driver
def unpack_bytes(b):
    import blosc2
    return blosc2.unpack_array2(b)


def _one(cid):
    v = _G["v"]
    try:
        out = A / f"quant{v}" / f"{cid}.json"
        if out.exists():
            return cid, None, 0.0
        t = time.time()
        st = A / ("stage5" if v == "5mm" else "stagethin") / f"{cid}.npz"
        with np.load(st) as z:
            if "slab5" in z.files:   # d117_5mm_ft compact stage: 5.0 mm slabs + 5 mm-TS lobes -> VS (d117_mat, CPU); no thin data
                import sys
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                import d117_mat as MT
                M = MT.mat(z, cid, want=("s5", "lobe"), device="cpu")
                xv, lobev, sim = M["s5"], M["lobe"], M["sim"]
                lobe15 = unpack_bytes(z["lobe15"].tobytes())
                dens = json.loads(str(z["dens5"]))
            else:
                xv, lobev, lobe15 = unpack_bytes(z["hu"].tobytes()), unpack_bytes(z["lobe"].tobytes()), unpack_bytes(z["lobe15"].tobytes())
                dens = json.loads(str(z["dens"]))
                sim = json.loads(str(z["sim"]))
        if v == "5mm":
            assert sim.get("T_mm") == 5.0, (cid, sim)
        segv = unpack_bytes((A / ("seg5" if v == "5mm" else "seg_thin") / f"{cid}.b2").read_bytes())
        assert segv.shape == xv.shape == lobev.shape, (segv.shape, xv.shape, lobev.shape)
        a = airway_stats(segv, lobev, xv, lobe15, VS)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"a": a, "d": dens}))
        os.replace(tmp, out)
        return cid, None, time.time() - t
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-300:])[:800], 0.0


def _init(v):
    os.nice(10)
    _G["v"] = v


def collect(v, ids):
    import pandas as pd
    rows = []
    for i in ids:
        p = A / f"quant{v}" / f"{i}.json"
        if not p.exists():
            continue
        q = json.loads(p.read_text())
        r = {"id": i}
        for g in REG:
            for s in ST:
                r[f"d_{g}_{s}"] = q["d"].get(g, {}).get(s, np.nan)
        for k, val in q["a"].items():
            r["a_" + k] = val
        rows.append(r)
    Q = pd.DataFrame(rows).set_index("id")
    Q.to_pickle(A / f"quant{v}_raw.pkl")
    print(f"collected {Q.shape} -> quant{v}_raw.pkl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["5mm", "thin"], default="5mm")
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--wait", action="store_true", help="keep polling for newly arrived segmentations until logs/SEG_DONE_<variant>")
    a = ap.parse_args()
    v = a.variant
    ids = [l.strip() for l in open(a.ids_file or (A / "lists" / ("ids_order.txt" if v == "5mm" else "ids_qc50.txt"))) if l.strip()]
    if a.collect:
        collect(v, ids)
        return
    (A / f"quant{v}").mkdir(exist_ok=True)
    segd = A / ("seg5" if v == "5mm" else "seg_thin")
    say = lambda m: print(f"[{dt.datetime.now():%F %T}] {m}", flush=True)
    ctx = mp.get_context("spawn")
    t0, ok, bad = time.time(), 0, 0
    with ctx.Pool(a.workers, initializer=_init, initargs=(v,), maxtasksperchild=40) as pool:
        while True:
            todo = [i for i in ids if not (A / f"quant{v}" / f"{i}.json").exists() and (segd / f"{i}.b2").exists()]
            fin = (A / "logs" / f"SEG_DONE_{v}").exists()
            if todo:
                for k, (cid, err, s) in enumerate(pool.imap_unordered(_one, todo), 1):
                    if err:
                        bad += 1
                        with open(A / "logs" / f"quant{v}_failed.jsonl", "a") as f:
                            f.write(json.dumps({"id": cid, "err": err}) + "\n")
                        say(f"FAILED {cid} {err[:200]}")
                    else:
                        ok += 1
                    if k % 100 == 0 or k == len(todo):
                        say(f"{k}/{len(todo)} this round; total ok {ok} fail {bad}; {(time.time() - t0) / max(ok + bad, 1):.2f} s/case wall")
                if bad and not a.wait:
                    break
            elif not a.wait or fin:
                break
            else:
                time.sleep(30)
            if not a.wait:
                break
    n = sum((A / f"quant{v}" / f"{i}.json").exists() for i in ids)
    say(f"finished: {n}/{len(ids)} present, ok {ok}, failed {bad}")
    if n == len(ids):
        collect(v, ids)


if __name__ == "__main__":
    main()
