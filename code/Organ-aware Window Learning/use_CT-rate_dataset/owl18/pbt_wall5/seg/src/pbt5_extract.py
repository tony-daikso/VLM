"""pbt_wall5 seg step 2 (GPU): Dataset117 segmentation + frozen embedding on the 5 mm-sim stage = owl18/airway_emb_5mm/src/
ae5_extract.py (md5 d26ac937ae83bc0ee41bcac39e4fa145) with ONLY these changes (numerics untouched):
  * defaults: AE_DIR = owl18/pbt_wall5/seg, AE_SPLIT = owl18/split.csv, AE_STAGE=stage, AE_SEG=masks, AE_EMB=emb, AE_MODE=5mm
  * AE_MAXMVOX (optional): skip stage cases with more than this many million voxels on the VS grid (RTX 3080 10 GB: peak VRAM
    ~ 0.20 GiB/Mvox at AE_CH=8); skipped ids -> logs/skipped_big_<tag>.txt (for an H100/H200 later)
  * AE_CH (pooling channel chunk, already an env knob of ae5_extract) may be lowered to cut the pooling peak
Outputs per case: masks/<id>.b2 (blosc2 uint8 argmax, canonical (X,Y,Z) on VS 0.703125x0.703125x1.0 of the stage crop:
0 bg 1 airway lumen 2 airway wall 3 artery 4 vein) and emb/<id>.npz (same keys as airway_emb_5mm/emb5).
--- original ae5_extract docstring ---
airway_emb_5mm step 2 (GPU) = airway_emb_pilot/src/ae_extract.py (md5 ef3e4f94...) with only these changes:
  * input stage dir AE_STAGE (stage5 = 5 mm-sim from ae5_prep.py; stagethin = thin-slice QC reference), output dirs AE_EMB, AE_SEG
  * AE_MODE=5mm (default) ASSERTS for every case that the staged npz carries the 5 mm simulation record (sim.T_mm == 5.0,
    det5mm thick_slab recipe); AE_MODE=thin asserts the thin flag (QC reference only, written to separate dirs)
  * the argmax segmentation (0 bg 1 lumen 2 wall 3 artery 4 vein, canonical (X,Y,Z) on VS) is saved as blosc2 seg/<id>.b2 for
    the CPU airway_stats post-processing
  * --stream: keep rescanning the stage dir for newly relayed cases until logs/TRANSFER_DONE exists (idle cap --max-idle s)
Original docstring follows.
airway_emb_pilot step 2 (GPU): TS lung_vessels (Dataset117 lung_airways_arteries_veins, nnUNetTrainerSkeletonRecall 3d_fullres,
fold 0) as an airway-aware encoder -> compact mask-guided embeddings per case.

Input stage/<id>.npz from ae_prep.py (native lung crop + 10 mm, canonical, resampled to VS = 0.703x0.703x1.0 = plan spacing,
exactly the vessel path of nodule_feats/src/extract_nod.py).  GPU: (X,Y,Z) -> (z,y,x), CTNorm with the plan's intensity
properties, custom sliding window = nnU-Net's (patch 96x160x160, step 0.5, gaussian, NO mirroring, autocast; the method-1
nenc_extract.Enc loop) with forward hooks, gaussian-blended across tiles:
   d1  decoder.stages[-1] (32 ch, stride 1)    d2  decoder.stages[-2] (64 ch, stride 2)
   e4  encoder.stages[2] (128 ch, stride 4)    e8  encoder.stages[3] (256 ch, stride 8)    e16 encoder.stages[4] (320, stride 16)
Segmentation = argmax of the blended logits (0 bg, 1 airway lumen, 2 airway wall, 3 artery, 4 vein; = extract_nod's segv).
Regions on the plan grid (lung = TS total lobes 1..5 resampled nearest, as extract_nod):
   lung  all lobes                      lum   airway lumen in lung           wall  airway wall in lung
   skel  medial ridge of lum (chessboard erosion depth local maximum, GPU; = centre line incl. small airways)
   ring  2-voxel peribronchial shell around lumen+wall, in lung, excluding lumen / wall / arteries / veins
   per   lumen+wall within ~20 mm of the lung surface (lung erosion depth on the stride-4 grid <= 6 cells)
   art   pulmonary arteries in lung (reference calibre)
Pooling per level: weighted mean (weights = region fraction of each feature cell; stride 1 = the mask itself) and max over
cells containing the region (lung: fraction >= .25).  Per lobe (1..5 = LUL LLL RUL RML RLL) weighted mean for skel, ring, wall.
Per case emb/<id>.npz (float16): g_<lvl>_<reg>_{mean,max} (C,), l_<lvl>_<reg> (5, C) (nan = region absent in that lobe),
n_<reg> voxel counts, n_<reg>_lobe (5,), vol_ml json (lum/wall/art/vein total and in lung; cross-check with quant a_*_ml).
Resumable (case done = npz exists), STOP file, logs/failed_<tag>.jsonl, DONE_<tag>.json.  Only train/dev ids accepted.
usage: python ae_extract.py --ids-file lists/ids.txt --tag g0 [--limit N] [--io-workers 4]"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

A = Path(os.environ.get("AE_DIR", "/media/daikso/Tony/CT-rate/owl18/pbt_wall5/seg"))
TASK = Path(os.environ.get("AE_TASK", str(Path.home() / ".totalsegmentator/nnunet/results/Dataset117_lung_airways_arteries_veins_282subj/"
                                                        "nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres")))
SPLIT = Path(os.environ.get("AE_SPLIT", "/media/daikso/Tony/CT-rate/owl18/split.csv"))
VS = (0.703125, 0.703125, 1.0)
HOOKS = {"d1": ("decoder", -1, 1), "d2": ("decoder", -2, 2), "e4": ("encoder", 2, 4), "e8": ("encoder", 3, 8), "e16": ("encoder", 4, 16)}
REGIONS = ["lung", "lum", "wall", "skel", "ring", "per", "art"]
LOBE_REGIONS = ["skel", "ring", "wall"]
CH = int(os.environ.get("AE_CH", "8"))   # channel chunk for pooling


def unpack(b):
    import blosc2
    return blosc2.unpack_array2(np.asarray(b).tobytes())


STAGE = A / os.environ.get("AE_STAGE", "stage")
MODE = os.environ.get("AE_MODE", "5mm")
SEGD = A / os.environ.get("AE_SEG", "masks")
MAXMVOX = float(os.environ.get("AE_MAXMVOX", "0"))
_BIG = {}


def too_big(cid):
    """AE_MAXMVOX filter (reads only the small shape member of the stage npz)."""
    if MAXMVOX <= 0:
        return False
    if cid not in _BIG:
        with np.load(STAGE / f"{cid}.npz") as z:
            _BIG[cid] = float(np.prod(z["shape"])) / 1e6 > MAXMVOX
    return _BIG[cid]


def load(cid):
    t = time.time()
    with np.load(STAGE / f"{cid}.npz") as z:
        hu, lobe = unpack(z["hu"]), unpack(z["lobe"])
        vs = z["vs"]
        sim = json.loads(str(z["sim"]))
    assert np.allclose(vs, VS), vs
    if MODE == "5mm":   # HARD RULE: model input must be the 5 mm simulation
        assert sim.get("T_mm") == 5.0 and sim.get("fine_mm") == 0.5 and "thick_slab" in sim.get("recipe", ""), (cid, sim)
    else:
        assert MODE == "thin" and sim.get("thin") is True, (cid, MODE, sim)
    return cid, hu, lobe, time.time() - t


class Enc:
    def __init__(self, step=0.5):
        import torch
        import totalsegmentator.nnunet  # noqa: F401
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        self.p = nnUNetPredictor(tile_step_size=step, use_gaussian=True, use_mirroring=False, perform_everything_on_device=True,
                                 device=torch.device("cuda"), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        self.p.initialize_from_trained_model_folder(str(TASK), use_folds=[0], checkpoint_name="checkpoint_final.pth")
        assert list(self.p.plans_manager.transpose_forward) == [0, 1, 2]
        sp = [float(v) for v in self.p.configuration_manager.spacing]
        assert np.allclose(sp, VS[::-1]), sp
        ip = self.p.plans_manager.foreground_intensity_properties_per_channel["0"]
        self.lo, self.hi, self.mu, self.sd = ip["percentile_00_5"], ip["percentile_99_5"], ip["mean"], max(ip["std"], 1e-8)
        self.net = self.p.network.to("cuda").eval()
        self.ps = [int(v) for v in self.p.configuration_manager.patch_size]
        self.h = {}
        for k, (part, i, _) in HOOKS.items():
            getattr(self.net, part).stages[i].register_forward_hook(lambda mod, inp, out, k=k: self.h.__setitem__(k, out))

    def __call__(self, x):
        """x (z,y,x) cuda float normalised -> logits (5,z,y,x) half (cropped), feats {k: (C, gz, gy, gx) on the padded grid}, pad_lo."""
        import torch
        import torch.nn.functional as F
        from acvl_utils.cropping_and_padding.padding import pad_nd_image
        from nnunetv2.inference.sliding_window_prediction import compute_gaussian
        with torch.inference_mode():
            data, rev = pad_nd_image(x[None], self.ps, "constant", {"value": 0}, True, None)
            pad_lo = [int(s.start) for s in rev[1:]]
            S = tuple(data.shape[1:])
            sls = self.p._internal_get_sliding_window_slicers(S)
            g = compute_gaussian(tuple(self.ps), sigma_scale=1. / 8, value_scaling_factor=10, device=torch.device("cuda"))
            lg = torch.zeros((5, *S), dtype=torch.half, device="cuda")
            nw = torch.zeros(S, dtype=torch.half, device="cuda")
            co, cw, gp = {}, {}, {}
            for k, (_, _, st) in HOOKS.items():
                cw[k] = torch.zeros(tuple(int(np.ceil(s / st)) for s in S), device="cuda")
                gp[k] = F.avg_pool3d(g.float()[None, None], st)[0, 0] if st > 1 else g.float()
            with torch.autocast("cuda", enabled=True):
                for sl in sls:
                    pr = self.net(data[sl][None])[0]
                    lg[sl] += (pr * g).half()
                    nw[sl[1:]] += g
                    for k, (_, _, st) in HOOKS.items():
                        f = self.h[k][0]
                        if k not in co:   # stride 1 accumulator in fp16 (32 ch x full grid), coarser ones fp32
                            co[k] = torch.zeros((f.shape[0], *cw[k].shape), device="cuda", dtype=torch.half if st == 1 else torch.float)
                        o = [int(round(s.start / st)) for s in sl[1:]]
                        e = [min(a + b, c) for a, b, c in zip(o, f.shape[1:], cw[k].shape)]
                        ln = [b - a for a, b in zip(o, e)]
                        idx = (slice(None),) + tuple(slice(a, b) for a, b in zip(o, e))
                        gw = gp[k][:ln[0], :ln[1], :ln[2]]
                        co[k][idx] += (f[:, :ln[0], :ln[1], :ln[2]].float() * gw).to(co[k].dtype)
                        cw[k][idx[1:]] += gw
            lg = (lg.float() / nw.float())
            for k in co:
                co[k] /= cw[k].clamp_min(1e-6).to(co[k].dtype)
            return lg[(slice(None),) + tuple(rev[1:])], co, pad_lo, len(sls)


def erode(m):
    import torch.nn.functional as F
    return -F.max_pool3d(-m[None, None], 3, 1, 1)[0, 0]


def depth(m, n):
    """chessboard erosion depth (number of 3x3x3 erosions survived + 1), capped at n."""
    d = m.clone()
    cur = m
    for _ in range(n - 1):
        cur = erode(cur)
        if cur.sum() == 0:
            break
        d += cur
    return d


def regions(seg, lob):
    import torch
    import torch.nn.functional as F
    lung = lob > 0
    lum, wall, art, vein = seg == 1, seg == 2, seg == 3, seg == 4
    R = {"lung": lung, "lum": lum & lung, "wall": wall & lung, "art": art & lung}
    L = R["lum"].half()
    d = depth(L, 10)
    R["skel"] = R["lum"] & (d >= F.max_pool3d(d[None, None].float(), 3, 1, 1)[0, 0].half())
    aw = lum | wall
    dil = F.max_pool3d(aw[None, None].half(), 5, 1, 2)[0, 0] > 0
    R["ring"] = dil & ~(aw | art | vein) & lung
    # distance to the lung surface on the stride-4 grid (cell = 2.8 x 2.8 x 4 mm), depth <= 6 cells ~ 20 mm
    lc = F.avg_pool3d(lung[None, None].half(), 4, ceil_mode=True)[0, 0] >= .5
    dc = depth(lc.half(), 8)
    shell = (dc <= 6) & lc
    shell = F.interpolate(shell[None, None].half(), scale_factor=4, mode="nearest")[0, 0][:lung.shape[0], :lung.shape[1], :lung.shape[2]] > 0
    R["per"] = aw & lung & shell
    return R


def pool(R, lob, co, pad_lo):
    import torch
    import torch.nn.functional as F
    out, cnt = {}, {}
    lobes = [(lob == j) for j in range(1, 6)]
    for r in REGIONS:
        cnt[f"n_{r}"] = np.int64(R[r].sum().item())
    for r in LOBE_REGIONS:
        cnt[f"n_{r}_lobe"] = np.array([(R[r] & lb).sum().item() for lb in lobes], np.int64)
    for k, (_, _, st) in HOOKS.items():
        f = co[k]
        C = f.shape[0]
        shp = f.shape[1:]

        def wmap(m):
            if st == 1:
                pm = F.pad(m.half(), (pad_lo[2], 0, pad_lo[1], 0, pad_lo[0], 0))
            else:
                pm = F.avg_pool3d(F.pad(m.half()[None, None], (pad_lo[2], 0, pad_lo[1], 0, pad_lo[0], 0)).float(), st, ceil_mode=True)[0, 0]
            pm = pm[:shp[0], :shp[1], :shp[2]]
            return F.pad(pm, (0, shp[2] - pm.shape[2], 0, shp[1] - pm.shape[1], 0, shp[0] - pm.shape[0])).float()

        def wmean(w):
            s = w.sum()
            if s <= 0:
                return np.full(C, np.nan, np.float32)
            acc = torch.zeros(C, device="cuda")
            for c0 in range(0, C, CH):
                acc[c0:c0 + CH] = (f[c0:c0 + CH].float() * w).sum((1, 2, 3))
            return (acc / s).cpu().numpy()

        def wmax(sel):
            if not bool(sel.any()):
                return np.full(C, np.nan, np.float32)
            acc = torch.empty(C, device="cuda")
            for c0 in range(0, C, CH):
                acc[c0:c0 + CH] = f[c0:c0 + CH].float().masked_fill(~sel, float("-inf")).amax((1, 2, 3))
            return acc.cpu().numpy()

        W = {}
        for r in REGIONS:
            w = wmap(R[r])
            W[r] = w
            out[f"g_{k}_{r}_mean"] = wmean(w).astype(np.float16)
            out[f"g_{k}_{r}_max"] = wmax(w >= (.25 if (r == "lung" and st > 1) else 1e-6)).astype(np.float16)
        for r in LOBE_REGIONS:
            out[f"l_{k}_{r}"] = np.stack([wmean(wmap(R[r] & lb)) for lb in lobes]).astype(np.float16)
        del W
    return out, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--io-workers", type=int, default=4)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--max-idle", type=int, default=900)
    a = ap.parse_args()
    import torch
    outdir = A / os.environ.get("AE_EMB", "emb")
    for p in (outdir, A / "logs", SEGD):
        p.mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    import pandas as pd
    sp = pd.read_csv(SPLIT, usecols=["volume", "split"])
    so = dict(zip(sp.volume, sp.split))
    bad = [i for i in ids if so.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"
    todo = [i for i in ids if not (outdir / f"{i}.npz").exists() and (STAGE / f"{i}.npz").exists()]
    big = [i for i in todo if too_big(i)]
    todo = [i for i in todo if not too_big(i)]
    if a.limit:
        todo = todo[:a.limit]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"pbt5_extract: {len(ids)} ids, {len(todo)} to do (stage present; {len(big)} > {MAXMVOX} Mvox skipped), AE_CH {CH}, tag {a.tag}, mode {MODE}, stage {STAGE.name}, "
        f"out {outdir.name}/{SEGD.name}, stream {a.stream}, gpu {torch.cuda.get_device_name()}")
    enc = Enc(a.step)
    vml = float(np.prod(VS)) / 1000
    logf = A / "logs" / f"log_{a.tag}.csv"
    new = not logf.exists()
    fh = open(logf, "a", newline="")
    wr = csv.writer(fh)
    if new:
        wr.writerow(["id", "io_s", "wait_s", "gpu_s", "reg_s", "pool_s", "save_s", "shape", "n_tiles", "peak_gib", "lum_inlung_ml", "finished"])
    t0, n_ok, failed = time.time(), 0, []
    ex = ThreadPoolExecutor(a.io_workers)

    def run(ids_):
        nonlocal n_ok
        it = iter(ids_)
        q = [(c, ex.submit(load, c)) for _, c in zip(range(a.io_workers + 2), it)]
        k = 0
        while q:
            if (A / "STOP").exists():
                say("STOP file -> stopping")
                break
            tw = time.time()
            cid, fut = q.pop(0)
            nxt = next(it, None)
            if nxt is not None:
                q.append((nxt, ex.submit(load, nxt)))
            k += 1
            try:
                _, hu, lobe, io_s = fut.result()
                wait_s = time.time() - tw
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                x = torch.from_numpy(hu).cuda().float().permute(2, 1, 0).contiguous()
                x = (x.clamp(enc.lo, enc.hi) - enc.mu) / enc.sd
                lob = torch.from_numpy(lobe).cuda().permute(2, 1, 0).contiguous()
                lg, co, pad_lo, ntile = enc(x)
                seg = lg.argmax(0).byte()
                seg_np = seg.permute(2, 1, 0).contiguous().cpu().numpy()
                del lg, x
                torch.cuda.synchronize()
                gpu_s = time.time() - t
                t = time.time()
                with torch.inference_mode():
                    R = regions(seg, lob)
                    vol = {f"{nm}_ml": float((seg == j).sum().item()) * vml for j, nm in enumerate(["bg", "aw", "awwall", "art", "vein"]) if j}
                    vol.update({f"{nm}_inlung_ml": float(R[r].sum().item()) * vml for nm, r in (("aw", "lum"), ("awwall", "wall"), ("art", "art"))})
                    torch.cuda.synchronize()
                    reg_s = time.time() - t
                    t = time.time()
                    out, cnt = pool(R, lob, co, pad_lo)
                    torch.cuda.synchronize()
                pool_s = time.time() - t
                del co, R, seg, lob
                t = time.time()
                tmp = outdir / f"{cid}.tmp.npz"
                import blosc2
                (SEGD / f"{cid}.b2.tmp").write_bytes(blosc2.pack_array2(seg_np, cparams={"codec": blosc2.Codec.ZSTD, "clevel": 5,
                                                                                       "nthreads": 2}))
                os.replace(SEGD / f"{cid}.b2.tmp", SEGD / f"{cid}.b2")
                del seg_np
                np.savez_compressed(tmp, **out, **cnt, vol_ml=json.dumps(vol), shape=np.array(hu.shape), input_mode=MODE)
                os.replace(tmp, outdir / f"{cid}.npz")
                n_ok += 1
                wr.writerow([cid, f"{io_s:.2f}", f"{wait_s:.2f}", f"{gpu_s:.2f}", f"{reg_s:.2f}", f"{pool_s:.2f}", f"{time.time() - t:.2f}",
                             "x".join(map(str, hu.shape)), ntile, f"{torch.cuda.max_memory_allocated() / 2**30:.1f}",
                             f"{vol['aw_inlung_ml']:.2f}", f"{dt.datetime.now():%F %T}"])
                fh.flush()
            except Exception as e:  # noqa: BLE001
                import traceback
                cid_ = cid
                err = (repr(e) + traceback.format_exc()[-500:])[:1000]
                failed.append(cid_)
                with open(A / "logs" / f"failed_{a.tag}.jsonl", "a") as ff:
                    ff.write(json.dumps({"id": cid_, "err": err}) + "\n")
                say(f"FAILED {cid_} {err[:300]}")
                co = R = seg = lob = lg = x = None
                torch.cuda.empty_cache()
            if k % 25 == 0 or k <= 3 or k == len(ids_):
                r = (time.time() - t0) / max(n_ok + len(failed), 1)
                say(f"{k}/{len(ids_)} ok {n_ok} fail {len(failed)}; {r:.2f} s/case overall; ETA {dt.datetime.now() + dt.timedelta(seconds=r * (len(ids_) - k)):%m-%d %H:%M}")

    run(todo)
    if a.stream:
        idle0 = time.time()
        while not (A / "STOP").exists():
            tdone = (A / "logs" / "TRANSFER_DONE").exists()
            more = [i for i in ids if not (outdir / f"{i}.npz").exists() and (STAGE / f"{i}.npz").exists() and i not in failed
                    and not too_big(i)]
            if more:
                say(f"stream: {len(more)} newly staged")
                run(more if not a.limit else more[:max(a.limit - n_ok, 0)])
                idle0 = time.time()
                if a.limit and n_ok >= a.limit:
                    break
            elif tdone:
                break
            elif time.time() - idle0 > a.max_idle:
                say(f"stream: idle > {a.max_idle} s and transfer not done -> exit")
                break
            else:
                time.sleep(15)
    if failed and not (A / "STOP").exists():
        retry = [c for c in dict.fromkeys(failed) if c != "?" and not (outdir / f"{c}.npz").exists()]
        say(f"retrying {len(retry)} failed once")
        failed.clear()
        run(retry)
    ex.shutdown()
    fh.close()
    s = dict(tag=a.tag, n=len(todo), ok=n_ok, failed=sorted(set(failed)), seconds=round(time.time() - t0),
             n_present=sum((outdir / f"{i}.npz").exists() for i in ids), n_ids=len(ids), finished=f"{dt.datetime.now():%F %T}")
    bigs = sorted(i for i in ids if (STAGE / f"{i}.npz").exists() and not (outdir / f"{i}.npz").exists() and too_big(i))
    if MAXMVOX > 0:
        (A / "logs" / f"skipped_big_{a.tag}.txt").write_text("".join(i + "\n" for i in bigs))
    s["skipped_big"] = len(bigs)
    s["maxmvox"] = MAXMVOX
    say(f"finished {s}")
    if not (A / "STOP").exists():
        (A / "logs" / f"DONE_{a.tag}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
