"""d117_5mm_ft step 2 (nano5, 1 GPU + CPU pool in the same job).
GPU (main process): ORIGINAL Dataset117 (fold 0, checkpoint_final) on hu_thin of stage_ft/<id>.npz = THIN-SLICE TEACHER ONLY.
   Same normalisation / sliding window as ae5_extract.Enc (patch 96x160x160, step .5, gaussian, no mirroring, autocast) but
   without hooks; softmax of the blended logits -> teach/<id>.npz : seg (argmax 0 bg 1 lumen 2 wall 3 artery 4 vein) and
   pmax (top-1 probability x 100, uint8), both blosc2, canonical (X, Y, Z) on VS (= ae5 seg5 convention).
CPU pool (roles train / monitor): build nnU-Net preprocessed cases for Dataset952_CTRATE5mmAirway, two per volume:
   <id>_s5 (5.0 mm, phase 0 = the inference input) and <id>_p5 (5.0 mm, random slab phase 0.5-4.5 mm), both EXACTLY 5.0 mm
   boxcar slabs (no other thickness; 11-23 rule), each with the SAME cleaned label
   label = teacher argmax, 5 (= ignore) where pmax < TAU (uncertain voxels: mostly class interfaces and thin distal branches)
   data = CTNormalization with the Dataset117 intensity properties (clip [.5, 99.5] pct, z-score), stored float16 (the nnU-Net
   loader copies crops into a float32 buffer); axes (z, y, x) = permute(2,1,0) of the stage (as ae5_extract); spacing = plan
   spacing (no resampling, no crop_to_nonzero); class_locations as DefaultPreprocessor (fast flatnonzero version from det5mm).
QC role: teacher only (thin pseudo-labels = QC reference).
Resumable; --stream waits for files pushed from Spark until logs/PUSH_DONE; STOP file honoured.
usage: python d117_teacher.py --list lists/ids_qc.txt:qc --list lists/ids_monitor.txt:monitor --list lists/ids_train.txt:train
       [--limit N] [--workers 10] [--stream]"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d117_mat as MT  # noqa: E402

D = Path(os.environ.get("D1N", "/work/u3254574/Tony/d117_5mm_ft"))
TASK = Path(os.environ["TASK117"])
ST = D / "stage_c"                     # v2 compact stage (d117_prep.py v2, materialised by d117_mat.py)
TEACH = D / "teach"
DS = "Dataset952_CTRATE5mmAirway"
PRE = Path(os.environ.get("nnUNet_preprocessed", str(D / "nnUNet_preprocessed"))) / DS
PP = PRE / "nnUNetPlans_3d_fullres"
VS = (0.703125, 0.703125, 1.0)
TAU = float(os.environ.get("D1_TAU", "0.6"))
IGN = 5
_G = {}


def unpack(b):
    import blosc2
    return blosc2.unpack_array2(np.asarray(b).tobytes())


def pack(a, clevel=5):
    import blosc2
    return np.frombuffer(blosc2.pack_array2(np.ascontiguousarray(a), cparams={"codec": blosc2.Codec.ZSTD, "clevel": clevel,
                                            "filters": [blosc2.Filter.BITSHUFFLE], "nthreads": 2}), np.uint8)


def setup():
    """plans / dataset.json / fingerprint for Dataset952 (idempotent)."""
    import shutil
    PRE.mkdir(parents=True, exist_ok=True)
    pl = json.load(open(TASK / "plans.json"))
    pl["dataset_name"] = DS
    json.dump(pl, open(PRE / "nnUNetPlans.json", "w"), indent=1)
    dj = json.load(open(TASK / "dataset.json"))
    dj["labels"]["ignore"] = IGN
    dj["name"] = DS
    dj["description"] = "5.0 mm-sim input only (s5 phase 0 + p5 random phase, fixed 5.0 mm) -> thin-slice Dataset117 teacher labels, ignore where pmax < TAU"
    json.dump(dj, open(PRE / "dataset.json", "w"), indent=1)
    shutil.copy(TASK / "dataset_fingerprint.json", PRE / "dataset_fingerprint.json")
    PP.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ GPU teacher
class Teacher:
    def __init__(self, step=0.5):
        import torch
        import totalsegmentator.nnunet  # noqa: F401  (registers nnUNetTrainerSkeletonRecall)
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        self.p = nnUNetPredictor(tile_step_size=step, use_gaussian=True, use_mirroring=False, perform_everything_on_device=True,
                                 device=torch.device("cuda"), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        self.p.initialize_from_trained_model_folder(str(TASK), use_folds=[0], checkpoint_name="checkpoint_final.pth")
        assert np.allclose([float(v) for v in self.p.configuration_manager.spacing], VS[::-1])
        ip = self.p.plans_manager.foreground_intensity_properties_per_channel["0"]
        self.lo, self.hi, self.mu, self.sd = ip["percentile_00_5"], ip["percentile_99_5"], ip["mean"], max(ip["std"], 1e-8)
        self.net = self.p.network.to("cuda").eval()
        self.ps = [int(v) for v in self.p.configuration_manager.patch_size]

    def __call__(self, hu):
        """hu (X,Y,Z) int16 numpy -> seg (X,Y,Z) uint8, pmax (X,Y,Z) uint8 percent"""
        import torch
        from acvl_utils.cropping_and_padding.padding import pad_nd_image
        from nnunetv2.inference.sliding_window_prediction import compute_gaussian
        with torch.inference_mode():
            x = torch.from_numpy(hu).cuda().float().permute(2, 1, 0).contiguous()
            x = (x.clamp(self.lo, self.hi) - self.mu) / self.sd
            data, rev = pad_nd_image(x[None], self.ps, "constant", {"value": 0}, True, None)
            S = tuple(data.shape[1:])
            sls = self.p._internal_get_sliding_window_slicers(S)
            g = compute_gaussian(tuple(self.ps), sigma_scale=1. / 8, value_scaling_factor=10, device=torch.device("cuda"))
            lg = torch.zeros((5, *S), dtype=torch.half, device="cuda")
            nw = torch.zeros(S, dtype=torch.half, device="cuda")
            with torch.autocast("cuda", enabled=True):
                for sl in sls:
                    pr = self.net(data[sl][None])[0]
                    lg[sl] += (pr * g).half()
                    nw[sl[1:]] += g
            lg = lg[(slice(None),) + tuple(rev[1:])].float() / nw[tuple(rev[1:])].float()
            pm, seg = torch.softmax(lg, 0).max(0)
            seg = seg.byte().permute(2, 1, 0).contiguous().cpu().numpy()
            pm = (pm * 100).round().byte().permute(2, 1, 0).contiguous().cpu().numpy()
        return seg, pm, len(sls)


# ------------------------------------------------------------------ CPU build
def fast_locations(seg, classes, seed=1234, n_min=10000, cover=0.01):
    """= det5mm s2_build.fast_locations (same contract as DefaultPreprocessor._sample_foreground_locations)."""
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


def _binit():
    os.nice(5)
    import blosc2
    blosc2.set_nthreads(1)
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    pm = PlansManager(str(PRE / "nnUNetPlans.json"))
    cm = pm.get_configuration("3d_fullres")
    dj = json.load(open(PRE / "dataset.json"))
    ip = pm.foreground_intensity_properties_per_channel["0"]
    _G.update(cm=cm, lm=pm.get_label_manager(dj), ip=ip)


def build(cid):
    try:
        import pickle
        from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2, comp_blosc2_params
        t0 = time.time()
        cm, lm, ip = _G["cm"], _G["lm"], _G["ip"]
        with np.load(TEACH / f"{cid}.npz") as z:
            seg, pm = unpack(z["seg"]), unpack(z["pmax"])
        lab = seg.copy()
        lab[pm < int(round(TAU * 100))] = IGN
        lab = np.ascontiguousarray(lab.transpose(2, 1, 0))[None].astype(np.int16)
        collect = list(lm.foreground_labels) + [[-1] + list(lm.all_labels)]
        locs = fast_locations(lab, collect)   # (1, z, y, x): coordinates incl. the channel axis, as nnU-Net
        nv = {int(k): int(v) for k, v in zip(*np.unique(lab, return_counts=True))}
        ps = tuple(cm.patch_size)
        with np.load(ST / f"{cid}.npz") as z:
            M = MT.mat(z, cid, want=("s5", "p5"), device="cpu")
        for tag in ("s5", "p5"):
                trunc = PP / f"{cid}_{tag}"
                if (PP / f"{cid}_{tag}.pkl").exists():
                    continue
                hu = M[tag]
                sim = dict(M["sim"]) if tag == "s5" else dict(recipe="det5mm s2_build.slab_sim (verbatim), T fixed 5.0 mm, random phase",
                                                                T_mm=5.0, phase_mm=M["p5_phase"])
                assert hu.shape == seg.shape, (cid, hu.shape, seg.shape)
                assert sim["T_mm"] == 5.0 and ((tag == "s5" and "thick_slab" in sim["recipe"]) or (tag == "p5" and 0 < sim["phase_mm"] < 5))
                d = ((np.clip(hu.transpose(2, 1, 0).astype(np.float32), ip["percentile_00_5"], ip["percentile_99_5"]) - ip["mean"])
                     / max(ip["std"], 1e-8)).astype(np.float16)[None]
                props = {"spacing": list(cm.spacing), "shape_before_cropping": d.shape[1:],
                         "bbox_used_for_cropping": [[0, s] for s in d.shape[1:]],
                         "shape_after_cropping_and_before_resampling": d.shape[1:], "class_locations": locs,
                         "d117": dict(source=cid, sim=tag, T=sim["T_mm"], phase=sim.get("phase_mm", 0.0), tau=TAU)}
                bd, cd = comp_blosc2_params(d.shape, ps, d.itemsize)
                bs, cs = comp_blosc2_params(lab.shape, ps, lab.itemsize)
                tmpd = PP / ".tmp"
                tmpd.mkdir(exist_ok=True)
                nnUNetDatasetBlosc2.save_case(d, lab, props, str(tmpd / trunc.name), chunks=cd, blocks=bd, chunks_seg=cs, blocks_seg=bs)
                for suf in (".b2nd", "_seg.b2nd", ".pkl"):
                    os.replace(tmpd / f"{trunc.name}{suf}", PP / f"{trunc.name}{suf}")
        return cid, None, dict(nvox=nv, s=round(time.time() - t0, 1))
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-500:])[:1000], {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="append", required=True, help="ids_file:role (role qc | monitor | train)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--io-workers", type=int, default=3)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--max-idle", type=int, default=1200)
    ap.add_argument("--stream-until", type=float, default=0, help="unix time: stop taking newly arrived cases after this (transfer-limited cutoff)")
    ap.add_argument("--tag", default="t")
    a = ap.parse_args()
    import torch
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    roles = {}
    for item in a.list:
        f, r = item.rsplit(":", 1)
        assert r in ("qc", "monitor", "train")
        roles.update({l.strip(): r for l in open(D / f) if l.strip()})
    ids = list(roles)
    if a.limit:
        ids = ids[:a.limit]
    setup()
    TEACH.mkdir(exist_ok=True)
    need_b = lambda i: roles[i] != "qc" and not all((PP / f"{i}_{t}.pkl").exists() for t in ("s5", "p5"))
    say(f"teacher: {len(ids)} ids, tau {TAU}, gpu {torch.cuda.get_device_name()}, workers {a.workers}")
    T = Teacher()
    pool = ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_binit)
    io = ThreadPoolExecutor(a.io_workers)
    futs, bfail, logb = [], [], open(D / "logs" / f"build_{a.tag}.jsonl", "a")
    logt = open(D / "logs" / f"teach_{a.tag}.csv", "a")
    t0, n_ok, n_fail, sub = time.time(), 0, [], set()

    def load(cid):
        with np.load(ST / f"{cid}.npz") as z:
            assert str(z["role"]) == "ft", cid
            return unpack(z["hip"]), np.asarray(z["zi" if "zi" in z.files else "zc_ip"], float)

    def drain(block=False):
        nonlocal futs
        keep = []
        for f in futs:
            if block or f.done():
                cid, err, info = f.result()
                if err:
                    bfail.append(cid)
                    say(f"BUILD FAILED {cid} {err[:300]}")
                else:
                    logb.write(json.dumps(dict(id=cid, **info)) + "\n")
                    logb.flush()
            else:
                keep.append(f)
        futs = keep

    def run(todo):
        nonlocal n_ok
        it = iter(todo)
        q = [(c, io.submit(load, c)) for _, c in zip(range(a.io_workers + 1), it)]
        while q:
            if (D / "STOP").exists():
                say("STOP")
                return
            cid, fu = q.pop(0)
            nx = next(it, None)
            if nx is not None:
                q.append((nx, io.submit(load, nx)))
            try:
                tw = time.time()
                hip, zi = fu.result()
                wait = time.time() - tw
                torch.cuda.synchronize()
                tg = time.time()
                hu, _ = MT.resample_vs(hip, None, zi, "cuda")          # thin teacher input on the VS grid (GPU trilinear)
                if n_ok < 3:                                           # GPU vs CPU resampling tolerance (logged)
                    hc, _ = MT.resample_vs(hip, None, zi, "cpu")
                    say(f"check {cid}: thin VS GPU vs CPU max|d| {int(np.abs(hu.astype(int) - hc).max())}, "
                        f"frac != {float((hu != hc).mean()):.2e}")
                seg, pm, nt = T(hu)
                torch.cuda.synchronize()
                gs = time.time() - tg
                tmp = TEACH / f"{cid}.tmp.npz"
                np.savez(tmp, seg=pack(seg), pmax=pack(pm), shape=np.array(seg.shape), tau_default=TAU,
                         teacher=str(TASK), input="thin crop (5 mm-TS crop box) resampled to VS on GPU - teacher only")
                os.replace(tmp, TEACH / f"{cid}.npz")
                n_ok += 1
                unc = float((pm < TAU * 100).mean())
                logt.write(f"{cid},{roles[cid]},{wait:.2f},{gs:.2f},{nt},{'x'.join(map(str, seg.shape))},{unc:.5f},"
                           f"{int((seg == 1).sum())},{dt.datetime.now():%F %T}\n")
                logt.flush()
            except Exception as e:  # noqa: BLE001
                n_fail.append(cid)
                say(f"TEACH FAILED {cid} {repr(e)[:300]}")
                torch.cuda.empty_cache()
                if n_ok == 0 and len(n_fail) >= 3:
                    raise SystemExit("3 failures before any success -> abort (environment problem)")
                continue
            if need_b(cid):
                sub.add(cid)
                futs.append(pool.submit(build, cid))
            drain()
            k = n_ok + len(n_fail)
            if k % 25 == 0 or k <= 3:
                r = (time.time() - t0) / k
                say(f"{k} done (fail {len(n_fail)}); {r:.2f} s/case; gpu {gs:.2f} s; build queue {len(futs)}")

    def todo_now():
        return [i for i in ids if (ST / f"{i}.npz").exists() and not (TEACH / f"{i}.npz").exists() and i not in n_fail]

    run(todo_now())
    # resume: teacher present from an earlier run but build missing
    for i in ids:
        if i not in sub and (TEACH / f"{i}.npz").exists() and need_b(i):
            sub.add(i)
            futs.append(pool.submit(build, i))
    if a.stream:
        idle0 = time.time()
        while not (D / "STOP").exists():
            more = todo_now()
            if more and not (a.stream_until and time.time() > a.stream_until):
                run(more)
                idle0 = time.time()
            elif (D / "logs" / "PUSH_DONE").exists() or all((TEACH / f"{i}.npz").exists() or i in n_fail for i in ids):
                break
            elif a.stream_until and time.time() > a.stream_until:
                say("stream cutoff reached (transfer-limited); training uses the cases built so far")
                break
            elif time.time() - idle0 > a.max_idle:
                say("stream idle -> exit")
                break
            else:
                time.sleep(20)
    say(f"teacher loop done ok {n_ok} fail {len(n_fail)}; waiting for {len(futs)} builds")
    drain(block=True)
    pool.shutdown()
    s = dict(tag=a.tag, n_ids=len(ids), teach_ok=n_ok, teach_fail=n_fail, build_fail=bfail,
             teach_present=sum((TEACH / f"{i}.npz").exists() for i in ids),
             build_present=sum(not need_b(i) for i in ids if roles[i] != "qc"), seconds=round(time.time() - t0),
             finished=f"{dt.datetime.now():%F %T}")
    say(f"finished {s}")
    (D / "logs" / f"DONE_teach_{a.tag}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
