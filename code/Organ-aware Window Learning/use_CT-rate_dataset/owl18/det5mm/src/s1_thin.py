"""det5mm (nano5 port of Spark src/s2_labels.py) step 1: thin-slice "answer" = TS lung_nodules (Dataset913) on the 1.5 mm cache crop C (thick 0).

Reuses the stage-2 code verbatim (src/ne_stage2_copy.py = CT-rate owl18/nodule_enc/src/nenc_extract.py, md5 in logs):
  CPU  : unpack(C) -> int32 (= _prep with thick 0) -> DefaultPreprocessor.run_case_npy(spacing 1.5, Dataset913 plans)
         (nano5: D5_GPU_PP=1 default -> same function with the resampling on the GPU, d5_gpu_pp.py)
  GPU  : the Enc sliding window (patch 128x192x192, step .5, gaussian, NO mirroring/TTA, fold 0, autocast, fp16
         accumulation) -- logits path only (`--full-enc` runs the unmodified Enc incl. feature hooks)
  post : stats_probs (plan-grid logits -> 1.5 mm C grid trilinear -> softmax) ; components() = nodule_feats stats
Per case labels15/<id>.npz (savez_compressed):
  pnod  float16 (Z,Y,X)  P(lung_nodule) on the C grid
  mask  uint8          pnod > .5
  lung  uint8          argmax over (background, lung) == lung   (TS "lung" class; for a 3-class nnU-Net label)
  comps (k,12) argmax==nodule components (= nodule_feats definition), comps_p05 (k,12) components of mask
  shape15, extra (json: pmax_all, n voxels)
Resumable (case done = npz exists), STOP file, failures -> logs/s2_failed.jsonl, logs/S2_DONE.json.
usage: python s1_thin.py --ids-file lists/batch1_5k_ids.txt [--workers 6] [--limit N] [--out labels15]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

W = Path("/work/james128333/Tony")
D = Path(os.environ.get("DET5", str(W / "det5mm")))
os.environ.setdefault("NE_OUT", str(D))
os.environ.setdefault("NE_CACHE", str(W / "ctrate_ft/ft_cache"))
os.environ.setdefault("NE_SPLIT", str(D / "lists/split_traindev_min.csv"))
os.environ.setdefault("NE_TASK", str(W / "nodule_enc/ts_home/nnunet/results/Dataset913_lung_nodules/nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import ne_stage2_copy as NE  # noqa: E402
import d5_gpu_pp as GP  # noqa: E402

GPU_PP = os.environ.get("D5_GPU_PP", "1") == "1"   # resampling on the GPU in the prep workers (d5_gpu_pp.py); 0 = CPU path

_G = {}


def _init_prep():
    os.nice(5)
    NE._init_prep(0.0)
    _G.update(NE._G)


def _prep(cid):
    """= NE._prep with thick 0, minus the lobe (MC) file."""
    tm = {}
    try:
        if (D / "STOP").exists():
            return cid, "STOP", None, tm
        t = time.time()
        C = NE.unpack(NE.CACHE / "C" / f"{cid}.b2")
        tm["load_s"] = time.time() - t
        x15 = C.astype(np.int32)
        t = time.time()
        if GPU_PP:
            data, props = GP.run_case_npy_gpu(x15, _G["pm"], _G["cm"], _G["pp"])
        else:
            data, _, props = _G["pp"].run_case_npy(np.ascontiguousarray(x15[None].astype(np.float32)), None, {"spacing": [NE.RS] * 3},
                                                   _G["pm"], _G["cm"], _G["dj"])
        tm["pp_s"] = time.time() - t
        out = dict(pp=data.astype(np.float32), props=dict(bbox=props["bbox_used_for_cropping"], shape_bc=props["shape_before_cropping"],
                   shape_ac=props["shape_after_cropping_and_before_resampling"]), x15=x15.astype(np.int16))
        return cid, None, out, tm
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-400:])[:900], None, tm


def logits_only(enc, data_np, cl=False):
    """Enc.__call__ restricted to the logits accumulator (identical tiling / gaussian / autocast / fp16 accumulation).
    cl: channels_last_3d memory format for the tile + network (same math, ~30% faster on GB10; fp16 rounding may differ)."""
    import torch
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian
    with torch.inference_mode():
        data = torch.from_numpy(data_np)
        data, rev = pad_nd_image(data, enc.ps, "constant", {"value": 0}, True, None)
        S = tuple(data.shape[1:])
        sls = enc.p._internal_get_sliding_window_slicers(S)
        data = data.cuda()
        g = compute_gaussian(tuple(enc.ps), sigma_scale=1. / 8, value_scaling_factor=10, device=torch.device("cuda"))
        lg = torch.zeros((3, *S), dtype=torch.half, device="cuda")
        nw = torch.zeros(S, dtype=torch.half, device="cuda")
        with torch.autocast("cuda", enabled=True):
            for sl in sls:
                x = data[sl][None]
                if cl:
                    x = x.contiguous(memory_format=torch.channels_last_3d)
                pr = enc.net(x)[0]
                lg[sl] += (pr * g).half()
                nw[sl[1:]] += g
        lg = (lg.float() / nw.float()).half()
        return lg[(slice(None),) + tuple(rev[1:])], len(sls)


def _post(job):
    cid, d, outdir = job
    t = time.time()
    try:
        pnod = d["pnod"]
        pf = pnod.astype(np.float32)
        x15 = d["x15"]
        lobe0 = np.zeros(x15.shape, np.uint8)
        mask = (pf > 0.5).astype(np.uint8)
        rows = NE.components(d["seg_nod"], pf, x15, lobe0)
        rows5 = NE.components(mask > 0, pf, x15, lobe0)
        extra = dict(pmax_all=float(pf.max()), n_mask=int(mask.sum()), n_argmax=int(d["seg_nod"].sum()), n_lung=int(d["lung"].sum()))
        tmp = outdir / f"{cid}.tmp.npz"
        np.savez_compressed(tmp, pnod=pnod, mask=mask, lung=d["lung"],
                            comps=np.array(rows, np.float32).reshape(-1, len(NE.COMP_COLS)),
                            comps_p05=np.array(rows5, np.float32).reshape(-1, len(NE.COMP_COLS)),
                            comp_cols=np.array(NE.COMP_COLS), shape15=np.array(x15.shape), extra=json.dumps(extra))
        tmp.rename(outdir / f"{cid}.npz")
        return cid, None, time.time() - t, len(rows), len(rows5)
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-400:])[:900], time.time() - t, -1, -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--out", default="labels15")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--post-workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--full-enc", action="store_true", help="use unmodified Enc.__call__ (with feature hooks) for logits")
    ap.add_argument("--tag", default="s2")
    ap.add_argument("--channels-last", action="store_true")
    a = ap.parse_args()
    import torch
    outdir = D / a.out
    outdir.mkdir(parents=True, exist_ok=True)
    (D / "logs").mkdir(exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    import pandas as pd
    so = dict(pd.read_csv(NE.SPLIT, usecols=["volume", "split"]).values)
    bad = [i for i in ids if so.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"     # test_locked / official valid never processed
    todo = [i for i in ids if not (outdir / f"{i}.npz").exists()]
    if a.limit:
        todo = todo[:a.limit]

    def say(m):
        print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)

    say(f"s2_labels: {len(ids)} ids, {len(todo)} to do, workers={a.workers}+{a.post_workers}, full_enc={a.full_enc}, channels_last={a.channels_last}, out={outdir}, task={NE.TASK}")
    enc = NE.Enc(0.5)
    if a.channels_last:
        enc.net.to(memory_format=torch.channels_last_3d)
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(a.workers, initializer=_init_prep)
    post = ctx.Pool(a.post_workers, initializer=NE._init_post)
    logf = D / "logs" / f"log_{a.tag}.csv"
    failf = D / "logs" / f"failed_{a.tag}.jsonl"
    new = not logf.exists()
    fh = open(logf, "a", newline="")
    wr = csv.writer(fh)
    if new:
        wr.writerow(["id", "load_s", "pp_s", "gpu_s", "prob_s", "post_s", "shape15", "n_tiles", "peak_gib", "n_argmax", "n_p05", "finished"])
    t0, n_ok, n_fail, recent, pend, tms, failed = time.time(), 0, 0, [], [], {}, []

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
            cid, err, ps, nn, n5 = pend.pop(0).get()
            tm = tms.pop(cid)
            if err:
                fail(cid, err)
            else:
                n_ok += 1
                wr.writerow([cid] + [f"{tm.get(k, 0):.2f}" for k in ("load_s", "pp_s", "gpu_s", "prob_s")] + [f"{ps:.2f}", tm.get("shape15"),
                            tm.get("n_tiles"), f"{tm.get('peak', 0):.2f}", nn, n5, f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"])
                fh.flush()
            recent.append(time.time())
            recent[:] = recent[-100:]
            k = n_ok + n_fail
            if k % 20 == 0 or k == len(todo) or k <= 3:
                rate = (recent[-1] - recent[0]) / max(len(recent) - 1, 1) if len(recent) > 1 else time.time() - t0
                eta = dt.datetime.now() + dt.timedelta(seconds=rate * (len(todo) - k))
                say(f"done {k}/{len(todo)} ok {n_ok} fail {n_fail}; {rate:.2f} s/case recent; ETA {eta:%m-%d %H:%M}")

    def bounded(ids_, k):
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

    def one_pass(ids_):
        for cid, err, d, tm in bounded(ids_, a.workers + 2):
            if err == "STOP":
                continue
            if err is not None:
                fail(cid, err)
                continue
            try:
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                if a.full_enc:
                    lg, dec, co, _ = enc(d["pp"])
                    del dec, co
                    ntl = -1
                else:
                    lg, ntl = logits_only(enc, d["pp"], a.channels_last)
                torch.cuda.synchronize()
                tm["gpu_s"] = time.time() - t
                t = time.time()
                p15 = NE.stats_probs(lg, d["props"])
                assert tuple(p15.shape[1:]) == d["x15"].shape, (p15.shape, d["x15"].shape)
                seg_nod = (p15.argmax(0) == 2).cpu().numpy()
                lung = (p15[1] > p15[0]).byte().cpu().numpy()
                pnod = p15[2].half().cpu().numpy()
                del p15, lg
                tm["prob_s"] = time.time() - t
                tm["shape15"] = "x".join(map(str, d["x15"].shape))
                tm["n_tiles"] = ntl
                tm["peak"] = torch.cuda.max_memory_allocated() / 2**30
                tms[cid] = tm
                pend.append(post.apply_async(_post, ((cid, dict(pnod=pnod, seg_nod=seg_nod, lung=lung, x15=d["x15"]), outdir),)))
            except Exception as e:  # noqa: BLE001
                import traceback
                torch.cuda.empty_cache()
                fail(cid, (repr(e) + traceback.format_exc()[-400:])[:900])
            drain()
        drain(block=True)

    one_pass(todo)
    if failed and not (D / "STOP").exists():
        retry = list(dict.fromkeys(failed))
        say(f"retrying {len(retry)} failed ids once")
        failed.clear()
        n_fail -= len(retry)
        one_pass([i for i in retry if not (outdir / f"{i}.npz").exists()])
    pool.close(); post.close(); pool.join(); post.join()
    fh.close()
    s = dict(tag=a.tag, n=len(todo), ok=n_ok, failed=len(set(failed)), failed_ids=sorted(set(failed)), seconds=round(time.time() - t0),
             n_present=sum((outdir / f"{i}.npz").exists() for i in ids), n_ids=len(ids), finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    say(f"finished {s}")
    if not (D / "STOP").exists():
        (D / "logs" / f"DONE_{a.tag}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
