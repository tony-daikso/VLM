"""肺浸潤 F_detemb step 3 (GPU, optional): PER-LOBE multi-scale encoder pools of a 5 mm nodule detector.
Re-uses nod5/src/n5_extract.py (md5 1c5f6fad...) unchanged for: the 5 mm guard (check_5mm: meta already_5mm true, thick 0),
CPU prep (_prep: C5 / MC5 from nod5/ft_cache5 -> nnU-Net preprocessing), lung_plan (5 mm TS lobes -> plan grid), and the
encoder network wrapper (Enc, hooks s4 / s8 / bn).  Only the pooled outputs differ (no detector stats / candidates here):
  for region r in {lung, LUL, LLL, RUL, RML, RLL} and level k in {s4 (128 ch), s8 (256), bn (320)}:
    mean  = lobe-fraction-weighted mean over coarse cells
    max   = max over cells with lobe fraction > .25 (fallback: the cell(s) of maximal fraction)
    gem   = GeM p=3 of relu(features), fraction-weighted
  -> lobe_<k>_<mean|max|gem> (6, C) float16, lobe_frac_sum (6, 3).
Output: F_detemb/feats/<tag>/cases/<id>.npz with fe_prov (tag, ckpt md5, cache, thick 0, already_5mm, code md5s).
Only train / dev ids (split.csv) are accepted; test_locked never touched.  Resumable, STOP file, bounded prefetch.
usage: NE_TASK=<nnunet model folder> python fe_lobe_extract.py --ids-file ids.txt --tag d913_lobe [--limit N]"""
from __future__ import annotations

import argparse, csv, datetime as dt, json, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np

O = "/media/daikso/Tony/CT-rate/owl18"
os.environ.setdefault("NE_CACHE", O + "/nod5/ft_cache5")
os.environ.setdefault("NE_SPLIT", O + "/split.csv")
os.environ.setdefault("NE_OUT", O + "/lung_opacity_5mm/F_detemb/feats")
sys.path.insert(0, O + "/nod5/src")
import n5_extract as N  # noqa: E402

OUT = Path(os.environ["NE_OUT"])
LEVELS = {"s4": 4, "s8": 8, "bn": 32}


def pools(co, pad_lo, lobe_p):
    import torch
    import torch.nn.functional as F
    o = {}
    fr_all = {}
    for k, st in LEVELS.items():
        f = co[k]                                      # (C, z, y, x)
        shp = f.shape[1:]
        outs = {"mean": [], "max": [], "gem": []}
        fsum = []
        for r in range(6):
            m = (lobe_p > 0) if r == 0 else (lobe_p == r)
            L = F.pad(m.float()[None, None], (pad_lo[2], 0, pad_lo[1], 0, pad_lo[0], 0))
            fr = F.avg_pool3d(L, st, ceil_mode=True)[0, 0][:shp[0], :shp[1], :shp[2]]
            fr = F.pad(fr, (0, shp[2] - fr.shape[2], 0, shp[1] - fr.shape[1], 0, shp[0] - fr.shape[0]))
            s = fr.sum()
            fsum.append(float(s.item()))
            if s <= 0:
                for kk in outs:
                    outs[kk].append(torch.zeros(f.shape[0], device=f.device))
                continue
            w = fr / s
            outs["mean"].append((f * w).sum((1, 2, 3)))
            sel = fr > 0.25
            if sel.sum() < 1:
                sel = fr >= fr.max()
            outs["max"].append(f[:, sel].max(1).values)
            outs["gem"].append(((f.clamp_min(0) ** 3) * w).sum((1, 2, 3)).clamp_min(1e-12) ** (1 / 3))
        for kk, v in outs.items():
            o[f"lobe_{k}_{kk}"] = torch.stack(v).cpu().numpy().astype(np.float16)
        fr_all[k] = fsum
    o["lobe_frac_sum"] = np.array([fr_all[k] for k in LEVELS], np.float32).T
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    import pandas as pd
    outdir, logd, stopf = OUT / a.tag / "cases", OUT / a.tag / "logs", OUT / a.tag / "STOP"
    for p in (outdir, logd):
        p.mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    sp = pd.read_csv(os.environ["NE_SPLIT"], usecols=["volume", "split"])
    so = dict(zip(sp.volume, sp.split))
    bad = [i for i in ids if so.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"
    for i in ids:
        N.check_5mm(i, 0.0)
    assert str(N.CACHE).endswith("/nod5/ft_cache5"), N.CACHE
    prov = dict(tag=a.tag, task=str(N.TASK), ckpt_md5=N.md5_file(N.TASK / "fold_0" / "checkpoint_final.pth"), cache=str(N.CACHE),
                thick=0.0, already_5mm=True, code="lung_opacity_5mm/F_detemb/src/fe_lobe_extract.py",
                code_md5=N.md5_file(Path(__file__).resolve()), n5_extract_md5=N.md5_file(Path(N.__file__).resolve()))
    (logd / "prov.json").write_text(json.dumps(prov, indent=1))
    todo = [i for i in ids if not (outdir / f"{i}.npz").exists()]
    if a.limit:
        todo = todo[:a.limit]

    def say(m):
        print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)

    say(f"fe_lobe_extract {a.tag}: {len(ids)} ids, {len(todo)} to do, ckpt {prov['ckpt_md5']}")
    enc = N.Enc(0.5)
    pool = mp.get_context("spawn").Pool(a.workers, initializer=N._init_prep, initargs=(0.0, str(stopf)))
    fh = open(logd / "log.csv", "a", newline="")
    wr = csv.writer(fh)
    wr.writerow(["id", "pp_s", "gpu_s", "pool_s", "peak_gib", "finished"])
    t0, n, recent = time.time(), 0, []
    for cid, err, d, tm in N.bounded(pool, todo, a.workers + 2):
        if err == "STOP":
            continue
        if err is not None:
            with open(logd / "failed.jsonl", "a") as ff:
                ff.write(json.dumps({"id": cid, "err": err}) + "\n")
            continue
        try:
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            lg, dec, co, pad_lo = enc(d["pp"])
            torch.cuda.synchronize()
            g = time.time() - t
            del dec
            t = time.time()
            lobe_p = N.lung_plan(d["lobe15"], d["props"], lg.shape[1:])
            res = pools(co, pad_lo, lobe_p)
            del lg, co, lobe_p
            res["fe_prov"] = json.dumps(dict(prov, id=cid, extracted=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"))
            tmp = outdir / f"{cid}.tmp.npz"
            np.savez_compressed(tmp, **res)
            tmp.rename(outdir / f"{cid}.npz")
            wr.writerow([cid, f"{tm.get('pp_s', 0):.2f}", f"{g:.2f}", f"{time.time() - t:.2f}",
                         f"{torch.cuda.max_memory_allocated() / 2**30:.2f}", f"{dt.datetime.now():%H:%M:%S}"])
            fh.flush()
        except Exception as e:  # noqa: BLE001
            torch.cuda.empty_cache()
            with open(logd / "failed.jsonl", "a") as ff:
                ff.write(json.dumps({"id": cid, "err": repr(e)[:500]}) + "\n")
        n += 1
        recent.append(time.time()); recent[:] = recent[-50:]
        if n % 20 == 0 or n <= 3:
            rate = (recent[-1] - recent[0]) / max(len(recent) - 1, 1) if len(recent) > 1 else time.time() - t0
            say(f"done {n}/{len(todo)}; {rate:.2f} s/case; ETA {dt.datetime.now() + dt.timedelta(seconds=rate * (len(todo) - n)):%m-%d %H:%M}")
    pool.close(); pool.join(); fh.close()
    say(f"finished {n} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
