"""d117_5mm_full step 2 (GPU): 5 mm fine-tuned Dataset117 on the pure-5 mm all5mm input (f_stage.stage), full cohort.

Model / inference = d117_5mm_ft pilot exactly: ae5_extract.Enc (verbatim copy, md5 in README) with AE_TASK = the TS-format folder of
the 5 mm fine-tuned weights (checkpoint_final, epoch 150), nnU-Net sliding window patch 96x160x160, step 0.5, gaussian, no
mirroring, autocast; hooks d1 d2 e4 e8 e16; argmax segmentation 0 bg 1 lumen 2 wall 3 artery 4 vein.
Only the loader differs from the pilot: f_stage.stage (all5mm vol5 + all5mm 5 mm TS mask; asserts z = 5.0 mm, RAS, mask grid).

Outputs per case (F_OUT = host work dir):
  emb5/<id>.npz    pilot-identical keys (ae5_extract.regions + pool, same math; pool_lean = pool without keeping the 7 weight maps
                   alive at once, checked bit-identical) + n_* counts, vol_ml, shape, input_mode="5mm"
  seg5/<id>.b2     argmax segmentation uint8 (X,Y,Z) on VS, all 5 classes (blosc2 zstd 5)  [= pilot seg5]
  emb5x/<id>.npz   EXTRA poolings (all 5 levels): global mean+max for vein, aw (lumen+wall), central (> ~20 mm from the lung
                   surface) / peripheral (<= ~20 mm; = the pilot "per" shell) versions of lumen, wall, ring, skel, art, vein;
                   per side (L = lobes 1-2, R = 3-5) mean for lum, wall, ring, skel, art, vein, aw; per lobe mean for lum, art,
                   vein, aw (pilot already has lobe skel / ring / wall); n_* voxel counts of every extra region.
  aux5/<id>.npz    lobe (VS, packed), lobe15 (packed), dens5 json, sim json, meta json (crop box on the vol5 grid, affine,
                   VS shape) -> any later quant can be recomputed on CPU from seg5 + aux5 + vol5 without the GPU.
  pwall5/<id>.b2   (only if F_PWALL=1) softmax probability of the wall class, float16, crop on VS (blosc2 zstd bitshuffle).
Resumable (case done = emb5x npz exists), STOP file, logs/failed_<tag>.jsonl, logs/log_<tag>.csv, DONE_<tag>.json.
F_MAXVOX: cases whose VS crop has more voxels are skipped (logs/big_<tag>.txt) and routed to a larger GPU.
Only train/dev ids accepted (split file); test_locked is never read.
usage: python f_extract.py --ids-file lists/x.txt --tag t [--limit N] [--io-workers 3]"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path(os.environ["F_OUT"])
os.environ.setdefault("AE_DIR", str(OUT))
os.environ.setdefault("AE_STAGE", "none")
import ae5_extract as AX  # noqa: E402  (Enc, regions, depth, HOOKS, REGIONS, LOBE_REGIONS: verbatim)
import f_stage as FS  # noqa: E402

SPLIT = Path(os.environ.get("F_SPLIT", str(HERE.parent / "lists/split_traindev.csv")))
CH = int(os.environ.get("AE_CH", "8"))
PWALL = os.environ.get("F_PWALL", "0") == "1"
PW_THR = float(os.environ.get("F_PWALL_THR", str(1 / 512)))   # wall prob below this stored as 0 (fp16 kept above)
MAXVOX = float(os.environ.get("F_MAXVOX", "inf"))
CHECK_X = os.environ.get("F_CHECK_X", "0") == "1"
SIDE_REG = ["lum", "wall", "ring", "skel", "art", "vein", "aw"]
LOBE_X = ["lum", "art", "vein", "aw"]


def pack(a, shuffle=False):
    import blosc2
    cp = {"codec": blosc2.Codec.ZSTD, "clevel": 5, "nthreads": 2}
    if shuffle:
        cp["filters"] = [blosc2.Filter.SHUFFLE]
    return blosc2.pack_array2(np.ascontiguousarray(a), cparams=cp)


def load(cid):
    if FS.STAGEC:   # streaming: wait for the crop pack to arrive (rsync renames atomically)
        p = Path(FS.STAGEC) / f"{cid}.npz"
        while not p.exists():
            if (OUT / "logs" / "TRANSFER_DONE").exists() or (OUT / "STOP").exists():
                raise FileNotFoundError(f"crop5 pack never arrived: {cid}")
            time.sleep(5)
    t = time.time()
    S = FS.stage(cid)
    assert S["sim"]["T_mm"] == 5.0 and "thick_slab" in S["sim"]["recipe"] and abs(S["sim"]["z_mm"] - 5.0) < 1e-3, (cid, S["sim"])
    return cid, S, time.time() - t


def shell_mask(lung):
    """= the 'per' shell of ae5_extract.regions (distance to the lung surface <= 6 stride-4 cells ~ 20 mm), verbatim lines."""
    import torch.nn.functional as F
    lc = F.avg_pool3d(lung[None, None].half(), 4, ceil_mode=True)[0, 0] >= .5
    dc = AX.depth(lc.half(), 8)
    shell = (dc <= 6) & lc
    return F.interpolate(shell[None, None].half(), scale_factor=4, mode="nearest")[0, 0][:lung.shape[0], :lung.shape[1], :lung.shape[2]] > 0


def _wmap(m, st, shp, pad_lo):
    import torch.nn.functional as F
    if st == 1:
        pm = F.pad(m.half(), (pad_lo[2], 0, pad_lo[1], 0, pad_lo[0], 0))
    else:
        pm = F.avg_pool3d(F.pad(m.half()[None, None], (pad_lo[2], 0, pad_lo[1], 0, pad_lo[0], 0)).float(), st, ceil_mode=True)[0, 0]
    pm = pm[:shp[0], :shp[1], :shp[2]]
    return F.pad(pm, (0, shp[2] - pm.shape[2], 0, shp[1] - pm.shape[1], 0, shp[0] - pm.shape[0])).float()


def _wmean(f, w):
    import torch
    C = f.shape[0]
    s = w.sum()
    if s <= 0:
        return np.full(C, np.nan, np.float32)
    acc = torch.zeros(C, device="cuda")
    for c0 in range(0, C, CH):
        acc[c0:c0 + CH] = (f[c0:c0 + CH].float() * w).sum((1, 2, 3))
    return (acc / s).cpu().numpy()


def _wmax(f, sel):
    import torch
    C = f.shape[0]
    if not bool(sel.any()):
        return np.full(C, np.nan, np.float32)
    acc = torch.empty(C, device="cuda")
    for c0 in range(0, C, CH):
        acc[c0:c0 + CH] = f[c0:c0 + CH].float().masked_fill(~sel, float("-inf")).amax((1, 2, 3))
    return acc.cpu().numpy()


def pool_lean(R, lob, co, pad_lo):
    """= ae5_extract.pool (same keys, same arithmetic) without holding all region weight maps at once."""
    out, cnt = {}, {}
    lobes = [(lob == j) for j in range(1, 6)]
    for r in AX.REGIONS:
        cnt[f"n_{r}"] = np.int64(R[r].sum().item())
    for r in AX.LOBE_REGIONS:
        cnt[f"n_{r}_lobe"] = np.array([(R[r] & lb).sum().item() for lb in lobes], np.int64)
    for k, (_, _, st) in AX.HOOKS.items():
        f = co[k]
        shp = f.shape[1:]
        for r in AX.REGIONS:
            w = _wmap(R[r], st, shp, pad_lo)
            out[f"g_{k}_{r}_mean"] = _wmean(f, w).astype(np.float16)
            out[f"g_{k}_{r}_max"] = _wmax(f, w >= (.25 if (r == "lung" and st > 1) else 1e-6)).astype(np.float16)
            del w
        for r in AX.LOBE_REGIONS:
            out[f"l_{k}_{r}"] = np.stack([_wmean(f, _wmap(R[r] & lb, st, shp, pad_lo)) for lb in lobes]).astype(np.float16)
    return out, cnt


# ---- extra poolings via a 70-atom partition of the lung (one gather pass per level; voxel-count weights)
# atom = (tissue t, shell s, lobe l):  t 0 other lung, 1 ring, 2 lumen skeleton, 3 lumen non-skeleton, 4 wall, 5 artery, 6 vein
#                                      s 0 central (> ~20 mm from the lung surface), 1 peripheral (= pilot 'per' shell);  l 1..5
NT, NS, NL = 7, 2, 5
T_OF = {"lum": (2, 3), "wall": (4,), "ring": (1,), "skel": (2,), "art": (5,), "vein": (6,), "aw": (2, 3, 4)}


def atoms(R, seg, lob):
    lung = R["lung"]
    t = torch_zeros_like_u8(lung)
    t[R["ring"]] = 1
    t[R["lum"]] = 3
    t[R["skel"]] = 2
    t[R["wall"]] = 4
    t[R["art"]] = 5
    t[(seg == 4) & lung] = 6
    sh = shell_mask(lung)
    a = (t.long() * NS + sh.long()) * NL + (lob.long() - 1).clamp_min(0)
    return a, lung


def torch_zeros_like_u8(m):
    import torch
    return torch.zeros(m.shape, dtype=torch.uint8, device=m.device)


def region_atoms():
    """name -> list of atom ids, for the global (mean+max), side (mean) and lobe (mean) extras."""
    ids = lambda ts, ss=(0, 1), ls=(1, 2, 3, 4, 5): [(t * NS + s) * NL + (l - 1) for t in ts for s in ss for l in ls]
    g = {"vein": ids(T_OF["vein"]), "aw": ids(T_OF["aw"])}
    for r in ("lum", "wall", "ring", "skel", "art", "vein", "aw"):
        g[f"{r}_per"] = ids(T_OF[r], (1,))
        g[f"{r}_cen"] = ids(T_OF[r], (0,))
    side = {r: [ids(T_OF[r], ls=(1, 2)), ids(T_OF[r], ls=(3, 4, 5))] for r in SIDE_REG}
    lobe = {r: [ids(T_OF[r], ls=(l,)) for l in range(1, 6)] for r in LOBE_X}
    if CHECK_X:   # self-check against the pilot pooling of the same regions (popped before saving)
        g.update({"chk_lum": ids(T_OF["lum"]), "chk_wall": ids(T_OF["wall"]), "chk_art": ids(T_OF["art"]), "chk_skel": ids(T_OF["skel"])})
    return g, side, lobe


def pool_extra(R, seg, lob, co, pad_lo, budget=1 << 27):
    """mean = voxel-weighted mean of the level's feature cell containing each region voxel (= ae5_extract wmean for interior
    cells; differs only at ceil-mode border cells), max = max over cells containing >= 1 region voxel (= wmax(w >= 1e-6)).
    Only voxels of tissue atoms t >= 1 are gathered (no extra region uses 'other lung'); voxels are sorted by atom so each atom
    is one contiguous segment (no atomics)."""
    import torch
    a, lung = atoms(R, seg, lob)
    NA = NT * NS * NL
    af = a.reshape(-1)
    sel = (lung.reshape(-1) & (af >= NS * NL)).nonzero().squeeze(1)
    av = af[sel]
    order = torch.argsort(av)
    av, sel = av[order], sel[order]
    del order, a, af
    Z, Y, X = lung.shape
    zz, yy, xx = sel // (Y * X), (sel // X) % Y, sel % X
    del sel
    cnt_t = torch.bincount(av, minlength=NA)
    ca = cnt_t.cpu().numpy().astype(np.float64)
    off = np.concatenate([[0], np.cumsum(ca)]).astype(np.int64)
    G, SD, LB = region_atoms()
    out, cnt = {}, {}
    csum = lambda L: int(ca[L].sum())
    for r, L in G.items():
        cnt[f"n_{r}"] = np.int64(csum(L))
    for r, LL in SD.items():
        cnt[f"n_{r}_side"] = np.array([csum(L) for L in LL], np.int64)
    for r, LL in LB.items():
        cnt[f"n_{r}_lobe"] = np.array([csum(L) for L in LL], np.int64)
    for k, (_, _, st) in AX.HOOKS.items():
        f = co[k]
        C = f.shape[0]
        gz, gy, gx = f.shape[1:]
        ff = f.reshape(C, -1)
        cell = ((zz + pad_lo[0]) // st).clamp_max(gz - 1) * (gy * gx) + ((yy + pad_lo[1]) // st).clamp_max(gy - 1) * gx + \
            ((xx + pad_lo[2]) // st).clamp_max(gx - 1)
        chunk = max(1 << 14, budget // C)
        Sg = torch.zeros((C, NA), dtype=torch.float32, device="cuda")
        Mg = torch.full((C, NA), float("-inf"), dtype=torch.float32, device="cuda")
        for j in range(NA):
            for c0 in range(int(off[j]), int(off[j + 1]), chunk):
                v = ff[:, cell[c0:min(c0 + chunk, int(off[j + 1]))]]
                Sg[:, j] += v.sum(1, dtype=torch.float32)
                Mg[:, j] = torch.maximum(Mg[:, j], v.amax(1).float())
                del v
        S, M = Sg.cpu().numpy().astype(np.float64), Mg.cpu().numpy()
        del Sg, Mg, cell

        def mean(L):
            n = ca[L].sum()
            return (S[:, L].sum(1) / n).astype(np.float32) if n > 0 else np.full(C, np.nan, np.float32)

        def mx(L):
            n = ca[L].sum()
            return M[:, L].max(1) if n > 0 else np.full(C, np.nan, np.float32)

        for r, L in G.items():
            out[f"g_{k}_{r}_mean"] = mean(L).astype(np.float16)
            out[f"g_{k}_{r}_max"] = mx(L).astype(np.float16)
        for r, LL in SD.items():
            out[f"s_{k}_{r}"] = np.stack([mean(L) for L in LL]).astype(np.float16)
        for r, LL in LB.items():
            out[f"l_{k}_{r}"] = np.stack([mean(L) for L in LL]).astype(np.float16)
    return out, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--io-workers", type=int, default=3)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--check-pool", action="store_true", help="also run ae5_extract.pool and assert bit-identical emb5")
    a = ap.parse_args()
    import torch
    if os.environ.get("F_CUDNN_BENCH", "0") == "1":
        torch.backends.cudnn.benchmark = True
    dirs = {k: OUT / k for k in ("emb5", "seg5", "emb5x", "aux5", "logs", "pwall5")}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    import pandas as pd
    so = dict(pd.read_csv(SPLIT, usecols=["volume", "split"]).values)
    bad = [i for i in ids if so.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"
    big = set()
    bf = dirs["logs"] / f"big_{a.tag}.txt"
    if bf.exists():
        big = set(bf.read_text().split())
    done = lambda i: (dirs["emb5x"] / f"{i}.npz").exists()
    todo = [i for i in ids if not done(i) and i not in big]
    if a.limit:
        todo = todo[:a.limit]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"f_extract: {len(ids)} ids, {len(todo)} to do, tag {a.tag}, task {AX.TASK}, gpu {torch.cuda.get_device_name()}, "
        f"pwall {PWALL}, maxvox {MAXVOX:g}")
    enc = AX.Enc(a.step)
    vml = float(np.prod(AX.VS)) / 1000
    logf = dirs["logs"] / f"log_{a.tag}.csv"
    new = not logf.exists()
    fh = open(logf, "a", newline="")
    wr = csv.writer(fh)
    if new:
        wr.writerow(["id", "io_s", "wait_s", "gpu_s", "reg_s", "pool_s", "xpool_s", "save_s", "shape", "n_tiles", "peak_gib",
                     "lum_inlung_ml", "pwall_mb", "host", "finished"])
    host = os.uname().nodename
    t0, n_ok, failed = time.time(), 0, []
    ex = ThreadPoolExecutor(a.io_workers)
    import blosc2
    it = iter(todo)
    q = [(c, ex.submit(load, c)) for _, c in zip(range(a.io_workers + 1), it)]
    k = 0
    while q:
        if (OUT / "STOP").exists() or (OUT / f"STOP_{a.tag}").exists():
            say("STOP file -> stopping")
            break
        tw = time.time()
        cid, fut = q.pop(0)
        nxt = next(it, None)
        if nxt is not None:
            q.append((nxt, ex.submit(load, nxt)))
        k += 1
        try:
            _, S, io_s = fut.result()
            hu, lobe = S["hu"], S["lobe"]
            if float(np.prod(hu.shape)) > MAXVOX:
                with open(bf, "a") as fb:
                    fb.write(cid + "\n")
                say(f"{cid}: VS {hu.shape} > maxvox -> big list")
                continue
            wait_s = time.time() - tw
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            x = torch.from_numpy(hu).cuda().float().permute(2, 1, 0).contiguous()
            x = (x.clamp(enc.lo, enc.hi) - enc.mu) / enc.sd
            lob = torch.from_numpy(lobe).cuda().permute(2, 1, 0).contiguous()
            lg, co, pad_lo, ntile = enc(x)
            seg = lg.argmax(0).byte()
            seg_np = seg.permute(2, 1, 0).contiguous().cpu().numpy()
            pw_b = None
            if PWALL:
                pw = torch.empty(lg.shape[1:], dtype=torch.half, device="cuda")
                for z0 in range(0, lg.shape[1], 32):
                    pw[z0:z0 + 32] = torch.softmax(lg[:, z0:z0 + 32].float(), 0)[2].half()
                pw[pw < PW_THR] = 0
                pw_np = pw.permute(2, 1, 0).contiguous().cpu().numpy()
                del pw
                pw_b = pack(pw_np, shuffle=True)
                del pw_np
            del lg, x
            torch.cuda.synchronize()
            gpu_s = time.time() - t
            t = time.time()
            with torch.inference_mode():
                R = AX.regions(seg, lob)
                vol = {f"{nm}_ml": float((seg == j).sum().item()) * vml for j, nm in enumerate(["bg", "aw", "awwall", "art", "vein"]) if j}
                vol.update({f"{nm}_inlung_ml": float(R[r].sum().item()) * vml for nm, r in (("aw", "lum"), ("awwall", "wall"), ("art", "art"))})
                torch.cuda.synchronize()
                reg_s = time.time() - t
                t = time.time()
                out, cnt = pool_lean(R, lob, co, pad_lo)
                if a.check_pool:
                    o2, c2 = AX.pool(R, lob, co, pad_lo)
                    for kk in o2:
                        assert np.array_equal(o2[kk], out[kk], equal_nan=True), kk
                    for kk in c2:
                        assert np.array_equal(c2[kk], cnt[kk]), kk
                torch.cuda.synchronize()
                pool_s = time.time() - t
                t = time.time()
                xo, xc = pool_extra(R, seg, lob, co, pad_lo)
                torch.cuda.synchronize()
                xpool_s = time.time() - t
                if CHECK_X:
                    msg = []
                    for kk in list(xo):
                        if "_chk_" in kk:
                            r = kk.split("_chk_")[1].rsplit("_", 1)[0]
                            ref = out[kk.replace("chk_", "")].astype(np.float32)
                            d = np.nanmax(np.abs(xo.pop(kk).astype(np.float32) - ref)) / max(np.nanmax(np.abs(ref)), 1e-6)
                            msg.append(f"{kk.split('_chk_')[0]}_{r}_{kk.rsplit('_', 1)[1]}={d:.4f}")
                    for kk in [c for c in xc if "_chk_" in c]:
                        assert int(xc.pop(kk)) == int(cnt[kk.replace("chk_", "")]), kk
                    say(f"{cid} CHECK_X rel max|diff| vs pilot pooling: " + " ".join(msg))
            peak = torch.cuda.max_memory_allocated() / 2**30
            del co, R, seg, lob
            t = time.time()
            (dirs["seg5"] / f"{cid}.b2.tmp").write_bytes(pack(seg_np))
            os.replace(dirs["seg5"] / f"{cid}.b2.tmp", dirs["seg5"] / f"{cid}.b2")
            del seg_np
            pmb = 0.0
            if pw_b is not None:
                (dirs["pwall5"] / f"{cid}.b2.tmp").write_bytes(pw_b)
                os.replace(dirs["pwall5"] / f"{cid}.b2.tmp", dirs["pwall5"] / f"{cid}.b2")
                pmb = len(pw_b) / 2**20
                del pw_b
            meta = dict(S["meta"], gpu=torch.cuda.get_device_name(), host=host, task=str(AX.TASK), n_tiles=ntile,
                        time=f"{dt.datetime.now():%F %T}")
            tmp = dirs["aux5"] / f"{cid}.tmp.npz"
            np.savez_compressed(tmp, lobe=np.frombuffer(pack(lobe), np.uint8), lobe15=np.frombuffer(pack(S["lobe15"]), np.uint8),
                                dens5=json.dumps(S["dens5"]), sim=json.dumps(S["sim"]), meta=json.dumps(meta))
            os.replace(tmp, dirs["aux5"] / f"{cid}.npz")
            tmp = dirs["emb5"] / f"{cid}.tmp.npz"
            np.savez_compressed(tmp, **out, **cnt, vol_ml=json.dumps(vol), shape=np.array(hu.shape), input_mode="5mm")
            os.replace(tmp, dirs["emb5"] / f"{cid}.npz")
            tmp = dirs["emb5x"] / f"{cid}.tmp.npz"
            np.savez_compressed(tmp, **xo, **xc, input_mode="5mm")
            os.replace(tmp, dirs["emb5x"] / f"{cid}.npz")
            n_ok += 1
            wr.writerow([cid, f"{io_s:.2f}", f"{wait_s:.2f}", f"{gpu_s:.2f}", f"{reg_s:.2f}", f"{pool_s:.2f}", f"{xpool_s:.2f}",
                         f"{time.time() - t:.2f}", "x".join(map(str, hu.shape)), ntile, f"{peak:.1f}", f"{vol['aw_inlung_ml']:.2f}",
                         f"{pmb:.1f}", host, f"{dt.datetime.now():%F %T}"])
            fh.flush()
        except Exception as e:  # noqa: BLE001
            import traceback
            err = (repr(e) + traceback.format_exc()[-600:])[:1200]
            failed.append(cid)
            with open(dirs["logs"] / f"failed_{a.tag}.jsonl", "a") as ff:
                ff.write(json.dumps({"id": cid, "err": err, "host": host}) + "\n")
            say(f"FAILED {cid} {err[:300]}")
            co = R = seg = lob = lg = x = None
            torch.cuda.empty_cache()
        if k % 25 == 0 or k <= 3 or k == len(todo):
            r = (time.time() - t0) / max(k, 1)
            say(f"{k}/{len(todo)} ok {n_ok} fail {len(failed)}; {r:.2f} s/case overall; "
                f"ETA {dt.datetime.now() + dt.timedelta(seconds=r * (len(todo) - k)):%m-%d %H:%M}")
    ex.shutdown(cancel_futures=True)
    fh.close()
    s = dict(tag=a.tag, n=len(todo), ok=n_ok, failed=sorted(set(failed)), seconds=round(time.time() - t0),
             n_present=sum(done(i) for i in ids), n_ids=len(ids), finished=f"{dt.datetime.now():%F %T}")
    say(f"finished {s}")
    if not (OUT / "STOP").exists() and not (OUT / f"STOP_{a.tag}").exists():
        (dirs["logs"] / f"DONE_{a.tag}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
