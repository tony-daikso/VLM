"""pbt_wall5 measure: explicit airway-wall measurement (wallmeas.measure_case, UNCHANGED copy of pbt_wall/measure/src/wallmeas.py,
md5 767c20b7ae86316a02fb70ba5d9a314a) on the SIMULATED 5 mm input of airway_emb_5mm (CPU only, nice 10, OMP 2).

Only the I/O differs from pbt_wall/measure/src/run_pilot.py:
  hu   = airway_emb_5mm/stage5/<id>.npz "hu"  (det5mm thick_slab 5 mm boxcar along z on the native canonical crop, then
         torch trilinear align_corners=True to VS 0.703125 x 0.703125 x 1.0; canonical RAS axes, axis 2 = superior)
  seg  = airway_emb_5mm/seg5/<id>.b2          (Dataset117 1 lumen / 2 wall / 3 artery / 4 vein, predicted ON the 5 mm-sim image, same VS grid)
  lobe = stage5 "lobe" (1..5 on VS)
  affine = diag(VS) (all three arrays share the VS grid; wallmeas works in world mm, only spacings matter.  The exact spacing
         after align_corners=True resampling is (n_native-1)*z/(n_vs-1), within ~0.3 % of VS -> ignored).
Caps identical to the thin 3,567 run (run_3567: PW_MAX_SECTIONS=2500, PW_MAX_ARTERY=250).
Variants (QC decomposition on ids_qc50 only; all read-only inputs):
  5mm      stage5    + seg5      -> work/feat/            (main)
  thinvs   stagethin + seg_thin  -> work/feat_thinvs/     (thin image on the same VS grid: isolates the VS-resampling effect vs native)
  img5     stage5    + seg_thin  -> work/feat_img5/       (5 mm image, thin segmentation: image effect only)
  seg5     stagethin + seg5      -> work/feat_seg5/       (thin image, 5 mm segmentation: segmentation effect only)
Reads on the HDD (/media/daikso/...) are done under owl18/hdd.lock (fcntl.flock).  airway_emb_5mm is read-only.
Output per case: <out>/work/feat[_v]/<id>.json {"volume","status":"ok","feat":{...},"meta","tm","variant"} (compare.py format),
                 <out>/work/xs[_v]/<id>.parquet cross-section table; logs/<log>.csv.
usage: python run5.py --root <airway_emb_5mm> --out <measure dir> --ids <list> [--variant 5mm] [--workers 5] [--loop] [--lock PATH|'']"""
import argparse, fcntl, json, os, sys, time, traceback
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wallmeas as W

VS = (0.703125, 0.703125, 1.0)
VAR = {"5mm": ("stage5", "seg5", ""), "thinvs": ("stagethin", "seg_thin", "_thinvs"),
       "img5": ("stage5", "seg_thin", "_img5"), "seg5": ("stagethin", "seg5", "_seg5")}
MAXS = int(os.environ.get("PW_MAX_SECTIONS", "2500"))
MAXA = int(os.environ.get("PW_MAX_ARTERY", "250"))
G = {}


def _read(paths):
    lk = G["lock"]
    t = time.time()
    if lk and any(p.startswith("/media/") for p in paths):
        with open(lk, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                w = time.time() - t; t = time.time()
                b = [open(p, "rb").read() for p in paths]
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    else:
        w = 0.0
        b = [open(p, "rb").read() for p in paths]
    return b, w, time.time() - t


def one(v):
    import io, blosc2
    assert not v.startswith("test") and not v.startswith("valid")
    root, out, var = G["root"], G["out"], G["var"]
    sd, gd, suf = VAR[var]
    t0 = time.time(); tm = {}
    if os.path.exists(f"{out}/work/feat{suf}/{v}.json") or any(os.path.exists(f"{d}/{v}.json") for d in G["skip_dirs"]):
        return dict(volume=v, status="skip")
    try:
        (bs, bg), tm["lock_wait_s"], tm["read_s"] = _read([f"{root}/{sd}/{v}.npz", f"{root}/{gd}/{v}.b2"])
        t = time.time()
        with np.load(io.BytesIO(bs)) as z:
            hu = blosc2.unpack_array2(z["hu"].tobytes())
            lobe = blosc2.unpack_array2(z["lobe"].tobytes())
            sim = json.loads(str(z["sim"]))
            zn = [float(x) for x in z["zooms_native"]]
        del bs
        seg = blosc2.unpack_array2(bg); del bg
        if sd == "stage5":
            assert sim.get("T_mm") == 5.0, sim
        assert seg.shape == hu.shape == lobe.shape, (seg.shape, hu.shape, lobe.shape)
        tm["load_s"] = time.time() - t
        A = np.diag(list(VS) + [1.0])
        hu_g = W.Grid(np.ascontiguousarray(hu.astype(np.int16)), A)
        seg_g = W.Grid(np.ascontiguousarray(seg.astype(np.uint8)), A)
        lobe_g = W.Grid(np.ascontiguousarray(lobe.astype(np.uint8)), A)
        xs, br, meta, tmm = W.measure_case(hu_g, seg_g, lobe_g, max_sections=MAXS, max_artery=MAXA)
        tm.update(tmm)
        X = pd.DataFrame({k: v_ for k, v_ in xs.items() if np.ndim(v_) == 1})
        X.to_parquet(f"{out}/work/xs{suf}/{v}.parquet", index=False)
        f = W.case_features(xs, meta)
        tm["case_s"] = time.time() - t0
        o = dict(volume=v, status="ok", variant=var, feat=f, meta=meta, tm=tm, shape=list(hu.shape), zooms=list(VS),
                 zooms_native=zn, sim=sim, caps=dict(max_sections=MAXS, max_artery=MAXA))
        p = f"{out}/work/feat{suf}/{v}.json"
        json.dump(o, open(p + ".tmp", "w"), default=float)
        os.replace(p + ".tmp", p)
        if G["delete_input"]:          # staged copies only (never used on airway_emb_5mm itself)
            assert "/airway_emb_5mm" not in root
            for q in (f"{root}/{sd}/{v}.npz", f"{root}/{gd}/{v}.b2"):
                os.remove(q)
        return dict(volume=v, status="ok", n_xs=f.get("n_xs"), **{k: round(x, 2) for k, x in tm.items()})
    except Exception as e:
        return dict(volume=v, status="fail", err=repr(e)[:300], tb=traceback.format_exc()[-600:], case_s=time.time() - t0)


def init(root, out, var, lock, skip_dirs=(), delete_input=False):
    os.nice(10)
    G.update(root=root, out=out, var=var, lock=lock, skip_dirs=list(skip_dirs), delete_input=delete_input)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ids", required=True)
    ap.add_argument("--variant", default="5mm", choices=list(VAR)); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--loop", action="store_true", help="poll for new seg files until --loop-hours elapse or all done")
    ap.add_argument("--loop-hours", type=float, default=12.0); ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--lock", default="/media/daikso/Tony/CT-rate/owl18/hdd.lock"); ap.add_argument("--log", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-dirs", default="", help="comma list of extra feat dirs: skip ids already measured there")
    ap.add_argument("--delete-input", action="store_true", help="delete the STAGED npz/b2 after a successful case")
    a = ap.parse_args()
    assert a.workers <= 6
    sd, gd, suf = VAR[a.variant]
    os.makedirs(f"{a.out}/work/xs{suf}", exist_ok=True); os.makedirs(f"{a.out}/work/feat{suf}", exist_ok=True)
    os.makedirs(f"{a.out}/logs", exist_ok=True)
    ids = [l.strip() for l in open(a.ids) if l.strip() and not l.startswith("#")]
    assert not any(i.startswith(("test", "valid")) for i in ids)
    import multiprocessing as mp
    logp = f"{a.out}/logs/{a.log or 'run5_' + a.variant}.csv"
    pool = mp.get_context("fork").Pool(a.workers, initializer=init, initargs=(a.root, a.out, a.variant, a.lock or None,
                                                                 [d for d in a.skip_dirs.split(",") if d], a.delete_input),
                                       maxtasksperchild=8)
    fails, t_start = set(), time.time()
    fd = f"{a.out}/work/feat{suf}"
    while True:
        done = {f[:-5] for f in os.listdir(fd) if f.endswith(".json")}
        todo = [i for i in ids if i not in done and i not in fails and os.path.exists(f"{a.root}/{sd}/{i}.npz")
                and os.path.exists(f"{a.root}/{gd}/{i}.b2")]
        todo = [i for i in todo if time.time() - os.path.getmtime(f"{a.root}/{gd}/{i}.b2") > 30]
        if a.limit:
            todo = todo[:a.limit]
        for r in pool.imap_unordered(one, todo):
            print(json.dumps(r, default=str)[:400], flush=True)
            if r["status"] == "skip":
                continue
            if r["status"] != "ok":
                fails.add(r["volume"])
            pd.DataFrame([{k: v for k, v in r.items() if k != "tb"}]).to_csv(logp, mode="a", header=not os.path.exists(logp), index=False)
        done = {f[:-5] for f in os.listdir(fd) if f.endswith(".json")}
        left = [i for i in ids if i not in done and i not in fails]
        if not a.loop or not left or a.limit or time.time() - t_start > a.loop_hours * 3600:
            break
        time.sleep(a.poll)
    pool.close(); pool.join()
    print("done", len(done), "fail", len(fails), "left", len(left), flush=True)
