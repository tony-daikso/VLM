"""Run wallmeas.measure_case on every pilot case whose lv117 mask exists (CPU only; nice 10, OMP 2).
Raw CT read under the shared HDD flock (owl18/hdd.lock). Outputs:
  work/xs/<vol>.parquet   cross-section table
  work/feat/<vol>.json    case features + meta + timings
  logs/run_pilot.csv      one row per case (status, timings)
Re-runnable: skips cases with work/feat/<vol>.json.  --loop: keep polling for new masks until all pilot cases are done.
usage: python run_pilot.py [--workers 3] [--loop] [--limit N]"""
import argparse, fcntl, gzip, json, os, sys, time, traceback
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wallmeas as W

PW = "/media/daikso/Tony/CT-rate/owl18/pbt_wall"
ME = PW + "/measure"
MASK = PW + "/masks/lv117"
LOBE = "/media/daikso/Tony/CT-rate/owl18/masks"
LOCK = "/media/daikso/Tony/CT-rate/owl18/hdd.lock"
CT = "/media/daikso/CTDATA/CT-RATE/dataset"
MAXS = int(os.environ.get("PW_MAX_SECTIONS", "6000"))   # pilot: 6000 / 0 (no cap)
MAXA = int(os.environ.get("PW_MAX_ARTERY", "0"))


def ct_path(v):
    sp, n, s, _ = v.split("_")
    return f"{CT}/{'train_fixed' if sp == 'train' else 'valid_fixed'}/{sp}_{n}/{sp}_{n}_{s}/{v}.nii.gz"


def one(v):
    import nibabel as nib
    assert not v.startswith("test")
    t0 = time.time(); tm = {}
    try:
        t = time.time()
        with open(LOCK, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                tm["lock_wait_s"] = time.time() - t; t = time.time()
                raw = open(ct_path(v), "rb").read()
                tm["read_s"] = time.time() - t
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
        t = time.time()
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw)); del raw
        hu = np.asarray(img.dataobj, dtype=np.int16)
        seg = nib.load(f"{MASK}/{v}.nii.gz")
        sd = np.asarray(seg.dataobj, dtype=np.uint8)
        lobe_g = None
        if os.path.exists(f"{LOBE}/{v}.nii.gz"):
            lo = nib.load(f"{LOBE}/{v}.nii.gz")
            ld = np.asarray(lo.dataobj, dtype=np.uint8)
            ld = np.where((ld >= 10) & (ld <= 14), ld, 0).astype(np.uint8)
            lobe_g = W.Grid(ld, lo.affine)
        tm["load_s"] = time.time() - t
        hu_g = W.Grid(hu, img.affine); seg_g = W.Grid(sd, seg.affine)
        xs, br, meta, tmm = W.measure_case(hu_g, seg_g, lobe_g, max_sections=MAXS, max_artery=MAXA)
        tm.update(tmm)
        X = pd.DataFrame({k: v_ for k, v_ in xs.items() if np.ndim(v_) == 1})
        X.to_parquet(f"{ME}/work/xs/{v}.parquet", index=False)
        f = W.case_features(xs, meta)
        tm["case_s"] = time.time() - t0
        o = dict(volume=v, status="ok", feat=f, meta=meta, tm=tm, shape=list(hu.shape),
                 zooms=[float(z) for z in img.header.get_zooms()[:3]])
        json.dump(o, open(f"{ME}/work/feat/{v}.json", "w"), default=float)
        return dict(volume=v, status="ok", n_xs=f.get("n_xs"), **{k: round(x, 2) for k, x in tm.items()})
    except Exception as e:
        return dict(volume=v, status="fail", err=repr(e)[:300], tb=traceback.format_exc()[-600:], case_s=time.time() - t0)


def init():
    os.nice(10)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--loop", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default=PW + "/pilot_cases.txt", help="id list (e.g. owl18/airway_emb_pilot/lists/ids_pilot.txt)")
    ap.add_argument("--log", default="run_pilot")
    a = ap.parse_args()
    os.makedirs(f"{ME}/work/xs", exist_ok=True); os.makedirs(f"{ME}/work/feat", exist_ok=True)
    ids = [l.strip() for l in open(a.ids) if l.strip() and not l.startswith("#")]
    assert not any(i.startswith("test") for i in ids)
    import multiprocessing as mp
    logp = f"{ME}/logs/{a.log}.csv"
    pool = mp.Pool(a.workers, initializer=init, maxtasksperchild=4)
    fails = set()
    while True:
        done = {f[:-5] for f in os.listdir(f"{ME}/work/feat")}
        todo = [i for i in ids if i not in done and i not in fails and os.path.exists(f"{MASK}/{i}.nii.gz")]
        if a.limit:
            todo = todo[:max(0, a.limit - len(done))]
        if todo:
            # masks are written atomically? wait 20 s after last modification to be safe
            todo = [i for i in todo if time.time() - os.path.getmtime(f"{MASK}/{i}.nii.gz") > 20]
        for r in pool.imap_unordered(one, todo):
            print(json.dumps(r, default=str)[:400], flush=True)
            if r["status"] != "ok":
                fails.add(r["volume"])
            pd.DataFrame([{k: v for k, v in r.items() if k != "tb"}]).to_csv(logp, mode="a", header=not os.path.exists(logp), index=False)
        done = {f[:-5] for f in os.listdir(f"{ME}/work/feat")}
        left = [i for i in ids if i not in done and i not in fails]
        if not a.loop or not left or (a.limit and len(done) >= a.limit):
            break
        time.sleep(60)
    pool.close(); pool.join()
    print("done", len(done), "fail", len(fails), flush=True)
