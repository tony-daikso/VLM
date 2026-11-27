"""5 mm redo, atelectasis step A features on the SIMULATED 5 mm image (CPU only; reads owl18/ft_cache, no CTDATA, no hdd.lock).

5 mm simulation = the project-wide method (det5mm / nodule_enc `ne_stage2_copy.thick_slab`, identical code imported):
  z only, in-plane untouched: linear upsample in z to 0.5 mm -> contiguous 5 mm boxcar slabs (spacing = thickness = 5 mm)
  -> back to the source z spacing (scipy zoom order 1, grid_mode) on the source grid.
  C  (1.5 mm iso lung crop)  -> thick_slab(C, 1.5, 5.0)  -> per-lobe statistics (lobe_feats.lobe_stats, unchanged)
  A  (3 mm full chest)       -> thick_slab(A, 3.0, 5.0)  -> chest statistics   (lobe_feats.chest_stats, unchanged)
Masks: the existing TotalSegmentator masks (MC / M3, from the thin images) are reused on the same grids - same precedent as
det5mm, nodule_enc (--thick 5) and fibrosis_mil (lobe labels from the native slice).
Output: owl18/redo5mm/atelectasis/work/lobe_feats_5mm.jsonl (resumable).  train/dev only.  No labels read."""
import csv, json, os, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/det5mm/src")
import lobe_feats as LF  # noqa: E402
from ne_stage2_copy import thick_slab  # noqa: E402

OUT = Path("/media/daikso/Tony/CT-rate/owl18/redo5mm/atelectasis/work/lobe_feats_5mm.jsonl")
SPLIT = "/media/daikso/Tony/CT-rate/owl18/split.csv"


def one(cid):
    try:
        t = time.time()
        C = LF.rd("C", cid); MC = LF.rd("MC", cid)
        C5, _ = thick_slab(C, 1.5, 5.0)
        f = {"volume": cid}
        f.update(LF.lobe_stats(C5.astype(np.int16), MC)); del C, C5, MC
        A = LF.rd("A", cid); M3 = LF.rd("M3", cid)
        A5, _ = thick_slab(A, 3.0, 5.0)
        f.update(LF.chest_stats(A5.astype(np.int16), M3))
        f["sec"] = round(time.time() - t, 2)
        return json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in f.items()})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"volume": cid, "error": repr(e)[:300]})


def init():
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    os.nice(10)


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out = OUT if not lim else OUT.with_name("lobe_feats_5mm_test.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    sp = {r["volume"]: r["split"] for r in csv.DictReader(open(SPLIT))}
    ids = sorted(p.stem for p in (LF.FT / "meta").glob("*.json"))
    ids = [i for i in ids if sp.get(i) in ("train", "dev")]
    done = set()
    if out.exists():
        for l in open(out):
            try:
                done.add(json.loads(l)["volume"])
            except Exception:
                pass
    todo = [i for i in ids if i not in done]
    if lim:
        todo = todo[:lim]
    print(time.strftime("%F %T"), len(ids), "ids", len(todo), "todo", flush=True)
    t0 = time.time(); n = 0
    with mp.get_context("fork").Pool(nw, initializer=init, maxtasksperchild=500) as pool, open(out, "a") as fh:
        for r in pool.imap_unordered(one, todo, chunksize=4):
            fh.write(r + "\n"); n += 1
            if n % 1000 == 0:
                fh.flush(); el = time.time() - t0
                print(time.strftime("%F %T"), n, f"{el / n:.2f} s/case ETA {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
    print(time.strftime("%F %T"), "finished", n, flush=True)


if __name__ == "__main__":
    main()
