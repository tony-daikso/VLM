"""verify_paracardiac: extra paracardiac density features (CPU; reads owl18/ft_cache A + M3 only, 3 mm grid; no segmentation rerun).
TS 'total' has no separate lingula: LUL (label 10) includes it, so the lingula is approximated by
  (a) LUL voxels within 15 mm of the heart (label 51), (b) the inferior half of the LUL (z below the LUL median),
  (c) the inferior-anterior quarter of the LUL (z below median and y above median; y = anterior in RAS).
RML (label 13) near-heart (<=15 mm) density is computed the same way.
Output work/vp_feats.jsonl (resumable).  train/dev only (split.csv).  No labels read."""
import csv, json, os, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np

FT = Path("/media/daikso/Tony/CT-rate/owl18/ft_cache")
OUT = Path("/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img/verify_paracardiac/work/vp_feats.jsonl")
SPLIT = "/media/daikso/Tony/CT-rate/owl18/split.csv"
V3 = 27 / 1000.0


def rd(k, cid):
    import blosc2
    return blosc2.unpack_array2((FT / k / f"{cid}.b2").read_bytes())


def dens(A, m, pre):
    n = int(m.sum())
    if n < 20:
        return {f"{pre}_ml": n * V3, f"{pre}_f500": None, f"{pre}_f100": None, f"{pre}_mean": None}
    v = A[m]
    return {f"{pre}_ml": n * V3, f"{pre}_f500": float((v > -500).mean()), f"{pre}_f100": float((v > -100).mean()), f"{pre}_mean": float(v.mean())}


def one(cid):
    from scipy import ndimage
    try:
        A = rd("A", cid).astype(np.float32); M = rd("M3", cid)
        f = {"volume": cid}
        heart = M == 51
        if heart.any():
            dist = ndimage.distance_transform_edt(~heart) * 3.0
            near = dist <= 15.0
        else:
            near = np.zeros_like(heart)
        f["heart_found"] = int(heart.any())
        lul = M == 10; rml = M == 13
        f.update(dens(A, lul & near, "LUL_nh")); f.update(dens(A, rml & near, "RML_nh"))
        if lul.sum() > 50:
            z, y, x = np.nonzero(lul)
            zm, ym = np.median(z), np.median(y)
            low = np.zeros_like(lul); low[z[z < zm], y[z < zm], x[z < zm]] = True
            la = (z < zm) & (y > ym)
            lowant = np.zeros_like(lul); lowant[z[la], y[la], x[la]] = True
            f.update(dens(A, low, "LUL_low")); f.update(dens(A, lowant, "LUL_lowant"))
        return json.dumps(f)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"volume": cid, "error": repr(e)[:300]})


def init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.nice(10)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sp = {r["volume"]: r["split"] for r in csv.DictReader(open(SPLIT))}
    ids = sorted(p.stem for p in (FT / "meta").glob("*.json"))
    ids = [i for i in ids if sp.get(i) in ("train", "dev")]
    done = set()
    if OUT.exists():
        for l in open(OUT):
            try:
                done.add(json.loads(l)["volume"])
            except Exception:
                pass
    todo = [i for i in ids if i not in done]
    print(time.strftime("%F %T"), len(ids), "ids", len(todo), "todo", flush=True)
    t0 = time.time(); n = 0
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6, initializer=init) as pool, open(OUT, "a") as fh:
        for r in pool.imap_unordered(one, todo, chunksize=8):
            fh.write(r + "\n"); n += 1
            if n % 2000 == 0:
                fh.flush(); el = time.time() - t0
                print(time.strftime("%F %T"), n, f"{el / n:.3f} s/case ETA {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
    print(time.strftime("%F %T"), "finished", n, flush=True)


if __name__ == "__main__":
    main()
