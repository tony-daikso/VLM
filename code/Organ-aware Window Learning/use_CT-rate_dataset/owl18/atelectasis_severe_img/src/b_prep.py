"""Step B prep (CT-rate CPU): whole-lung 3 mm volumes for the 3D model.
Reads owl18/ft_cache C (1.5 mm lung crop, int16 HU) + MC (lobe labels 1..5), train/dev only (split.csv; test_locked refused).
  HU : 2x2x2 average pool -> 3 mm, clip [-1024, 276] -> uint8 (5.1 HU per level)
  lobe: 2x2x2 nearest -> uint8 0..5
  fixed grid Z,Y,X = 112, 88, 120 (3 mm): crop centred, padded with air (HU -1024 -> 0) / lobe 0.
Output work/b3d/{hu,lobe}.u8 raw memmaps [N, Z, Y, X] + index.csv (row, volume, split, fold, crop info).  No labels read.
Resumable through work/b3d/done/<row>.ok markers.  usage: python b_prep.py [--workers 4]
"""
import argparse, csv, os, time, multiprocessing as mp
from pathlib import Path
import numpy as np

FT = Path("/media/daikso/Tony/CT-rate/owl18/ft_cache")
OUT = Path("/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img/work/b3d")
SPLIT = "/media/daikso/Tony/CT-rate/owl18/split.csv"
G = (112, 88, 120)
_G = {}


def rd(k, cid):
    import blosc2
    return blosc2.unpack_array2((FT / k / f"{cid}.b2").read_bytes())


def init(n):
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        os.nice(12)
    except Exception:
        pass
    _G["hu"] = np.memmap(OUT / "hu.u8", dtype=np.uint8, mode="r+", shape=(n,) + G)
    _G["lb"] = np.memmap(OUT / "lobe.u8", dtype=np.uint8, mode="r+", shape=(n,) + G)


def place(a, fill):
    out = np.full(G, fill, a.dtype)
    src, dst = [], []
    for d in range(3):
        n, g = a.shape[d], G[d]
        if n >= g:
            s0 = (n - g) // 2; src.append(slice(s0, s0 + g)); dst.append(slice(0, g))
        else:
            d0 = (g - n) // 2; src.append(slice(0, n)); dst.append(slice(d0, d0 + n))
    out[tuple(dst)] = a[tuple(src)]
    return out, [a.shape[d] - G[d] for d in range(3)]


def one(job):
    row, cid = job
    try:
        C = rd("C", cid).astype(np.float32); MC = rd("MC", cid)
        sh = [s - s % 2 for s in C.shape]
        C = C[:sh[0], :sh[1], :sh[2]]
        H = C.reshape(sh[0] // 2, 2, sh[1] // 2, 2, sh[2] // 2, 2).mean((1, 3, 5))
        L = MC[:sh[0]:2, :sh[1]:2, :sh[2]:2]
        H = np.clip(np.round((np.clip(H, -1024, 276) + 1024) / 1300 * 255), 0, 255).astype(np.uint8)
        H, over = place(H, 0); L, _ = place(L.astype(np.uint8), 0)
        _G["hu"][row] = H; _G["lb"][row] = L
        lost = int((MC > 0).sum() / 8 - (L > 0).sum())
        (OUT / "done" / f"{row}.ok").write_text(f"{cid},{over[0]},{over[1]},{over[2]},{lost}")
        return row, None
    except Exception as e:  # noqa: BLE001
        return row, repr(e)[:300]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    (OUT / "done").mkdir(parents=True, exist_ok=True)
    sp = {r["volume"]: r for r in csv.DictReader(open(SPLIT))}
    ids = sorted(p.stem for p in (FT / "meta").glob("*.json"))
    ids = [i for i in ids if sp.get(i, {}).get("split") in ("train", "dev")]
    n = len(ids)
    if not (OUT / "index.csv").exists():
        with open(OUT / "index.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["row", "volume", "split", "fold", "patient_id"])
            for r, i in enumerate(ids):
                w.writerow([r, i, sp[i]["split"], sp[i]["fold"], sp[i]["patient_id"]])
        for k in ("hu", "lobe"):
            np.memmap(OUT / f"{k}.u8", dtype=np.uint8, mode="w+", shape=(n,) + G).flush()
    todo = [(r, i) for r, i in enumerate(ids) if not (OUT / "done" / f"{r}.ok").exists()]
    print(time.strftime("%F %T"), f"N={n} todo={len(todo)} grid={G}", flush=True)
    t0 = time.time(); k = 0
    with mp.get_context("fork").Pool(a.workers, initializer=init, initargs=(n,), maxtasksperchild=1000) as pool:
        for row, err in pool.imap_unordered(one, todo, chunksize=8):
            k += 1
            if err:
                print("FAILED", row, ids[row], err, flush=True)
            if k % 1000 == 0:
                el = time.time() - t0
                print(time.strftime("%F %T"), f"{k}/{len(todo)} {el / k:.2f} s/case ETA {(len(todo) - k) * el / k / 60:.0f} min", flush=True)
    print(time.strftime("%F %T"), "finished", k, flush=True)


if __name__ == "__main__":
    main()
