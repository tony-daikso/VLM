"""C 組：D117-ft 5 mm emb5x（中央/周邊、左右、肺葉 pooling；d117_5mm_full/out/emb5x）平行讀取 → work/E_d117x.npy（float16）。
只讀 Tony 磁碟（sda）上的特徵檔，不讀影像。每檔檢查 input_mode == 5mm。"""
import os, sys, time, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_common import *

DIR = O + "/d117_5mm_full/out/emb5x"
M = pd.read_pickle(W + "/master.pkl"); vols = M.index.values
z = np.load(f"{DIR}/{vols[0]}.npz")
KEYS = [k for k in z.files if k.split("_")[0] in ("g", "l", "s") and z[k].dtype.kind == "f"]
DIM = sum(z[k].size for k in KEYS)


def one(i):
    v = vols[i]; p = f"{DIR}/{v}.npz"
    if not os.path.exists(p):
        return i, None, "missing"
    z = np.load(p)
    mode = str(z["input_mode"]) if "input_mode" in z.files else "?"
    return i, np.concatenate([z[k].astype(np.float16).ravel() for k in KEYS]), mode


if __name__ == "__main__":
    install_guard()
    t0 = time.time()
    X = np.lib.format.open_memmap(W + "/E_d117x.npy.tmp", mode="w+", dtype=np.float16, shape=(len(vols), DIM))
    X[:] = np.nan
    modes = {}
    with Pool(int(os.environ.get("NW", 6))) as pool:
        for c, (i, x, m) in enumerate(pool.imap_unordered(one, range(len(vols)), chunksize=16)):
            if x is not None:
                X[i] = x
            modes[m] = modes.get(m, 0) + 1
            if c % 2000 == 0:
                print(c, round(time.time() - t0), modes, flush=True)
    X.flush(); del X
    os.replace(W + "/E_d117x.npy.tmp", W + "/E_d117x.npy")
    json.dump({"dim": DIM, "n_keys": len(KEYS), "modes": modes, "sec": round(time.time() - t0)}, open(W + "/build_x_summary.json", "w"))
    print("DONE", modes, time.time() - t0, flush=True)
