"""步驟 1b（可選，低優先）：由 eq5 直方圖（emphysema_5mm/B_quant/work/hist，vol5 影像＋5 mm TS mask）衍生 HU 帶比例 → work/F_hist.pkl。
14 區域（whole/upper/middle/lower/shell/core/5 肺葉/s_*），直方圖 [-1100,-500) 1 HU bin＋under＋over（≥ -500）：
各區域 [-950,-800)、[-800,-700)、[-700,-600)、[-600,-500)、≥-500、低段毛玻璃帶 [-800,-500) 比例；肺葉 max／min／range／超過 5%、15% 的肺葉數。
HDD 被其他工作佔用：每 100 檔一批、在 owl18/hdd.lock 下讀 bytes、依 inode 排序減少尋軌；以 ionice idle 執行；可續跑（work/hist_cache/）。無標籤。"""
import os, sys, io, fcntl, time, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bf_common import *

install_guard()
M = pd.read_pickle(W + "/master.pkl")
vols = M.index.values
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
BN = ["f950_800", "f800_700", "f700_600", "f600_500", "fge500", "fggo800_500"]
CD = W + "/hist_cache"; os.makedirs(CD, exist_ok=True)
t0 = time.time()
order = sorted(vols, key=lambda v: os.stat(f"{HIST}/{v}.npz").st_ino)
CH = 100
REG = None
for i in range(0, len(order), CH):
    cf = f"{CD}/c{i:05d}.pkl"
    if os.path.exists(cf):
        continue
    chunk = order[i:i + CH]; raw = {}
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for v in chunk:
            with open(f"{HIST}/{v}.npz", "rb") as fh:
                raw[v] = fh.read()
        fcntl.flock(lk, fcntl.LOCK_UN)
    res = {}
    for v, b in raw.items():
        d = np.load(io.BytesIO(b))
        assert int(d["h0"]) == -1100 and int(d["h1"]) == -500
        h = d["hist"].astype(np.float64); assert h.shape == (14, 602)
        tot = h.sum(1)
        bd = lambda a, c: h[:, 1 + a + 1100: 1 + c + 1100].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            res[v] = (np.stack([bd(-950, -800), bd(-800, -700), bd(-700, -600), bd(-600, -500), h[:, -1], bd(-800, -500)], 1) / tot[:, None],
                      [str(r) for r in d["regions"]])
    pickle.dump(res, open(cf + ".tmp", "wb")); os.replace(cf + ".tmp", cf)
    print("chunk", i + len(chunk), round(time.time() - t0), flush=True)

res = {}
for f in sorted(os.listdir(CD)):
    if f.endswith(".pkl"):
        res.update(pickle.load(open(f"{CD}/{f}", "rb")))
assert set(res) == set(vols), (len(res), len(vols))
REG = next(iter(res.values()))[1]
rows = np.stack([res[v][0] for v in vols]).astype(np.float32)
X = pd.DataFrame(index=vols)
for r, rn in enumerate(REG):
    for b, bn in enumerate(BN):
        X[f"h_{rn}_{bn}"] = rows[:, r, b]
li = [REG.index(l) for l in LOB]
for b, bn in enumerate(BN[1:], 1):
    A = rows[:, li, b]
    X[f"h_lobeMax_{bn}"] = np.nanmax(A, 1); X[f"h_lobeMin_{bn}"] = np.nanmin(A, 1)
    X[f"h_lobeRange_{bn}"] = X[f"h_lobeMax_{bn}"] - X[f"h_lobeMin_{bn}"]
    X[f"h_lobeN05_{bn}"] = (A > 0.05).sum(1); X[f"h_lobeN15_{bn}"] = (A > 0.15).sum(1)
for bn, sh in (("fge500", "fge500"), ("fggo800_500", "fggo")):
    X[f"h_UmL_{sh}"] = X[f"h_upper_{bn}"] - X[f"h_lower_{bn}"]
    X[f"h_SmC_{sh}"] = X[f"h_shell_{bn}"] - X[f"h_core_{bn}"]
X = X.replace([np.inf, -np.inf], np.nan).astype(np.float32)
X.to_pickle(W + "/F_hist.pkl")
print("DONE F_hist", X.shape, round(time.time() - t0), flush=True)
