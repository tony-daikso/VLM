"""步驟 1：由既有純 5 mm 產物衍生「浸潤 HU 帶」特徵 F_band（不讀影像，只讀已對齊特徵表；(a) 直方圖部分另見 bf_hist.py → F_hist）。
來源（全部 vol5 影像＋5 mm TS mask，血統見 report）：
  (a) emphysema_5mm/B_quant/work/hist/<id>.npz：14 區域（whole/upper/middle/lower/shell/core/5 肺葉/s_*）HU 直方圖
      [-1100,-500) 1 HU bin＋under＋over（≥ -500）。→ 各區域 [-950,-800)、[-800,-700)、[-700,-600)、[-600,-500)、≥-500 比例，
      低段毛玻璃帶 [-800,-500)，及肺葉間 max／range／加權和。
  (b) mosaic C F_lobe5（redo5mm lobe5_feats）：各肺葉 >-500、>-100、solid(>-300 開運算) → [-500,-100) 帶比例、實質化 >-100，肺葉 max／range／總 ml。
  (c) mosaic C F_d117q（d117_5mm_full quant5）：各肺葉／區域 haa [-600,-250]、dense250 (>-249) → 肺葉 max／range。
HDD 讀取在 owl18/hdd.lock（fcntl.flock）下分批進行。無標籤。"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bf_common import *

install_guard()
os.makedirs(W, exist_ok=True)
M, _ = load_master()
vols = M.index.values
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
out = W + "/F_band.pkl"
t0 = time.time()

X = pd.DataFrame(index=vols)
# ---- (b) lobe5 bands
L5 = pd.read_pickle(MC + "/F_lobe5.pkl").reindex(vols)
mid = np.stack([(L5[f"{l}_f500"] - L5[f"{l}_f100"]).values for l in LOB], 1)
c100 = np.stack([L5[f"{l}_f100"].values for l in LOB], 1)
fs = np.stack([L5[f"{l}_fsolid"].values for l in LOB], 1)
vol = np.stack([L5[f"{l}_vol"].values for l in LOB], 1)
for nm, A in (("mid500_100", mid), ("f100", c100), ("fsolid", fs)):
    for k, l in enumerate(LOB):
        X[f"l5_{l}_{nm}"] = A[:, k]
    X[f"l5_lobeMax_{nm}"] = np.nanmax(A, 1); X[f"l5_lobeRange_{nm}"] = np.nanmax(A, 1) - np.nanmin(A, 1)
    X[f"l5_wsum_{nm}"] = np.nansum(A * vol, 1) / np.nansum(vol, 1)
    X[f"l5_ml_{nm}"] = np.nansum(A * vol, 1)
X["l5_solidcc_max"] = np.nanmax(np.stack([L5[f"{l}_solidcc"].values for l in LOB], 1), 1)
X["l5_postf500_max"] = np.nanmax(np.stack([L5[f"{l}_postf500"].values for l in LOB], 1), 1)

# ---- (c) d117 quant5 haa / dense250
Q = pd.read_pickle(MC + "/F_d117q.pkl").reindex(vols)
for st in ("haa", "dense250"):
    A = np.stack([Q[f"d_{l}_{st}"].values for l in LOB], 1)
    X[f"q_lobeMax_{st}"] = np.nanmax(A, 1); X[f"q_lobeRange_{st}"] = np.nanmax(A, 1) - np.nanmin(A, 1)
    Z = np.stack([Q[f"d_{z}_{st}"].values for z in ("zlow", "zmid", "zup", "L_zlow", "L_zmid", "L_zup", "R_zlow", "R_zmid", "R_zup")], 1)
    X[f"q_zoneMax_{st}"] = np.nanmax(Z, 1); X[f"q_zoneRange_{st}"] = np.nanmax(Z, 1) - np.nanmin(Z, 1)
    X[f"q_lung_{st}"] = Q[f"d_lung_{st}"].values
X = X.replace([np.inf, -np.inf], np.nan).astype(np.float32)
X.to_pickle(out)
print("DONE F_band", X.shape, "nan-rows", int(X.isna().all(1).sum()), round(time.time() - t0), flush=True)
