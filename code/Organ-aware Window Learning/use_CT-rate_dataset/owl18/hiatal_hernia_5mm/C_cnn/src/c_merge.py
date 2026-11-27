#!/usr/bin/env python3
"""合併 CT-rate 與 Spark 兩段 crop → work/crops_{hu,lab}.npy、crops_meta.csv（依 split_traindev.csv 順序），並建 work/master.csv。
master：volume, split, fold, patient_id, age（split_traindev.csv）＋ y = labels_disease18.csv 的 hiatal_hernia（報告衍生）
       ＋ sizeg／typeg（舊 master.pkl 中純報告文字衍生的大小／型別分組；影像衍生欄位一律不取）。
usage: python c_merge.py --work DIR --parts DIR/crops_X_ct DIR2/... (prefix without _hu/_lab)  --split CSV --labels CSV --oldmaster CSV(text-only size/type columns exported from old master.pkl)
"""
import argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--parts", nargs="+", required=True)
ap.add_argument("--split", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--oldmaster", required=True)
ap.add_argument("--allow-missing", action="store_true", help="pilot only: ids without a crop part -> ok=False")
a = ap.parse_args()
sp = pd.read_csv(a.split)
assert set(sp.split) == {"train", "dev"}
ids = sp.volume.tolist(); pos = {c: i for i, c in enumerate(ids)}; N = len(ids)
H = np.lib.format.open_memmap(f"{a.work}/crops_hu.npy", "w+", np.int16, (N, 24, 72, 72))
L = np.lib.format.open_memmap(f"{a.work}/crops_lab.npy", "w+", np.uint8, (N, 24, 72, 72))
metas = []
for p in a.parts:                                  # p = "<dir>|<tag>"
    d, tag = p.split("|")
    m = pd.read_csv(f"{d}/crops_meta_{tag}.csv")
    h = np.load(f"{d}/crops_hu_{tag}.npy", mmap_mode="r"); l = np.load(f"{d}/crops_lab_{tag}.npy", mmap_mode="r")
    for r in m.itertuples():
        i = pos[r.volume]
        H[i] = h[r.row]; L[i] = l[r.row]
    m["part"] = tag; metas.append(m)
    print(tag, len(m), int(m.ok.sum()), flush=True)
H.flush(); L.flush()
md = pd.concat(metas).drop_duplicates("volume", keep="last").set_index("volume").reindex(ids)
if not a.allow_missing:
    assert md.part.notna().all(), "missing ids"
md["ok"] = md.ok.fillna(False).astype(bool)
md["row"] = md.row.fillna(-1)
md.drop(columns=["row"]).reset_index().to_csv(f"{a.work}/crops_meta.csv", index=False)
lab = pd.read_csv(a.labels, index_col="volume", usecols=["volume", "hiatal_hernia"]).reindex(ids)
om = pd.read_csv(a.oldmaster, index_col="volume")[["sizeg", "typeg", "dsize", "dtype"]].reindex(ids)
M = sp.set_index("volume")[["split", "fold", "patient_id", "age"]].copy()
M["y"] = lab.hiatal_hernia.values
for c in ["sizeg", "typeg", "dsize", "dtype"]:
    M[c] = om[c].values
M.reset_index().to_csv(f"{a.work}/master.csv", index=False)
print("master", M.shape, "pos train", int(M[M.split == "train"].y.sum()), "pos dev", int(M[M.split == "dev"].y.sum()),
      "ok", int(md.ok.sum()), "flags", md.flag.value_counts().to_dict())
