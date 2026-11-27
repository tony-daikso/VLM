#!/usr/bin/env python3
"""I_mil：合併兩台 host 的 bag meta（陣列不合併，每 host 一份 npy），依 split_traindev.csv 順序輸出 bags_meta.csv＋統計。
bags_meta.csv 每列 = 一例：part（ct|spark）＋ row（該 host 的 bags_<part>.npy / coords_<part>.npy 列號）＋ y／split／fold／sizeg／typeg（取自 C_cnn master.csv，不改標籤）＋ 覆蓋率／旗標。
usage: python i_a_merge.py --parts DIR|ct DIR|spark --split CSV --master CSV --out DIR
"""
import argparse
import numpy as np, pandas as pd
from i_a_bags import COORD_COLS, K

ap = argparse.ArgumentParser()
ap.add_argument("--parts", nargs="+", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--master", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
sp = pd.read_csv(a.split); assert set(sp.split) == {"train", "dev"}
ids = sp.volume.tolist()
ms = []
for p in a.parts:
    d, tag = p.split("|")
    m = pd.read_csv(f"{d}/bags_meta_{tag}.csv"); m["part"] = tag
    C = np.load(f"{d}/coords_{tag}.npy", mmap_mode="r"); X = np.load(f"{d}/bags_{tag}.npy", mmap_mode="r")
    assert C.shape[0] == X.shape[0] == len(m), (tag, C.shape, X.shape, len(m))
    nv = (np.asarray(C[:, :, 0]) > 0).sum(1)
    assert (nv == m.n_patches.fillna(0).values).all(), f"{tag}: valid-mask vs n_patches mismatch"
    ms.append(m); print(tag, len(m), int(m.ok.sum()), X.shape, flush=True)
md = pd.concat(ms)
assert not md.volume.duplicated().any(), "duplicate ids across hosts"
md = md.set_index("volume").reindex(ids)
assert md.part.notna().all(), f"missing ids: {md.part.isna().sum()}"
M = pd.read_csv(a.master, index_col="volume").reindex(ids)
out = sp.set_index("volume")[["split", "fold"]].copy()
out["y"] = M.y.values; out["sizeg"] = M.sizeg.values; out["typeg"] = M.typeg.values
cols = ["part", "row", "ok", "n_patches", "n_cand", "trimmed", "n_win", "z_cov", "cov_mean", "cov_min", "flags", "flag",
        "anchor_slab", "nslab", "zlo", "zhi", "sto_top_rel", "sto_bot_rel", "sto_cx", "sto_cy", "sto_cz", "eso_vox", "sto_vox",
        "cx", "cy", "px", "vol_dz", "mask_dz", "affdiff", "sim_T", "native_dz", "shape", "vol_path", "err"]
for c in cols:
    out[c] = md[c].values if c in md else np.nan
out["row"] = out.row.astype(int)
out.reset_index().to_csv(f"{a.out}/bags_meta.csv", index=False)
open(f"{a.out}/coord_cols.txt", "w").write("\n".join(f"{i}\t{c}" for i, c in enumerate(COORD_COLS)) + "\n")
L = []
w = L.append
w(f"N {len(out)}  ok {int(out.ok.sum())}  K {K}  parts {out.part.value_counts().to_dict()}")
w(f"n_patches: mean {out.n_patches.mean():.1f} median {out.n_patches.median():.0f} min {out.n_patches.min():.0f} "
  f"p5 {out.n_patches.quantile(.05):.0f} max {out.n_patches.max():.0f};  full (=K) {int((out.n_patches == K).sum())}")
w(f"n_cand (before cap): median {out.n_cand.median():.0f} p95 {out.n_cand.quantile(.95):.0f} max {out.n_cand.max():.0f}; trimmed cases {int((out.trimmed > 0).sum())}")
w(f"z_cov (designed slab span inside image): mean {out.z_cov.mean():.3f}; <1 {int((out.z_cov < 1).sum())}; <0.75 {int((out.z_cov < .75).sum())}; <0.5 {int((out.z_cov < .5).sum())}")
w(f"cov_mean (patch voxel inside image, per bag): mean {out.cov_mean.mean():.3f}; bags with cov_mean<0.9 {int((out.cov_mean < .9).sum())}")
w("anchor flag: " + str(out.flag.value_counts().to_dict()))
FL = out["flags"].fillna("")
for f in ["zcut", "trim", "no_sto", "eso_edge", "fb_sto", "fb_none"]:
    w(f"flag {f}: {int(FL.str.contains(f).sum())}")
for g, s in [("y", out.y), ("sizeg", out.sizeg.fillna("na")), ("typeg", out.typeg.fillna("na"))]:
    t = out.groupby(s).agg(n=("ok", "size"), n_patches=("n_patches", "mean"), z_cov=("z_cov", "mean"),
                           zcut=("flags", lambda x: x.fillna("").str.contains("zcut").mean()),
                           trim=("flags", lambda x: x.fillna("").str.contains("trim").mean()))
    w(f"-- by {g}\n" + t.round(3).to_string())
txt = "\n".join(L) + "\n"
open(f"{a.out}/bags_stats.txt", "w").write(txt); print(txt)
