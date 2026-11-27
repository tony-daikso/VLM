#!/usr/bin/env python3
"""E_R4 step 0: per-case 5 mm lineage asserts for every input of the mosaic R4 stack (CT-rate CPU, no image read).

For all 23,868 train+dev volumes:
  * all5mm/features/radar/<vol>.npz (the per-case RADAR+ output radar5.h5 was assembled from):
      spacing[2] == 5.0, input starts with '5mm-sim (a5_prep)', mask_source == 'totalseg' (a5_gpu TS run on vol5)
      and its whole_emb / organ_emb / organ_present == radar5.h5 row (fp16 tolerance)  -> h5 rows are these 5 mm features
  * all5mm/features/masks/<vol>.nii.gz header: z spacing == 5.0 (5 mm TS mask from all5mm, not owl18/masks)
  * radar5.h5 md5 == radar5.h5.md5 ; U5 data5mm/radar_traindev.h5 arrays == radar5.h5 rows (used by the opt6 / emb heads)
  * U3 out5mm logs: every base trained on radar5.h5; OOF rows/folds == split.csv train folds; dev rows == split.csv dev
  * U5 data5mm labels (mosaic column) == labels_disease18.csv v6; split_used == split.csv train/dev + folds
Reads of masks / npz are done in chunks under hdd.lock.  Output: tables/lineage_cases.csv (per case), tables/lineage.csv.
"""
import hashlib
import json
import os
import sys

import h5py
import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e_common as C  # noqa: E402

C.guard()


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    D = C.rows()
    vols = D.volume_name.values
    rep = []
    # radar5.h5 integrity
    m_ref = open(C.RADAR5 + ".md5").read().split()[0]
    m = md5(C.RADAR5)
    assert m == m_ref, (m, m_ref)
    rep.append(("radar5.h5", C.RADAR5, "RADAR+ 凍結 on vol5 + 5 mm TS mask", "通過", f"md5 {m} == radar5.h5.md5"))
    with h5py.File(C.RADAR5, "r") as h:
        vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
        assert h.attrs["source_dir"] == C.RADAR5_NPZ, h.attrs["source_dir"]
        pos = pd.Series(np.arange(len(vn)), index=vn).loc[vols].values
        W5 = h["whole_emb"][:]; P5 = h["organ_present"][:]; E5 = h["organ_emb"][:]
    with h5py.File(C.U5D + "/radar_traindev.h5", "r") as h:
        vu = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
        pu = pd.Series(np.arange(len(vu)), index=vu).loc[vols].values
        ok_u = (np.array_equal(h["whole_emb"][:][pu], W5[pos]) and np.array_equal(h["organ_present"][:][pu], P5[pos])
                and np.array_equal(h["organ_emb"][:][pu], E5[pos]))
    assert ok_u, "U5 radar_traindev.h5 != radar5.h5 rows"
    rep.append(("U5 data5mm/radar_traindev.h5", C.U5D + "/radar_traindev.h5", "radar5.h5 的 train/dev 子集", "通過",
                "whole_emb／organ_emb／organ_present 23,868 列逐位元等於 radar5.h5"))
    # per case
    out = []
    CH = 400
    for i0 in range(0, len(vols), CH):
        with C.hdd_lock():
            for j in range(i0, min(i0 + CH, len(vols))):
                v = vols[j]
                z = np.load(os.path.join(C.RADAR5_NPZ, v + ".npz"))
                sp = z["spacing"].astype(float); inp = str(z["input"]); ms = str(z["mask_source"])
                dw = float(np.abs(z["whole_emb"].astype(np.float16).astype(np.float32) - W5[pos[j]].astype(np.float32)).max())
                de = float(np.abs(z["organ_emb"].astype(np.float16).astype(np.float32) - E5[pos[j]].astype(np.float32)).max())
                pe = bool(np.array_equal(z["organ_present"], P5[pos[j]]))
                mh = nib.load(os.path.join(C.MASK5, v + ".nii.gz")).header
                mz = float(mh.get_zooms()[2])
                out.append((v, sp[2], inp, ms, dw, de, pe, mz))
        if i0 % 4000 == 0:
            print(i0, flush=True)
    L = pd.DataFrame(out, columns=["volume_name", "radar_z_mm", "radar_input", "mask_source", "whole_maxdiff", "organ_maxdiff",
                                   "present_equal", "mask_z_mm"])
    L.to_csv(os.path.join(C.E, "tables", "lineage_cases.csv"), index=False)
    chk = {"radar_z==5": (L.radar_z_mm == 5.0).all(), "input 5mm-sim": L.radar_input.str.startswith("5mm-sim (a5_prep)").all(),
           "mask_source totalseg": (L.mask_source == "totalseg").all(), "h5==npz whole": (L.whole_maxdiff == 0).all(),
           "h5==npz organ": (L.organ_maxdiff == 0).all(), "present equal": L.present_equal.all(), "mask_z==5": (L.mask_z_mm == 5.0).all()}
    print(chk, flush=True)
    assert all(chk.values()), chk
    rep.append(("逐例 RADAR 5 mm 特徵", C.RADAR5_NPZ + "/<vol>.npz", "a5_gpu：RADAR+ 套在 vol5＋5 mm mask", "通過",
                f"{len(L):,} 例 z＝5.0 mm、input＝5mm-sim (a5_prep)、mask_source＝totalseg，且與 radar5.h5 逐位元相同"))
    rep.append(("逐例 5 mm TS mask", C.MASK5 + "/<vol>.nii.gz", "all5mm a5_gpu（TS total fast 跑在 vol5，thin=False）", "通過",
                f"{len(L):,} 例 header z spacing＝5.0 mm"))
    # U3 bases
    sp = pd.read_csv(C.O + "/split.csv").set_index("volume")
    for b in C.RADAR_BASES:
        lg = open(os.path.join(C.U3, "logs", b + ".log")).readline()
        assert "radar5.h5" in lg and "/all5mm/" in lg, (b, lg[:200])
        o = pd.read_csv(os.path.join(C.U3, b, "oof_scores.csv")); d = pd.read_csv(os.path.join(C.U3, b, "dev_scores.csv"))
        assert len(o) == 21484 and len(d) == 2384
        assert (sp.loc[o.volume, "split"] == "train").all() and (sp.loc[o.volume, "fold"].values == o.fold.values).all()
        assert (sp.loc[d.volume, "split"] == "dev").all()
        rep.append((f"base radar:{b}", os.path.join(C.U3, b), "U3：在 radar5.h5 上重新訓練（Spark）", "通過",
                    "log 的 --h5＝all5mm radar5.h5；OOF 21,484／dev 2,384；fold 與 split.csv 一致"))
    done = json.load(open(os.path.join(C.U3, "logs", "DONE.json")))
    assert done["h5"].endswith("all5mm/heads/U3_radar_base/data/radar5.h5")
    # labels / split for the opt6 / emb heads
    lu = pd.read_csv(C.U5D + "/labels_traindev.csv").set_index("volume").loc[vols, C.F].values
    assert np.array_equal(np.nan_to_num(lu, nan=-1), np.nan_to_num(D.label.values, nan=-1))
    su = pd.read_csv(C.U5D + "/split_used.csv").set_index("volume").loc[vols]
    assert (su.split.values == D.split.values).all() and (su.fold.values[D.split == "train"] == D.fold.values[D.split == "train"]).all()
    rep.append(("標籤／split（opt6、emb 頭用）", C.U5D, "labels v6、split.csv", "通過", "馬賽克欄與 labels_disease18.csv 一致；split／fold 與 split.csv 一致"))
    aux = pd.read_csv(C.U5D + "/opt6_aux_traindev.csv", nrows=2)
    rep.append(("aux（加權用）", C.U5D + "/opt6_aux_traindev.csv", "報告文字衍生＋掃描參數", "通過",
                "只用 st_mosaic_attenuation_pattern（報告狀態）、kgroup（kernel）、年齡；無任何影像特徵：" + ",".join(c for c in aux.columns if not c.startswith("st_"))[:200]))
    pd.DataFrame(rep, columns=["項目", "路徑", "來源", "驗證", "依據"]).to_csv(os.path.join(C.E, "tables", "lineage.csv"), index=False)
    json.dump(C.opened_summary(), open(os.path.join(C.E, "tables", "opened_files_lineage.json"), "w"), indent=0)
    print("LINEAGE OK", flush=True)


if __name__ == "__main__":
    main()
