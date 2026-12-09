#!/usr/bin/env python
"""列出各分割資料集的原生標籤：檔名（tar/zip 內 per-class 檔）、值域與前景體素數，輸出 JSON 供 labels.py 核對。
輕量（只讀少數病例）；請以 Slurm CPU 作業執行，不要在登入節點長跑。
  python scripts/m3_dump_native_labels.py --out <dir> [--only name1,name2]
讀取方式：zip（zipfile 目錄）、tar.gz（串流只讀前 N 個 member）、一般檔（glob）。
"""
from __future__ import annotations

import argparse
import glob
import gzip
import io
import json
import os
import re
import sys
import tarfile
import traceback
import zipfile

import numpy as np

R = "/mnt/shared/p01/Tony"


def nii_stats(buf: bytes) -> dict:
    import nibabel as nib
    if buf[:2] == b"\x1f\x8b":
        buf = gzip.decompress(buf)
    sz = int.from_bytes(buf[:4], "little")
    img = (nib.Nifti2Image if sz == 540 else nib.Nifti1Image).from_bytes(buf)
    a = np.asarray(img.dataobj)
    u, c = np.unique(a, return_counts=True)
    if len(u) > 40:
        return {"shape": list(a.shape), "axcodes": "".join(nib.aff2axcodes(img.affine)), "n_unique": int(len(u)),
                "min": float(a.min()), "max": float(a.max())}
    return {"shape": list(a.shape), "axcodes": "".join(nib.aff2axcodes(img.affine)),
            "values": {str(float(x) if a.dtype.kind == "f" else int(x)): int(n) for x, n in zip(u, c)}}


def zip_names(zp, pat):
    z = zipfile.ZipFile(zp)
    return z, [n for n in z.namelist() if re.search(pat, n)]


def do_zip(zp, pat, n_stats=3, union_names=False):
    z, names = zip_names(zp, pat)
    out = {"zip": zp, "n_matching": len(names), "first": names[:5]}
    if union_names:
        out["distinct_basenames"] = sorted({os.path.basename(n) for n in names})
    out["stats"] = {n: nii_stats(z.read(n)) for n in names[:n_stats] if n.endswith((".nii", ".nii.gz"))}
    return out


def do_tgz(tp, max_members=80, stats_members=40, case_depth=1):
    """串流讀 tar.gz 前 max_members 個 member，列檔名；前 stats_members 個 nii.gz 算值域。"""
    out = {"tar": tp, "members": [], "stats": {}}
    with tarfile.open(tp, "r|gz") as t:
        for i, m in enumerate(t):
            if i >= max_members:
                break
            out["members"].append(m.name)
            if m.isfile() and m.name.endswith((".nii", ".nii.gz")) and len(out["stats"]) < stats_members:
                f = t.extractfile(m)
                try:
                    out["stats"][m.name] = nii_stats(f.read())
                except Exception as e:  # noqa: BLE001
                    out["stats"][m.name] = {"error": str(e)}
    return out


def do_files(pat, k=3):
    fs = sorted(glob.glob(pat, recursive=True))
    return {"pattern": pat, "n": len(fs), "stats": {f: nii_stats(open(f, "rb").read()) for f in fs[:k]}}


def targets():
    T = {}
    T["ts_v2"] = lambda: do_zip(f"{R}/public_ct/TotalSegmentator_v2/Totalsegmentator_dataset_v201.zip", r"/segmentations/", 1, True)
    T["ts_v1"] = lambda: do_zip(f"{R}/public_ct/TotalSegmentator_v1/Totalsegmentator_dataset.zip", r"/segmentations/", 1, True)
    T["amos22"] = lambda: do_zip(f"{R}/public_ct/AMOS22/amos22.zip", r"labelsTr/.*\.nii\.gz$", 3)
    T["ctspine1k"] = lambda: do_files(f"{R}/public_ct/CTSpine1K/raw_data/labels/**/*.nii.gz", 6)
    T["luna16_lung"] = lambda: do_zip(f"{R}/public_ct/LUNA16/zenodo_3723295/seg-lungs-LUNA16.zip", r"\.(mhd|nii\.gz)$", 0)
    T["flare22"] = lambda: do_zip(f"{R}/FLARE/FLARE22_50labeled/FLARE22Train.zip", r"labels?/.*\.nii\.gz$|Labels?.*\.nii\.gz$", 3)
    T["flare_task2_gt"] = lambda: do_files(f"{R}/FLARE/Task2-LaptopSeg/train_gt_label/**/*.nii.gz", 3)
    T["verse"] = lambda: do_files(f"{R}/public_ct/VerSe/**/*seg*.nii.gz", 4)
    T["kits"] = lambda: do_files(f"{R}/public_ct/KiTS/**/segmentation*.nii.gz", 3)
    T["abdomenatlas_masks"] = lambda: do_tgz(sorted(glob.glob(f"{R}/AbdomenAtlas3Mini/mask_only/*.tar.gz"))[0], 140, 70)
    T["cads_case"] = lambda: do_files(f"{R}/CADS/0030_tcia_tcga_lihc/segmentations/**/*.nii.gz", 9)
    T["merlinplus_part1"] = lambda: do_tgz(f"{R}/MerlinPlus/MerlinPlus_part001of025_1000cases.tar.gz", 130, 60)
    T["cancerverse_label"] = lambda: do_tgz(f"{R}/CancerVerse/CancerVerse_Label.tar.gz", 40, 20)
    pants = sorted(glob.glob(f"{R}/PanTS/*Label*.tar.gz"))
    T["pants_label"] = lambda: do_tgz(pants[0], 60, 40)
    def ctspine_sample():
        fs = sorted(glob.glob(f"{R}/public_ct/CTSpine1K/raw_data/labels/**/*.nii.gz", recursive=True))[::25]
        mx, per = {}, {}
        for f in fs:
            v = nii_stats(open(f, "rb").read())["values"]
            sub = f.split("/labels/")[1].split("/")[0]
            per.setdefault(sub, set()).update(int(float(k)) for k in v if float(k) > 0)
        return {"n_files": len(fs), "label_ids_by_subset": {k: sorted(x) for k, x in per.items()}}
    T["ctspine1k_sample"] = ctspine_sample

    def luna_values():
        z = zipfile.ZipFile(f"{R}/public_ct/LUNA16/zenodo_3723295/seg-lungs-LUNA16.zip")
        out = {}
        for n in [n for n in z.namelist() if n.endswith(".mhd")][:4]:
            hdr = z.read(n).decode()
            raw = z.read(n.replace(".mhd", ".zraw"))
            import zlib
            a = np.frombuffer(zlib.decompress(raw), dtype=np.uint8)
            u, c = np.unique(a, return_counts=True)
            out[n] = {"header": hdr[:400], "values": {str(int(x)): int(y) for x, y in zip(u, c)}}
        return out
    T["luna16_values"] = luna_values
    for t in ("Task03_Liver", "Task06_Lung", "Task07_Pancreas", "Task08_HepaticVessel", "Task09_Spleen", "Task10_Colon"):
        T["msd_" + t] = (lambda t=t: do_tar_plain(f"{R}/public_ct/MSD/{t}.tar", "labelsTr", 2))
    return T


def do_tar_plain(tp, key, k):
    out = {"tar": tp, "stats": {}}
    with tarfile.open(tp, "r:") as t:
        for m in t:
            if key in m.name and m.name.endswith(".nii.gz") and "/._" not in m.name:
                out["stats"][m.name] = nii_stats(t.extractfile(m).read())
                if len(out["stats"]) >= k:
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    for name, fn in targets().items():
        if only and name not in only:
            continue
        p = os.path.join(a.out, name + ".json")
        try:
            res = fn()
        except Exception as e:  # noqa: BLE001
            res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}
        json.dump(res, open(p, "w"), indent=1, ensure_ascii=False)
        print(name, "ERR" if "error" in res else "ok", flush=True)


if __name__ == "__main__":
    main()
