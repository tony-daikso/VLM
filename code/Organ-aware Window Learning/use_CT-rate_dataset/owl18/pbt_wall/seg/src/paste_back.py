"""pbt_wall seg: paste crop-grid masks (nano5 seg_crop.py output, relayed to seg/nano5_back/) onto the full raw grid
-> masks/lv117/<vol>.nii.gz, same format as the 3080 path (uint8, raw shape, raw affine, raw qform/sform codes).
Geometry comes from the crop header descrip ("pbtcrop full=XxYxZ o=i,j,k"); raw affine = crop affine shifted back by o.
The crop-grid file is deleted after a successful paste.  Log: logs/paste_log.csv.
usage: python paste_back.py [--src seg/nano5_back]"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_lv as S  # noqa: E402


def paste(p: Path):
    import nibabel as nib
    vol = p.name[:-7]
    m = nib.load(str(p))
    desc = m.header["descrip"].tobytes().decode(errors="ignore")
    g = re.search(r"full=(\d+)x(\d+)x(\d+) o=(\d+),(\d+),(\d+)", desc)
    if not g:
        raise ValueError(f"{vol}: no geometry in descrip {desc!r}")
    full = tuple(int(x) for x in g.groups()[:3]); o = np.array([int(x) for x in g.groups()[3:]])
    lab = np.asanyarray(m.dataobj).astype(np.uint8)
    aff = m.affine.copy()
    aff[:3, 3] = (m.affine @ np.array([-o[0], -o[1], -o[2], 1.0]))[:3]
    F = np.zeros(full, np.uint8)
    F[o[0]:o[0] + lab.shape[0], o[1]:o[1] + lab.shape[1], o[2]:o[2] + lab.shape[2]] = lab
    hdr = m.header.copy()
    qc, sc = int(hdr["qform_code"]), int(hdr["sform_code"])
    hdr["descrip"] = b""
    im = nib.Nifti1Image(F, aff, header=hdr)
    im.set_qform(aff, code=qc if qc > 0 else 1)
    im.set_sform(aff, code=sc if sc > 0 else 1)
    im.header["scl_slope"] = 1
    im.header["scl_inter"] = 0
    tmp = S.OUTD / f".{vol}.tmp.nii.gz"
    nib.save(im, str(tmp))
    os.replace(tmp, S.OUTD / f"{vol}.nii.gz")
    cnt = np.bincount(lab.ravel(), minlength=5)[:5]
    vml = float(np.prod(m.header.get_zooms()[:3])) / 1000.0
    return dict(vol=vol, shape="x".join(map(str, full)), crop="x".join(map(str, lab.shape)), airway_ml=round(cnt[1] * vml, 2),
                wall_ml=round(cnt[2] * vml, 2), artery_ml=round(cnt[3] * vml, 2), vein_ml=round(cnt[4] * vml, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(S.SEG / "nano5_back"))
    a = ap.parse_args()
    src = Path(a.src)
    files = sorted(src.glob("train_*.nii.gz"))
    S.OUTD.mkdir(parents=True, exist_ok=True)
    S.LOGD.mkdir(parents=True, exist_ok=True)
    logf = S.LOGD / "paste_log.csv"
    new = not logf.exists()
    lf = open(logf, "a", newline="")
    w = csv.DictWriter(lf, fieldnames=["time", "vol", "status", "shape", "crop", "airway_ml", "wall_ml", "artery_ml", "vein_ml", "err"])
    if new:
        w.writeheader()
    n = nf = 0
    for p in files:
        try:
            r = paste(p)
            w.writerow({**r, "time": S.now(), "status": "ok"})
            p.unlink()
            n += 1
        except Exception as e:  # noqa: BLE001
            w.writerow(dict(time=S.now(), vol=p.name[:-7], status="fail", err=repr(e)[:300]))
            nf += 1
        lf.flush()
    S.say(f"paste_back: {n} ok, {nf} failed, {len(files)} files")


if __name__ == "__main__":
    main()
