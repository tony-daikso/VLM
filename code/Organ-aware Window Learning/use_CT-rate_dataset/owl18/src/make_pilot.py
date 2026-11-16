"""Pick pilot cases from split.csv (train only) and build flat symlink folders for the Merlin mw_exp code.

common.case_ids() globs ct_dir/*.nii.gz (flat) and patches.py reads masks from output_dir/masks/{id}.nii.gz, so:
  <root>/<set>/ct/{id}.nii.gz  -> symlink to the nested CT-RATE file
  <root>/<set>/out/masks       -> symlink to the existing TS mask folder (read only, never written)
Sets (disjoint, seed fixed):
  pilot  : 60 cases, stratified matrix (512 / 768 / 1024 from the metadata 'Rows') x z-extent tertile
  timing : 12 cases for the single-process cold-read timing breakdown (prep_timing.py)
  scale8 : 48 cases for the 8-process throughput test
No labels are read; only split.csv (split column) and the DICOM metadata csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
MASKS = Path("/media/daikso/Tony/A6000/ctrate_radar/masks")
OWL = Path("/media/daikso/Tony/CT-rate/owl18")


def ct_path(vol: str) -> Path:
    sp, n, s, _ = vol.split("_")  # train_1_a_1
    root = CT / ("train_fixed" if sp == "train" else "valid_fixed")
    return root / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(OWL / "pilot"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    rng = np.random.default_rng(a.seed)
    s = pd.read_csv(OWL / "split.csv", usecols=["volume", "split"])
    s = s[s.split == "train"]
    m = pd.read_csv(CT / "metadata/train_metadata.csv", usecols=["VolumeName", "Rows", "NumberofSlices", "ZSpacing"])
    m["volume"] = m.VolumeName.str[:-7]
    d = s.merge(m, on="volume", how="left")
    d["z_mm"] = d.NumberofSlices * d.ZSpacing
    d = d[d.Rows.isin([512, 768, 1024]) & d.z_mm.notna()]
    d = d[[(MASKS / f"{v}.nii.gz").exists() for v in d.volume]]
    d["z_bin"] = pd.qcut(d.z_mm, 3, labels=["z_short", "z_mid", "z_long"])
    d = d.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    # per (matrix, z_bin) cell: pilot 8/4/8 for 512/768/1024 -> 24+12+24 = 60
    n_pilot = {512: 8, 768: 4, 1024: 8}
    rows = []
    for (r, zb), g in d.groupby(["Rows", "z_bin"], observed=True):
        k = n_pilot[r]
        for nm, lo, hi in (("pilot", 0, k), ("timing", k, k + (2 if r != 768 else 0)),
                           ("scale8", k + 2, k + 2 + (7 if r != 768 else 2))):
            gg = g.iloc[lo:hi].copy()
            gg["set"] = nm
            rows.append(gg)
    sel = pd.concat(rows)
    root.mkdir(parents=True, exist_ok=True)
    sel[["set", "volume", "Rows", "NumberofSlices", "ZSpacing", "z_mm", "z_bin"]].to_csv(root / "pilot_cases.csv", index=False)
    for nm, g in sel.groupby("set"):
        (root / nm / "ct").mkdir(parents=True, exist_ok=True)
        (root / nm / "out").mkdir(parents=True, exist_ok=True)
        ml = root / nm / "out" / "masks"
        if not ml.exists():
            ml.symlink_to(MASKS)
        for v in g.volume:
            p = ct_path(v)
            assert p.exists(), p
            ln = root / nm / "ct" / f"{v}.nii.gz"
            if not ln.exists():
                ln.symlink_to(p)
        print(nm, len(g), g.groupby(["Rows", "z_bin"], observed=True).size().to_dict())


if __name__ == "__main__":
    main()
