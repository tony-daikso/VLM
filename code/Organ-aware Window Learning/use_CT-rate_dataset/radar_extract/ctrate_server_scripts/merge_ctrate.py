"""
Merge the per-volume .npz files from run_ctrate.py into one HDF5 file.

Datasets (N = number of volumes, rows sorted by VolumeName):
  volume_name    [N]           str, without .nii.gz
  split          [N]           str (train / valid)
  combo          [N]           str, body regions from ctrate_region.csv
  organ_emb      [N, 36, 256]  float16 (or float32 with --float32); zeros where absent
  organ_present  [N, 36]       bool
  organ_source   [N, 36]       int8   0 absent, 1 sliding window, 2 organ-centred crop
  organ_voxels   [N, 36]       int64  voxels of the organ in RADAR's preprocessed grid
  whole_emb      [N, 256]      RADAR+ whole-image embedding
Attributes: organs (names, in column order), source_dir.

Example:
  python scripts/merge_ctrate.py --emb-dir /data/ctrate_radar/embeddings --out ctrate_radar.h5
"""
import argparse
import os
import sys

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("RADAR_ON_MERLIN", os.path.join(os.path.dirname(HERE), "RADAR_ON_MERLIN")))
from radar_on_merlin.organs import ORGANS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HERE, "ctrate_region.csv"))
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--float32", action="store_true")
    args = ap.parse_args()

    ids = sorted(f[: -len(".npz")] for f in os.listdir(args.emb_dir)
                 if f.endswith(".npz") and not f.startswith("."))
    info = pd.read_csv(args.csv, usecols=["VolumeName", "split", "combo"])
    info.index = info["VolumeName"].str.removesuffix(".nii.gz")
    n = len(ids)
    dtype = np.float32 if args.float32 else np.float16

    organ_emb = np.zeros((n, len(ORGANS), 256), dtype=dtype)
    present = np.zeros((n, len(ORGANS)), dtype=bool)
    source = np.zeros((n, len(ORGANS)), dtype=np.int8)
    voxels = np.zeros((n, len(ORGANS)), dtype=np.int64)
    whole = np.zeros((n, 256), dtype=dtype)

    for i, sid in enumerate(tqdm(ids, desc="merge")):
        d = np.load(os.path.join(args.emb_dir, f"{sid}.npz"))
        organ_emb[i] = d["organ_emb"]
        present[i] = d["organ_present"]
        source[i] = d["organ_source"]
        voxels[i] = d["organ_voxels"]
        whole[i] = d["whole_emb"]

    str_dt = h5py.string_dtype()
    with h5py.File(args.out, "w") as f:
        f.create_dataset("volume_name", data=np.array(ids, dtype=object), dtype=str_dt)
        for col in ("split", "combo"):
            vals = [str(info[col].get(s, "")) for s in ids]
            f.create_dataset(col, data=np.array(vals, dtype=object), dtype=str_dt)
        f.create_dataset("organ_emb", data=organ_emb, compression="gzip")
        f.create_dataset("organ_present", data=present)
        f.create_dataset("organ_source", data=source)
        f.create_dataset("organ_voxels", data=voxels)
        f.create_dataset("whole_emb", data=whole, compression="gzip")
        f.attrs["organs"] = ORGANS
        f.attrs["source_dir"] = os.path.abspath(args.emb_dir)

    print(f"wrote {n} volumes to {args.out}")
    print("organ coverage (fraction of volumes with an embedding):")
    for name, frac in zip(ORGANS, present.mean(0) if n else np.zeros(len(ORGANS))):
        print(f"  {name:20s} {frac:6.1%}")


if __name__ == "__main__":
    main()
