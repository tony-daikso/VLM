#!/usr/bin/env python3
"""U5 data prep (run once on CT-rate): train/dev-only copies of the inputs opt6_u5.py reads.
  labels_traindev.csv : volume + 18 v6 findings, rows of --split only (labels file read with every other row skipped,
                        exactly as owl_probe.load_rows; no other row is parsed)
  radar_traindev.h5   : (optional, --radar_h5) volume_name / whole_emb / organ_emb / organ_present of the --split rows,
                        same dtypes, rows in --split order (for transfer to the GPU host)."""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_labels_split import FINDINGS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True); ap.add_argument("--labels_src", default="")
ap.add_argument("--radar_h5", default=""); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
td = pd.read_csv(a.split)
assert set(td["split"]) <= {"train", "dev"}
keepv = set(td["volume"])
if a.labels_src:
    vcol = pd.read_csv(a.labels_src, usecols=["volume"])["volume"]
    lab = pd.read_csv(a.labels_src, skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keepv])
    assert len(lab) == len(td) and set(lab["volume"]) == keepv
    lab = lab.set_index("volume").loc[td["volume"]][FINDINGS].reset_index()
    lab.to_csv(os.path.join(a.out, "labels_traindev.csv"), index=False)
    print("labels", lab.shape)
if a.radar_h5:
    import h5py
    with h5py.File(a.radar_h5, "r") as h, h5py.File(os.path.join(a.out, "radar_traindev.h5"), "w") as g:
        vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
        pos = pd.Series(np.arange(len(vn)), index=vn).loc[td["volume"]].values
        o = np.argsort(pos); sp = pos[o]
        g.create_dataset("volume_name", data=np.array(td["volume"].values, dtype="S"))
        for k in ("whole_emb", "organ_present", "organ_emb"):
            X = np.empty((len(pos),) + h[k].shape[1:], h[k].dtype)
            for i in range(0, len(sp), 2048):
                X[o[i:i + 2048]] = h[k][sp[i:i + 2048]]
            g.create_dataset(k, data=X, compression="gzip", compression_opts=4)
            print(k, X.shape, X.dtype)
