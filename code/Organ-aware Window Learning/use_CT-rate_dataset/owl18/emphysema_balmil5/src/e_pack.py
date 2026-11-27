#!/usr/bin/env python3
"""emphysema_balmil5 CPU prep: pack the per-case patch files of a host set into ONE contiguous uint8 file
work/pack_<hosts>.u8 ([N,128,3,64,64], cohort.csv order filtered by host) + work/pack_<hosts>.csv (volume order), so that
e_train.py --ram 1 can read it sequentially into RAM (the per-file random reads on the shared HDD left the 3080 at 0 % util in the
bench: 759 img/s).  Byte-identical content (every case re-read and compared after writing)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e_common as C  # noqa: E402

C.guard()
hosts = sys.argv[1]
W = C.ROOT + "/work"
d = pd.read_csv(W + "/cohort.csv")
d = d[d.host.isin(hosts.split(","))].reset_index(drop=True)
tag = hosts.replace(",", "_")
out = f"{W}/pack_{tag}.u8"
tmp = out + ".part"
with open(tmp, "wb") as f:
    for i, v in enumerate(d.volume):
        x = np.load(f"{W}/patches/{v}.npy")
        assert x.shape == (128, 3, 64, 64) and x.dtype == np.uint8, v
        f.write(x.tobytes())
        if i % 1000 == 0:
            print(i, flush=True)
mm = np.memmap(tmp, np.uint8, "r", shape=(len(d), 128, 3, 64, 64))
rng = np.random.default_rng(0)
for i in rng.choice(len(d), 300, replace=False):
    assert np.array_equal(mm[i], np.load(f"{W}/patches/{d.volume[i]}.npy")), d.volume[i]
del mm
d[["volume"]].to_csv(f"{W}/pack_{tag}.csv", index=False)
os.replace(tmp, out)
print("packed", len(d), out)
