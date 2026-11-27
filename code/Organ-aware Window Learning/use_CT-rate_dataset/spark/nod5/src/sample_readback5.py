"""Spark-side readback QC of ft_cache5 (md5-identical to the nano5b copy): random sample of ids, blosc2.unpack_array2 like
nenc_extract, checks dtype / shape vs meta / MC labels / already_5mm / HU range / lung HU.  usage: python sample_readback5.py cache ids.txt N"""
import json, random, sys
from pathlib import Path
import numpy as np, blosc2
C0 = Path(sys.argv[1]); ids = [l.strip() for l in open(sys.argv[2]) if l.strip()]
random.seed(0); S = random.sample(ids, min(int(sys.argv[3]), len(ids))); bad = []; med = []
for i in S:
    m = json.loads((C0 / "meta" / f"{i}.json").read_text())
    C = blosc2.unpack_array2((C0 / "C" / f"{i}.b2").read_bytes()); M = blosc2.unpack_array2((C0 / "MC" / f"{i}.b2").read_bytes())
    ok = (C.dtype == np.int16 and M.dtype == np.uint8 and list(C.shape) == m["C_shape"] and M.shape == C.shape and m["already_5mm"] is True
          and set(np.unique(M).tolist()) <= {0, 1, 2, 3, 4, 5} and C.min() >= -1024 and C.max() <= 3071 and C.ndim == 3)
    lm = float(np.median(C[M > 0])) if (M > 0).any() else None
    if not ok or lm is None or not (-950 < lm < -500): bad.append((i, list(C.shape), lm))
    med.append(lm)
v = np.array([x for x in med if x is not None])
print(f"readback {len(S)} ids: bad {len(bad)} {bad[:5]}; lung HU median of medians {np.median(v):.0f} (range {v.min():.0f}..{v.max():.0f})")
