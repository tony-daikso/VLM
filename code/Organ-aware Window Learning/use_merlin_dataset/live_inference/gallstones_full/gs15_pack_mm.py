"""Pack the FT input of every crop listed in a train/val labels csv into uncompressed .npy files (memmap-able):
  OUT/ids.npy (str), OUT/hu.npy int16 [N,64,64,64] (central 64^3 of the 96^3 x 1.5 mm crop, HU), OUT/gb.npy uint8 [N,32768]
  (packbits of the GB-dilated-3mm region r0 on the same 64^3).  Same content as gallstones15/scripts/gs15_cnn_pack.py
  (which failed for the full set: it stacks ~16 GB in RAM and writes one compressed npz).  Labels are not stored.
usage: gs15_pack_mm.py CROPS_DIR LABELS OUT_DIR"""
import sys, os, numpy as np, pandas as pd
CR, LAB, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
lab = pd.read_csv(LAB); assert set(lab.split) <= {"train", "val"}
C, S0 = 64, 96; o = (S0 - C) // 2; sl = (slice(o, o + C),) * 3
ids = [s for s in lab.study_id if os.path.exists(f"{CR}/{s}.npz")]
N = len(ids)
H = np.lib.format.open_memmap(f"{OUT}/hu.tmp.npy", "w+", np.int16, (N, C, C, C))
G = np.lib.format.open_memmap(f"{OUT}/gb.tmp.npy", "w+", np.uint8, (N, C ** 3 // 8))
ok = np.zeros(N, bool)
for i, s in enumerate(ids):
    z = np.load(f"{CR}/{s}.npz")
    if "hu" not in z: continue
    rs = tuple(z["rshape"]); Rg = np.unpackbits(z["regions"])[:int(np.prod(rs))].reshape(rs)
    H[i] = z["hu"][0][sl]; G[i] = np.packbits(Rg[0, 0][sl].ravel()); ok[i] = True
    if i % 2000 == 0: print("packed", i, "/", N, flush=True)
H.flush(); G.flush(); del H, G
os.replace(f"{OUT}/hu.tmp.npy", f"{OUT}/hu.npy"); os.replace(f"{OUT}/gb.tmp.npy", f"{OUT}/gb.npy")
np.save(f"{OUT}/ids.npy", np.array(ids)); np.save(f"{OUT}/ok.npy", ok)
print("PACK_DONE", int(ok.sum()), "of", len(lab), flush=True)
