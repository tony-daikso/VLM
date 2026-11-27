"""hash load_vol5 arrays + affine for ids (argv[2]) from dirs (argv[3:] in priority order) under all5mm root argv[1]"""
import sys, os, hashlib, numpy as np
R = sys.argv[1]; sys.path.insert(0, R + "/src"); from a5_prep import load_vol5
for c in open(sys.argv[2]).read().split():
    p = [f"{R}/{d}/{c}{e}" for d in sys.argv[3:] for e in (".npz", ".nii.gz") if os.path.exists(f"{R}/{d}/{c}{e}")]
    if not p: print(c, "MISSING"); continue
    im = load_vol5(p[0]); a = np.ascontiguousarray(np.asarray(im.dataobj))
    print(c, hashlib.md5(a.tobytes()).hexdigest(), a.shape, np.round(im.affine, 3).tolist().__repr__().replace(" ", ""))
