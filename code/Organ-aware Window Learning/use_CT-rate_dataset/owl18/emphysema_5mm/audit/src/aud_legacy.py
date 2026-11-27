import sys, os, glob, json, fcntl, numpy as np, nibabel as nib
os.nice(10)
A, LOGS, LOCK = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
log = {}
for lf in LOGS:
    for l in open(lf):
        p = l.strip().split(",")
        if len(p) >= 9: log.setdefault(p[0], (os.path.basename(lf), p[7], p[8]))
fs = sorted(glob.glob(A + "/vol5/*.nii.gz"))
res = {"n": len(fs), "nolog": [], "shape_mismatch": [], "z_not5": [], "ok": 0, "native_z_from_log": {}}
lk = open(LOCK, "a") if LOCK else None
for f in fs:
    cid = os.path.basename(f)[:-7]
    if lk: fcntl.flock(lk, fcntl.LOCK_EX)
    try:
        im = nib.load(f); sh = list(im.shape); zo = [float(z) for z in im.header.get_zooms()[:3]]; aff = im.affine.copy()
    finally:
        if lk: fcntl.flock(lk, fcntl.LOCK_UN)
    if abs(zo[2] - 5.0) > 1e-3: res["z_not5"].append(cid)
    if cid not in log: res["nolog"].append([cid, sh, [round(z, 4) for z in zo], "".join(nib.aff2axcodes(aff))]); continue
    src, lsh, nat = log[cid]
    if "x".join(map(str, sh)) != lsh: res["shape_mismatch"].append([cid, sh, lsh])
    else: res["ok"] += 1
    nz = nat.split("x")[2]; res["native_z_from_log"][nz] = res["native_z_from_log"].get(nz, 0) + 1
print(json.dumps(res))
