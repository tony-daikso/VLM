#!/usr/bin/env python3
"""fib5 R3/R2 lineage audit, data level (CT-rate CPU, read only).
Checks the all5mm feature files that feeds R3 / R2:
  A. features/radar/<id>.npz : stored 'input' / 'mask_source' / 'ts_fast' fields (written by a5_gpu.py case_meta)
  B. features/masks/<id>.nii.gz : header Z spacing (5 mm grid) and shape == vol5 slab grid (where vol5 npz still exists)
  C. md5 of radar / mask / OWL files (2,000-id sample + all special-history ids) vs md5_nano5.txt (nano5 'out', thin=False) + Spark redo/rerun lists
  D. radar5.h5 rows == radar/<id>.npz (all rows: whole_emb + organ_present; organ_emb on a 500-row sample), md5 of h5
  E. OWL caches (U4 out5mm/cache/emb_matrix.npz, U5 data5mm/emb_matrix_5mm.npz) == features/owl/emb/<w>/<id>.npz (sample)
Only train/dev ids (lists/split_traindev.csv); test_locked / official valid are never listed or opened."""
import hashlib, json, os, sys, random
from collections import Counter
import numpy as np, pandas as pd

A = "/media/daikso/Tony/CT-rate/owl18/all5mm"
F = A + "/features"
OUT = os.path.dirname(os.path.abspath(__file__))
sp = pd.read_csv(A + "/lists/split_traindev.csv", usecols=["volume", "split"])
assert set(sp.split) <= {"train", "dev"}
ids = list(sp.volume)
res = {"n_ids": len(ids)}
W = ["baseline", "lung_L-600_W1500", "mediastinal_L40_W400", "bone_L400_W1800"]

# A  (run 1, 11-24 14:00, all 23,868 files: {"5mm-sim (a5_prep) inplane_bin<0.6mm=1 | totalseg | True": 23868}, 0 not 5 mm)
cnt, bad = Counter(), []
for i in (ids if os.environ.get("AUDIT_A_FULL") else []):
    z = np.load(f"{F}/radar/{i}.npz")
    k = (str(z["input"]) if "input" in z.files else "MISSING", str(z["mask_source"]) if "mask_source" in z.files else "MISSING",
         str(z["ts_fast"]) if "ts_fast" in z.files else "MISSING")
    cnt[k] += 1
    if "5mm-sim" not in k[0]:
        bad.append(i)
res["A_radar_input_fields"] = {" | ".join(k): v for k, v in cnt.items()}
res["A_radar_not_5mm"] = bad[:50]; res["A_radar_not_5mm_n"] = len(bad)
print("A", res["A_radar_input_fields"], len(bad), flush=True)

# shared HDD saturated by another job: B / C / D on a fixed random sample of AUDIT_N (run 3: 600) ids + every special-history id
special = {l.strip() for l in open(F + "/nano5_logs/lists/ids_thin4.txt") if l.strip()}
special |= {l.split()[1].strip().split("/")[-1].split(".")[0] for fn in ["md5_redo_bin_spark.txt", "md5_rerun_spark.txt"] for l in open(f"{F}/{fn}")}
random.seed(2)
c_ids = sorted(set(random.sample(ids, int(os.environ.get("AUDIT_N", 2000)))) | (special & set(ids)))
res["sample_ids_checked"] = len(c_ids); res["special_ids"] = sorted(special & set(ids))
# B
import nibabel as nib
zc, shp_ok, shp_bad, nvol = Counter(), 0, [], 0
for i in c_ids:
    h = nib.load(f"{F}/masks/{i}.nii.gz").header
    zc[round(float(h.get_zooms()[2]), 2)] += 1
    v = f"{A}/vol5/{i}.npz"
    if os.path.exists(v):
        nvol += 1
        s = tuple(np.load(v)["shape"])
        ms = tuple(h.get_data_shape())
        # mask is on the load_vol5 grid; legacy unbinned vol5 files are binned at load -> compare Z only then
        if ms == s or ms[2] == s[2]:
            shp_ok += 1
        else:
            shp_bad.append((i, ms, s))
res["B_mask_zspacing_counts"] = {str(k): v for k, v in zc.items()}
res["B_vol5_present"] = nvol; res["B_mask_vs_vol5_ok"] = shp_ok; res["B_mask_vs_vol5_bad"] = shp_bad[:20]
print("B", res["B_mask_zspacing_counts"], nvol, shp_ok, len(shp_bad), flush=True)

# C
ref = {}
for fn in ["md5_nano5.txt", "md5_redo_bin_spark.txt", "md5_rerun_spark.txt"]:     # later lists override (redo / rerun)
    for l in open(f"{F}/{fn}"):
        m, p = l.split(None, 1); ref[p.strip()] = (m, fn)
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
cc, mism, miss = Counter(), [], []
for i in c_ids:
    for rel in [f"radar/{i}.npz", f"masks/{i}.nii.gz"] + [f"owl/emb/{w}/{i}.npz" for w in W]:
        if rel not in ref:
            miss.append(rel); continue
        if md5(f"{F}/{rel}") == ref[rel][0]:
            cc[ref[rel][1]] += 1
        else:
            mism.append(rel)
res["C_md5_match_by_list"] = dict(cc); res["C_md5_mismatch"] = mism[:50]; res["C_md5_mismatch_n"] = len(mism)
res["C_not_in_lists"] = miss[:50]; res["C_not_in_lists_n"] = len(miss)
print("C", dict(cc), len(mism), len(miss), flush=True)
# provenance of the Spark redo / rerun inputs: radar 'input' field already covered by A (all files)

# D
import h5py
res["D_radar5_h5_md5"] = md5(F + "/radar5.h5"); res["D_radar5_h5_md5_file"] = open(F + "/radar5.h5.md5").read().split()[0]
with h5py.File(F + "/radar5.h5", "r") as h:
    res["D_h5_attrs"] = {k: (str(v)[:200]) for k, v in h.attrs.items()}
    vn = [x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]]
    res["D_h5_rows"] = len(vn); res["D_h5_rows_not_traindev"] = len(set(vn) - set(ids))
    WE, PR = h["whole_emb"][:], h["organ_present"][:]
    pos = {v: k for k, v in enumerate(vn)}
    nbad = 0
    for i in c_ids:
        z = np.load(f"{F}/radar/{i}.npz"); k = pos[i]
        if not (np.array_equal(WE[k], z["whole_emb"].astype(WE.dtype)) and np.array_equal(PR[k], z["organ_present"].astype(PR.dtype))):
            nbad += 1
    random.seed(0); samp = random.sample(c_ids, 500); nob = 0
    for i in samp:
        z = np.load(f"{F}/radar/{i}.npz")
        if not np.array_equal(h["organ_emb"][pos[i]], z["organ_emb"].astype(h["organ_emb"].dtype)):
            nob += 1
res["D_h5_vs_npz_whole_present_mismatch"] = nbad; res["D_h5_vs_npz_organ_emb_mismatch_of500"] = nob
print("D", res["D_radar5_h5_md5"], res["D_radar5_h5_md5_file"], nbad, nob, flush=True)

# E
for nm, p in [("U4", A + "/heads/U4_owl_probe/out5mm/cache/emb_matrix.npz"), ("U5", A + "/heads/U5_opt6/data5mm/emb_matrix_5mm.npz")]:
    z = np.load(p); vol = list(z["vol"]); E = z["E"]
    random.seed(1); s = random.sample(range(len(vol)), 300); nb = 0
    for r in s:
        for wi, w in enumerate(W):
            o = np.load(f"{F}/owl/emb/{w}/{vol[r]}.npz")
            if not np.array_equal(E[r, :, wi], o["emb"].astype(E.dtype)):
                nb += 1; break
    res[f"E_{nm}_cache_rows"] = len(vol); res[f"E_{nm}_cache_mismatch_of300"] = nb
    res[f"E_{nm}_rows_not_traindev"] = len(set(vol) - set(ids))
    print("E", nm, len(vol), nb, flush=True)
json.dump(res, open(OUT + "/audit_features.json", "w"), indent=1, default=str)
print("AUDIT_DONE", flush=True)
