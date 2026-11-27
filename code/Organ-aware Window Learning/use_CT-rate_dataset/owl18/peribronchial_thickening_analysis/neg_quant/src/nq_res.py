"""resolution facts for the wall-thickness features (read-only: quant_raw.pkl, nodule_feats/cases/*.npz zooms, file sizes of a 300-case sample)"""
import glob, os, numpy as np, pandas as pd, json
Q = pd.read_pickle("../fibrosis_analysis/work/quant_raw.pkl")
out = {}
for c in ["a_aw_wt_med_all","a_aw_wt_p90_all","a_aw_wt_med_p30","a_aw_wt_p90_p30","a_aw_wtr_med_all","a_aw_dlum_med_all","a_aw_dlum_med_p30"]:
    v = Q[c].dropna(); vc = v.round(4).value_counts()
    out[c] = {"n_unique": int(v.nunique()), "top": {str(k): int(n) for k, n in vc.head(8).items()}}
print(json.dumps(out, indent=1, ensure_ascii=False))
Z = []
fs = sorted(glob.glob("../nodule_feats/cases/*.npz"))
for f in fs:
    z = np.load(f, allow_pickle=True); Z.append(z["zooms"])
Z = np.array(Z); print("zooms n", len(Z)); print(pd.DataFrame(Z, columns=["x","y","z"]).describe(percentiles=[.05,.25,.5,.75,.95]).round(3).to_string())
print("z<=1.0", (Z[:,2] <= 1.01).mean(), "z<=1.5", (Z[:,2] <= 1.51).mean(), "z>=2", (Z[:,2] >= 1.99).mean())
import sys; sys.path.insert(0, "../nodule_feats/src")
CT = "/media/daikso/CTDATA/CT-RATE/dataset"
rng = np.random.default_rng(0); ids = [os.path.basename(f)[:-4] for f in rng.choice(fs, 300, replace=False)]
sz = []
for cid in ids:
    sp, n = cid.split("_")[:2]; s = cid.split("_")[2]; TF = "train_fixed" if sp == "train" else "valid_fixed"
    p = f"{CT}/{TF}/{sp}_{n}/{sp}_{n}_{s}/{cid}.nii.gz"
    if os.path.exists(p): sz.append(os.path.getsize(p))
sz = np.array(sz) / 2**20; print("nii.gz MiB sample n", len(sz), "mean", sz.mean().round(1), "median", np.median(sz).round(1), "-> 25,692 cases TB", (sz.mean() * 25692 / 2**20).round(2))
print(open("/media/daikso/Tony/CT-rate/owl18/masks/class_map.json").read()[:600])
