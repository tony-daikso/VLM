#!/usr/bin/env python3
"""all5mm: reproduction check / 5 mm-vs-thin comparison of RADAR + OWL embeddings for given ids.
usage: python a5_cmp.py <out_dir> <ref_root> id1 id2 ...   (ref_root has A6000/ctrate_radar/embeddings and CT-rate/owl18/emb)"""
import sys
import numpy as np
out, ref, ids = sys.argv[1], sys.argv[2], sys.argv[3:]
cos = lambda a, b: float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
for i in ids:
    a = np.load(f"{out}/radar/{i}.npz"); b = np.load(f"{ref}/A6000/ctrate_radar/embeddings/{i}.npz")
    pr = a["organ_present"] & b["organ_present"]
    oc = [cos(a["organ_emb"][k].astype(float), b["organ_emb"][k].astype(float)) for k in np.where(pr)[0]]
    s = (f"{i} RADAR whole cos {cos(a['whole_emb'].astype(float), b['whole_emb'].astype(float)):.4f}; organs present "
         f"{int(a['organ_present'].sum())}/{int(b['organ_present'].sum())} both {int(pr.sum())}, organ cos median {np.median(oc):.4f} min {min(oc):.4f}")
    for w in ("baseline", "lung_L-600_W1500", "mediastinal_L40_W400", "bone_L400_W1800"):
        x = np.load(f"{out}/owl/emb/{w}/{i}.npz"); y = np.load(f"{ref}/CT-rate/owl18/emb/{w}/{i}.npz")
        p = x["organ_present"] & y["organ_present"]
        c = [cos(x["emb"][k].astype(float), y["emb"][k].astype(float)) for k in np.where(p)[0]]
        s += f" | OWL {w.split('_')[0]} units {int(x['organ_present'].sum())}/{int(y['organ_present'].sum())} cos med {np.median(c):.4f} min {min(c):.4f}"
    print(s, flush=True)
