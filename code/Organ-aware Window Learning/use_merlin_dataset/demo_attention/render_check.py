"""Sanity PNG: axial + coronal slice through the hotspot, case-grid CT (W400/L40) with the attention map overlaid
(diverging, 0 = transparent) and the finding's unit outlines. usage: python render_check.py <cases_dir> <att_dir> <id> <finding> <out.png>"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

cases, attd, cid, f, out = sys.argv[1:6]
ct = np.asanyarray(nib.load(f"{cases}/{cid}/ct.nii.gz").dataobj).astype(np.float32)
att = np.asanyarray(nib.load(f"{attd}/{cid}/att_{f}.nii.gz").dataobj)
lab = np.asanyarray(nib.load(f"{attd}/{cid}/units_label.nii.gz").dataobj)
m = json.load(open(f"{attd}/{cid}/attention_meta.json"))[f]
i, j, k = m["hotspot_ijk_case_grid"]
v = np.nanmax(np.abs(att)) or 1
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
for a, (c, h, title) in zip(ax, ((ct[:, :, k], att[:, :, k], f"axial z={k}"), (ct[:, j, :], att[:, j, :], f"coronal y={j}"))):
    c, h = c[::-1], h[::-1]                       # radiological view: patient right on screen left
    a.imshow(np.clip((c.T - (40 - 200)) / 400, 0, 1), cmap="gray", origin="lower")
    hm = np.ma.masked_where(h.T == 0, h.T)
    im = a.imshow(hm, cmap="RdBu_r", vmin=-v, vmax=v, alpha=0.55, origin="lower")
    ii = ct.shape[0] - 1 - i
    a.plot(*(([ii], [j]) if "axial" in title else ([ii], [k])), "g+", ms=18, mew=2)
    a.set_title(f"{cid} {f} prob={m['prob']} {title}  (image left = patient right)")
    a.axis("off")
fig.colorbar(im, ax=ax, shrink=0.6, label="local logit")
fig.suptitle(f"hotspot {m['hotspot_ras']}; top units " +
             ", ".join(f"{u['key']}:{u['contrib']:.2f}" for u in m["units"][:4]))
plt.savefig(out, dpi=80, bbox_inches="tight")
