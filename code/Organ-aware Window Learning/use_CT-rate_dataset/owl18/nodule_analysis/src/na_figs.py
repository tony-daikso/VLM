"""Slice PNGs at detector component locations for <=6 audit cases. Reads each CT once under the shared HDD flock.
usage: na_figs.py id:k[,k] id:k ...   (k = component row index in comps (argmax, sorted by eqd desc, 0 = largest))"""
import fcntl, gzip, sys
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

O = Path("/media/daikso/Tony/CT-rate/owl18")
A = O / "nodule_analysis"
CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
C = pd.read_pickle(A / "work/comps.pkl")
C = C[(C.src == "comps") & (C.lobe > 0)]
args = sys.argv[1:]
assert len(args) <= 6
for a in args:
    cid, ks = a.split(":")
    sp, n, s, _ = cid.split("_")
    assert sp == "train"
    p = CT / "train_fixed" / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{cid}.nii.gz"
    with open(O / "hdd.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            raw = open(p, "rb").read()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(raw)))
    hu = np.asanyarray(img.dataobj).astype(np.float32)
    zo = np.array(img.header.get_zooms()[:3])
    z = np.load(O / "nodule_feats/cases" / f"{cid}.npz")
    aff15 = z["aff"]
    cc = C[C.id == cid].sort_values("eqd_mm", ascending=False).reset_index(drop=True)
    ks = [int(k) for k in ks.split(",")]
    fig, axs = plt.subplots(len(ks), 2, figsize=(9, 4.6 * len(ks)), squeeze=False)
    for r, k in enumerate(ks):
        c = cc.iloc[k]
        w = aff15 @ np.array([c.cx / 1.5, c.cy / 1.5, c.cz / 1.5, 1.0])
        v = np.round(np.linalg.inv(img.affine) @ w)[:3].astype(int)
        v = np.clip(v, 0, np.array(hu.shape) - 1)
        sl = hu[:, :, v[2]].T
        for j, (ax, zoom) in enumerate(zip(axs[r], (False, True))):
            ax.imshow(np.clip(sl, -1200, 300), cmap="gray", origin="lower", vmin=-1200, vmax=300,
                      extent=(0, sl.shape[1] * zo[0], 0, sl.shape[0] * zo[1]))
            x, y = v[0] * zo[0], v[1] * zo[1]
            rad = max(c.ext_max_mm, 6)
            ax.add_patch(plt.Circle((x, y), rad, fill=False, color="red", lw=1))
            if zoom:
                ax.set_xlim(x - 35, x + 35); ax.set_ylim(y - 35, y + 35)
            ax.set_xticks([]); ax.set_yticks([])
        axs[r][0].set_title(f"{cid} comp{k}: eqd {c.eqd_mm:.1f} mm, ext {c.ext_max_mm:.1f} mm, pmean {c.pmean:.2f}, "
                            f"HU mean {c.hu_mean:.0f} / max {c.hu_max:.0f}, {c.lobe_name}", fontsize=8)
    fig.tight_layout()
    fig.savefig(A / "figs" / f"{cid}.png", dpi=110)
    plt.close(fig)
    print("saved", cid, ks)
