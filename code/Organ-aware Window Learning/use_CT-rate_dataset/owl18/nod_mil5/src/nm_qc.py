#!/usr/bin/env python3
"""nod_mil5 pilot QC figures (figs/qc_<id>.png): 8 cases (5 確定 with a high-pmax det5v2 candidate of different sizes,
2 可能, 1 明確否認).  Panels: (a) axial 5 mm slab at the top candidate with lung contour, kept grid boxes of that slab
(yellow) and boxes containing the candidate (red), candidate circle (cyan, eqd); (b) coronal reformat through the candidate
(z = 5 mm slabs) with lung contour and the kept patch centres of the patches crossing that row (z coverage); (c) axial
lung max-projection coloured by how many kept patches cover each pixel; bottom: up to 4 patches containing the candidate,
the 3 channels (slab s-1, s, s+1) each.  det5v2 positions are for QC only."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_common as C  # noqa: E402
import nm_cover as V  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

FIG = f"{C.ROOT}/figs"


def win(a):
    return np.clip((a.astype(np.float32) - C.HU0) / (C.HU1 - C.HU0), 0, 1)


def pick():
    R = pd.read_csv(f"{C.ROOT}/tables/cover_cases.csv")
    NR = pd.read_csv(f"{C.ROOT}/tables/cover_nodules.csv")
    best = NR.sort_values("pmax", ascending=False).drop_duplicates("volume")
    d = best[(best.y == 2) & (best.pmax >= 0.8)]
    out = []
    for st, n in (("<5 mm", 1), ("5-10 mm", 2), (">10 mm", 2)):
        out += list(d[d.stratum == st].sort_values("volume").volume.iloc[::7][:n])
    out += list(R[(R.y == 1)].sort_values("volume").volume.iloc[[3, 50]])
    out += list(R[(R.y == 0) & R.deny].sort_values("volume").volume.iloc[[5]])
    return out


def fig_case(vol, y):
    m = np.load(f"{C.ROOT}/work/meta/{vol}.npz")
    W = win(np.load(f"{C.ROOT}/work/crops/{vol}.npy"))
    S, X, Y = W.shape
    lung = np.unpackbits(m["lung_pack"])[:S * X * Y].reshape(S, X, Y).astype(bool)
    G = m["grid"].astype(int)
    d = C.load_det(vol)
    sel = d["pmax"] >= 0.5
    if sel.any():
        j = int(np.argmax(np.where(sel, d["pmax"], -1)))
        cs, cx, cy = C.det_to_crop({k: v[[j]] for k, v in d.items()}, m)
        cs, cx, cy = float(cs[0]), float(cx[0]), float(cy[0])
        eq, pm = float(d["eqd_mm"][j]), float(d["pmax"][j])
        cont = V.contain(G, cs, cx, cy, "any")
    else:
        cs, cx, cy = S // 2, X / 2, Y / 2
        eq = pm = None
        cont = np.zeros(len(G), bool)
    zs = int(np.clip(np.rint(cs), 1, S - 2))
    fig = plt.figure(figsize=(18, 13))
    gs = fig.add_gridspec(3, 6, height_ratios=[2.2, 1, 1])
    ax = fig.add_subplot(gs[0, 0:2])
    ax.imshow(W[zs].T, cmap="gray", origin="lower", vmin=0, vmax=1)
    ax.contour(lung[zs].T.astype(float), [0.5], colors="lime", linewidths=0.8, origin="lower")
    g = G[G[:, 0] == zs]
    for s, x0, y0 in g:
        ax.add_patch(Rectangle((x0 - .5, y0 - .5), C.PS, C.PS, fill=False, ec="yellow", lw=0.5, alpha=0.5))
    for s, x0, y0 in G[cont & (G[:, 0] == zs)]:
        ax.add_patch(Rectangle((x0 - .5, y0 - .5), C.PS, C.PS, fill=False, ec="red", lw=1.4))
    if eq is not None:
        ax.add_patch(Circle((cx, cy), max(eq / 2 / C.SP, 3), fill=False, ec="cyan", lw=1.2))
    ax.set_title(f"axial slab {zs}/{S} (5 mm): {len(g)} kept patches on this slab (yellow, 64 px = 44.8 mm, stride 32)"
                 + (f"\nred = patches containing det5v2 candidate (eqd {eq:.1f} mm, pmax {pm:.2f}, cyan)" if eq else ""), fontsize=9)
    ax.axis("off")
    ax = fig.add_subplot(gs[0, 2:4])
    yr = int(np.clip(np.rint(cy), 0, Y - 1))
    ax.imshow(W[:, :, yr], cmap="gray", origin="lower", aspect=5.0 / C.SP, vmin=0, vmax=1)
    ax.contour(lung[:, :, yr].astype(float), [0.5], colors="lime", linewidths=0.8, origin="lower")
    gg = G[(G[:, 2] <= yr) & (yr < G[:, 2] + C.PS)]
    ax.plot(gg[:, 1] + C.PS / 2, gg[:, 0], "y.", ms=2, alpha=0.6)
    if eq is not None:
        ax.plot([cx], [cs], "o", mfc="none", mec="cyan", ms=10)
    ax.set_title(f"coronal reformat at crop row y={yr}: kept patch centres crossing it (yellow); z = 5 mm slabs", fontsize=9)
    ax.axis("off")
    ax = fig.add_subplot(gs[0, 4:6])
    cov = np.zeros((X, Y), np.int32)
    for s, x0, y0 in G:
        cov[x0:x0 + C.PS, y0:y0 + C.PS] += 1
    lm = lung.any(0)
    ax.imshow(W.max(0).T, cmap="gray", origin="lower", vmin=0, vmax=1)
    im = ax.imshow(np.ma.masked_where(~lm, cov).T, cmap="viridis", origin="lower", alpha=0.55)
    plt.colorbar(im, ax=ax, fraction=0.04)
    lc = float(json.loads(str(m["info"]))["lung_cov"])
    ax.set_title(f"axial MIP: # kept patches covering each pixel (summed over z)\nN = {len(G)} patches, lung voxels covered {lc:.3f}", fontsize=9)
    ax.axis("off")
    k = np.where(cont)[0]
    if len(k):
        dist = [abs(G[i, 0] - cs) * 10 + np.hypot(G[i, 1] + 32 - cx, G[i, 2] + 32 - cy) for i in k]
        k = k[np.argsort(dist)][:4]
    for t, i in enumerate(k):
        s, x0, y0 = G[i]
        for c in range(3):
            ax = fig.add_subplot(gs[1 + t // 2, (t % 2) * 3 + c])
            ax.imshow(W[s - 1 + c, x0:x0 + C.PS, y0:y0 + C.PS].T, cmap="gray", origin="lower", vmin=0, vmax=1)
            if c == 1 or abs(s - 1 + c - cs) < 0.5:
                ax.plot([cx - x0], [cy - y0], "c+", ms=8)
            ax.set_title(f"patch {t + 1} ch{c} = slab {s - 1 + c}" + (" (centre)" if c == 1 else ""), fontsize=8)
            ax.axis("off")
    lab = {0: "negative (explicit denial)", 1: "possible", 2: "definite"}[y]
    fig.suptitle(f"{vol}  label v3 = {y} ({lab})  crop {S}x{X}x{Y} (5 mm x 0.7 x 0.7 mm), HU window [{C.HU0:.0f}, {C.HU1:.0f}]",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{FIG}/qc_{vol}.png", dpi=80)
    plt.close(fig)
    return dict(volume=vol, y=y, N=len(G), k_any=int(cont.sum()), eqd=eq, pmax=pm, slab=zs)


def overview():
    E = pd.read_csv(f"{C.ROOT}/tables/extract_stats.csv")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].hist(E.n_patch, 50); axs[0].set_title(f"patches / case (median {E.n_patch.median():.0f})")
    axs[1].hist(E.mb_npy, 50); axs[1].set_title(f"crop int16 npy MB (median {E.mb_npy.median():.1f})")
    axs[2].hist(E.lung_cov, 50); axs[2].set_title(f"lung voxels covered by kept grid (median {E.lung_cov.median():.4f})")
    fig.tight_layout(); fig.savefig(f"{FIG}/overview_extract.png", dpi=80); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    overview()
    D = pd.read_csv(f"{C.ROOT}/work/cohort_pilot.csv").set_index("volume")
    rows = [fig_case(v, int(D.loc[v, "y"])) for v in pick()]
    print(pd.DataFrame(rows).to_string())
    pd.DataFrame(rows).to_csv(f"{C.ROOT}/tables/qc_cases.csv", index=False)
