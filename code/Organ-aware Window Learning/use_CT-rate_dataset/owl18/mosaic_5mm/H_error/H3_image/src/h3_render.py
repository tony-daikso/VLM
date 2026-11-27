#!/usr/bin/env python3
"""H3 image error review for mosaic_attenuation_pattern (D_best train OOF), pure 5 mm.
image: all5mm vol5 (load_vol5) ; mask: 5 mm TS masks (nod5/masks5 or G from_ct copy of all5mm/features/masks).
CPU only.  Audit hook forbids thin / test / valid paths.  Asserts z spacing == 5 mm per case."""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "masks_thin", "out_thin", "_thin.", "/thin/",
          "mosaic_attenuation_analysis", "test_locked", "valid_fixed", "valid_reports", "validation_", "/det5mm/")


def _audit(ev, args):
    if ev == "open" and args and not isinstance(args[0], int):
        p = os.fsdecode(args[0])
        for f in FORBID:
            if f in p:
                raise PermissionError(f"H3 5mm guard: forbidden {p}")


sys.addaudithook(_audit)
os.nice(10)
import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T = Path("/home/daikso_spark/Desktop/Tony")
H = T / "mosaic_5mm/H_error/H3_image"
A5 = T / "all5mm"
G = T / "mosaic_5mm/G_dethead/work/from_ct/media/daikso/Tony/CT-rate/owl18/all5mm"
MIL = T / "mosaic_5mm/F_MIL"
sys.path.insert(0, str(A5 / "src"))
SPF = 0.75


def paths(v):
    for vd, md in ((A5 / "vol5", T / "nod5/masks5"), (G / "vol5", G / "features/masks")):
        for ext in (".npz", ".nii.gz"):
            p = vd / f"{v}{ext}"
            if p.exists() and (md / f"{v}.nii.gz").exists():
                return p, md / f"{v}.nii.gz"
    return None, None


def select():
    s = pd.read_csv(H / "in/D_best_oof.csv")
    t = pd.read_csv(H / "in/lung5mm_table.csv")
    d = s.merge(t[["volume_name", "label", "status", "age", "sex", "lung_ml_5mm", "mask_qc_bad", "whole_p50", "s5"]],
                on="volume_name")
    d = d[(d.split == "train") & d.label.notna()].copy()
    assert d.volume_name.str.startswith("train_").all()
    neg = d[d.label == 0].sort_values("score", ascending=False)
    pos = d[d.label == 1].sort_values("score")
    rng = np.random.default_rng(0)
    fp = neg.head(40).assign(grp="FP")
    fn = pos.head(40).assign(grp="FN")
    # typical TP: positives with score between 60th-90th pct of positives; typical TN: negatives in 10th-40th pct of negatives
    pq = pos.score.quantile([.6, .9]).values
    tp = pos[(pos.score >= pq[0]) & (pos.score <= pq[1])]
    tp = tp.iloc[rng.choice(len(tp), 20, replace=False)].assign(grp="TP")
    nq = neg.score.quantile([.1, .4]).values
    tn = neg[(neg.score >= nq[0]) & (neg.score <= nq[1])]
    tn = tn.iloc[rng.choice(len(tn), 20, replace=False)].assign(grp="TN")
    c = pd.concat([fp, fn, tp, tn])
    c["rank_in_grp"] = c.groupby("grp").cumcount() + 1
    # MIL attention
    mo = pd.read_csv(MIL / "runs/pilot_spark/oof.csv")
    c["mil_logit"] = c.volume_name.map(dict(zip(mo.volume, mo.logit)))
    c.to_csv(H / "in/cases.csv", index=False)
    print(c.groupby("grp").agg(n=("score", "size"), smin=("score", "min"), smax=("score", "max"),
                               mil=("mil_logit", lambda x: x.notna().sum())))
    return c


def mil_att():
    out = {}
    for k in range(5):
        o = pd.read_csv(MIL / f"runs/pilot_spark/oof_fold{k}.csv")
        a = np.load(MIL / f"runs/pilot_spark/att_oof_fold{k}.npy").astype(np.float32)
        assert len(o) == len(a), (k, len(o), a.shape)
        for v, row in zip(o.volume.values, a):
            out[v] = row
    return out


ATT = None


def render(row):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    from scipy import ndimage as ndi
    from a5_prep import load_vol5
    from PIL import Image
    v = row["volume_name"]
    out = H / "png" / f"{row['grp']}_{int(row['rank_in_grp']):02d}_{v}.png"
    if out.exists():
        return v, "skip", str(out)
    try:
        ip, mp = paths(v)
        assert ip is not None, "no 5mm files"
        img = load_vol5(ip)
        m = nib.load(str(mp))
        z = np.array(img.header.get_zooms()[:3], float)
        mz = m.header.get_zooms()
        assert abs(z[2] - 5.0) < 1e-3, f"image z {z}"
        assert abs(float(mz[2]) - 5.0) < 1e-3, f"mask z {mz}"
        assert nib.aff2axcodes(img.affine) == ("R", "A", "S")
        hu = np.asarray(img.dataobj).astype(np.float32)
        lab = np.asarray(m.dataobj).astype(np.uint8)
        assert lab.shape == hu.shape and np.allclose(m.affine, img.affine, atol=1e-3)
        lung = (lab >= 10) & (lab <= 14)
        zs = np.nonzero(lung.any((0, 1)))[0]
        z0, z1 = zs[0], zs[-1]
        ks = [int(round(z0 + f * (z1 - z0))) for f in (0.2, 0.5, 0.8)][::-1]  # upper, mid, lower (RAS: high z = superior)
        # in-plane crop around lung
        xs = np.nonzero(lung.any((1, 2)))[0]; ys = np.nonzero(lung.any((0, 2)))[0]
        pad = int(15 / z[0])
        sx = slice(max(xs[0] - pad, 0), min(xs[-1] + pad + 1, hu.shape[0]))
        sy = slice(max(ys[0] - pad, 0), min(ys[-1] + pad + 1, hu.shape[1]))
        # attention top-10% (13 of 128) patches mapped to vol5 voxel coords
        apts = []
        a = ATT.get(v) if ATT is not None else None
        if a is not None:
            mf = np.load(MIL / "work/meta" / f"{v}.npz")
            assert abs(float(mf["zooms"][2]) - 5.0) < 1e-3
            # reproduce f_extract crop origin
            lab2 = lab.copy(); lab2[(lab2 < 10) | (lab2 > 14)] = 0
            lo = []
            for ax in range(3):
                aa = np.nonzero(lab2.any(axis=tuple(i for i in range(3) if i != ax)))[0]; lo.append(int(aa[0]))
            mxy = [int(np.ceil(70 / z[i])) for i in range(2)]
            ox, oy, oz = max(lo[0] - mxy[0], 0), max(lo[1] - mxy[1], 0), lo[2]
            top = np.argsort(-a)[:13]
            for i in top:
                vx = ox + (mf["cx"][i] + 0.5) * SPF / z[0] - 0.5
                vy = oy + (mf["cy"][i] + 0.5) * SPF / z[1] - 0.5
                vz = oz + int(mf["slab"][i])
                apts.append((vx, vy, vz, float(a[i]), int(mf["lobe"][i])))
        fig = plt.figure(figsize=(16, 8.4), dpi=80)
        gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.8], wspace=0.02, hspace=0.06, left=0.005, right=0.995, bottom=0.005, top=0.92)
        lv = hu[lung]; p50 = float(np.median(lv)); NL = float(np.clip(round(p50 / 10) * 10, -900, -550))
        ext = [sx.start * z[0], sx.stop * z[0], sy.start * z[1], sy.stop * z[1]]

        def ax_show(ax, k, W, L, title):
            sl = hu[sx, sy, k].T
            ax.imshow(sl, cmap="gray", vmin=L - W / 2, vmax=L + W / 2, origin="lower", aspect=z[1] / z[0],
                      interpolation="bilinear")
            ax.contour(lung[sx, sy, k].T, levels=[0.5], colors="#00c8ff", linewidths=0.6, origin="lower")
            if apts:
                pts = [p for p in apts if abs(p[2] - k) <= 1]
                for p in pts:
                    ax.add_patch(plt.Rectangle((p[0] - sx.start - 24 / z[0], p[1] - sy.start - 24 / z[1]),
                                               48 / z[0], 48 / z[1], fill=False, ec="#ff3030" if p[2] == k else "#ffb000",
                                               lw=0.9))
            ax.set_title(title, fontsize=9, pad=2)
            ax.axis("off")
        names = ["upper", "mid", "lower"]
        for j, k in enumerate(ks):
            ax_show(fig.add_subplot(gs[0, j]), k, 1500, -600, f"{names[j]} z={k}  lung W1500/L-600")
            ax_show(fig.add_subplot(gs[1, j]), k, 400, NL, f"{names[j]} z={k}  narrow W400/L{NL:.0f} (case-median lung HU)")
        # coronal through lung centroid (y)
        yc = int(np.round(np.nonzero(lung)[1].mean()))
        cor = hu[sx, yc, :].T
        axc = fig.add_subplot(gs[0, 3])
        axc.imshow(cor, cmap="gray", vmin=-1350, vmax=150, origin="lower", aspect=z[2] / z[0], interpolation="bilinear")
        axc.contour(lung[sx, yc, :].T, levels=[0.5], colors="#00c8ff", linewidths=0.6, origin="lower")
        for k in ks:
            axc.axhline(k, color="y", lw=0.4, ls=":")
        if apts:
            for p in apts:
                if abs(p[1] - yc) * z[1] <= 15:
                    axc.plot(p[0] - sx.start, p[2], "s", mfc="none", mec="#ff3030", ms=5, mew=0.8)
        axc.set_title(f"coronal y={yc} W1500/L-600", fontsize=9, pad=2); axc.axis("off")
        axn = fig.add_subplot(gs[1, 3])
        axn.imshow(cor, cmap="gray", vmin=NL - 200, vmax=NL + 200, origin="lower", aspect=z[2] / z[0], interpolation="bilinear")
        axn.contour(lung[sx, yc, :].T, levels=[0.5], colors="#00c8ff", linewidths=0.6, origin="lower")
        if apts:   # all top-att patches projected on coronal (z vs x)
            axn.scatter([p[0] - sx.start for p in apts], [p[2] for p in apts], s=10, c="#ff3030", marker="x", lw=0.8)
        axn.set_title(f"coronal narrow W400/L{NL:.0f} (x = all top-10% att, projected)", fontsize=7, pad=2); axn.axis("off")
        mil = row.get("mil_logit")
        milt = f"MIL logit {mil:+.2f}" if pd.notna(mil) else "MIL n/a"
        attt = "red box = MIL att top10% (same slab), orange = +-1 slab" if apts else "no MIL attention for this case"
        lab_s = "POS" if row["label"] == 1 else "NEG"
        sx_ = row["sex"] if isinstance(row["sex"], str) else "?"
        fig.suptitle(f"{row['grp']} #{int(row['rank_in_grp'])}  {v}   D_best={row['score']:.3f}  label={lab_s} ({row['status']})  "
                     f"age {row['age']:.0f} {sx_}  lung {row['lung_ml_5mm'] / 1000:.2f} L  p50 {row['whole_p50']:.0f} HU  "
                     f"{milt}{'  QC-BAD' if row['mask_qc_bad'] else ''}\n5 mm vol5 + 5 mm TS lung mask (cyan); {attt}",
                     fontsize=9, y=0.995)
        tmp = str(out) + ".tmp.png"
        fig.savefig(tmp, dpi=80, facecolor="white")
        plt.close(fig)
        im = Image.open(tmp).convert("L") if False else Image.open(tmp).convert("RGB")
        im = im.quantize(colors=48, method=Image.Quantize.MEDIANCUT)
        im.save(out, optimize=True)
        os.remove(tmp)
        sz = out.stat().st_size
        return v, f"ok {sz // 1024}KB att={len(apts)} z={z.tolist()}", str(out)
    except Exception as e:
        import traceback
        return v, f"fail {type(e).__name__}: {e} {traceback.format_exc()[-300:]}", ""


def init():
    global ATT
    os.nice(0)
    ATT = mil_att()


if __name__ == "__main__":
    c = select()
    if len(sys.argv) > 1 and sys.argv[1] == "select":
        sys.exit()
    rows = c.to_dict("records")
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        rows = rows[1:2] + rows[43:44]
    (H / "png").mkdir(exist_ok=True)
    res = []
    with Pool(int(os.environ.get("NW", "4")), initializer=init) as p:
        for r in p.imap_unordered(render, rows):
            print(r[:2], flush=True); res.append(r)
    json.dump(res, open(H / "render_log.json", "w"), indent=1)
