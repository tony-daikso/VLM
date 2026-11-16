"""Pilot sanity checks on prep / patches / emb (no labels, no classification).

usage: python src/pilot_qc.py --config config/config_pilot.yaml [--n-png 6]
Writes <pilot>/qc/*.png and <pilot>/qc/qc_report.md  (qc dir = output_dir/../../qc).
prep arrays are in nnU-Net order (z, y, x) of a RAS+ volume: x index grows to patient RIGHT, y to ANTERIOR, z to SUPERIOR.
PNGs are drawn in radiological convention (patient right on image left, anterior / superior on top).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_cfg, read_plans, unit_names
from extract import crop, window_key
from windowing import apply_window


def md(df, floatfmt="{:.3f}"):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def orient_png(cfg, cid, names, path):
    p = np.load(cfg["out"] / "prep" / f"{cid}.npz")
    hu, units = p["hu"], p["units"]
    info = json.loads((cfg["out"] / "patches" / f"{cid}.json").read_text())["units"]
    hz, hy, hx = [int(round(c)) for c in info["heart"]["centroid"]]
    cmap = plt.get_cmap("tab20", len(names))
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.5))
    views = [("axial @ heart centroid", hu[hz][::-1, ::-1], units[hz][::-1, ::-1], ("R", "L", "A", "P")),
             ("coronal @ heart centroid", hu[:, hy][::-1, ::-1], units[:, hy][::-1, ::-1], ("R", "L", "S", "I")),
             ("sagittal @ heart centroid", hu[:, :, hx][::-1, ::-1], units[:, :, hx][::-1, ::-1], ("A", "P", "S", "I"))]
    for a, (ttl, im, um, (l, r, t, b)) in zip(ax, views):
        a.imshow(np.clip(im, -1000, 400), cmap="gray", vmin=-1000, vmax=400, interpolation="nearest")
        ov = np.ma.masked_where(um == 0, um - 1)
        a.imshow(ov, cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, alpha=0.45, interpolation="nearest")
        for k, u in enumerate(names):
            ys, xs = np.nonzero(um == k + 1)
            if len(ys) >= 12:
                a.text(xs.mean(), ys.mean(), u.replace("lung_", "").replace("_lobe", ""), color="white", fontsize=7,
                       ha="center", va="center", bbox=dict(facecolor="black", alpha=0.5, pad=0.5, lw=0))
        kw = dict(color="yellow", fontsize=16, fontweight="bold", transform=a.transAxes, ha="center", va="center")
        a.text(0.03, 0.5, l, **kw); a.text(0.97, 0.5, r, **kw); a.text(0.5, 0.96, t, **kw); a.text(0.5, 0.04, b, **kw)
        a.set_title(ttl); a.axis("off")
    fig.suptitle(f"{cid}  prep shape (z,y,x)={hu.shape}  3 mm RAS; letters = patient side from the affine", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig)


def window_png(cfg, cid, unit, names, norm, P, path):
    p = np.load(cfg["out"] / "prep" / f"{cid}.npz")
    info = json.loads((cfg["out"] / "patches" / f"{cid}.json").read_text())["units"][unit]
    t = max(info["tiles"], key=lambda t: t["n_vox"])
    h = crop(p["hu"], t["start"], P, cfg["pad_hu"])
    m = crop(p["units"], t["start"], P, 0) == names.index(unit) + 1
    z = int(np.argmax(m.sum((1, 2))))
    W = cfg["windows"]
    fig, ax = plt.subplots(2, len(W), figsize=(4.2 * len(W), 8))
    for j, (wn, w) in enumerate(W.items()):
        x = apply_window(h, w, norm)
        ax[0, j].imshow(x[z][::-1, ::-1], cmap="gray", interpolation="nearest")
        ax[0, j].contour(m[z][::-1, ::-1], levels=[0.5], colors="r", linewidths=0.6)
        ax[0, j].set_title(f"{wn}: [{x.min():.2f}, {x.max():.2f}]"); ax[0, j].axis("off")
        ax[1, j].hist(x[m].ravel(), bins=60, color="C1", alpha=0.8, label=f"{unit} mask")
        ax[1, j].hist(x[~m].ravel(), bins=60, color="C0", alpha=0.35, label="rest of patch")
        ax[1, j].set_yscale("log"); ax[1, j].legend(fontsize=7); ax[1, j].set_xlabel("network input value")
    fig.suptitle(f"{cid} / {unit}: patch {P} axial slice with most mask voxels; red = unit mask", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-png", type=int, default=6)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    plans = read_plans(cfg)
    names, P, norm = unit_names(cfg), plans["patch_size"], plans["norm"]
    qc = cfg["out"].parent.parent / "qc"
    qc.mkdir(exist_ok=True)
    ids = sorted(p.stem for p in (cfg["out"] / "patches").glob("*.json"))
    R = [f"# pilot QC ({len(ids)} cases, {cfg['out']})\n", f"nnU-Net norm: {norm}\n"]

    # ---------- 1. units: presence, voxels, tiles; geometry; HU inside the mask
    rows, geo, shapes = [], [], []
    hu_in = {u: [] for u in names}
    winrows = []
    lung = [u for u in names if u.startswith("lung_")]
    bone = ["thoracic_spine", "ribs_left", "ribs_right", "sternum"]
    soft = ["heart", "aorta", "great_vessels", "esophagus", "stomach", "pulmonary_vein"]
    for cid in ids:
        info = json.loads((cfg["out"] / "patches" / f"{cid}.json").read_text())
        shapes.append(info["shape"])
        p = np.load(cfg["out"] / "prep" / f"{cid}.npz")
        hu, units = p["hu"], p["units"]
        c = {}
        for k, u in enumerate(names):
            d = info["units"][u]
            tl = d.get("tiles", [])
            rows.append(dict(id=cid, unit=u, present=d["present"], voxels=d["voxels"], n_tiles=len(tl),
                             min_tile_vox=min([t["n_vox"] for t in tl], default=0),
                             tile_cover=sum(t["n_vox"] for t in tl) / max(d["voxels"], 1),
                             tile_oob=float(np.mean([any(s < 0 or s + q > n for s, q, n in zip(t["start"], P, hu.shape)) for t in tl])) if tl else np.nan))
            if d["voxels"]:
                c[u] = d["centroid"]
                v = hu[units == k + 1].astype(np.float32)
                hu_in[u].append(np.median(v))
                for grp, wn in ((lung, "lung"), (bone, "bone"), (soft, "mediastinal")):
                    if u in grp:
                        for w2, w in cfg["windows"].items():
                            if w.get("type") == "baseline":
                                lo, hi = norm["percentile_00_5"], norm["percentile_99_5"]
                            else:
                                lo, hi = w["level"] - w["width"] / 2, w["level"] + w["width"] / 2
                            f = np.clip((v - lo) / (hi - lo), 0, 1)
                            winrows.append(dict(group=wn + "_units", window=w2, sat_lo=float((v <= lo).mean()),
                                                sat_hi=float((v >= hi).mean()), p05=float(np.percentile(f, 5)),
                                                p50=float(np.median(f)), p95=float(np.percentile(f, 95)), std01=float(f.std())))
        g = dict(id=cid)
        if "heart" in c and "thoracic_spine" in c:
            g["heart_left_of_spine"] = c["heart"][2] < c["thoracic_spine"][2]
            g["heart_minus_spine_x_mm"] = (c["heart"][2] - c["thoracic_spine"][2]) * 3
            g["sternum_anterior_to_spine"] = c["sternum"][1] > c["thoracic_spine"][1] if "sternum" in c else np.nan
        if "stomach" in c and "thoracic_spine" in c:
            g["stomach_left_of_spine"] = c["stomach"][2] < c["thoracic_spine"][2]
        if "lung_upper_lobe_left" in c and "lung_upper_lobe_right" in c:
            g["left_lung_label_on_left"] = c["lung_upper_lobe_left"][2] < c["lung_upper_lobe_right"][2]
        if "trachea" in c and "heart" in c:
            g["trachea_above_heart"] = c["trachea"][0] > c["heart"][0]
        if "stomach" in c and "heart" in c:
            g["heart_above_stomach"] = c["heart"][0] > c["stomach"][0]
        if "lung_upper_lobe_left" in c and "lung_lower_lobe_left" in c:
            g["upper_lobe_above_lower"] = c["lung_upper_lobe_left"][0] > c["lung_lower_lobe_left"][0]
        geo.append(g)
    df = pd.DataFrame(rows)
    df.to_csv(qc / "unit_stats_per_case.csv", index=False)
    s = df.groupby("unit", sort=False).agg(present_rate=("present", "mean"), vox_min=("voxels", "min"),
                                           vox_p5=("voxels", lambda x: x.quantile(0.05)), vox_median=("voxels", "median"),
                                           tiles_1=("n_tiles", lambda x: (x == 1).mean()), tiles_2=("n_tiles", lambda x: (x == 2).mean()),
                                           tiles_ge3=("n_tiles", lambda x: (x >= 3).mean()), tiles_max=("n_tiles", "max"),
                                           min_tile_vox=("min_tile_vox", "min"), tile_cover_min=("tile_cover", "min"),
                                           tile_oob_rate=("tile_oob", "mean")).reset_index()
    s["hu_median_in_mask(med over cases)"] = [float(np.median(hu_in[u])) if hu_in[u] else np.nan for u in s.unit]
    s["hu_median_in_mask(min..max)"] = [f"{min(hu_in[u]):.0f}..{max(hu_in[u]):.0f}" if hu_in[u] else "" for u in s.unit]
    sh = np.array(shapes)
    R += [f"prep shape (z,y,x) median {np.median(sh, 0).tolist()}, min {sh.min(0).tolist()}, max {sh.max(0).tolist()}; patch {P}\n",
          "## 1. units\n", md(s), "",
          "not present (case, unit, voxels): " + str([(r.id, r.unit, r.voxels) for r in df[~df.present].itertuples()]), "",
          "tile_cover = sum of tile n_vox / unit voxels (>1 when tiles overlap); tile_oob_rate = tiles reaching outside the volume (padded with pad_hu)\n"]
    gd = pd.DataFrame(geo)
    gd.to_csv(qc / "geometry_checks.csv", index=False)
    R += ["## 2. orientation (unit centroids in RAS index space; x grows to patient right)\n"]
    for col in gd.columns:
        if gd[col].dtype == bool or gd[col].dtype == object and col != "id":
            v = gd[col].dropna().astype(bool)
            R.append(f"- {col}: {int(v.sum())}/{len(v)}" + ("" if v.all() else f"  FAIL ids: {gd.id[gd[col] == False].tolist()}"))  # noqa: E712
    R.append(f"- heart centroid minus spine centroid along x, mm (negative = patient left): median {gd.heart_minus_spine_x_mm.median():.1f}, "
             f"min {gd.heart_minus_spine_x_mm.min():.1f}, max {gd.heart_minus_spine_x_mm.max():.1f}\n")

    # ---------- 3. windows
    wd = pd.DataFrame(winrows).groupby(["group", "window"], sort=False).mean().reset_index()
    R += ["## 3. windows: HU inside the unit masks mapped to [0,1] by each window (mean over cases x units)\n",
          "sat_lo / sat_hi = fraction of mask voxels clipped at the window floor / ceiling; p05/p50/p95/std01 on the [0,1] scale\n", md(wd), ""]

    # ---------- 4. embeddings
    R += ["## 4. embeddings\n"]
    wk = [(n, window_key(n, w)) for n, w in cfg["windows"].items()]
    E = {}
    for n, k in wk:
        fs = sorted((cfg["out"] / "emb" / k).glob("*.npz"))
        zs = [np.load(f) for f in fs]
        E[n] = dict(ids=[f.stem for f in fs], emb=np.stack([z["emb"].astype(np.float32) for z in zs]),
                    present=np.stack([z["organ_present"] for z in zs]), raw=np.stack([z["raw_norm"] for z in zs]),
                    fb=np.stack([z["n_fallback"] for z in zs]), nt=np.stack([z["n_tiles"] for z in zs]))
        z0 = zs[0]
        dims, stages = z0["stage_dims"].tolist(), z0["stages_used"].tolist()
    e0 = E[wk[0][0]]
    R.append(f"files per window: { {n: len(E[n]['ids']) for n in E} }; emb shape per case {e0['emb'].shape[1:]}, stages {stages} dims {dims} (sum {sum(dims)})")
    R.append(f"same id order in every window: {all(E[n]['ids'] == e0['ids'] for n in E)}; emb ids == patches ids: {e0['ids'] == ids}")
    er = []
    off = np.cumsum([0] + dims)
    for n in E:
        e, pr = E[n]["emb"], E[n]["present"]
        ep = e[pr]
        r = dict(window=n, n_nan=int(np.isnan(e).sum()), n_inf=int(np.isinf(e).sum()),
                 present_but_zero=int((np.abs(ep).sum(1) == 0).sum()), absent_nonzero=int((np.abs(e[~pr]).sum(1) != 0).sum()),
                 n_fallback=int(E[n]["fb"].sum()))
        for j, st in enumerate(stages):
            nn = np.linalg.norm(ep[:, off[j]:off[j + 1]], axis=1)
            r[f"L2_stage{st}(mean)"] = float(nn.mean()); r[f"L2_stage{st}(min)"] = float(nn.min())
            r[f"rawnorm_stage{st}(mean)"] = float(E[n]["raw"][pr][:, j].mean())
        r["dim_std_over_cases(min)"] = float(min(e[pr[:, k], k].std(0).min() for k in range(len(names)) if pr[:, k].sum() > 2))
        r["dim_std_over_cases(mean)"] = float(np.mean([e[pr[:, k], k].std(0).mean() for k in range(len(names)) if pr[:, k].sum() > 2]))
        er.append(r)
    R += ["", md(pd.DataFrame(er), "{:.4f}"), "",
          "L2 per stage is after per-stage L2 normalisation and tile averaging (1.0 for single-tile units, <1 when tiles differ); rawnorm = norm before normalisation\n"]

    def cosmat(x):
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        return x @ x.T

    cr = []
    for k, u in enumerate(names):
        r = dict(unit=u)
        for n in E:
            x = E[n]["emb"][E[n]["present"][:, k], k]
            if len(x) < 3:
                continue
            c = cosmat(x)[np.triu_indices(len(x), 1)]
            r[f"{n} med"] = float(np.median(c)); r[f"{n} min"] = float(c.min()); r[f"{n} max"] = float(c.max())
        cr.append(r)
    R += ["### cosine similarity between different cases, same unit (448-d)\n", md(pd.DataFrame(cr)), ""]
    # centred cosine (remove the per-unit mean) and unit-vs-unit, window-vs-window
    n0 = "mediastinal" if "mediastinal" in E else wk[0][0]
    x = E[n0]["emb"]; pr = E[n0]["present"]
    mu = np.stack([x[pr[:, k], k].mean(0) for k in range(len(names))])
    cu = cosmat(mu)
    iu = np.triu_indices(len(names), 1)
    R.append(f"cosine between the mean embeddings of different units ({n0}): median {np.median(cu[iu]):.3f}, min {cu[iu].min():.3f}, max {cu[iu].max():.3f} "
             f"(max pair: {names[iu[0][cu[iu].argmax()]]} / {names[iu[1][cu[iu].argmax()]]})")
    cen = []
    for k in range(len(names)):
        xc = x[pr[:, k], k] - mu[k]
        cen.append(cosmat(xc)[np.triu_indices(len(xc), 1)])
    cen = np.concatenate(cen)
    R.append(f"after removing each unit's mean ({n0}): case-vs-case cosine median {np.median(cen):.3f}, p5 {np.percentile(cen, 5):.3f}, p95 {np.percentile(cen, 95):.3f}")
    wn = list(E)
    wr = []
    for i in range(len(wn)):
        for j in range(i + 1, len(wn)):
            a_, b_ = E[wn[i]]["emb"], E[wn[j]]["emb"]
            m = E[wn[i]]["present"]
            cs = (a_[m] * b_[m]).sum(1) / (np.linalg.norm(a_[m], axis=1) * np.linalg.norm(b_[m], axis=1))
            wr.append(f"{wn[i]} vs {wn[j]}: {np.median(cs):.3f} [{cs.min():.3f}, {cs.max():.3f}]")
    R += ["cosine same case + unit, different windows (median [min, max]): " + "; ".join(wr), ""]
    # identical embeddings anywhere?
    flat = x[pr]
    cc = cosmat(flat); np.fill_diagonal(cc, 0)
    R.append(f"largest cosine between any two different (case, unit) embeddings ({n0}): {cc.max():.5f}; pairs > 0.9999: {int((cc > 0.9999).sum() // 2)}\n")
    lg = cfg["out"] / "extract_log.csv"
    if lg.exists():
        el = pd.read_csv(lg)
        R += ["## 5. extract log\n", el.describe().T.to_string(), ""]

    # ---------- PNGs
    pick = ids[:: max(1, len(ids) // a.n_png)][: a.n_png]
    for cid in pick:
        orient_png(cfg, cid, names, qc / f"orient_{cid}.png")
    for cid, u in ((pick[0], "lung_lower_lobe_right"), (pick[1], "thoracic_spine"), (pick[2], "heart")):
        window_png(cfg, cid, u, names, norm, P, qc / f"windows_{cid}_{u}.png")
    R.append("PNGs: " + ", ".join(sorted(p.name for p in qc.glob("*.png"))))
    (qc / "qc_report.md").write_text("\n".join(R))
    print("\n".join(R))


if __name__ == "__main__":
    main()
