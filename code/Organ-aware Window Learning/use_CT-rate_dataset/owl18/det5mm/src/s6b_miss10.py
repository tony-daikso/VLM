#!/usr/bin/env python3
"""det5mm step 6b: spot-check thin-answer lesions >= 10 mm (in lung) of eval1k that the NEW 5 mm detector misses
(s6_det matching rule) - automatic category + figure per lesion:
  ignore_consolidation : the training-answer cleaning (s2_build.clean_label) put this component in ignore
                         (eqd > 30 mm and sphericity < .6) -> expected
  extrapulmonary       : the cleaning moved it to background (expected)
  fragment_or_small    : a new detection lies inside the lesion's extent (centre within eqd_thin) but fails the matching
                         rule (fragmented / under-measured)
  true_miss            : no new detection within eqd_thin of the centre
Also: whether the OLD detector matched it. Figures: det_eval/miss10/<k>_<cat>_<id>.png (thin 1.5 mm C + simulated 5 mm,
axial through the lesion, thin answer red, new detections green circles, old detections blue dashed).
"""
import os
import sys

import numpy as np
import pandas as pd

D5 = "/media/daikso/Tony/CT-rate/owl18/det5mm"
sys.path.insert(0, os.path.join(D5, "src"))
os.environ.setdefault("NE_CACHE", "/media/daikso/Tony/CT-rate/owl18/ft_cache")
import s2_build as B  # noqa: E402
import s6_det as S  # noqa: E402

OUT = os.path.join(D5, "det_eval", "miss10")
RS = 1.5


def unpack(p):
    import blosc2
    return blosc2.unpack_array2(open(p, "rb").read())


def analyse(v):
    mc = unpack(f"{S.MC}/{v}.b2")
    ct = S.comps(f"{S.THIN}/{v}.npz")
    if not len(ct):
        return []
    il = S.thin_inlung(ct, mc)
    big = ct[il & (ct[:, 2] >= 10)]
    if not len(big):
        return []
    cn, co = S.comps(f"{S.NEW}/{v}.npz"), S.comps(f"{S.OLD}/{v}.npz")
    dn = cn[(cn[:, 7] > 0) & (cn[:, 2] >= 3)]
    do = co[(co[:, 7] > 0) & (co[:, 2] >= 3)]
    fn, _ = S.match(big, dn)
    fo, _ = S.match(big, do)
    out = []
    if fn.all():
        return out
    z = np.load(f"{S.THIN}/{v}.npz")
    _, rows = B.clean_label(z["pnod"], z["lung"], mc)
    for r, found, fold in zip(big, fn, fo):
        if found:
            continue
        cen = r[9:12]
        cat_clean = "keep"
        if rows:
            d = [np.linalg.norm(np.array(x["com_mm"]) - cen) for x in rows]
            j = int(np.argmin(d))
            if d[j] < max(6, r[2] / 2):
                cat_clean = rows[j]["cat"]
        dist = np.linalg.norm(cn[:, 9:12] - cen, axis=1) if len(cn) else np.zeros(0)
        near = cn[dist <= r[2]] if len(cn) else cn
        if cat_clean == "consolidation_ignore":
            cat = "ignore_consolidation"
        elif cat_clean == "extrapulmonary":
            cat = "extrapulmonary"
        elif len(near):
            cat = "fragment_or_small"
        else:
            cat = "true_miss"
        out.append(dict(volume=v, eqd=round(r[2], 1), ext=round(r[8], 1), pmax=round(r[3], 2), hu_mean=round(r[5], 0), lobe_thin=int(r[7]),
                        cz=cen[0], cy=cen[1], cx=cen[2], clean_cat=cat_clean, cat=cat, old_found=bool(fold),
                        new_near_n=len(near), new_near_maxeqd=round(float(near[:, 2].max()), 1) if len(near) else 0.0))
    return out


def fig(r, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mp
    import ne_stage2_copy as NE
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "DejaVu Sans"]
    v = r["volume"]
    C = unpack(f"{os.environ['NE_CACHE']}/C/{v}.b2")
    x5 = NE.thick_slab(C, RS, 5.0)[0]
    pn = np.load(f"{S.THIN}/{v}.npz")["pnod"].astype(np.float32)
    cn, co = S.comps(f"{S.NEW}/{v}.npz"), S.comps(f"{S.OLD}/{v}.npz")
    z, y, x = (int(round(r[c] / RS)) for c in ("cz", "cy", "cx"))
    h = 40
    sl = (z, slice(max(y - h, 0), y + h), slice(max(x - h, 0), x + h))
    fig_, ax = plt.subplots(1, 2, figsize=(10, 5.4))
    for i, (img, nm) in enumerate(((C, "薄 1.5 mm"), (x5, "模擬 5 mm"))):
        ax[i].imshow(img[sl], cmap="gray", vmin=-1350, vmax=150, origin="lower")
        ax[i].contour(pn[sl] > 0.5, levels=[0.5], colors="red", linewidths=1, origin="lower")
        for c, col, ls in ((cn, "lime", "-"), (co, "deepskyblue", "--")):
            for q in c:
                if abs(q[9] / RS - z) <= 3 and abs(q[10] / RS - y) < h and abs(q[11] / RS - x) < h:
                    ax[i].add_patch(mp.Circle((q[11] / RS - max(x - h, 0), q[10] / RS - max(y - h, 0)), max(q[2] / RS / 2 + 2, 3),
                                              fill=False, ec=col, ls=ls, lw=1.2))
        ax[i].set_title(nm)
        ax[i].axis("off")
    fig_.suptitle(f"{v}：薄切片 {r['eqd']} mm（最大延伸 {r['ext']} mm，HU 均 {r['hu_mean']}）；清理類別 {r['clean_cat']}；判定 {r['cat']}；舊偵測器{'有' if r['old_found'] else '沒'}抓到\n"
                  "紅＝薄切片答案 P>.5；綠圈＝新偵測器；藍虛線＝舊偵測器（z±3 voxel）", fontsize=9)
    fig_.tight_layout()
    fn = os.path.join(OUT, f"{k:02d}_{r['cat']}_{v}.png")
    fig_.savefig(fn, dpi=95)
    plt.close(fig_)


def main():
    from joblib import Parallel, delayed
    os.makedirs(OUT, exist_ok=True)
    vs = S.ids("eval1k_ids.txt")
    R = pd.DataFrame([r for rr in Parallel(n_jobs=12, batch_size=8)(delayed(analyse)(v) for v in vs) for r in rr])
    R.to_csv(os.path.join(OUT, "misses_ge10.csv"), index=False)
    L = [f"# eval1k：新偵測器漏掉的薄切片 ≥10 mm 肺內病灶（{len(R)} 顆，{R.volume.nunique() if len(R) else 0} 例）\n",
         "| 類別 | 顆數 | 其中舊偵測器有抓到 |", "|---|---|---|"]
    for c, g in R.groupby("cat"):
        L.append(f"| {c} | {len(g)} | {int(g.old_found.sum())} |")
    rng = np.random.default_rng(0)
    pick = R.iloc[rng.permutation(len(R))[:20]] if len(R) > 20 else R
    for k, (_, r) in enumerate(pick.iterrows(), 1):
        fig(r, k)
    L.append(f"\n抽 {len(pick)} 顆畫圖：{OUT}")
    L.append(pick[["volume", "eqd", "ext", "hu_mean", "clean_cat", "cat", "old_found", "new_near_n", "new_near_maxeqd"]].to_string(index=False))
    open(os.path.join(OUT, "miss10.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
