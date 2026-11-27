#!/usr/bin/env python3
"""det5mm step 2 QC: answer-cleaning statistics and figures (CT-rate CPU; thresholds from env as in s2_build.py).
  stats : every component (P >= .3 region) of the given thin answers: core eqd, sphericity (eqd > 15 mm), share of core in
          the dilated TS lobe mask, category -> qc_clean/components.csv, summary md (before / after: number of nodule
          components and nodule volume by size bin)
  figs  : 10 cases (3 extrapulmonary, 4 consolidation-like / large ignored, 3 large kept) -> qc_clean/qc_XX_<id>.png:
          axial + coronal through the component, thin 1.5 mm C with the raw P>.5 contour (red) and the cleaned label
          (2 green, 3 ignore yellow, removed = blue dashed), lung window
usage: python s2_qc_clean.py <labels dir> <n cases|all>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

D5 = "/media/daikso/Tony/CT-rate/owl18/det5mm"
sys.path.insert(0, os.path.join(D5, "src"))
os.environ.setdefault("NE_CACHE", "/media/daikso/Tony/CT-rate/owl18/ft_cache")
import s2_build as B  # noqa: E402

CACHE = os.environ["NE_CACHE"]
OUT = os.path.join(D5, "qc_clean")
RS = 1.5


def unpack(p):
    import blosc2
    return blosc2.unpack_array2(open(p, "rb").read())


def one(v, lab_dir):
    from scipy import ndimage as ndi
    z = np.load(os.path.join(lab_dir, v + ".npz"))
    MC = unpack(os.path.join(CACHE, "MC", v + ".b2"))
    lab, rows = B.clean_label(z["pnod"], z["lung"], MC)
    raw = z["pnod"].astype(np.float32) > 0.5
    rc, rn = ndi.label(raw, structure=np.ones((3, 3, 3), bool))
    cc, cn = ndi.label(lab == 2, structure=np.ones((3, 3, 3), bool))
    eq = lambda c, n: (6 * np.bincount(c.ravel())[1:] * RS ** 3 / np.pi) ** (1 / 3) if n else np.zeros(0)
    for r in rows:
        r["volume"] = v
    return rows, dict(volume=v, raw_n=rn, raw_vox=int(raw.sum()), clean_n=cn, clean_vox=int((lab == 2).sum()), ign_vox=int((lab == 3).sum()),
                      raw_eqd=eq(rc, rn).round(2).tolist(), clean_eqd=eq(cc, cn).round(2).tolist())


def fig(v, row, lab_dir, k, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "DejaVu Sans"]
    z = np.load(os.path.join(lab_dir, v + ".npz"))
    C = unpack(os.path.join(CACHE, "C", v + ".b2"))
    MC = unpack(os.path.join(CACHE, "MC", v + ".b2"))
    lab, _ = B.clean_label(z["pnod"], z["lung"], MC)
    raw = z["pnod"].astype(np.float32) > 0.5
    cz, cy, cx = (int(round(c / RS)) for c in row["com_mm"])
    fig_, ax = plt.subplots(1, 2, figsize=(13, 6.6))
    for i, (sl, nm) in enumerate(((np.s_[cz], f"軸狀 z={cz}"), (np.s_[:, cy], f"冠狀 y={cy}"))):
        img = C[sl]
        ax[i].imshow(img, cmap="gray", vmin=-1350, vmax=150, origin="lower")
        ax[i].contour(MC[sl] > 0, levels=[0.5], colors="cyan", linewidths=0.5, origin="lower")
        ax[i].contour(raw[sl], levels=[0.5], colors="red", linewidths=1.0, origin="lower")
        ov = np.zeros((*img.shape, 4))
        ov[lab[sl] == 2] = (0, 1, 0, 0.35)
        ov[lab[sl] == 3] = (1, 1, 0, 0.35)
        ax[i].imshow(ov, origin="lower")
        ax[i].set_title(nm)
        ax[i].axis("off")
    fig_.suptitle(f"{title}\n{v}：核心等效直徑 {row['eqd']} mm，sphericity {row['sph']}，核心在肺葉遮罩（膨脹 3 mm）內比例 {row['inlung']}，"
                  f"類別 {row['cat']}\n紅＝原始 P>.5；綠＝清理後結節（label 2）；黃＝ignore；青＝TS 肺葉邊界", fontsize=10)
    fig_.tight_layout()
    fn = os.path.join(OUT, f"qc_{k:02d}_{row['cat']}_{v}.png")
    fig_.savefig(fn, dpi=95)
    plt.close(fig_)
    return fn


def main():
    from joblib import Parallel, delayed
    lab_dir = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    vs = sorted(f[:-4] for f in os.listdir(lab_dir) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    if sys.argv[2] != "all":
        vs = vs[:int(sys.argv[2])]
    R = Parallel(n_jobs=12, batch_size=8)(delayed(one)(v, lab_dir) for v in vs)
    comp = pd.DataFrame([r for rows, _ in R for r in rows])
    case = pd.DataFrame([c for _, c in R])
    comp.to_csv(os.path.join(OUT, "components.csv"), index=False)
    case.to_csv(os.path.join(OUT, "cases.csv"), index=False)
    L = [f"# 答案清理 QC（{len(vs)} 例；參數 {B.P}）\n", "## 元件類別（P≥.3 連通區）\n", "| 類別 | 元件數 | 例數 | 核心等效直徑中位（mm） |", "|---|---|---|---|"]
    for c, g in comp.groupby("cat"):
        L.append(f"| {c} | {len(g)} | {g.volume.nunique()} | {g.eqd.median():.1f} |")
    big = comp[comp.eqd > 15]
    L += ["\n## 等效直徑 >15 mm 元件的 sphericity 分布（肺內）\n"]
    bi = big[big.inlung >= B.P["INLUNG"]]
    if len(bi):
        L.append("| eqd 範圍 | n | sph P10 | P25 | 中位 | P75 |")
        L.append("|---|---|---|---|---|---|")
        for lo, hi in ((15, 20), (20, 30), (30, 50), (50, 1e9)):
            g = bi[(bi.eqd > lo) & (bi.eqd <= hi)].sph.dropna()
            if len(g):
                q = np.percentile(g, [10, 25, 50, 75])
                L.append(f"| {lo}–{hi if hi < 1e9 else '∞'} | {len(g)} | {q[0]:.2f} | {q[1]:.2f} | {q[2]:.2f} | {q[3]:.2f} |")
    re_ = np.concatenate([np.array(x) for x in case.raw_eqd if len(x)]) if len(case) else np.zeros(0)
    ce_ = np.concatenate([np.array(x) for x in case.clean_eqd if len(x)]) if len(case) else np.zeros(0)
    bins = [0, 3, 5, 10, 20, 30, 1e9]
    lb = ["<3", "3–5", "5–10", "10–20", "20–30", "≥30"]
    hr, hc = np.histogram(re_, bins)[0], np.histogram(ce_, bins)[0]
    L += ["\n## 清理前後的結節元件（前＝P>.5 連通區；後＝label 2 連通區）\n", "| 等效直徑 | 前 | 後 |", "|---|---|---|"]
    L += [f"| {a} | {x} | {y} |" for a, x, y in zip(lb, hr, hc)]
    L += [f"| 合計元件 | {len(re_)} | {len(ce_)} |",
          f"| 有結節的例子 | {(case.raw_n > 0).sum()} | {(case.clean_n > 0).sum()} |",
          f"| 結節總體積（mL） | {case.raw_vox.sum() * RS ** 3 / 1000:.1f} | {case.clean_vox.sum() * RS ** 3 / 1000:.1f} |",
          f"| ignore 體積（mL） | – | {case.ign_vox.sum() * RS ** 3 / 1000:.1f} |"]
    # figures: 3 extrapulmonary (largest), 4 consolidation-like or largest ignored, 3 large kept
    picks = []
    for cat, n in (("extrapulmonary", 3), ("consolidation_ignore", 4), ("keep", 3)):
        g = comp[(comp.cat == cat) & (comp.n_core > 0)].sort_values("eqd", ascending=False)
        g = g.drop_duplicates("volume")
        if cat == "extrapulmonary":
            g = g[g.eqd >= 5]
        sel = g.iloc[np.linspace(0, len(g) - 1, min(n, len(g))).round().astype(int)] if len(g) else g
        picks += [(r.volume, r._asdict() if hasattr(r, "_asdict") else dict(r), cat) for _, r in sel.iterrows()]
    fns = []
    for k, (v, row, cat) in enumerate(picks, 1):
        title = {"extrapulmonary": "肺外 → 背景", "consolidation_ignore": "大且不規則（像實質化）→ ignore", "keep": "保留的大元件（對照）"}[cat]
        fns.append(fig(v, row, lab_dir, k, title))
    L += ["\n## QC 圖\n"] + [f"- {os.path.basename(f)}" for f in fns]
    open(os.path.join(OUT, "qc_clean.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
