"""d117_5mm_full: consistency of the NEW input pipeline (all5mm vol5 -> VS) vs the PILOT pipeline (d117_5mm_ft stage_c: boxcar made
on the fly from the thin crop) on the same pilot cases, same fine-tuned model.  Descriptive only (no labels used).
  emb5  : per-feature Pearson r across cases (median over features, per level/region block); per-case identification
          (is the new embedding nearest, after standardisation, to the same case's pilot embedding?)
  quant : ICC(3,1) and Spearman per frozen feature (141), summary
  seg5  : per class Dice after integer-shift alignment (the two VS grids have the same spacing but different origins; shift found
          by FFT cross-correlation of the artery+vein masks, then +-1 voxel refinement on all foreground); volumes ml per class
usage: python f_consist.py <new_dir with emb5 seg5 quant5> <ids file> <out csv prefix>"""
import json
import os
import sys

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
OLD = O + "/d117_5mm_ft"
sys.path.insert(0, O + "/airway_emb_5mm/src")
sys.path.insert(0, O + "/d117_5mm_ft/src")
from ae5_eval import derive  # noqa: E402
from d117_eval import load_emb  # noqa: E402


def unpack(p):
    import blosc2
    return blosc2.unpack_array2(open(p, "rb").read())


def icc31(a, b):
    x = np.c_[a, b]
    ok = np.isfinite(x).all(1)
    x = x[ok]
    if len(x) < 10 or x.std() == 0:
        return np.nan
    n, k = x.shape
    gm = x.mean()
    ssr = k * ((x.mean(1) - gm) ** 2).sum()
    ssc = n * ((x.mean(0) - gm) ** 2).sum()
    sse = ((x - gm) ** 2).sum() - ssr - ssc
    msr, mse = ssr / (n - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse)


def align_dice(a, b):
    """a, b uint8 label volumes (same spacing). returns dict class->Dice after best integer shift of b onto a."""
    from numpy.fft import rfftn, irfftn
    va, vb = np.isin(a, (3, 4)).astype(np.float32), np.isin(b, (3, 4)).astype(np.float32)
    sh = [x + y for x, y in zip(va.shape, vb.shape)]
    cc = irfftn(rfftn(va, sh) * np.conj(rfftn(vb, sh)), sh)
    idx = np.unravel_index(np.argmax(cc), cc.shape)
    s = [i if i <= n // 2 else i - n for i, n in zip(idx, sh)]   # shift such that a[x] ~ b[x - s]

    def shifted(sv):
        out = np.zeros_like(a)
        src = tuple(slice(max(0, -d), min(nb, na - d)) for d, na, nb in zip(sv, a.shape, b.shape))
        dst = tuple(slice(max(0, d), max(0, d) + (sl.stop - sl.start)) for d, sl in zip(sv, src))
        if all(sl.stop > sl.start for sl in src):
            out[dst] = b[src]
        return out

    best, bs = -1, s
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                sv = [s[0] + dz, s[1] + dy, s[2] + dx]
                bb = shifted(sv)
                ov = ((a > 0) & (bb > 0)).sum() * 2 / max((a > 0).sum() + (bb > 0).sum(), 1)
                if ov > best:
                    best, bs = ov, sv
    bb = shifted(bs)
    r = {"shift": bs, "fg": best}
    for c, nm in ((1, "管腔"), (2, "管壁"), (3, "動脈"), (4, "靜脈")):
        x, y = a == c, bb == c
        r[nm] = 2 * (x & y).sum() / max(x.sum() + y.sum(), 1)
    return r


def main():
    new, idsf, outp = sys.argv[1:4]
    ids = [l.strip() for l in open(idsf) if l.strip()]
    ids = [i for i in ids if os.path.exists(f"{new}/emb5/{i}.npz") and os.path.exists(f"{OLD}/emb5_ft/{i}.npz")]
    print(len(ids), "cases")
    # ---- emb
    En, Eo = load_emb(ids, new + "/emb5"), load_emb(ids, OLD + "/emb5_ft")
    assert list(En.columns) == list(Eo.columns)
    r = []
    for c in En.columns:
        a, b = En[c].values, Eo[c].values
        ok = np.isfinite(a) & np.isfinite(b)
        r.append(np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 10 and a[ok].std() > 0 and b[ok].std() > 0 else np.nan)
    R = pd.Series(r, index=En.columns)
    blk = R.groupby([c.rsplit("_", 1)[0] for c in R.index]).median()
    mu, sd = Eo.mean(), Eo.std().replace(0, 1)
    Zn, Zo = ((En - mu) / sd).fillna(0).values, ((Eo - mu) / sd).fillna(0).values
    dist = ((Zn[:, None] - Zo[None]) ** 2).sum(2)
    ident = float((dist.argmin(1) == np.arange(len(ids))).mean())
    # ---- quant
    feats = json.load(open(OLD + "/results/frozen_config.json"))["feats"]

    def qraw(d):
        rows = []
        for i in ids:
            q = json.load(open(f"{d}/{i}.json"))
            row = {"id": i}
            for g, v in q["d"].items():
                if isinstance(v, dict):
                    for s_, x in v.items():
                        row[f"d_{g}_{s_}"] = x
            for k, v in q["a"].items():
                row["a_" + k] = v
            rows.append(row)
        return derive(pd.DataFrame(rows).set_index("id"))[0]

    have_q = all(os.path.exists(f"{new}/quant5/{i}.json") for i in ids)
    Qrows = []
    if have_q:
        Xn, Xo = qraw(new + "/quant5"), qraw(OLD + "/quant5_ft")
        for c in feats:
            a = Xn[c].values.astype(float) if c in Xn else np.full(len(ids), np.nan)
            b = Xo[c].values.astype(float) if c in Xo else np.full(len(ids), np.nan)
            ok = np.isfinite(a) & np.isfinite(b)
            sp = pd.Series(a[ok]).corr(pd.Series(b[ok]), method="spearman") if ok.sum() > 10 else np.nan
            Qrows.append({"feat": c, "icc": icc31(a, b), "spearman": sp, "mean_new": np.nanmean(a), "mean_old": np.nanmean(b)})
    Qd = pd.DataFrame(Qrows)
    # ---- seg
    S = []
    for i in ids:
        a, b = unpack(f"{OLD}/seg5_ft/{i}.b2"), unpack(f"{new}/seg5/{i}.b2")
        r_ = align_dice(a, b)
        vml = 0.703125 * 0.703125 / 1000
        r_.update({"id": i, **{f"ml_old_{c}": float((a == c).sum() * vml) for c in (1, 2, 3, 4)},
                   **{f"ml_new_{c}": float((b == c).sum() * vml) for c in (1, 2, 3, 4)}})
        S.append(r_)
    Sd = pd.DataFrame(S)
    R.to_csv(outp + "_emb_feature_r.csv")
    blk.to_csv(outp + "_emb_block_r.csv")
    Qd.to_csv(outp + "_quant_icc.csv", index=False)
    Sd.to_csv(outp + "_seg.csv", index=False)
    summ = {"n": len(ids), "emb_r_median": float(np.nanmedian(R)), "emb_r_p10": float(np.nanpercentile(R, 10)),
            "emb_identification_rate": ident,
            "quant_icc_median": float(Qd.icc.median()) if have_q else None,
            "quant_icc_p10": float(Qd.icc.quantile(.1)) if have_q else None,
            "quant_frac_icc_ge_.75": float((Qd.icc >= .75).mean()) if have_q else None,
            "seg_dice_median": {k: float(Sd[k].median()) for k in ("管腔", "管壁", "動脈", "靜脈", "fg")},
            "vol_icc": {nm: icc31(Sd[f"ml_new_{c}"].values, Sd[f"ml_old_{c}"].values) for c, nm in ((1, "管腔"), (2, "管壁"), (3, "動脈"), (4, "靜脈"))},
            "vol_ratio_median_new_over_old": {nm: float((Sd[f"ml_new_{c}"] / Sd[f"ml_old_{c}"]).median()) for c, nm in ((1, "管腔"), (2, "管壁"), (3, "動脈"), (4, "靜脈"))}}
    json.dump(summ, open(outp + "_summary.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
    print(blk.groupby(lambda s: s.split("_")[1]).median())
    if have_q:
        print(Qd.sort_values("icc").head(15).to_string())


if __name__ == "__main__":
    main()
