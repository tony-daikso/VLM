"""d117_5mm_full cross-platform consistency (descriptive, no labels): the same 40 crop5 packs (20 pilot + 20 non-pilot) through the
same f_extract on H100 (nano5 production / nbench outputs), RTX 3080 (CT-rate) and GB10 (Spark).  Same input pack -> same VS grid,
so seg5 is compared voxel-wise without alignment.
  emb5  : pilot load_emb columns (the prereg e-head input): per-feature Pearson r across cases, ICC(3,1), |SMD| = |mean diff| / SD
  emb5x : every array key flattened (+ log1p n_*)
  quant5: 141 frozen pilot features after derive(): ICC(3,1), Spearman, |SMD|; plus exact-equality rate
  seg5  : Dice per class + fraction of identical voxels
usage: python xplat_cmp.py <xplat dir> <out prefix>"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
sys.path.insert(0, O + "/airway_emb_5mm/src")
sys.path.insert(0, O + "/d117_5mm_ft/src")
from ae5_eval import derive  # noqa: E402
from d117_eval import load_emb  # noqa: E402


def icc31(a, b):
    x = np.c_[a, b]
    x = x[np.isfinite(x).all(1)]
    if len(x) < 10 or x.std() == 0:
        return np.nan
    n, k = x.shape
    gm = x.mean()
    ssr = k * ((x.mean(1) - gm) ** 2).sum()
    ssc = n * ((x.mean(0) - gm) ** 2).sum()
    sse = ((x - gm) ** 2).sum() - ssr - ssc
    msr, mse = ssr / (n - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse) if (msr + (k - 1) * mse) > 0 else np.nan


def colstats(A, B):
    r, icc, smd, same = [], [], [], []
    for c in A.columns:
        a, b = A[c].values.astype(float), B[c].values.astype(float)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        same.append(bool(np.array_equal(a, b)))
        if len(a) > 10 and a.std() > 0 and b.std() > 0:
            r.append(np.corrcoef(a, b)[0, 1]); icc.append(icc31(a, b))
            smd.append(abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2))
        else:
            r.append(np.nan); icc.append(np.nan); smd.append(np.nan)
    return pd.DataFrame({"r": r, "icc": icc, "abs_smd": smd, "identical": same}, index=A.columns)


def summ(S):
    return {"n_feat": len(S), "r_median": float(np.nanmedian(S.r)), "r_p10": float(np.nanpercentile(S.r, 10)),
            "r_p1": float(np.nanpercentile(S.r, 1)), "r_min": float(np.nanmin(S.r)),
            "icc_median": float(np.nanmedian(S.icc)), "icc_p10": float(np.nanpercentile(S.icc, 10)),
            "abs_smd_median": float(np.nanmedian(S.abs_smd)), "abs_smd_p99": float(np.nanpercentile(S.abs_smd, 99)),
            "abs_smd_max": float(np.nanmax(S.abs_smd)), "frac_identical": float(S.identical.mean())}


def load_x(ids, d):
    rows, names = [], None
    for i in ids:
        z = np.load(f"{d}/{i}.npz")
        v, nm = [], []
        for k in sorted(z.files):
            if k == "input_mode":
                continue
            a = np.atleast_1d(z[k]).astype(np.float32).ravel()
            if k.startswith("n_"):
                a = np.log1p(a)
            v.append(a); nm += [f"{k}_{j}" for j in range(a.size)]
        rows.append(np.concatenate(v))
        if names is None:
            names = nm
        assert nm == names
    return pd.DataFrame(np.stack(rows), index=ids, columns=names)


def qmat(ids, d, feats):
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
    X = derive(pd.DataFrame(rows).set_index("id"))[0]
    return pd.DataFrame({c: X[c] if c in X else np.nan for c in feats}, index=ids).astype(float)


def unpack(p):
    import blosc2
    return blosc2.unpack_array2(open(p, "rb").read())


def main():
    X, outp = sys.argv[1:3]
    ids = [l.strip() for l in open(X + "/ids.txt") if l.strip()]
    pil = set(l.strip() for l in open(O + "/d117_5mm_full/lists/ids_pilot.txt"))
    plats = [p for p in ("h100", "3080", "gb10") if os.path.isdir(f"{X}/{p}/emb5x")]
    have = [i for i in ids if all(os.path.exists(f"{X}/{p}/emb5x/{i}.npz") and os.path.exists(f"{X}/{p}/quant5/{i}.json") for p in plats)]
    print("platforms", plats, "cases with all outputs", len(have), "pilot", sum(i in pil for i in have))
    feats = json.load(open(O + "/d117_5mm_ft/results/frozen_config.json"))["feats"]
    E = {p: load_emb(have, f"{X}/{p}/emb5") for p in plats}
    EX = {p: load_x(have, f"{X}/{p}/emb5x") for p in plats}
    Q = {p: qmat(have, f"{X}/{p}/quant5", feats) for p in plats}
    res, allcols = {}, []
    for a, b in itertools.combinations(plats, 2):
        k = f"{a}_vs_{b}"
        se, sx, sq = colstats(E[a], E[b]), colstats(EX[a], EX[b]), colstats(Q[a], Q[b])
        se.to_csv(f"{outp}_{k}_emb5.csv"); sq.to_csv(f"{outp}_{k}_quant5.csv")
        blk = se.r.groupby([c.split("_")[1] if c.startswith(("g_", "l_")) else "n" for c in se.index]).median().to_dict()
        segr = []
        for i in have:
            sa, sb = unpack(f"{X}/{a}/seg5/{i}.b2"), unpack(f"{X}/{b}/seg5/{i}.b2")
            assert sa.shape == sb.shape, (i, sa.shape, sb.shape)
            r_ = {"id": i, "pilot": i in pil, "same_vox": float((sa == sb).mean()), "fg": 2 * ((sa > 0) & (sb > 0)).sum() / max((sa > 0).sum() + (sb > 0).sum(), 1)}
            for c, nm in ((1, "管腔"), (2, "管壁"), (3, "動脈"), (4, "靜脈")):
                x, y = sa == c, sb == c
                r_[nm] = 2 * (x & y).sum() / max(x.sum() + y.sum(), 1)
            segr.append(r_)
        Sg = pd.DataFrame(segr)
        Sg.to_csv(f"{outp}_{k}_seg5.csv", index=False)
        # per-case max abs emb diff (standardised by the across-case SD of platform a)
        sd = E[a].std().replace(0, np.nan)
        zd = ((E[a] - E[b]).abs() / sd)
        res[k] = {"emb5": summ(se), "emb5_block_r_median": blk, "emb5x": summ(sx), "quant5": summ(sq),
                  "quant5_lowest_icc": sq.icc.sort_values().head(8).round(4).to_dict(),
                  "emb5_case_median_absdiff_over_sd": float(np.nanmedian(zd.values)),
                  "seg_dice_median": {c: float(Sg[c].median()) for c in ("管腔", "管壁", "動脈", "靜脈", "fg")},
                  "seg_dice_min": {c: float(Sg[c].min()) for c in ("管腔", "管壁", "動脈", "靜脈", "fg")},
                  "seg_same_vox_median": float(Sg.same_vox.median()), "seg_same_vox_min": float(Sg.same_vox.min()),
                  "seg_dice_median_pilot_vs_nonpilot": {g: {c: float(Sg[Sg.pilot == g][c].median()) for c in ("管腔", "管壁", "fg")} for g in (True, False)}}
    if os.path.isdir(f"{X}/h100_qlocal/quant5"):   # CPU check: nano5-CPU quant vs CT-rate-CPU quant on the same H100 seg5
        qa = [i for i in have if os.path.exists(f"{X}/h100_qlocal/quant5/{i}.json")]
        nano_q = [i for i in qa if i not in pil]   # non-pilot H100 cases: quant5 came from the nano5 job (pilot nbench quant was computed on CT-rate)
        if nano_q:
            A, B = qmat(nano_q, f"{X}/h100/quant5", feats), qmat(nano_q, f"{X}/h100_qlocal/quant5", feats)
            res["quant_cpu_nano5_vs_ctrate_same_seg"] = {"n": len(nano_q), "max_abs_diff": float(np.nanmax(np.abs(A.values - B.values))),
                                                         "frac_identical": float(np.mean([np.array_equal(A[c].values, B[c].values, equal_nan=True) for c in feats]))}
    json.dump({"ids": have, "n_pilot": sum(i in pil for i in have), "platforms": plats, "pairs": res}, open(outp + "_summary.json", "w"),
              ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
