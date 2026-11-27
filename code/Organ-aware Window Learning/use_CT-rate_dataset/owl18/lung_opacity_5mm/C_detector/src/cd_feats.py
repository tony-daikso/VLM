"""肺浸潤 C_detector step 1: per-case 5 mm nodule-detector features (no labels read).
Sources (pure 5 mm, lineage verified in the report):
  nod5/feats/det5v2_c5/cases/<id>.npz  = Dataset952 (det5v2, TS913 re-fine-tuned with 5 mm C5 input crops), ckpt md5 ade2fdbf...
  nod5/feats/d913_c5/cases/<id>.npz    = frozen TS Dataset913 run on the same 5 mm C5 crops, ckpt md5 331a0e29...
  Both read nod5/ft_cache5 (5 mm vol5 + 5 mm TS lobe mask crop, meta already_5mm=true, thick=0); n5_prov checked per file.
Only the detector-statistic arrays (comps, comps_p03, extra, cand_n, cand_geo) are used; encoder embeddings are not.
Out: work/det_feats.parquet (index volume)."""
import json, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool

O = "/media/daikso/Tony/CT-rate/owl18"
OUT = O + "/lung_opacity_5mm/C_detector/work"
TAGS = {"v2": ("det5v2_c5", "ade2fdbf5cec5552c06d8d4dabd4f13a"), "d913": ("d913_c5", "331a0e29fcfc3805fc76d84704e6cd57")}
FORBID = ("test_locked", "/CTDATA", "/ft_cache/", "valid_", "det5mm/cases", "nodule_feats", "nodule_enc/cases")
BINS = [(0, 3), (3, 5), (5, 10), (10, 20), (20, 1e9)]
# COMP_COLS = k vol_mm3 eqd_mm pmax pmean hu_mean hu_max lobe ext_max_mm cx cy cz


def guard():
    def _a(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.fsdecode(args[0])
            for f in FORBID:
                if f in p:
                    raise PermissionError("forbidden path " + p)
    sys.addaudithook(_a)


def comp_stats(c, pre):
    d = {}
    c = c[np.isfinite(c[:, 1])] if c.size else c.reshape(0, 12)
    inl = c[c[:, 7] > 0] if len(c) else c
    for nm, a in (("all", c), ("lung", inl)):
        p = f"{pre}_{nm}_"
        d[p + "n"] = len(a)
        d[p + "max_eqd"] = a[:, 2].max() if len(a) else 0.0
        d[p + "sum_vol"] = np.log1p(a[:, 1].sum()) if len(a) else 0.0
        d[p + "max_pmax"] = a[:, 3].max() if len(a) else 0.0
        d[p + "mean_pmean"] = a[:, 4].mean() if len(a) else 0.0
    a = inl
    p = pre + "_"
    for lo, hi in BINS:
        d[p + f"n_{lo}_{int(min(hi, 99))}"] = int(((a[:, 2] >= lo) & (a[:, 2] < hi)).sum()) if len(a) else 0
    # subsolid / GGO-like (mean HU < -300) vs solid (> -100)
    d[p + "n_ggo"] = int((a[:, 5] < -300).sum()) if len(a) else 0
    d[p + "n_solid"] = int((a[:, 5] > -100).sum()) if len(a) else 0
    d[p + "vol_ggo"] = np.log1p(a[a[:, 5] < -300, 1].sum()) if len(a) else 0.0
    d[p + "hu_mean_wavg"] = float(np.average(a[:, 5], weights=a[:, 1])) if len(a) and a[:, 1].sum() > 0 else -1000.0
    if len(a):
        big = a[np.argmax(a[:, 2])]
        d[p + "big_hu"] = big[5]; d[p + "big_ext"] = big[8]
    else:
        d[p + "big_hu"] = -1000.0; d[p + "big_ext"] = 0.0
    for L in range(1, 6):
        m = a[:, 7] == L if len(a) else np.zeros(0, bool)
        d[p + f"lobe{L}_n"] = int(m.sum())
        d[p + f"lobe{L}_vol"] = np.log1p(a[m, 1].sum()) if m.any() else 0.0
    d[p + "n_lobes"] = int(len(set(a[:, 7].astype(int)))) if len(a) else 0
    return d


def one(args):
    cid, = args
    row = {"volume": cid}
    for k, (tag, md5) in TAGS.items():
        z = np.load(f"{O}/nod5/feats/{tag}/cases/{cid}.npz", allow_pickle=False)
        pv = json.loads(str(z["n5_prov"]))
        assert pv["ckpt_md5"] == md5 and pv["thick"] == 0 and pv["already_5mm"] is True and pv["id"] == cid, (cid, k, pv)
        assert pv["cache"].endswith("/nod5/ft_cache5"), pv["cache"]
        row.update(comp_stats(z["comps"].astype(float), k + "_a"))
        row.update(comp_stats(z["comps_p03"].astype(float), k + "_p3"))
        ex = json.loads(str(z["extra"]))
        row[k + "_pmax_lung"] = ex["pmax_lung"]; row[k + "_psum_lung"] = np.log1p(ex["psum_lung"])
        row[k + "_cand_n"] = int(z["cand_n"])
    return row


if __name__ == "__main__":
    guard()
    ids = sorted(f[:-4] for f in os.listdir(f"{O}/nod5/feats/det5v2_c5/cases") if f.endswith(".npz"))
    ids2 = set(f[:-4] for f in os.listdir(f"{O}/nod5/feats/d913_c5/cases") if f.endswith(".npz"))
    assert set(ids) == ids2, "id sets differ"
    with Pool(4) as pool:
        rows = pool.map(one, [(i,) for i in ids], chunksize=64)
    df = pd.DataFrame(rows).set_index("volume")
    df.to_pickle(OUT + "/det_feats.pkl")
    print(df.shape, df.describe().T.iloc[:12])
