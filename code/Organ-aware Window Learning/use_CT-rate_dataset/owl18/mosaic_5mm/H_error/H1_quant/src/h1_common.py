"""H1_quant (mosaic_attenuation_pattern 5 mm error analysis) shared loader.
Inputs (all pure 5 mm or text/metadata; read under hdd.lock):
  A_labels_age/work/master_scored.pkl  (labels v6, status, report-word flags, train_metadata Manufacturer/Kernel text cols,
                                         s5 = opt6_5mm/final OOF, 5 mm lung volume/density; built by A ma5_build.py)
  shared/scores/D_best_{oof,dev}.csv    (main model)
  shared/scores/F_MIL_{oof,dev}.csv if present, else F_MIL/runs/pilot_spark/oof.csv (Spark 11.8k train only)
  D_full_stack/work/feat_full_*.jsonl   (mh5_extract 5 mm: R_sd, res_mad, laa950 ...; lineage asserted per row)
Never opens: thin images, owl18/masks, ft_cache, old mosaic_attenuation_analysis, opt6 v6, owl_probe/full, test_locked,
official valid (audit hook)."""
import fcntl, io, json, os, sys
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
MA = O + "/mosaic_5mm"
H1 = MA + "/H_error/H1_quant"
SH = MA + "/shared"
ERR = SH + "/errors"
LOCK = O + "/hdd.lock"
F = "mosaic_attenuation_pattern"
FORBID = ("test_locked", "valid_fixed", "valid_reports", "validation_", "/owl18/masks/", "ft_cache", "masks_thin",
          "mosaic_attenuation_analysis", "opt6/final/v6", "owl_probe/full", "/thin/", "thin_slice", "thinslice")
sys.path.insert(0, SH)
from ma5_common import auroc, boot_counts, ci, MatchedAUC, ZH, FINDINGS, AGE_BINS, AGE_LAB, fmt, fci  # noqa


def guard():
    def hook(ev, args):
        if ev == "open" and args and isinstance(args[0], str) and any(f in args[0] for f in FORBID):
            raise PermissionError("FORBIDDEN read: " + args[0])
    sys.addaudithook(hook)


def read_locked(path):
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return open(path, "rb").read()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def csv_locked(path, **kw):
    return pd.read_csv(io.BytesIO(read_locked(path)), **kw)


def mil_source():
    full = SH + "/scores/F_MIL_oof.csv"
    if os.path.exists(full):
        return "full", full
    return "pilot_spark", MA + "/F_MIL/runs/pilot_spark/oof.csv"


KERN_KEEP = ["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]


def load():
    import pickle
    M = pickle.loads(read_locked(MA + "/A_labels_age/work/master_scored.pkl"))
    assert len(M) == 23868 and set(M.split) == {"train", "dev"}
    for sp, fn in (("train", "D_best_oof.csv"), ("dev", "D_best_dev.csv")):
        d = csv_locked(SH + "/scores/" + fn, index_col="volume_name")
        assert set(d.split) == {sp}
        M.loc[d.index, "D"] = d.score
        assert (M.loc[d.index, "fold"].values == d.fold.values).all()
    assert M.D.notna().all()
    src, path = mil_source()
    mil = csv_locked(path)
    mil = mil.rename(columns={"volume": "volume_name"}).set_index("volume_name")
    col = "logit" if "logit" in mil.columns else "score"
    M["MIL"] = mil[col].reindex(M.index)
    if src == "full" and os.path.exists(SH + "/scores/F_MIL_dev.csv"):
        dv = csv_locked(SH + "/scores/F_MIL_dev.csv").set_index("volume_name")
        M.loc[dv.index, "MIL"] = dv["score"]
    M.attrs["mil_src"] = src
    # 5 mm heterogeneity features (mh5_extract, D group); per-row lineage check
    keep = ["R_sd", "res_mad", "laa950", "lung_p50", "par_sd", "L_sd"]
    rows = []
    for fn in ("feat_full_ct.jsonl", "feat_full_spark.jsonl", "feat_full_relay.jsonl"):
        for l in read_locked(MA + "/D_full_stack/work/" + fn).decode().splitlines():
            r = json.loads(l)
            if "lineage" not in r or r.get("R_sd") is None:
                continue
            L = r["lineage"]
            assert (abs(L["img_zooms"][2] - 5.0) < 1e-6 and abs(L["mask_zooms"][2] - 5.0) < 1e-6
                    and "vol5" in L["img"] and r["volume"] in L["img"]), L
            rows.append({"volume": r["volume"], **{k: r.get(k, np.nan) for k in keep}})
    Q = pd.DataFrame(rows).drop_duplicates("volume", keep="last").set_index("volume").reindex(M.index)
    for k in keep:
        M["h_" + k] = Q[k]
    M["lung_L"] = M.lung_raw_ml / 1000
    M["kern_g"] = np.where(M.kernel.isin(KERN_KEEP), M.kernel, "其他")
    M["manu_g"] = M.manufacturer.replace({"SIEMENS": "Siemens（舊名）"})
    M["sex_g"] = M.sex.map({"M": "男", "F": "女"}).fillna("缺")
    M["age_g"] = pd.cut(M.age, AGE_BINS, right=False, labels=AGE_LAB).astype(str)
    tr = M[(M.split == "train") & M.y.notna()]
    edges = np.quantile(tr.lung_raw_ml, np.linspace(0, 1, 11)); edges[0], edges[-1] = -np.inf, np.inf
    M["lv_dec"] = pd.cut(M.lung_raw_ml, edges, labels=[f"D{i+1:02d}" for i in range(10)]).astype(str)
    M.attrs["lv_edges"] = edges
    return M


def thresholds(y, s):
    y = np.asarray(y); s = np.asarray(s)
    P = np.sort(s[y == 1]); N = s[y == 0]
    # sens80: largest t with TPR >= .80
    t80 = P[int(np.floor(0.2 * len(P)))]
    # Youden over all unique pos scores as candidate thresholds (predict pos if s >= t)
    cand = np.unique(s)
    Ns = np.sort(N)
    tpr = 1 - np.searchsorted(P, cand, "left") / len(P)
    fpr = 1 - np.searchsorted(Ns, cand, "left") / len(Ns)
    j = np.argmax(tpr - fpr)
    return {"youden": float(cand[j]), "sens80": float(t80)}


def cat(y, s, t):
    p = s >= t
    return np.select([(y == 1) & p, (y == 1) & ~p, (y == 0) & p, (y == 0) & ~p], ["TP", "FN", "FP", "TN"], "excluded")
