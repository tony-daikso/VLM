#!/usr/bin/env python3
"""AUDIT (read-only) of B_quant: completeness / consistency / lineage fields over ALL rows, + sample selection.
Runs on Spark (copies md5-identical to CT-rate).  Writes nothing; prints JSON + CSV blocks to stdout."""
import os, json, glob, collections
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
os.nice(10)
import numpy as np, pandas as pd
W = os.path.expanduser("~/Desktop/Tony/emphysema_5mm/B_quant/work")
out = {}
rows = []
per = {}
for f in ["feat_ct.jsonl", "feat_spark.jsonl", "feat_spark_remote.jsonl"]:
    n = nerr = nbad = 0; ok_ids = []; err_ids = []
    for l in open(f"{W}/{f}"):
        n += 1
        try:
            d = json.loads(l)
        except Exception:
            nbad += 1; continue
        if "error" in d:
            nerr += 1; err_ids.append((d["volume"], d["error"][:160])); continue
        d["_file"] = f; ok_ids.append(d["volume"]); rows.append(d)
    c = collections.Counter(ok_ids)
    per[f] = {"lines": n, "unparsable": nbad, "error_rows": nerr, "ok_rows": len(ok_ids), "ok_unique": len(c),
              "dup_ok_within": sum(v - 1 for v in c.values() if v > 1), "error_examples": err_ids[:5],
              "error_ids_unique": len(set(i for i, _ in err_ids))}
    per[f]["_ok"] = set(ok_ids); per[f]["_err"] = set(i for i, _ in err_ids)
files = list(per)
cross = {}
for i in range(3):
    for j in range(i + 1, 3):
        cross[f"{files[i]}&{files[j]}"] = len(per[files[i]]["_ok"] & per[files[j]]["_ok"])
allok = set().union(*[per[f]["_ok"] for f in files])
allerr = set().union(*[per[f]["_err"] for f in files])
M = pd.read_csv(f"{W}/meta.csv", index_col=0)
SP = pd.read_csv(f"{W}/split.csv", index_col=0)
out["per_file"] = {f: {k: v for k, v in per[f].items() if not k.startswith("_")} for f in files}
out["cross_file_ok_overlap"] = cross
out["union_ok"] = len(allok)
out["errors_never_succeeded"] = sorted(allerr - allok)[:20]
out["n_errors_never_succeeded"] = len(allerr - allok)
out["meta_n"] = len(M); out["meta_split"] = M.split.value_counts().to_dict()
out["meta_minus_ok"] = sorted(set(M.index) - allok)[:10]; out["ok_minus_meta"] = sorted(allok - set(M.index))[:10]
out["meta_ids_not_traindev_in_split"] = int((~SP.reindex(M.index).split.isin(["train", "dev"])).sum())
out["any_valid_or_test_id"] = int(sum(1 for i in allok if not i.startswith("train_")))
out["split_csv_splits"] = SP.split.value_counts(dropna=False).to_dict()
# lineage fields over all rows
F = pd.DataFrame(rows).drop_duplicates("volume", keep="last").set_index("volume")
lin = pd.json_normalize(F["lineage"].tolist()).set_index(F.index)
lin["file"] = F["_file"]; lin["host"] = F["host"]
lin["img_base_ok"] = [os.path.basename(p).split(".")[0] == v for v, p in zip(lin.index, lin.img)]
lin["mask_base_ok"] = [os.path.basename(p) == v + ".nii.gz" for v, p in zip(lin.index, lin["mask"])]
lin["img_z"] = lin.img_zooms.map(lambda z: z[2]); lin["mask_z"] = lin.mask_zooms.map(lambda z: z[2])
lin["inplane_eq"] = [np.allclose(a[:2], b[:2], atol=1e-4) for a, b in zip(lin.img_zooms, lin.mask_zooms)]
lin["ext"] = np.where(lin.img.str.endswith(".npz"), "npz", "nii.gz")
g = lin.groupby(["file", "host"]).agg(n=("img", "size"), img_dirs=("img", lambda s: dict(collections.Counter(map(os.path.dirname, s)))),
                                         mask_dirs=("mask", lambda s: dict(collections.Counter(map(os.path.dirname, s)))),
                                         npz=("ext", lambda s: int((s == "npz").sum())), niigz=("ext", lambda s: int((s == "nii.gz").sum())),
                                         simT5=("sim_T_mm", lambda s: int((s == 5.0).sum())), simT_nan=("sim_T_mm", lambda s: int(s.isna().sum())),
                                         remote=("remote", lambda s: dict(collections.Counter(map(str, s)))),
                                         img_base_ok=("img_base_ok", "all"), mask_base_ok=("mask_base_ok", "all"),
                                         img_z_max_dev=("img_z", lambda s: float(np.abs(s - 5).max())),
                                         mask_z_max_dev=("mask_z", lambda s: float(np.abs(s - 5).max())), inplane_eq=("inplane_eq", "all"))
out["lineage_by_file"] = json.loads(g.reset_index().to_json(orient="records", force_ascii=False))
out["npz_with_simT_nan"] = int(((lin.ext == "npz") & lin.sim_T_mm.isna()).sum())
out["niigz_ids_n"] = int((lin.ext == "nii.gz").sum())
out["inplane_spacing_img_px_quantiles"] = np.quantile(lin.img_zooms.map(lambda z: z[0]), [0, .01, .5, .99, 1]).tolist()
# whole-dataset consistency: hist-derived laa950_a / laa950_e (features_5mm) vs scalar from extract (jsonl region_stats)
X = pd.read_csv(f"{W}/features_5mm.csv.gz", index_col=0)
out["features_shape"] = list(X.shape); out["features_dup_index"] = int(X.index.duplicated().sum())
out["features_ids_eq_meta"] = bool(set(X.index) == set(M.index))
na = X.isna().sum(); out["feature_nan_counts_nonzero"] = {k: int(v) for k, v in na[na > 0].items()}
inf = np.isinf(X.select_dtypes("number")).sum(); out["feature_inf_nonzero"] = {k: int(v) for k, v in inf[inf > 0].items()}
J = F.reindex(X.index)
for a, b in [("laa950_a", "whole_laa950"), ("laa910_a", "whole_laa910"), ("laa930_a", "whole_laa930"), ("laa950_e", "s_whole_laa950"),
             ("p15_a", "whole_p15"), ("upper_laa950", "upper_laa950"), ("RUL_laa950", "RUL_laa950")]:
    d = (X[a] - pd.to_numeric(J[b], errors="coerce")).abs()
    out[f"cons_{a}_vs_{b}"] = {"max_abs": float(d.max()), "n_gt_1e-6": int((d > 1e-6).sum()), "nan": int(d.isna().sum())}
# raw scalar sanity
for c in ["lung_ml", "lung_raw_ml", "whole_n", "trach_core_med", "aorta_med", "air_offset", "whole_mean", "sec"]:
    v = pd.to_numeric(F[c], errors="coerce")
    out[f"dist_{c}"] = {"nan": int(v.isna().sum()), "q": [round(float(x), 3) for x in np.nanquantile(v, [0, .001, .01, .5, .99, .999, 1])]}
out["lung_ml_lt_1000"] = int((pd.to_numeric(F.lung_ml) < 1000).sum())
out["lung_ml_lt_500_ids"] = F.index[pd.to_numeric(F.lung_ml) < 500].tolist()[:20]
out["whole_n_lt_50"] = int((pd.to_numeric(F.whole_n) < 50).sum())
out["air_offset_ok_frac"] = float(F.air_offset_ok.fillna(False).astype(bool).mean())
out["trach_n0"] = int((pd.to_numeric(F.trach_n) == 0).sum()); out["aorta_n0"] = int((pd.to_numeric(F.aorta_n) == 0).sum())
# hist file count check
out["hist_files"] = len(glob.glob(f"{W}/hist/*.npz"))
# sample selection for lineage header checks (>=30) and recompute (10): stratified by host & ext & dir
rng = np.random.default_rng(20261124)
lin["dir"] = lin.img.map(os.path.dirname)
samp = []
for (h, dd, e), grp in lin.groupby(["host", "dir", "ext"]):
    k = {"npz": 8, "nii.gz": 4}[e] if "redo" not in dd and "rerun" not in dd else 3
    samp += list(rng.choice(grp.index.values, size=min(k, len(grp)), replace=False))
S = lin.loc[samp, ["host", "file", "img", "mask", "sim_T_mm", "ext"]]
S["s"] = 1
print("JSON_BEGIN"); print(json.dumps(out, ensure_ascii=False, indent=1, default=str)); print("JSON_END")
print("SAMPLE_BEGIN"); print(S.to_csv()); print("SAMPLE_END")
