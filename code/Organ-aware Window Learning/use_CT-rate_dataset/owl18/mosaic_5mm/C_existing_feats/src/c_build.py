"""C 組 步驟 1：把各個「合格」既有 5 mm 特徵集對齊到 train+dev 23,868 列，存到 work/。
只讀特徵檔（不讀影像）。每個集合的來源與血統見 report.md 的血統表；不合格的集合（airway_emb_5mm、pbt_wall5、
nodule_enc、舊 mosaic_attenuation_analysis 等）在這裡完全不讀（c_common.install_guard 會擋）。"""
import os, sys, json, glob, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_common import *

install_guard()
t0 = time.time()
M = load_base()
vols = M.index.values
os.makedirs(W, exist_ok=True)
M.to_pickle(W + "/master.pkl")
src = {}


def jsonl_rows(files):
    rows = {}
    for f in files:
        with open(f) as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                if "error" in r or "volume" not in r:
                    continue
                rows[r["volume"]] = r
    return rows


def scalar_frame(rows, drop_keys):
    out = {}
    for v, r in rows.items():
        out[v] = {k: (float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else np.nan)
                  for k, x in r.items() if k not in drop_keys and not isinstance(x, (dict, list, str, bool))}
    return pd.DataFrame.from_dict(out, orient="index")


# ---------------------------------------------------------------- 1. 密度定量（emphysema_5mm/B_quant，eq5_extract.py）
BQ = O + "/emphysema_5mm/B_quant/work"
rows = jsonl_rows([BQ + "/feat_spark.jsonl", BQ + "/feat_spark_remote.jsonl", BQ + "/feat_ct.jsonl"])
lin_ok = sum(1 for r in rows.values() if abs(r["lineage"]["mask_zooms"][2] - 5.0) < 1e-3 and abs(r["lineage"]["img_zooms"][2] - 5.0) < 1e-3
             and ("all5mm/features/masks" in r["lineage"]["mask"] or "nod5/masks5" in r["lineage"]["mask"])
             and r["lineage"].get("sim_T_mm") in (5.0, None))
D = scalar_frame(rows, {"volume", "sx", "sy", "sz", "nz", "host", "sec", "lineage", "air_offset_ok", "trach_core_r"})
D = D[[c for c in D.columns if not c.endswith("_n")]]          # voxel counts duplicate *_ml
D = D.reindex(vols)
if not os.path.exists(W + "/F_dens.pkl"):
    D.to_pickle(W + "/F_dens.pkl")
src["dens"] = dict(n_rows=len(rows), n_aligned=int(D.notna().any(axis=1).sum()), n_cols=D.shape[1], lineage_5mm_rows=lin_ok)
print("dens", D.shape, lin_ok, time.time() - t0, flush=True)

# ---------------------------------------------------------------- 2. 肺葉定量（redo5mm/atelectasis lobe5_feats.py）
LW = O + "/redo5mm/atelectasis/work"
rows5 = jsonl_rows([LW + "/lobe5_spark.jsonl", LW + "/lobe5_ct.jsonl", LW + "/lobe5_retry.jsonl", LW + "/lobe5_retry2.jsonl"])
ex = next(iter(rows5.values()))
lin_keys = [k for k, x in ex.items() if isinstance(x, (dict, str, list, bool))]
L5 = scalar_frame(rows5, {"volume", "sec", "host"} | set(lin_keys))
L5 = L5[[c for c in L5.columns if not any(c.startswith(p) for p in ("img_", "mask_", "sim_", "lock_", "read_"))]]
L5 = L5.reindex(vols)
if not os.path.exists(W + "/F_lobe5.pkl"):
    L5.to_pickle(W + "/F_lobe5.pkl")
src["lobe5"] = dict(n_rows=len(rows5), n_aligned=int(L5.notna().any(axis=1).sum()), n_cols=L5.shape[1], lineage_keys=lin_keys)
print("lobe5", L5.shape, lin_keys, time.time() - t0, flush=True)

# ---------------------------------------------------------------- 3. D117-ft 5 mm 氣道＋密度定量（d117_5mm_full quant5_raw.pkl）
Q = pd.read_pickle(O + "/d117_5mm_full/work/quant5_raw.pkl")
Q = Q.apply(pd.to_numeric, errors="coerce").reindex(vols)
if not os.path.exists(W + "/F_d117q.pkl"):
    Q.to_pickle(W + "/F_d117q.pkl")
src["d117q"] = dict(n_aligned=int(Q.notna().any(axis=1).sum()), n_cols=Q.shape[1])
print("d117q", Q.shape, time.time() - t0, flush=True)

# ---------------------------------------------------------------- 4. D117-ft 5 mm 嵌入 emb5（全域 g_＋肺葉 l_）
# 用 d117_5mm_full/work/emb5_matrix.pkl：f_eval.py 以 pilot load_emb 從 out/emb5（全部 5 mm 新管線）組成的矩陣，逐檔讀取太慢（HDD）。
if not os.path.exists(W + "/E_d117e.npy"):
    E5 = pd.read_pickle(O + "/d117_5mm_full/work/emb5_matrix.pkl")
    miss = int((~pd.Index(vols).isin(E5.index)).sum())
    E5 = E5.reindex(vols)
    np.save(W + "/E_d117e.npy", E5.values.astype(np.float32))
    src["d117e"] = dict(dim=int(E5.shape[1]), missing=miss, col_example=list(E5.columns[:3]))
    del E5
else:
    src["d117e"] = dict(dim=16022, missing=3, note="built in first run")
print("d117e", src["d117e"], time.time() - t0, flush=True)
# 5. emb5x（中央/周邊、左右、肺葉 pooling）由 c_build_x.py 另外平行讀取

# ---------------------------------------------------------------- 6. OWL 5 mm 逐肺葉 embedding（emphysema_5mm/C_owl owl5_Z：all5mm U4 emb_matrix 肺葉 unit 的 PCA128）
CO = O + "/emphysema_5mm/C_owl/work"
Z = np.load(CO + "/owl5_Z.npy"); P = np.load(CO + "/owl5_P.npy")[:, :5]; ov = np.load(CO + "/owl5_vol.npy")
pos = pd.Series(np.arange(len(ov)), index=ov).reindex(vols)
assert pos.notna().all()
Z = Z[pos.values.astype(int)]; P = P[pos.values.astype(int)]
np.save(W + "/E_owl.npy", Z.reshape(len(vols), -1).astype(np.float32))
np.save(W + "/E_owl_P.npy", P)
src["owl"] = dict(dim=int(Z.shape[1] * Z.shape[2]), missing_lobes=int((~P).sum()))
print("owl", Z.shape, time.time() - t0, flush=True)

# ---------------------------------------------------------------- 7. RADAR 5 mm（all5mm radar5.h5：lung / trachea / pulmonary_artery 器官 emb＋whole）
import h5py
with h5py.File(O + "/all5mm/features/radar5.h5", "r") as f:
    org = [o if isinstance(o, str) else o.decode() for o in f.attrs["organs"]]
    hv = [x.decode() if isinstance(x, bytes) else x for x in f["volume_name"][:]]
    sel = [org.index(o) for o in ("lung", "trachea", "pulmonary_artery")]
    ss = sorted(sel); back = [ss.index(i) for i in sel]          # h5py needs increasing indices
    E = f["organ_emb"][:, ss, :][:, back, :]; Pr = f["organ_present"][:, ss][:, back]; Wh = f["whole_emb"][:]
pos = pd.Series(np.arange(len(hv)), index=hv).reindex(vols)
assert pos.notna().all()
ix = pos.values.astype(int)
E = E[ix].astype(np.float32); Pr = Pr[ix].astype(bool); Wh = Wh[ix].astype(np.float32)
E[~Pr] = np.nan
R = np.concatenate([E.reshape(len(vols), -1), Wh], 1)
np.save(W + "/E_radar.npy", R)
src["radar"] = dict(dim=int(R.shape[1]), organ_absent={o: int((~Pr[:, i]).sum()) for i, o in enumerate(("lung", "trachea", "pulmonary_artery"))})
print("radar", R.shape, time.time() - t0, flush=True)

# ---------------------------------------------------------------- 8. 其他 17 類 5 mm 分數（opt6 final 5 mm，同一檔案的其他欄）
so = pd.read_csv(S5_DIR + "/scores_train_oof_prob.csv", index_col="volume")
sd = pd.read_csv(S5_DIR + "/scores_dev_prob.csv", index_col="volume")
S17 = pd.concat([so, sd]).reindex(vols).drop(columns=[FIND])
S17 = pd.DataFrame(logit(S17.values), index=vols, columns=S17.columns)
S17.to_pickle(W + "/F_s17.pkl")
src["s17"] = dict(n_cols=S17.shape[1])

# ---------------------------------------------------------------- 9. 5 mm MIL 分數（支擴 MIL c2、纖維化 fib5 c1；同 split fold 的 OOF，dev＝全 train 重訓）
mo = pd.read_csv(O + "/bronchiectasis_mil5/runs/full_c2/oof.csv", index_col="volume")[["logit_bx"]]
md = pd.read_csv(O + "/bronchiectasis_mil5/runs/full_c2/dev.csv", index_col="volume")[["logit_bx"]]
fo = pd.read_csv(O + "/fib5/runs/full_c1_5mm/oof.csv", index_col="volume")[["p0", "p1", "p2"]]
fd = pd.read_csv(O + "/fib5/runs/full_c1_5mm/dev.csv", index_col="volume")[["p0", "p1", "p2"]]
MF = pd.concat([pd.concat([mo, md]), pd.concat([fo, fd]).add_prefix("fib_")], axis=1).reindex(vols)
MF.to_pickle(W + "/F_mil.pkl")
src["mil"] = dict(n_bx=int(MF.logit_bx.notna().sum()), n_fib=int(MF.fib_p0.notna().sum()))

# ---------------------------------------------------------------- 10. 肺葉間／區域間離散度（由 1、2、6 衍生）
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
X = pd.DataFrame(index=vols)
for st in ["mean", "sd", "p05", "p10", "p15", "p25", "p50", "p75", "p90", "laa950", "laa930", "laa910"]:
    A = D[[f"{l}_{st}" for l in LOB]].values
    X[f"lobeSD_{st}"] = np.nanstd(A, 1); X[f"lobeRange_{st}"] = np.nanmax(A, 1) - np.nanmin(A, 1)
    X[f"lobeMaxAbsZ_{st}"] = np.nanmax(np.abs(A - np.nanmean(A, 1, keepdims=True)), 1)
    X[f"UmL_{st}"] = D[f"upper_{st}"] - D[f"lower_{st}"]
    X[f"SmC_{st}"] = D[f"shell_{st}"] - D[f"core_{st}"]
    wl = D[["LUL_ml", "LLL_ml"]].values; wr = D[["RUL_ml", "RML_ml", "RLL_ml"]].values
    lv = (D[["LUL_" + st, "LLL_" + st]].values * wl).sum(1) / wl.sum(1)
    rv = (D[["RUL_" + st, "RML_" + st, "RLL_" + st]].values * wr).sum(1) / wr.sum(1)
    X[f"absLmR_{st}"] = np.abs(lv - rv)
for reg in ["whole", "upper", "middle", "lower", "shell", "core"] + LOB:
    X[f"{reg}_IQR"] = D[f"{reg}_p75"] - D[f"{reg}_p25"]
    X[f"{reg}_P90mP10"] = D[f"{reg}_p90"] - D[f"{reg}_p10"]
    X[f"{reg}_P50mP15"] = D[f"{reg}_p50"] - D[f"{reg}_p15"]
for st in ["mean", "f500", "f950", "f100", "sd", "med"]:
    cols = [f"{l}_{st}" for l in LOB]
    if all(c in L5.columns for c in cols):
        A = L5[cols].values
        X[f"l5_lobeSD_{st}"] = np.nanstd(A, 1); X[f"l5_lobeRange_{st}"] = np.nanmax(A, 1) - np.nanmin(A, 1)
Zc = np.where(P[..., None], Z, np.nan)
cen = np.nanmean(Zc, 1, keepdims=True)
dc = np.sqrt(np.nansum((Zc - cen) ** 2, 2))
X["owl_lobe_dcen_mean"] = np.nanmean(dc, 1); X["owl_lobe_dcen_max"] = np.nanmax(dc, 1)
pd_ = [np.sqrt(((Z[:, i] - Z[:, j]) ** 2).sum(1)) for i in range(5) for j in range(i + 1, 5)]
pm = np.stack([P[:, i] & P[:, j] for i in range(5) for j in range(i + 1, 5)], 1)
X["owl_lobe_pair_mean"] = np.nanmean(np.where(pm, np.stack(pd_, 1), np.nan), 1)
X["owl_L_UmL"] = np.sqrt(((Z[:, 0] - Z[:, 1]) ** 2).sum(1)); X["owl_R_UmL"] = np.sqrt(((Z[:, 2] - Z[:, 4]) ** 2).sum(1))
X["owl_LmR"] = np.sqrt(((Z[:, :2].mean(1) - Z[:, 2:5].mean(1)) ** 2).sum(1))
X = X.replace([np.inf, -np.inf], np.nan)
X.to_pickle(W + "/F_disp.pkl")
src["disp"] = dict(n_cols=X.shape[1])
print("disp", X.shape, time.time() - t0, flush=True)

json.dump(src, open(W + "/build_summary.json", "w"), indent=1, ensure_ascii=False, default=str)
print("DONE", time.time() - t0, flush=True)
