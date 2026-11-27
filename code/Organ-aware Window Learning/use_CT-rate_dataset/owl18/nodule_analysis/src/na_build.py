"""Build per-case master table for lung-nodule label/detector analysis (pilot 3,500 only: train 3,000 + dev 500).
Reads: nodule_feats pilot npz (comps / comps_p03 / sparse probs), fine_lung_pilot labels (fold), split.csv (text_id),
v6_train_compact.jsonl (status / quotes / detail), official TRAIN reports + TRAIN metadata (pilot ids are all official train),
pilot scores (R3, R3+Sn, R3+S). test_locked / official valid files are never opened.
Writes work/master.pkl, work/comps.pkl"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi

O = Path("/media/daikso/Tony/CT-rate/owl18")
NF = O / "nodule_feats"
OUT = O / "nodule_analysis" / "work"
OUT.mkdir(parents=True, exist_ok=True)
COLS = ["k", "vol_mm3", "eqd_mm", "pmax", "pmean", "hu_mean", "hu_max", "lobe", "ext_max_mm", "cx", "cy", "cz"]
LOBE = {1: "LUL", 2: "LLL", 3: "RUL", 4: "RML", 5: "RLL"}

ids = open(NF / "logs/ids_pilot.txt").read().split()
assert all(i.startswith("train_") for i in ids)
lab = pd.read_csv(O / "fine_lung_pilot/labels_pilot.csv", index_col=0).loc[ids]
assert set(lab.split) == {"train", "dev"}
sp = pd.read_csv(O / "split.csv", usecols=["volume", "patient_id", "text_id", "split", "age", "sex"]).set_index("volume").loc[ids]
assert set(sp.split) <= {"train", "dev"}
M = pd.DataFrame(index=pd.Index(ids, name="id"))
M["split"] = lab.split; M["fold"] = lab.fold; M["patient_id"] = sp.patient_id; M["text_id"] = sp.text_id
M["y0"] = lab.lung_nodule.astype(int)

# ---- v6 LLM extraction
need = set(M.text_id)
v6 = {}
for line in open(O / "error_analysis/v6_train_compact.jsonl"):
    r = json.loads(line)
    if r["text_id"] in need:
        a = r["ans"]["lung_nodule"]
        v6[r["text_id"]] = dict(st=a["s"], q=a["q"], d=a["d"], flag="lung_nodule" in r["review_flags"],
                                qbad=any("lung_nodule" in str(x) for x in r["quotes_bad"]))
stc = pd.read_csv(O / "labels_disease18_status.csv", usecols=["volume", "lung_nodule"]).set_index("volume").lung_nodule
for t in set(M.text_id) - set(v6):   # texts shared with official valid are not in the train-only compact file: status only
    v6[t] = dict(st=None, q=[], d={}, flag=False, qbad=False)
M["v6_missing"] = M.text_id.map(lambda t: v6[t]["st"] is None)
M["status"] = [v6[t]["st"] or stc.loc[i] for i, t in zip(M.index, M.text_id)]
M["quotes"] = M.text_id.map(lambda t: " || ".join(v6[t]["q"]))
M["rep_mm"] = M.text_id.map(lambda t: v6[t]["d"].get("largest_mm")).astype(float)
M["atten"] = M.text_id.map(lambda t: v6[t]["d"].get("attenuation", "not_stated"))
M["side"] = M.text_id.map(lambda t: v6[t]["d"].get("side", "not_stated"))
M["rep_lobes"] = M.text_id.map(lambda t: ",".join(v6[t]["d"].get("lobes", []) or []))
M["review_flag"] = M.text_id.map(lambda t: v6[t]["flag"])
M["quotes_bad"] = M.text_id.map(lambda t: v6[t]["qbad"])
q = M.quotes.str.lower()
M["millimetric"] = q.str.contains(r"millimetric|millimeter|millimetr|mm-sized|mm sized|tiny|micronodul|punctate|small nodul")
M["calcified_q"] = q.str.contains(r"calcif|granulom")

def size_bin(r):
    if r.status != "present":
        return r.status
    m = r.rep_mm
    if np.isfinite(m):
        return "≤4 mm" if m < 5 else "5–9 mm" if m < 10 else "10–19 mm" if m < 20 else "≥20 mm"
    return "未寫大小·微小" if r.millimetric else "未寫大小·其他"
M["size_bin"] = M.apply(size_bin, axis=1)

# ---- reports (official TRAIN reports only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv")
rep["id"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep.set_index("id").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
M["technique"] = rep.Technique_EN.fillna("")

# ---- metadata (official TRAIN metadata)
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                 usecols=["VolumeName", "Manufacturer", "ManufacturerModelName", "ConvolutionKernel", "ZSpacing", "XYSpacing", "CTDIvol"])
md["id"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md.set_index("id").reindex(ids)
M["vendor"] = md.Manufacturer.replace({"SIEMENS": "Siemens", "Siemens Healthineers": "Siemens"}).fillna("?")
M["kernel_raw"] = md.ConvolutionKernel.astype(str)
M["zsp"] = pd.to_numeric(md.ZSpacing, errors="coerce")
F = pd.read_csv(NF / "features_pilot.csv", index_col=0, usecols=lambda c: c in ("id", "kcat", "sp_z", "sp_xy") or c == "Unnamed: 0")
M["kcat"] = F.kcat.reindex(ids).fillna("other").values

# ---- scores
S = pd.read_csv(NF / "results/scores_pilot.csv", index_col=0).reindex(ids)
def col(name):
    c = [x for x in S.columns if x.startswith("lung_nodule|" + name)]
    assert len(c) == 2, (name, c)
    o, d = [x for x in c if x.endswith("|oof")][0], [x for x in c if x.endswith("|dev")][0]
    return np.where(M.split == "train", S[o], S[d])
M["s_R3"] = col("R3 ")
M["s_R3Sn"] = col("F2 融合 R3 + Sn（")
M["s_R3S"] = col("F2 融合 R3 + S（GBM")
M["s_Sn"] = col("Sn 結節（全部）")

# ---- detector components
rows = []
thr_rows = []
for i in ids:
    z = np.load(NF / "cases" / f"{i}.npz")
    for nm in ("comps", "comps_p03"):
        c = z[nm].reshape(-1, len(COLS))
        for r in c:
            rows.append([i, nm] + list(map(float, r)))
    # lower-threshold components from sparse probs (p >= .1 stored); size + prob only
    co, pr = z["sp_coord"].astype(int), z["sp_prob"].astype(np.float32) / 255
    out = {}
    for t in (0.1, 0.2, 0.3, 0.5):
        keep = pr >= t - 1e-6
        if keep.sum() == 0:
            out[t] = []
            continue
        cc, pp = co[keep], pr[keep]
        lo = cc.min(0); shp = cc.max(0) - lo + 1
        g = np.zeros(shp, bool); g[tuple((cc - lo).T)] = True
        P = np.zeros(shp, np.float32); P[tuple((cc - lo).T)] = pp
        L, n = ndi.label(g, structure=np.ones((3, 3, 3), bool))
        if n == 0:
            out[t] = []; continue
        idx = np.arange(1, n + 1)
        nv = ndi.sum_labels(np.ones(shp, np.float32), L, idx)
        pm = ndi.maximum(P, L, idx); pmean = ndi.mean(P, L, idx)
        eq = (6 * nv * 1.5 ** 3 / np.pi) ** (1 / 3)
        for e, a, b in zip(eq, pm, pmean):
            thr_rows.append([i, t, float(e), float(a), float(b)])
C = pd.DataFrame(rows, columns=["id", "src"] + COLS)
C["lobe_name"] = C.lobe.astype(int).map(LOBE).fillna("none")
T = pd.DataFrame(thr_rows, columns=["id", "thr", "eqd_mm", "pmax", "pmean"])
C.to_pickle(OUT / "comps.pkl"); T.to_pickle(OUT / "comps_thr.pkl")
M.to_pickle(OUT / "master.pkl")
print(M.shape, C.shape, T.shape)
print(pd.crosstab(M.status, M.y0))
print(M.size_bin.value_counts())
