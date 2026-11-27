"""Build per-case master table for 食道裂孔疝氣 hiatal_hernia (train + dev only).  Adapted from emphysema_analysis/em_build.py.
Reads split.csv, labels_disease18(.csv/_status.csv) (+ v6.1 for comparison), full_v6_merged.jsonl (filtered by train/dev
text_id BEFORE parsing), official TRAIN reports + TRAIN metadata (train/dev rows only), opt6 v6 calibrated scores (current
best) + stack_radar5_owl3 + its base models, OWL patches/<id>.json geometry (train/dev ids only), RADAR h5 organ voxel
counts (train/dev rows only).  test_locked / official valid files are never opened.  Writes work/master.pkl"""
import json, re, sys
import numpy as np, pandas as pd
import h5py
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *

sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"}
ids = sp.index
M = sp[["patient_id", "text_id", "split", "fold", "age", "sex", "region_combo"]].copy()
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
lab61 = pd.read_csv(O + "/labels_disease18_v6_1.csv", index_col="volume").reindex(ids)
M["y"] = lab[F]
M["y61"] = lab61[F]
M["status"] = st[F]
for f in FINDINGS:
    if f != F:
        M["y_" + f] = lab[f]; M["st_" + f] = st[f]

# ---- v6 raw answers (train/dev text ids only)
need = set(M.text_id)
v6 = {}
pat = re.compile(r'"text_id": "([0-9a-f]+)"')
with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
    for line in fh:
        m = pat.search(line[:80])
        if not m or m.group(1) not in need:
            continue
        r = json.loads(line)
        a = r["answer"][F]
        v6[r["text_id"]] = dict(st=a["status"], q=a["quotes"], why=a.get("why", ""), d=a["detail"],
                                flag=F in (r.get("review_flags") or []))
print("v6 found", len(v6), "of", len(need))
g = lambda t, k, dflt=None: v6.get(t, {}).get(k, dflt)
M["v6_missing"] = ~M.text_id.isin(v6)
M["st_json"] = M.text_id.map(lambda t: g(t, "st"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()))
M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", [])))
M["why"] = M.text_id.map(lambda t: g(t, "why", ""))
M["dsize"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("size", "not_stated"))
M["dtype"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("type", "not_stated"))
M["review_flag"] = M.text_id.map(lambda t: bool(g(t, "flag", False)))

# ---- reports (official TRAIN file only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")

# ---- scanner metadata (official TRAIN metadata only)
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                 usecols=["VolumeName", "Manufacturer", "ZSpacing", "NumberofSlices", "PatientSex", "ReconstructionDiameter"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(ids)].set_index("volume").reindex(ids)
M["sex"] = M.sex.fillna(md.PatientSex)
M["manu"] = md.Manufacturer.replace({"SIEMENS": "Siemens Healthineers"}).fillna("NA")
M["zsp"] = pd.to_numeric(md.ZSpacing, errors="coerce")
M["zlen_mm"] = pd.to_numeric(md.NumberofSlices, errors="coerce") * M.zsp
M["fov_mm"] = pd.to_numeric(md.ReconstructionDiameter, errors="coerce")

# ---- positive sub-groups from quotes (mutually exclusive, priority order)
q = M.quotes.str.lower()
R = {
    "large": r"\b(large|giant|massive|huge|big|significant|marked|prominent|considerable|wide)\b|intrathoracic stomach|upside[- ]down|most of the stomach|large part of the stomach|whole stomach|entire stomach",
    "moderate": r"\bmoderate|\bmoderately",
    "parae": r"para-?o?esophageal|rolling|mixed[- ]type|mixed type|type (ii|iii|2|3)\b",
    "sliding": r"sliding|axial|type (i|1)\b",
    "small": r"\b(small|mild|mildly|minimal|minimally|slight|slightly|tiny|minor|little|limited|incipient|early)\b",
    "occl": r"occlusive|occluding",
    "fundus": r"fundus|gastric|stomach",
}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)
M["kw_hh"] = q.str.contains(r"hiat|hernia")


def size_grp(row):
    if row.y != 1:
        return None
    if row.kw_large or row.dsize == "large":
        return "large"
    if row.kw_moderate or row.dsize == "moderate":
        return "moderate"
    if row.kw_small or row.dsize == "small":
        return "small"
    return "nosize"


def type_grp(row):
    if row.y != 1:
        return None
    if row.kw_parae or row.dtype == "paraesophageal":
        return "parae"
    if row.kw_sliding or row.dtype == "sliding":
        return "sliding"
    return "notype"


M["sizeg"] = M.apply(size_grp, axis=1)
M["typeg"] = M.apply(type_grp, axis=1)

# ---- negatives: explicit denial vs other
spec = q.str.contains(r"hiat|hernia")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_其他否認句", "unmentioned", "uncertain"], default="")

# ---- report-text scan (sentence level) for ALL cases
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"


def kw_sent(txt, pat, excl=None, neg=True):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(pat, s, re.I) and (not neg or not re.search(NEG, s, re.I)) and not (excl and re.search(excl, s, re.I)):
            out.append(s.strip())
    return " || ".join(out)


txt = M.findings + " " + M.impression
M["rep_hh"] = txt.map(lambda t: kw_sent(t, r"hiat|hernia", r"inguinal|umbilical|incisional|ventral|abdominal wall|bochdalek|morgagni|disc|disk|lumbar|spinal|schmorl|femoral"))
M["rep_hh_any"] = txt.str.contains(r"hiat", case=False)
M["rep_hh_neg"] = txt.map(lambda t: kw_sent(t, r"hiat", None, neg=False))
M["rep_eso"] = txt.map(lambda t: kw_sent(t, r"esophag|oesophag", r"hiat|hernia"))
M["rep_eso_dil"] = txt.str.contains(r"(esophag\w*|oesophag\w*)[^.]{0,60}(dilat|ectasi|widen|enlarg|thicken|fluid|air[- ]fluid)|(dilat|ectasi|widen|enlarg|thicken)\w*[^.]{0,40}(esophag|oesophag)", case=False)
M["rep_upper_abd"] = txt.str.contains(r"liver|gallbladder|spleen|adrenal|kidney|pancrea|upper abdom", case=False)
M["txt_len"] = txt.str.len()

# ---- scores
def load_scores(oof, dev, cols=None):
    a = pd.read_csv(oof, index_col="volume"); b = pd.read_csv(dev, index_col="volume")
    cols = cols or FINDINGS
    return pd.concat([a[cols], b[cols]]).reindex(ids)


S = load_scores(BK + "/opt6/final/v6/calibrated/scores_train_oof_prob.csv", BK + "/opt6/final/v6/calibrated/scores_dev_prob.csv")
R0 = load_scores(BK + "/owl_probe/full/runs/stack_radar5_owl3/oof_scores.csv", BK + "/owl_probe/full/runs/stack_radar5_owl3/dev_scores.csv")
assert S.notna().all().all()
M["s"] = S[F]; M["s_ref"] = R0[F]
for f in FINDINGS:
    if f != F:
        M["s_" + f] = S[f]
BASES = {"radar_lin": BK + "/radar_models/lin_gate", "radar_mlp": BK + "/radar_models/mlp_gate",
         "radar_xgb": BK + "/radar_models/xgb", "owl_E0": BK + "/owl_probe/full/runs/E0__sel__stdunit",
         "owl_E2": BK + "/owl_probe/full/runs/E2__sel__stdunit", "owl_E3l": BK + "/owl_probe/full/runs/E3_late__sel__stdunit"}
for k, d in BASES.items():
    try:
        M["b_" + k] = load_scores(d + "/oof_scores.csv", d + "/dev_scores.csv", [F])[F]
    except Exception as e:
        print("base", k, "missing", e)

# ---- OWL patch geometry (3 mm canonical grid, axis0 = z superior+). train/dev ids only.
UN = ["lung_lower_lobe_left", "lung_lower_lobe_right", "lung_upper_lobe_left", "lung_upper_lobe_right", "heart",
      "esophagus", "stomach", "aorta", "thoracic_spine"]
rows = {}
for v in ids:
    try:
        d = json.load(open(f"{O}/patches/{v}.json"))
    except FileNotFoundError:
        continue
    r = {"nz": d["shape"][0]}
    for u in UN:
        x = d["units"].get(u, {})
        r[f"g_{u}_pres"] = bool(x.get("present", False))
        r[f"g_{u}_vox"] = x.get("voxels", 0)
        bb = x.get("bbox")
        r[f"g_{u}_z0"] = bb[0][0] if bb else np.nan
        r[f"g_{u}_z1"] = bb[1][0] if bb else np.nan
    rows[v] = r
G = pd.DataFrame.from_dict(rows, orient="index").reindex(ids)
print("patch json found", G.nz.notna().sum())
M = M.join(G)

# ---- RADAR organ voxel counts (train/dev rows only, read by sorted positions)
with h5py.File("/media/daikso/Tony/A6000/ctrate_radar/ctrate_radar.h5", "r") as h:
    vn = pd.Index([x.decode() if isinstance(x, bytes) else str(x) for x in h["volume_name"][:]]).str.replace(".nii.gz", "", regex=False)
    organs = [str(o) for o in h.attrs["organs"]]
    pos = np.where(vn.isin(ids))[0]
    vox = h["organ_voxels"][pos]; pres = h["organ_present"][pos]
    combo = h["combo"][pos]
RV = pd.DataFrame(vox, index=vn[pos], columns=["rv_" + o for o in organs])
for o in ["liver", "stomach", "esophagus", "spleen", "kidney", "lung", "heart"]:
    M["rv_" + o] = RV["rv_" + o].reindex(ids)
M["radar_combo"] = pd.Series([c.decode() if isinstance(c, bytes) else str(c) for c in combo], index=vn[pos]).reindex(ids)

M.to_pickle(FA + "/work/master.pkl")

tr = M[M.split == "train"]; dv = M[M.split == "dev"]
print(M.shape, "train labelled", tr.y.notna().sum(), "pos", int(tr.y.sum()), "dev pos", int(dv.y.sum()))
print("OOF AUROC best", auroc(tr.y, tr.s), "ref", auroc(tr.y, tr.s_ref), "matched", matched_auc(tr.y, tr.s, tr.age))
print("dev AUROC best", auroc(dv.y, dv.s), "ref", auroc(dv.y, dv.s_ref))
for k in BASES:
    if "b_" + k in M:
        print("base", k, auroc(tr.y, tr["b_" + k]), auroc(dv.y, dv["b_" + k]))
print(pd.crosstab(tr.status, tr.y.fillna(-1)))
print("v6 vs v6.1:", pd.crosstab(tr.y.fillna(-1), tr.y61.fillna(-1)))
print(tr[tr.y == 1].sizeg.value_counts()); print(tr[tr.y == 1].typeg.value_counts())
print(tr[tr.y == 1].dsize.value_counts()); print(tr[tr.y == 1].dtype.value_counts())
print(tr.neg_type.value_counts())
print(tr.region_combo.value_counts()); print(tr.radar_combo.value_counts())
print("neg with non-negated hh sentence", int(((tr.y == 0) & (tr.rep_hh != "")).sum()),
      "pos without", int(((tr.y == 1) & (tr.rep_hh == "")).sum()))
