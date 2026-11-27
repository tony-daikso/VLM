"""Build per-case master table for 支氣管周圍增厚 (peribronchial_thickening).  train + dev only.
Reads split.csv, labels_disease18(.csv/_status.csv), full_v6_merged.jsonl (filtered by train/dev text_id BEFORE parsing),
official TRAIN reports + TRAIN metadata (train/dev rows only), opt6 final v6 calibrated scores (current best), uncalibrated,
+ stack_radar5_owl3 (reference).  test_locked / official valid files are never opened.  Writes work/master.pkl"""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *

B = "bronchiectasis"
sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"}
ids = sp.index
M = sp[["patient_id", "text_id", "split", "fold", "age", "sex"]].copy()
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
for f in FINDINGS:
    M["y_" + f] = lab[f]; M["st_" + f] = st[f]
M["y"] = M["y_" + F]; M["status"] = M["st_" + F]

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
        v6[r["text_id"]] = {f: dict(st=r["answer"][f]["status"], q=r["answer"][f]["quotes"], why=r["answer"][f].get("why", ""),
                                    d=r["answer"][f]["detail"], qbad=any(f in str(x) for x in (r.get("quotes_bad") or [])))
                            for f in (F, B, "lung_opacity")}
print("v6 found", len(v6), "of", len(need), flush=True)
M["v6_missing"] = ~M.text_id.isin(v6)
for f, pre in ((F, ""), (B, "b_"), ("lung_opacity", "o_")):
    g = lambda t, k, dflt=None, f=f: v6.get(t, {}).get(f, {}).get(k, dflt)
    M[pre + "st_json"] = M.text_id.map(lambda t: g(t, "st"))
    M[pre + "quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", []) or []))
    M[pre + "why"] = M.text_id.map(lambda t: g(t, "why", ""))
    M[pre + "side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
    M[pre + "lobes"] = M.text_id.map(lambda t: ",".join((g(t, "d", {}) or {}).get("lobes", []) or []))
    M[pre + "quotes_bad"] = M.text_id.map(lambda t: bool(g(t, "qbad", False)))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()), flush=True)

# ---- reports + metadata (official TRAIN files, train/dev rows only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                 usecols=["VolumeName", "Manufacturer", "ConvolutionKernel", "ZSpacing", "XYSpacing", "ManufacturerModelName", "CTDIvol"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["vendor"] = md.Manufacturer.replace({"SIEMENS": "Siemens", "Siemens Healthineers": "Siemens"}).fillna("?")
M["kernel"] = md.ConvolutionKernel.astype(str).str.replace(r"\[\s*'([^']+)'.*", r"\1", regex=True)
M["zsp"] = pd.to_numeric(md.ZSpacing, errors="coerce")
M["model"] = md.ManufacturerModelName.astype(str); M["ctdi"] = pd.to_numeric(md.CTDIvol, errors="coerce")
M["xysp"] = md.XYSpacing.astype(str).str.extract(r"([0-9.]+)")[0].astype(float)

# ---- positive sub-groups from quotes (mutually exclusive, priority order)
q = M.quotes.str.lower()
M["kw_cuff"] = q.str.contains(r"cuff")
M["kw_pbv"] = q.str.contains(r"peribronchovascular|bronchovascular")
M["kw_wall"] = q.str.contains(r"wall")
M["kw_peri"] = q.str.contains(r"peribronch")


def group(row):
    if row.y != 1:
        return None
    if row.kw_cuff:
        return "cuff"
    if row.kw_pbv:
        return "pbv"
    if row.kw_peri and not row.kw_wall:
        return "peri"
    if row.kw_wall:
        return "wall"
    return "other"


M["grp"] = M.apply(group, axis=1)
MILD = r"\b(minimal|mild|mildly|slight|slightly|minor|few|tiny|subtle|focal|minimally|limited|borderline|faint|small)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|severe|marked|markedly|significant|prominent|advanced|widespread|evident|obvious|increased)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度字眼", np.where(M.severe & ~M.mild, "重度／明顯字眼",
                    np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["nlobes"] = M.lobes.map(lambda s: 0 if s == "" else len(s.split(",")))
M["loc_lower"] = q.str.contains(r"lower|basal|base")
M["loc_upper"] = q.str.contains(r"upper|apex|apical")
M["loc_middle"] = q.str.contains(r"middle|lingul")
M["diffuse_kw"] = q.str.contains(r"\b(?:diffuse|diffusely|widespread|both lungs|bilateral|both|throughout|generali[sz]ed)\b")

# ---- report context (whole report, sentence level non-negated)
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
TXT = (M.findings + " " + M.impression)


def kw_sent(txt, kw):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(kw, s, re.I) and not re.search(NEG, s, re.I):
            out.append(s.strip())
    return " || ".join(out)


CTX = {
    "c_bronchitis": r"bronchitis|bronchiolitis|bronchial (?:disease|pathology|inflam)|airway disease|small airway",
    "c_asthma": r"asthma|reactive airway",
    "c_copd": r"\bcopd\b|chronic obstructive|chronic bronch",
    "c_infect": r"pneumoni|infect|bronchopneumon|covid|viral|atypical|tuberc|aspiration",
    "c_tib": r"tree.in.bud|budding.tree|tree-like|centri?.?acinar|centrilobular|bud\b|budding",
    "c_mucus": r"mucus|mucous plug|mucoid|secretion",
    "c_peri_infilt": r"(?:peribronch|peribronchovascular|bronchovascular)\w*[^.;]{0,40}(?:infiltrat|densit|opacit|consolid|ground.glass|reticul)"
                     r"|(?:infiltrat|densit|opacit|consolid|ground.glass)\w*[^.;]{0,40}peribronch",
    "c_bv_prom": r"(?:bronchovascular|vascular|bronchial) (?:structures?|markings?|bundles?)[^.;]{0,30}(?:prominen|increas|accentuat|thick|dens)"
                 r"|(?:prominen|increas|accentuat)\w*[^.;]{0,30}bronchovascular",
    "c_pbt_kw": r"wall thicken|peribronch\w* thicken|bronch\w* wall|cuffing|peribronchovascular thicken|thickened bronch|thickening of (?:the )?bronch",
}
for k, r in CTX.items():
    M[k] = TXT.map(lambda t, r=r: kw_sent(t, r))
    M[k + "_any"] = M[k].str.len() > 0

# ---- negatives: explicit denial vs blanket normal sentence
spec = q.str.contains(r"bronch|wall|cuff")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_整體正常句", "unmentioned", "uncertain"], default="")

# ---- scores
def load_scores(oof, dev):
    a = pd.read_csv(oof, index_col="volume"); b = pd.read_csv(dev, index_col="volume")
    return pd.concat([a[FINDINGS], b[FINDINGS]]).reindex(ids)


S = load_scores(BK + "/opt6/final/v6/calibrated/scores_train_oof_prob.csv", BK + "/opt6/final/v6/calibrated/scores_dev_prob.csv")
U = load_scores(BK + "/opt6/final/v6/oof_scores.csv", BK + "/opt6/final/v6/dev_scores.csv")
R0 = load_scores(BK + "/owl_probe/full/runs/stack_radar5_owl3/oof_scores.csv", BK + "/owl_probe/full/runs/stack_radar5_owl3/dev_scores.csv")
assert S.notna().all().all()
for f in FINDINGS:
    M["s_" + f] = S[f]; M["u_" + f] = U[f]; M["r_" + f] = R0[f]
M["s"] = M["s_" + F]; M["s_ref"] = M["r_" + F]
M.to_pickle(FA + "/work/master.pkl")
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
print(M.shape, tr.y.notna().sum(), int(tr.y.sum()))
print("OOF cal", auroc(tr.y, tr.s), "uncal", auroc(tr.y, tr["u_" + F]), "ref", auroc(tr.y, tr.s_ref),
      "| dev cal", auroc(dv.y, dv.s), "uncal", auroc(dv.y, dv["u_" + F]), "ref", auroc(dv.y, dv.s_ref))
print(tr[tr.y == 1].grp.value_counts())
print(tr[tr.y == 1].sev.value_counts())
print(tr[tr.y == 1].side.value_counts())
print(tr.neg_type.value_counts())
print(pd.crosstab(tr.status, tr.y.fillna(-1)))
for k in CTX:
    print(k, "pos", round(tr[tr.y == 1][k + "_any"].mean(), 3), "neg", round(tr[tr.y == 0][k + "_any"].mean(), 3),
          "neg n", int(tr[tr.y == 0][k + "_any"].sum()))
print(M.kernel.value_counts().head(15))
print(M.zsp.describe()); print(M.model.value_counts().head(10))
