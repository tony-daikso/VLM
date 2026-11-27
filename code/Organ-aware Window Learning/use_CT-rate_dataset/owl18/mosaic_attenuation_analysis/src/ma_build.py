"""Build per-case master table for 馬賽克衰減 (mosaic_attenuation_pattern), train + dev only.
Reads split.csv, labels_disease18(.csv/_status.csv), full_v6_merged.jsonl (filtered by train/dev text_id BEFORE parsing),
official TRAIN reports + TRAIN metadata (train/dev rows only), opt6 final v6 calibrated scores (current best) and
stack_radar5_owl3 (reference).  test_locked / official valid files are never opened.  Writes work/master.pkl
(adapted from fibrosis_analysis/src/fa_build.py)"""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_attenuation_analysis/src")
from ma_common import *

sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"}
ids = sp.index
M = sp[["patient_id", "text_id", "split", "fold", "age", "sex"]].copy()
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
M["y"] = lab[F]
M["status"] = st[F]
for f in FINDINGS:
    if f != F:
        M["y_" + f] = lab[f]; M["st_" + f] = st[f]

# ---- v6 raw answers (train/dev text ids only); keep quotes of a few related findings too
need = set(M.text_id)
REL = ["lung_opacity", "peribronchial_thickening", "bronchiectasis", "emphysema", "interlobular_septal_thickening", "lung_nodule"]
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
                                flag=F in (r.get("review_flags") or []),
                                qbad=any(F in str(x) for x in (r.get("quotes_bad") or [])),
                                op=(r["answer"]["lung_opacity"].get("detail") or {}).get("pattern", "not_stated"),
                                relq={k: " || ".join(r["answer"][k]["quotes"]) for k in REL})
print("v6 found", len(v6), "of", len(need))
g = lambda t, k, dflt=None: v6.get(t, {}).get(k, dflt)
M["v6_missing"] = ~M.text_id.isin(v6)
M["st_json"] = M.text_id.map(lambda t: g(t, "st"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()))
M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", [])))
M["why"] = M.text_id.map(lambda t: g(t, "why", ""))
M["side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
M["review_flag"] = M.text_id.map(lambda t: bool(g(t, "flag", False)))
M["quotes_bad"] = M.text_id.map(lambda t: bool(g(t, "qbad", False)))
M["op_pattern"] = M.text_id.map(lambda t: g(t, "op", "not_stated"))
for k in REL:
    M["q_" + k] = M.text_id.map(lambda t: (g(t, "relq", {}) or {}).get(k, ""))

# ---- reports + metadata
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                 usecols=["VolumeName", "Manufacturer", "SeriesDescription", "ConvolutionKernel", "ZSpacing", "XYSpacing",
                          "CTDIvol", "PatientPosition", "Exposure"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["manufacturer"] = md.Manufacturer.astype(str)
M["series"] = md.SeriesDescription.astype(str)
M["kernel"] = md.ConvolutionKernel.astype(str).str.replace(r"\[\s*'([^']+)'.*", r"\1", regex=True)
M["slice_mm"] = pd.to_numeric(md.ZSpacing, errors="coerce")
M["ctdi"] = pd.to_numeric(md.CTDIvol, errors="coerce")
M["position"] = md.PatientPosition.astype(str)

# ---- positive sub-groups from quotes (mosaic wording)
q = M.quotes.str.lower()
M["kw_mosaic"] = q.str.contains(r"mosaic")
M["kw_perfusion"] = q.str.contains(r"perfusion")
M["kw_airtrap"] = q.str.contains(r"air[- ]?trap|trapping|air retention")
M["kw_smallairway"] = q.str.contains(r"small airway|bronchiol")
M["kw_expir"] = q.str.contains(r"expirat")


def wording(row):
    if row.y != 1:
        return None
    if row.kw_mosaic and row.kw_airtrap:
        return "mosaic_airtrap"
    if row.kw_mosaic and row.kw_perfusion:
        return "mosaic_perfusion"
    if row.kw_mosaic:
        return "mosaic_only"
    if row.kw_airtrap:
        return "airtrap_only"
    return "other"


M["grp"] = M.apply(wording, axis=1)
MILD = r"\b(minimal|mild|mildly|slight|slightly|small|few|tiny|focal|faint|minimally|subtle|partial|in places|areas? of|some|patchy|occasional)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|widespread|severe|marked|prominent|significant|advanced|common|evident|remarkable|throughout)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度／局部字眼", np.where(M.severe & ~M.mild, "瀰漫／重度字眼",
                    np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["loc_upper"] = q.str.contains(r"upper|apex|apical")
M["loc_lower"] = q.str.contains(r"lower|basal|base")
M["loc_middle"] = q.str.contains(r"middle|lingul")
M["loc_both"] = q.str.contains(r"both lung|bilateral|both hemithora|lung parenchyma|lungs\b")

# report-level context words (whole report, any status)
txt = (M.findings + " " + M.impression).str.lower()
M["rep_covid"] = txt.str.contains(r"covid|corona|viral pneumon|pandemic")
M["rep_smallairway"] = txt.str.contains(r"small airway|bronchiolitis")
M["rep_expir"] = txt.str.contains(r"expirat")

# ---- negatives: explicit denial vs blanket normal sentence
spec = q.str.contains(r"mosaic|perfusion|air[- ]?trap|trapping")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_整體正常句", "unmentioned", "uncertain"], default="")

# ---- unreported-keyword check in report text (sentence level, non-negated) for negatives
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
KWF = r"mosaic|air[- ]?trap|trapping|perfusion|heterogene|inhomogene|non-?homogene|density difference|attenuation difference|" \
      r"hypoattenuat|hyperlucen|hypo-?dense area|small airway|bronchiolit"


def kw_sent(t):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(t)):
        if re.search(KWF, s, re.I) and not re.search(NEG, s, re.I):
            out.append(s.strip())
    return " || ".join(out)


M["rep_kw"] = (M.findings + " " + M.impression).map(kw_sent)


# ---- scores
def load_scores(oof, dev):
    a = pd.read_csv(oof, index_col="volume"); b = pd.read_csv(dev, index_col="volume")
    return pd.concat([a[FINDINGS], b[FINDINGS]]).reindex(ids)


S = load_scores(BK + "/opt6/final/v6/calibrated/scores_train_oof_prob.csv", BK + "/opt6/final/v6/calibrated/scores_dev_prob.csv")
R0 = load_scores(BK + "/owl_probe/full/runs/stack_radar5_owl3/oof_scores.csv", BK + "/owl_probe/full/runs/stack_radar5_owl3/dev_scores.csv")
assert S.notna().all().all()
M["s"] = S[F]; M["s_ref"] = R0[F]
for f in FINDINGS:
    if f != F:
        M["s_" + f] = S[f]
M.to_pickle(FA + "/work/master.pkl")
tr = M[M.split == "train"]
print(M.shape, tr.y.notna().sum(), int(tr.y.sum()))
print("OOF AUROC best", auroc(tr.y, tr.s), "ref", auroc(tr.y, tr.s_ref))
dv = M[M.split == "dev"]
print("dev AUROC best", auroc(dv.y, dv.s), "ref", auroc(dv.y, dv.s_ref))
print(tr[tr.y == 1].grp.value_counts())
print(tr[tr.y == 1].sev.value_counts())
print(tr[tr.y == 1].side.value_counts())
print(tr.neg_type.value_counts())
print(pd.crosstab(tr.status, tr.y.fillna(-1)))
print("series with exp/insp words:", M.series.str.contains(r"(?i)exp|insp").sum())
print(M.series.str.lower().str.extract(r"(exp\w*|insp\w*)")[0].value_counts().head(10))
print("rep_expir", M.rep_expir.sum(), "rep_covid", M.rep_covid.sum(), "rep_smallairway", M.rep_smallairway.sum())
print("--- sample positive quotes")
for s_ in tr[tr.y == 1].quotes.sample(40, random_state=1):
    print(" *", s_[:220])
print("--- uncertain quotes")
for s_ in tr[tr.status == "uncertain"].quotes.head(30):
    print(" ?", s_[:220])
