"""Build per-case master table for 肺塌陷 (atelectasis).  train + dev only.
Reads split.csv, labels_disease18(.csv/_status.csv), full_v6_merged.jsonl (filtered by train/dev text_id BEFORE parsing),
official TRAIN reports + TRAIN metadata (train/dev rows only), opt6 final v6 calibrated scores (current best) + stack_radar5_owl3
(reference).  test_locked / official valid files are never opened.  Writes work/master.pkl"""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import *

FIB = "pulmonary_fibrotic_sequela"; PE = "pleural_effusion"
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
                                    d=r["answer"][f]["detail"], qbad=any(f in str(x) for x in (r.get("quotes_bad") or [])),
                                    flag=f in (r.get("review_flags") or []))
                            for f in (F, FIB, PE)}
print("v6 found", len(v6), "of", len(need), flush=True)
M["v6_missing"] = ~M.text_id.isin(v6)
for f, pre in ((F, ""), (FIB, "f_"), (PE, "pe_")):
    g = lambda t, k, dflt=None, f=f: v6.get(t, {}).get(f, {}).get(k, dflt)
    M[pre + "st_json"] = M.text_id.map(lambda t: g(t, "st"))
    M[pre + "quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", []) or []))
    M[pre + "why"] = M.text_id.map(lambda t: g(t, "why", ""))
    M[pre + "side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
    M[pre + "lobes"] = M.text_id.map(lambda t: ",".join((g(t, "d", {}) or {}).get("lobes", []) or []))
    M[pre + "quotes_bad"] = M.text_id.map(lambda t: bool(g(t, "qbad", False)))
    M[pre + "flag"] = M.text_id.map(lambda t: bool(g(t, "flag", False)))
M["dtype"] = M.text_id.map(lambda t: (v6.get(t, {}).get(F, {}).get("d", {}) or {}).get("type", "not_stated"))
M["pe_amount"] = M.text_id.map(lambda t: (v6.get(t, {}).get(PE, {}).get("d", {}) or {}).get("amount", "not_stated"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()), flush=True)
print(pd.crosstab(M.st_json.fillna("NA"), M.status.fillna("NA")), flush=True)

# ---- reports + metadata (official TRAIN files, train/dev rows only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                 usecols=["VolumeName", "Manufacturer", "ConvolutionKernel", "ZSpacing", "XYSpacing"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["vendor"] = md.Manufacturer.replace({"SIEMENS": "Siemens", "Siemens Healthineers": "Siemens"}).fillna("?")
M["kernel"] = md.ConvolutionKernel.astype(str).str.replace(r"\[\s*'([^']+)'.*", r"\1", regex=True)
M["zsp"] = pd.to_numeric(md.ZSpacing, errors="coerce")

# ---- atelectasis positive sub-groups from quotes + v6 detail type (mutually exclusive, priority order)
q = M.quotes.str.lower()
R = {
    "lobar": r"lobar|collaps|(?<!sub)(?<!sub-)segmental atelect|atelectasis of the (?:right|left)? ?(?:upper|middle|lower) lobe|total atelect|complete atelect",
    "obstruct": r"obstruct|resorpt|endobronch",
    "compress": r"passive|compress|relaxation|adjacent to (?:the )?(?:pleural )?effusion|accompanying (?:the )?effusion|secondary to (?:the )?(?:pleural )?effusion",
    "fibroatel": r"fibro-?atelect|fibroatelect|sequel|scar|fibrotic|fibrous",
    "dependent": r"dependent|hypoventil|posterior (?:basal|base)|gravity",
    "plate": r"plate|plaque|discoid|disc-like|band",
    "linear": r"linear|line-like|strip",
    "subseg": r"subsegment|sub-segment",
    "generic": r"atelect",
}
ZHG = {"lobar": "肺葉性／節段性塌陷（lobar／segmental／collapse）", "obstruct": "阻塞性（obstructive／resorptive）",
       "compress": "被動性／壓迫性（passive／compressive）", "fibroatel": "纖維性塌陷（fibroatelectatic／sequela）",
       "dependent": "重力依賴性／低通氣（dependent／hypoventilation）", "plate": "盤狀／板狀（plate／discoid／band）",
       "linear": "線狀（linear）", "subseg": "亞節段（subsegmental）", "generic": "「atelectasis／atelectatic」泛稱", "other": "其他"}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)


def group(row):
    if row.y != 1:
        return None
    if row["dtype"] == "segmental_lobar" or row.kw_lobar:
        return "lobar"
    if row.kw_obstruct:
        return "obstruct"
    if row["dtype"] in ("passive_compressive", "compressive") or row.kw_compress:
        return "compress"
    for k in ["fibroatel", "dependent", "plate", "linear", "subseg", "generic"]:
        if row["kw_" + k]:
            return k
    return "other"


M["grp"] = M.apply(group, axis=1)
MILD = r"\b(minimal|minimally|mild|mildly|slight|slightly|small|minor|few|tiny|subtle|focal|limited|thin|millimetric|faint)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|large|severe|marked|massive|widespread|prominent|significant|advanced|multiple|numerous|complete|total|wide|lobar|collapsed?)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度字眼", np.where(M.severe & ~M.mild, "重度字眼",
                    np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["nlobes"] = M.lobes.map(lambda s: 0 if s == "" else len(s.split(",")))
lobes = M.lobes.fillna("")
M["loc_lower"] = q.str.contains(r"lower|basal|base") | lobes.str.contains("LL")
M["loc_upper"] = q.str.contains(r"upper|apex|apical") | lobes.str.contains("UL")
M["loc_middle"] = q.str.contains(r"middle|lingul") | lobes.str.contains("RML")
M["lingula_rml_only"] = M.loc_middle & ~M.loc_lower & ~M.loc_upper
TXT = (M.findings + " " + M.impression)
TL = TXT.str.lower()
M["rep_mass"] = TL.str.contains(r"\bmass\b|malignan|tumou?r|carcinoma|neoplas|metasta")
M["rep_postop"] = TL.str.contains(r"operat|lobectomy|resection|thoracotomy|sternotomy|pneumonectomy|surgical")
M["rep_pneumothorax"] = TL.str.contains(r"pneumothorax")
M["rep_elevated_diaphragm"] = TL.str.contains(r"elevat\w* (?:of the )?(?:right |left )?(?:hemi)?diaphragm|diaphragm\w* (?:is |was )?elevat|eventration")

# ---- negatives: explicit denial vs blanket normal sentence
spec = q.str.contains(r"atelect|collaps")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_整體正常句", "unmentioned", "uncertain"], default="")

# ---- keyword check in report text (sentence level, non-negated) for negatives
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
KW_TRUE = r"atelect|collaps"                           # the finding itself
KW_GREY = (r"hypoventil|dependent (?:densit|opacit|change|area|region)|ventilation diff|aeration diff|"
           r"(?:linear|band|band-like|bandlike|plate-like|platelike|strip|reticulolinear)\s+(?:densit|opacit|shadow|appearance|area|change)|"
           r"parenchymal band|subsegmental (?:densit|opacit)")


def kw_sent(txt, kw):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(kw, s, re.I) and not re.search(NEG, s, re.I):
            out.append(s.strip())
    return " || ".join(out)


M["rep_kw"] = TXT.map(lambda t: kw_sent(t, KW_TRUE))
M["rep_kw_any"] = TXT.str.contains(KW_TRUE, case=False, regex=True)    # incl. negated
M["rep_grey"] = TXT.map(lambda t: kw_sent(t, KW_GREY))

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
print(F, "OOF cal", auroc(tr.y, tr.s), "uncal", auroc(tr.y, tr["u_" + F]), "ref", auroc(tr.y, tr.s_ref),
      "| dev cal", auroc(dv.y, dv.s), "uncal", auroc(dv.y, dv["u_" + F]))
print(tr[tr.y == 1].grp.value_counts())
print(tr[tr.y == 1].dtype.value_counts())
print(pd.crosstab(tr[tr.y == 1].grp, tr[tr.y == 1].dtype))
print(tr.neg_type.value_counts())
print(pd.crosstab(tr.status, tr.y.fillna(-1)))
print("neg with non-negated atel kw:", int(((tr.y == 0) & (tr.rep_kw != "")).sum()), " grey:", int(((tr.y == 0) & (tr.rep_grey != "")).sum()))
print(M.kernel.value_counts().head(15))
