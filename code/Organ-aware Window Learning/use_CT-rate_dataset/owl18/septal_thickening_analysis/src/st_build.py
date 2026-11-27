"""Build per-case master table for 小葉間隔增厚 (interlobular_septal_thickening).  Adapted from bronchiectasis_analysis/ba_build.py.
train + dev only.  Reads split.csv, labels_disease18(.csv/_status.csv), full_v6_merged.jsonl (filtered by train/dev text_id
BEFORE parsing), official TRAIN reports + TRAIN metadata + official TRAIN predicted labels (train/dev rows only),
opt6 final v6 calibrated scores (current best) + uncalibrated + stack_radar5_owl3 (reference).
test_locked / official valid files are never opened.  Writes work/master.pkl"""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/septal_thickening_analysis/src")
from st_common import *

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

# ---- v6 raw answers (train/dev text ids only): septal thickening + lung_opacity (for GGO pattern)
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
                                    d=r["answer"][f]["detail"], flag=f in (r.get("review_flags") or []))
                            for f in (F, "lung_opacity")}
print("v6 found", len(v6), "of", len(need), flush=True)
M["v6_missing"] = ~M.text_id.isin(v6)
g = lambda t, k, dflt=None, f=F: v6.get(t, {}).get(f, {}).get(k, dflt)
M["st_json"] = M.text_id.map(lambda t: g(t, "st"))
M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", []) or []))
M["why"] = M.text_id.map(lambda t: g(t, "why", ""))
M["side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
M["review_flag"] = M.text_id.map(lambda t: bool(g(t, "flag", False)))
M["op_pattern"] = M.text_id.map(lambda t: (g(t, "d", {}, "lung_opacity") or {}).get("pattern", "not_stated"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()), flush=True)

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
# official CT-RATE (RadBERT-predicted) train labels, for label-agreement only
ofl = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/multi_abnormality_labels/train_predicted_labels.csv")
ofl["volume"] = ofl.VolumeName.str.replace(".nii.gz", "", regex=False)
ofl = ofl[ofl.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["y_official"] = ofl["Interlobular septal thickening"]

# ---- positive sub-groups (mutually exclusive, priority order) from v6 quotes + whole-report context
q = M.quotes.str.lower()
TXT = (M.findings + " " + M.impression).str.lower()
R = {
    "crazy": r"craz|crazy[- ]?pav",
    "kerley": r"kerley",
    "nodular": r"nodular (interlobular |septal |interstitial )?(septal )?thicken|beaded|irregular (interlobular |septal )?(septal )?thicken",
    "intralob": r"intralobular",
    "interst": r"interstitial",
}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)
M["kw_septal"] = q.str.contains(r"sept")
# context words in the WHOLE report (sentence level, non-negated)
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"


def kw_sent(txt, kw, neg=True):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(kw, s, re.I) and not (neg and re.search(NEG, s, re.I)):
            out.append(s.strip())
    return " || ".join(out)


CTX = {
    "ggo": r"ground[- ]?glass|frosted glass|ground glass|buzlu",
    "covid": r"covid|corona|viral pneumon|sars",
    "edema": r"edema|oedema|congesti|stasis|fluid overload|heart failure|cardiac decompens",
    "ild": r"honeycomb|interstitial lung disease|\bild\b|\buip\b|\bnsip\b|pulmonary fibrosis|interstitial fibrosis|reticul",
    "lymphang": r"lymphang|carcinomatos",
    "subpleural": r"subpleural|peripheral|periphery",
    "basal": r"lower lobe|basal|bases|base of|posterobasal|dependent",
}
for k, r in CTX.items():
    M["ctx_" + k] = TXT.map(lambda t, r=r: bool(kw_sent(t, r)))
M["q_ggo"] = q.str.contains(CTX["ggo"], regex=True)


def group(row):
    if row.y != 1:
        return None
    if row.kw_crazy:
        return "crazy"
    if row.kw_kerley:
        return "kerley"
    if row.kw_nodular:
        return "nodular"
    if row.q_ggo:
        return "septal_ggo"
    if row.kw_septal:
        return "septal"
    if row.kw_interst:
        return "interst"
    return "other"


M["grp"] = M.apply(group, axis=1)
MILD = r"\b(minimal|mild|mildly|slight|slightly|minor|few|tiny|subtle|focal|minimally|limited|small|sparse|occasional|faint|localized|localised)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|severe|marked|massive|widespread|prominent|significant|advanced|pronounced|moderate|moderately|common|widely|evident|increased)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度字眼", np.where(M.severe & ~M.mild, "中重度字眼",
                    np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["loc_lower"] = q.str.contains(r"lower|basal|base|posterior|dependent")
M["loc_upper"] = q.str.contains(r"upper|apex|apical|apices")
M["loc_middle"] = q.str.contains(r"middle|lingul")
M["loc_subpl"] = q.str.contains(r"subpleural|peripher")
M["loc_diffuse"] = q.str.contains(r"diffuse|both lungs|bilateral|widespread|all lobes|each lung")
M["zone"] = np.where(M.loc_diffuse & ~M.loc_lower & ~M.loc_upper, "瀰漫／雙肺（未分區）",
                     np.where(M.loc_lower & ~M.loc_upper, "只寫下葉／基底／後側",
                              np.where(M.loc_upper & ~M.loc_lower, "只寫上葉",
                                       np.where(M.loc_upper & M.loc_lower, "上下葉都寫",
                                                np.where(M.loc_middle, "只寫中葉／舌葉", "未寫區域")))))

# ---- negatives: explicit denial vs blanket normal sentence
spec = q.str.contains(r"sept|interstiti|kerley|craz")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_整體正常句", "unmentioned", "uncertain"], default="")

# ---- unreported-keyword check in report text (sentence level, non-negated)
KWS = (r"(?<!para)(?<!para-)septa(l)? (thicken|prominen|thickness|line)|thicken\w* (of|in) (the )?(interlobular |interlobar )?septa|"
       r"interlobular|craz\w* pav|crayz|cringing pav|kerley|interstitial (thicken|prominen|increase|change|pattern|marking|densit|sign|tissue)|"
       r"subpleural (interstiti|line)")
CARD = r"atrial|ventric|nasal|cardiac sept|interatrial|interventricular|paraseptal|para-septal"


def kw_sent2(txt, kw):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(kw, s, re.I) and not re.search(NEG, s, re.I) and not re.search(CARD, s, re.I) \
                and not re.search(r"previous|prior|regress|resolv|disappear", s, re.I):
            out.append(s.strip())
    return " || ".join(out)


M["rep_kw"] = (M.findings + " " + M.impression).map(lambda t: kw_sent2(t, KWS))
M["rep_kw_any"] = TXT.str.contains(KWS, regex=True)
M["rep_reticular"] = (M.findings + " " + M.impression).map(lambda t: kw_sent(t, r"reticul"))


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
print(tr[tr.y == 1].sev.value_counts()); print(tr[tr.y == 1].zone.value_counts()); print(tr[tr.y == 1].side.value_counts())
print(tr.neg_type.value_counts())
print(pd.crosstab(tr.status, tr.y.fillna(-1)))
print(pd.crosstab(tr.y.fillna(-1), tr.y_official))
for k in CTX:
    print("ctx", k, "pos", tr[tr.y == 1]["ctx_" + k].mean().round(3), "neg", tr[tr.y == 0]["ctx_" + k].mean().round(3))
print("neg with non-negated kw:", int(((tr.y == 0) & (tr.rep_kw != "")).sum()))
