"""Build per-case master table for 支氣管擴張 (bronchiectasis), with 支氣管周圍增厚 (peribronchial_thickening) as companion.
train + dev only.  Reads split.csv, labels_disease18(.csv/_status.csv), full_v6_merged.jsonl (filtered by train/dev text_id
BEFORE parsing), official TRAIN reports + TRAIN metadata (train/dev rows only), opt6 final v6 calibrated scores (current best)
+ stack_radar5_owl3 (reference).  test_locked / official valid files are never opened.  Writes work/master.pkl"""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_analysis/src")
from ba_common import *

P = "peribronchial_thickening"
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

# ---- v6 raw answers (train/dev text ids only), both airway findings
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
                            for f in (F, P)}
print("v6 found", len(v6), "of", len(need), flush=True)
M["v6_missing"] = ~M.text_id.isin(v6)
for f, pre in ((F, ""), (P, "p_")):
    g = lambda t, k, dflt=None, f=f: v6.get(t, {}).get(f, {}).get(k, dflt)
    M[pre + "st_json"] = M.text_id.map(lambda t: g(t, "st"))
    M[pre + "quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", []) or []))
    M[pre + "why"] = M.text_id.map(lambda t: g(t, "why", ""))
    M[pre + "side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
    M[pre + "lobes"] = M.text_id.map(lambda t: ",".join((g(t, "d", {}) or {}).get("lobes", []) or []))
    M[pre + "quotes_bad"] = M.text_id.map(lambda t: bool(g(t, "qbad", False)))
M["dtype"] = M.text_id.map(lambda t: (v6.get(t, {}).get(F, {}).get("d", {}) or {}).get("type", "not_stated"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()),
      "pbt:", int(((M.p_st_json != M["st_" + P]) & ~M.v6_missing).sum()))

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

# ---- bronchiectasis positive sub-groups from quotes (mutually exclusive, priority order)
q = M.quotes.str.lower()
R = {
    "traction": r"traction",
    "cystic": r"cystic|varicose|saccular|cyst",
    "cyl": r"cylindric|tubular",
    "bronchiolect": r"bronchiolect",
    "dilat": r"dilat|ectatic|enlarg|widen|calib",
    "generic": r"bronchiect|bornchiect|bronchiectas",
    "ectasia": r"\bectasia",
}
ZHG = {"traction": "牽引性（traction）", "cystic": "囊狀／曲張（cystic／varicose）", "cyl": "圓柱狀（cylindrical）",
       "bronchiolect": "細支氣管擴張（bronchiolectasis）", "dilat": "「支氣管擴大／ectatic」描述", "ectasia": "「bronchial ectasia」慣用句（多為 diffuse mild）", "generic": "「bronchiectasis／bronchiectatic」泛稱",
       "other": "其他"}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)


def group(row):
    if row.y != 1:
        return None
    if row.dtype == "traction" or row.kw_traction:
        return "traction"
    if row.dtype in ("cystic", "varicose") or row.kw_cystic:
        return "cystic"
    if row.dtype == "cylindrical" or row.kw_cyl:
        return "cyl"
    for k in ["bronchiolect", "generic", "ectasia", "dilat"]:
        if row["kw_" + k]:
            return k
    return "other"


M["grp"] = M.apply(group, axis=1)
MILD = r"\b(minimal|mild|mildly|slight|slightly|small|minor|few|tiny|subtle|focal|minimally|subsegmental|segmental|limited|borderline)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|large|severe|marked|massive|widespread|prominent|significant|advanced|multiple|numerous|bilateral|cystic|varicose)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度字眼", np.where(M.severe & ~M.mild, "重度字眼",
                    np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["nlobes"] = M.lobes.map(lambda s: 0 if s == "" else len(s.split(",")))
M["loc_lower"] = q.str.contains(r"lower|basal|base")
M["loc_upper"] = q.str.contains(r"upper|apex|apical")
M["loc_middle"] = q.str.contains(r"middle|lingul")
M["mucus"] = (M.findings + " " + M.impression).str.lower().str.contains(r"mucus|mucous plug|mucoid|secretion")
M["tib"] = (M.findings + " " + M.impression).str.lower().str.contains(r"tree.in.bud|budding tree|tree-like|branching|centri?.?acinar|centrilobular")

# ---- negatives: explicit denial vs blanket normal sentence
spec = q.str.contains(r"bronch")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_整體正常句", "unmentioned", "uncertain"], default="")

# ---- unreported-keyword check in report text (sentence level, non-negated) for negatives
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
KWB = r"bronchiect|bronchiolect|bornchiect|bronch[^.]*\bectasia|\bectasia[^.]*bronch|\bectatic bronch|dilat\w* bronch|bronch\w* (?:are |were |is |was )?dilat|traction bronch|signet|bronchial (?:calib|diamet|enlarg|widen)"


def kw_sent(txt, kw=KWB):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(kw, s, re.I) and not re.search(NEG, s, re.I):
            out.append(s.strip())
    return " || ".join(out)


TXT = M.findings + " " + M.impression
M["rep_kw"] = TXT.map(kw_sent)
M["rep_kw_any"] = TXT.str.contains(KWB, case=False, regex=True)    # incl. negated
KWP = r"wall thicken|peribronch\w* thicken|bronch\w* wall|cuffing|peribronchovascular thicken|thickened bronch"
M["p_rep_kw"] = TXT.map(lambda t: kw_sent(t, KWP))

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
for f in (F, P):
    print(f, "OOF cal", auroc(tr["y_" + f], tr["s_" + f]), "uncal", auroc(tr["y_" + f], tr["u_" + f]), "ref", auroc(tr["y_" + f], tr["r_" + f]),
          "| dev cal", auroc(dv["y_" + f], dv["s_" + f]), "uncal", auroc(dv["y_" + f], dv["u_" + f]))
print(tr[tr.y == 1].grp.value_counts())
print(tr[tr.y == 1].dtype.value_counts())
print(tr.neg_type.value_counts())
print(pd.crosstab(tr.status, tr.y.fillna(-1)))
print(M.kernel.value_counts().head(15))
