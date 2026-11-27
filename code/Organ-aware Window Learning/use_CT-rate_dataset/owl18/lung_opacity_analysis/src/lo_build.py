"""Build per-case master table for 肺浸潤 (lung_opacity), train + dev only.
Reads split.csv, labels_disease18(.csv/_status.csv) + the existing v6.1 re-judge (labels_disease18_v6_1.csv / change_log, read only,
used only as an alternative evaluation label), full_v6_merged.jsonl (filtered by train/dev text_id BEFORE parsing), official TRAIN
reports + TRAIN metadata (train/dev rows only), opt6 final v6 calibrated scores (current best) + uncalibrated + stack_radar5_owl3
(reference).  test_locked / official valid files are never opened.  Labels are never changed.  Writes work/master.pkl"""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_analysis/src")
from lo_common import *

NB = ["consolidation", "lung_nodule"]          # definition neighbours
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
# existing v6.1 re-judge (alternative label, evaluation only)
l61 = pd.read_csv(O + "/labels_disease18_v6_1.csv", index_col="volume").reindex(ids)
s61 = pd.read_csv(O + "/labels_disease18_status_v6_1.csv", index_col="volume").reindex(ids)
M["y61"] = l61[F]; M["status61"] = s61[F]
need = set(M.text_id)
cl = pd.read_csv("/media/daikso/Tony/CT-rate/disease18/full_v6_1/change_log.csv")
cl = cl[(cl.finding == F) & cl.text_id.isin(need)].drop_duplicates("text_id").set_index("text_id")
M["v61_src"] = M.text_id.map(cl.source).fillna("")

# ---- v6 raw answers (train/dev text ids only)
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
                            for f in [F] + NB}
print("v6 found", len(v6), "of", len(need), flush=True)
M["v6_missing"] = ~M.text_id.isin(v6)
for f, pre in ((F, ""), ("consolidation", "c_"), ("lung_nodule", "n_")):
    g = lambda t, k, dflt=None, f=f: v6.get(t, {}).get(f, {}).get(k, dflt)
    M[pre + "st_json"] = M.text_id.map(lambda t: g(t, "st"))
    M[pre + "quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", []) or []))
    M[pre + "side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
    M[pre + "review_flag"] = M.text_id.map(lambda t: bool(g(t, "flag", False)))
M["why"] = M.text_id.map(lambda t: v6.get(t, {}).get(F, {}).get("why", ""))
M["pattern"] = M.text_id.map(lambda t: (v6.get(t, {}).get(F, {}).get("d", {}) or {}).get("pattern", "not_stated"))
M["lobes"] = M.text_id.map(lambda t: ",".join((v6.get(t, {}).get(F, {}).get("d", {}) or {}).get("lobes", []) or []))
M["quotes_bad"] = M.text_id.map(lambda t: bool(v6.get(t, {}).get(F, {}).get("qbad", False)))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()), flush=True)

# ---- reports + metadata (official TRAIN files, train/dev rows only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                 usecols=["VolumeName", "Manufacturer", "ConvolutionKernel", "ZSpacing", "XYSpacing", "CTDIvol"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["vendor"] = md.Manufacturer.replace({"SIEMENS": "Siemens", "Siemens Healthineers": "Siemens"}).fillna("?")
M["kernel"] = md.ConvolutionKernel.astype(str).str.replace(r"\[\s*'([^']+)'.*", r"\1", regex=True)
M["zsp"] = pd.to_numeric(md.ZSpacing, errors="coerce")
M["ctdi"] = pd.to_numeric(md.CTDIvol, errors="coerce")
M["xysp"] = pd.to_numeric(md.XYSpacing.astype(str).str.extract(r"([0-9.]+)")[0], errors="coerce")

# ---- positive sub-groups from quotes (mutually exclusive, priority order)
TXT = (M.findings + " " + M.impression)
q = M.quotes.str.lower()
R = {
    "covid": r"covid|corona|viral pneumon|viral infect|sars|atypical pneumon",
    "crazy": r"crazy",
    "consol": r"consolid",
    "tib": r"tree.in.bud|budding|tree-like|centri?lobul|centri?acinar|bronchiolit|bronchocentric|branching",
    "nodular": r"nodular|nodule|micronodul|reticulonodul",
    "ggo": r"ground|frosted|glass",
    "pneumon": r"pneumon|infiltrat",
    "density": r"densit|opacit|attenuation",
}
ZHG = {"covid": "COVID／病毒性肺炎字眼", "crazy": "crazy paving", "consol": "含實質化（consolidation）", "tib": "樹芽／小葉中心（細支氣管炎型）",
       "nodular": "結節狀浸潤／毛玻璃（nodular）", "ggo": "毛玻璃（GGO，無實質化）", "pneumon": "浸潤／肺炎泛稱（infiltration）",
       "density": "密度增加／opacity 泛稱", "other": "其他"}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)


def group(row):
    if row.y != 1:
        return None
    for k in R:
        if row["kw_" + k]:
            return k
    return "other"


M["grp"] = M.apply(group, axis=1)
MILD = r"\b(minimal|mild|mildly|slight|slightly|small|minor|few|tiny|subtle|faint|focal|minimally|millimetric|subsegmental|limited|thin|vague|a few|several small)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|large|severe|marked|massive|widespread|prominent|significant|advanced|multiple|numerous|multifocal|all lobes|both lungs)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度字眼", np.where(M.severe & ~M.mild, "重度字眼",
                    np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["nlobes"] = M.lobes.map(lambda s: 0 if s == "" else len(s.split(",")))
M["loc_lower"] = q.str.contains(r"lower|basal|base|posterior|dependent")
M["loc_upper"] = q.str.contains(r"upper|apex|apical")
M["loc_middle"] = q.str.contains(r"middle|lingul")
M["loc_periph"] = q.str.contains(r"subpleural|peripheral|periph")
M["dependent"] = q.str.contains(r"dependent|hypoventil|gravit|posterior (?:segment|part|region|basal)")
M["regress"] = q.str.contains(r"regress|decreas|resolv|improv|partial|reduc|resorb|sequel")
M["hedge_q"] = q.str.contains(r"\?|possible|may be|likely|suspicious|cannot be exclud|compatible|consistent")
M["imp_only"] = (M.y == 1) & ~M.findings.str.lower().str.contains(r"ground|infiltrat|consolid|opacit|densit|crazy|pneumon|glass", regex=True)

# ---- negatives
spec = q.str.contains(r"infiltrat|opacit|ground|glass|consolid|densit|pneumon|crazy")
blanket = q.str.contains(r"normal|natural|unremarkable|clear|aerat|ventilat")
massdeny = q.str.contains(r"mass|nodul|lesion")
resolved = q.str.contains(r"resol|disappear|no longer|regress\w* complete|completely")
M["neg_type"] = np.select([(M.status == "absent") & resolved,
                           (M.status == "absent") & spec & massdeny,
                           (M.status == "absent") & spec,
                           (M.status == "absent"),
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_已消退", "absent_腫塊或浸潤合併否認句", "absent_明確否認浸潤", "absent_整體正常句", "unmentioned", "uncertain"], default="")


def unc_type(t):
    for k, r in (("毛玻璃字眼（ground-glass）", r"ground|glass"), ("浸潤字眼（infiltration）", r"infiltrat|pneumon"),
                 ("實質化字眼", r"consolid"), ("樹芽／小葉中心", R["tib"]), ("密度／opacity 字眼", r"densit|opacit"),
                 ("結節或腫塊", r"nodul|mass"), ("肺塌陷", r"atelect")):
        if re.search(r, t):
            return k
    return "其他"


M["unc_type"] = np.where(M.status == "uncertain", q.map(unc_type), "")

# ---- unreported keyword check (sentence level) for negatives
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
KWO = r"ground.glass|frosted|infiltrat|consolidat|opacit|density increase|increased density|crazy|pneumon|tree.in.bud|budding"
MTNEG = r"(?:active )?(?:infiltrat\w*|opacit\w*|consolidat\w*)[^.]*\bor\b[^.]*(?:mass|lesion|nodul\w*|effusion|pneumothorax)[^.]*\b(?:is|are|was|were)\s+(?:detected|observed|seen|found)"


def kw_sent(txt, kw=KWO):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(kw, s, re.I) and not re.search(NEG, s, re.I):
            out.append(s.strip())
    return " || ".join(out)


M["rep_kw"] = TXT.map(kw_sent)
M["mtneg"] = TXT.map(lambda t: kw_sent(t, MTNEG) != "")          # sentence-level, no negation word in the sentence
M["mtneg_q"] = M.quotes.map(lambda t: kw_sent(t.replace(" || ", ". "), MTNEG) != "")
NEGC = NEG[:-3] + r"|atypical|exclud\w*|differential|rule out|pandemic)\b"
M["covid_rep"] = TXT.map(lambda t: any(re.search(r"covid|corona|viral pneumon", s_, re.I) and not re.search(NEGC, s_, re.I)
                                       for s_ in re.split(r"(?<=[.;])\s+", str(t))))
M["atel_kw"] = TXT.str.lower().str.contains(r"atelect")
M["seq_kw"] = TXT.str.lower().str.contains(r"sequel|fibrot|band")
M["mosaic_kw"] = TXT.str.lower().str.contains(r"mosaic")
M["emph_kw"] = TXT.str.lower().str.contains(r"emphysem")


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
print(M.shape, tr.y.notna().sum(), int(tr.y.sum()), "dev", dv.y.notna().sum(), int(dv.y.sum()))
print("OOF cal", auroc(tr.y, tr.s), "uncal", auroc(tr.y, tr["u_" + F]), "ref", auroc(tr.y, tr.s_ref),
      "| dev cal", auroc(dv.y, dv.s), "ref", auroc(dv.y, dv.s_ref))
print("v6.1 label OOF", auroc(tr.y61, tr.s), "dev", auroc(dv.y61, dv.s))
print(tr[tr.y == 1].grp.value_counts()); print(tr[tr.y == 1].pattern.value_counts())
print(tr.neg_type.value_counts()); print(pd.crosstab(tr.status, tr.y.fillna(-1)))
print(tr.v61_src.value_counts()); print(M.kernel.value_counts().head(12)); print(M.vendor.value_counts())
print("mtneg in pos", int((tr.mtneg & (tr.y == 1)).sum()), "mtneg quote", int((tr.mtneg_q & (tr.y == 1)).sum()))
