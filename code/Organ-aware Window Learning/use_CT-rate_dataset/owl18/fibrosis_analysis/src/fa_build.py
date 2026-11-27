"""Build per-case master table for 纖維化後遺症 (train + dev only).
Reads split.csv, labels_disease18(.csv/_status.csv), full_v6_merged.jsonl (filtered by train/dev text_id BEFORE parsing),
official TRAIN reports (train/dev rows only), opt6 v6 calibrated scores (current best) + stack_radar5_owl3 (reference).
test_locked / official valid files are never opened.  Writes work/master.pkl"""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import *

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
                                flag=F in (r.get("review_flags") or []),
                                qbad=any(F in str(x) for x in (r.get("quotes_bad") or [])))
print("v6 found", len(v6), "of", len(need))
g = lambda t, k, dflt=None: v6.get(t, {}).get(k, dflt)
M["v6_missing"] = ~M.text_id.isin(v6)
M["st_json"] = M.text_id.map(lambda t: g(t, "st"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()))
M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", [])))
M["why"] = M.text_id.map(lambda t: g(t, "why", ""))
M["dtype"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("type", "not_stated"))
M["side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
M["lobes"] = M.text_id.map(lambda t: ",".join((g(t, "d", {}) or {}).get("lobes", []) or []))
M["review_flag"] = M.text_id.map(lambda t: bool(g(t, "flag", False)))
M["quotes_bad"] = M.text_id.map(lambda t: bool(g(t, "qbad", False)))

# ---- reports
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")

# ---- positive sub-groups from quotes (mutually exclusive, priority order)
q = M.quotes.str.lower()
R = {
    "ild": r"honeycomb|interstitial fibros|\buip\b|usual interstitial|nsip|non-?specific interstitial|traction bronchi|"
           r"interstitial lung disease|\bild\b|pulmonary fibrosis|idiopathic|fibrotic interstitial|interstitial pneumon",
    "postinf": r"tubercul|\btb\b|post-?inflam|post-?infect|post-?radiat|radiation|radiotherap|actinic|covid|post-?pneumon|"
               r"pneumonia sequel|sequela of (?:pneumonia|infection|inflammation)|infection sequel|inflammatory sequel",
    "fibrocalc": r"fibrocalc|fibro-?calc|fibronodul|fibro-?nodul|fibrocavit",
    "distort": r"architectur|distortion|volume loss",
    "pleuropar": r"recession|pleuroparenchymal|pleuro-?parenchymal|parenchymal-pleural|pleural-parenchymal",
    "fibroatel": r"fibroatelect|fibro-?atelect|fibrotic atelect|atelectasis-fibrosis|fibrosis-atelectasis",
    "band": r"\bbands?\b|band-like|strand|linear|stripe|streak|\blines?\b|reticul",
    "scar": r"scar|cicatri",
    "sequela": r"sequel",
    "fibrosis": r"fibro|fibrot",
}
ZHG = {"ild": "間質性纖維化（UIP／NSIP／蜂巢／牽引性支擴）", "postinf": "感染／結核／放射後", "fibrocalc": "纖維鈣化／纖維結節",
       "distort": "架構扭曲／容積減少", "pleuropar": "胸膜實質（recession／pleuroparenchymal）", "fibroatel": "纖維性肺塌陷",
       "band": "條帶／線狀（band／strand／linear）", "scar": "疤痕（scar）", "sequela": "「sequela」泛稱",
       "fibrosis": "纖維化／fibrotic change 泛稱", "other": "其他"}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)
pos = M.y == 1


def group(row):
    if row.y != 1:
        return None
    if row.dtype == "interstitial_fibrosis" or row.kw_ild:
        return "ild"
    for k in ["postinf", "fibrocalc", "distort", "pleuropar", "fibroatel", "band", "scar", "sequela", "fibrosis"]:
        if row["kw_" + k]:
            return k
    return "other"


M["grp"] = M.apply(group, axis=1)
MILD = r"\b(minimal|mild|mildly|slight|slightly|small|millimetric|few|tiny|trace|subsegmental|linear|faint|minimally|focal|thin)\b"
SEVERE = r"\b(extensive|diffuse|large|severe|marked|massive|widespread|prominent|significant|advanced|multiple|numerous)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度字眼", np.where(M.severe & ~M.mild, "重度字眼", np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["loc_upper"] = q.str.contains(r"upper|apex|apical|apic")
M["loc_lower"] = q.str.contains(r"lower|basal|base")
M["loc_middle"] = q.str.contains(r"middle|lingul")
M["loc_subpl"] = q.str.contains(r"subpleural|pleural|periph")
M["nlobes"] = M.lobes.map(lambda s: 0 if s == "" else len(s.split(",")))

# ---- negatives: explicit denial vs blanket normal sentence
spec = q.str.contains(r"fibro|scar|sequel|band|recession|honeycomb|strand")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_整體正常句", "unmentioned", "uncertain"], default="")

# uncertain quote type
def unc_type(t):
    if re.search(r"reticul", t):
        return "網狀（reticular）"
    if re.search(r"striation|stria", t):
        return "胸膜下條紋（striation）"
    if re.search(r"\bbands?\b|band-like|strand", t):
        return "帶狀／條狀（band／strand-like）"
    if re.search(r"linear|\blines?\b", t):
        return "線狀（linear／lines）"
    if re.search(r"fibro|scar|sequel", t):
        return "含纖維化字眼但被判不確定"
    if re.search(r"interstiti", t):
        return "間質（interstitial）"
    return "其他"
M["unc_type"] = np.where(M.status == "uncertain", q.map(unc_type), "")

# ---- unreported-keyword check in report text (sentence level, non-negated) for negatives
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
KWF = r"fibro|fibrot|sequel|scar|parenchymal band|\bbands?\b|recession|honeycomb|architectural distortion|traction bronch|reticul"


def kw_sent(txt):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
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
print(tr.neg_type.value_counts())
print(pd.crosstab(tr.status, tr.y.fillna(-1)))
