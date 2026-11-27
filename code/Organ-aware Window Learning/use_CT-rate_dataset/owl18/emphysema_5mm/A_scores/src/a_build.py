"""PART A 5 mm: = emphysema_analysis/src/em_build.py with ONLY the score source swapped to the pure-5 mm opt6 final
(redo5mm/atelectasis/opt6_5mm/final, Platt-calibrated, OOF train 5-fold + dev full-fit) and the 5 mm stack_radar5_owl3 as
reference.  Text / label / metadata parts unchanged.  No thin-lineage file is read (asserted).  Writes A_scores/work/master5.pkl.
Original doc: Build per-case master table for 肺氣腫 emphysema (train + dev only).  Adapted from fibrosis_analysis/fa_build.py.
Reads split.csv, labels_disease18(.csv/_status.csv), full_v6_merged.jsonl (filtered by train/dev text_id BEFORE parsing),
official TRAIN reports + TRAIN metadata (train/dev rows only), opt6 v6 calibrated scores (current best) + stack_radar5_owl3 (reference).
test_locked / official valid files are never opened.  Writes work/master.pkl"""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_5mm/A_scores/src")
from a_common import *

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
                                flag=F in (r.get("review_flags") or []))
print("v6 found", len(v6), "of", len(need))
g = lambda t, k, dflt=None: v6.get(t, {}).get(k, dflt)
M["v6_missing"] = ~M.text_id.isin(v6)
M["st_json"] = M.text_id.map(lambda t: g(t, "st"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()))
M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", [])))
M["why"] = M.text_id.map(lambda t: g(t, "why", ""))
M["dtype"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("type", "not_stated"))
M["side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
M["review_flag"] = M.text_id.map(lambda t: bool(g(t, "flag", False)))

# ---- reports (official TRAIN file only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")

# ---- scanner metadata (official TRAIN metadata only)
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                 usecols=["VolumeName", "Manufacturer", "ConvolutionKernel", "ZSpacing", "CTDIvol", "XYSpacing"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(ids)].set_index("volume").reindex(ids)
kern = md.ConvolutionKernel.astype(str).str.extract(r"^\['?([A-Za-z0-9]+)")[0].fillna(md.ConvolutionKernel.astype(str))
M["manu"] = md.Manufacturer.replace({"SIEMENS": "Siemens Healthineers"}).fillna("NA")
M["kernel"] = kern.fillna("NA")
# sharp (lung / bone) vs soft-standard kernels: Philips L/YA/YB/YC/D/E/EA/SA?; Siemens Bl5x/Br6x/B70; others standard
SHARP = re.compile(r"^(L|LungB|YA|YB|YC|YD|D|E|EA|Bl5\d\w*|Br5\d\w*|Br6\d\w*|B70\w*|B60\w*)$")
M["kern_sharp"] = M.kernel.map(lambda k: bool(SHARP.match(str(k))))
M["zsp"] = md.ZSpacing
M["ctdi"] = pd.to_numeric(md.CTDIvol, errors="coerce")

# ---- positive sub-groups from quotes (mutually exclusive, priority order)
q = M.quotes.str.lower()
R = {
    "panlob": r"panlobul|pan-?lobul|panacinar|pan-?acinar",
    "bullous": r"bull(a|ae|ous)\b|bullous|\bbullae\b|\bbleb|giant bull",
    "centri": r"centri-?lobul|centrilobul|centriacinar|centro-?acinar|centrolobul",
    "parasep": r"para-?septal|paraseptal|distal acinar",
    "aeration": r"aeration|hyperaer|hyperinfl|over-?inflat|hyperlucen|increased (lung )?volume",
}
ZHG = {"panlob": "全小葉型（panlobular）", "bullous": "肺泡型／肺大泡（bullous／bulla）", "mixed": "混合型（小葉中心＋隔旁）",
       "centri": "小葉中心型（centrilobular）", "parasep": "隔旁型（paraseptal）", "aeration": "「emphysematous aeration increase」通氣增加句",
       "generic": "「emphysema／emphysematous changes」泛稱", "other": "其他"}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)
M["kw_emph"] = q.str.contains(r"emphysem")


def group(row):
    if row.y != 1:
        return None
    if row.kw_panlob or row.dtype == "panlobular":
        return "panlob"
    if row.kw_bullous or row.dtype == "bullous":
        return "bullous"
    if (row.kw_centri and row.kw_parasep) or row.dtype == "mixed":
        return "mixed"
    if row.kw_centri or row.dtype == "centrilobular":
        return "centri"
    if row.kw_parasep or row.dtype == "paraseptal":
        return "parasep"
    if row.kw_aeration:
        return "aeration"
    if row.kw_emph:
        return "generic"
    return "other"


M["grp"] = M.apply(group, axis=1)
MILD = r"\b(minimal|mild|mildly|slight|slightly|minor|few|tiny|focal|small|early|faint|minimally|limited|localized|localised|scattered|occasional|sparse)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|severe|marked|massive|widespread|prominent|significant|advanced|large|giant|pronounced|moderate|moderately|common|widely|evident)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度字眼", np.where(M.severe & ~M.mild, "中重度字眼", np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["loc_upper"] = q.str.contains(r"upper|apex|apical|apic")
M["loc_lower"] = q.str.contains(r"lower|basal|base")
M["loc_middle"] = q.str.contains(r"middle|lingul")
M["loc_subpl"] = q.str.contains(r"subpleural|periph|paraseptal")
M["loc_both"] = q.str.contains(r"both lungs?|bilateral|each lung|lungs bilaterally|both hemithora")


# quote -> reported lobes (approximate; for OWL localisation only)
def lobes_from_quote(t):
    s = set()
    if re.search(r"right upper|upper lobe of the right|right lung upper|right apex|right apical|apex of the right", t): s.add("RUL")
    if re.search(r"left upper|upper lobe of the left|left lung upper|left apex|left apical|apex of the left|lingul", t): s.add("LUL")
    if re.search(r"upper lobes|both upper|bilateral upper|upper zones|bilateral apical|both apices|apices|apical segments of both", t): s |= {"RUL", "LUL"}
    if re.search(r"right middle|middle lobe", t): s.add("RML")
    if re.search(r"right lower|lower lobe of the right|right lung lower|right basal", t): s.add("RLL")
    if re.search(r"left lower|lower lobe of the left|left lung lower|left basal", t): s.add("LLL")
    if re.search(r"lower lobes|both lower|bilateral lower|basal segments of both|lower zones|bases", t): s |= {"RLL", "LLL"}
    return ",".join(sorted(s))


M["lobes"] = q.map(lobes_from_quote).where(M.y == 1, "")
M["nlobes"] = M.lobes.map(lambda s: 0 if s == "" else len(s.split(",")))
M["zone"] = np.where(M.loc_upper & ~M.loc_lower & ~M.loc_middle, "只寫上葉／肺尖",
                     np.where(M.loc_lower & ~M.loc_upper, "只寫下葉／基底",
                              np.where(M.loc_upper & M.loc_lower, "上下葉都寫", "未寫區域")))

# ---- negatives: explicit denial vs blanket normal sentence
spec = q.str.contains(r"emphysem|bull|bleb")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_整體正常句", "unmentioned", "uncertain"], default="")

# ---- report-text grey-zone / missed-keyword scan (sentence level, non-negated) for ALL cases
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
KW = {
    "emph_word": r"emphysem",
    "subcut": r"subcutaneous emphysem|mediastinal emphysem|soft tissue emphysem|subcutaneous air|pneumomediast|interstitial emphysem",
    "bulla": r"\bbull(a|ae|ous)\b|\bbleb|pneumatocel",
    "cyst": r"(air|thin[- ]walled|parenchymal|lung|pulmonary|subpleural)\s+cysts?\b|cysts? (in|of|within) the (lung|parenchyma|\w+ lobe)|cystic (lesion|area|change)s? (in|of) the (lung|\w+ lobe)|lung cyst|cystic lung",
    "hyperinf": r"hyperinfl|hyperaer|aeration increase|increased aeration|over-?inflat|hyperlucen|increased (radio)?lucen",
    "airtrap": r"air[- ]trapping",
    "mosaic": r"mosaic",
}


def kw_sent(txt, pat, excl=None):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(pat, s, re.I) and not re.search(NEG, s, re.I) and not (excl and re.search(excl, s, re.I)):
            out.append(s.strip())
    return " || ".join(out)


txt = M.findings + " " + M.impression
M["rep_emph"] = txt.map(lambda t: kw_sent(t, KW["emph_word"], r"subcutaneous|mediastin|soft tissue|chest wall|interstitial emphysem"))
for k in ["subcut", "bulla", "cyst", "hyperinf", "airtrap", "mosaic"]:
    M["rep_" + k] = txt.map(lambda t, p=KW[k]: kw_sent(t, p))
# any mention (incl. negated) of emphysema wording in the report text
M["txt_emph_any"] = txt.str.contains(r"emphysem", case=False)

# ---- scores
def load_scores(oof, dev):
    a = pd.read_csv(oof, index_col="volume"); b = pd.read_csv(dev, index_col="volume")
    return pd.concat([a[FINDINGS], b[FINDINGS]]).reindex(ids)


SRC = [R5F + "/scores_train_oof_prob.csv", R5F + "/scores_dev_prob.csv", R5F + "/stack_radar5_owl3_oof_scores.csv", R5F + "/stack_radar5_owl3_dev_scores.csv"]
for p in SRC:   # lineage guard: only the pure 5 mm redo5mm outputs
    assert "/redo5mm/atelectasis/opt6_5mm/final/" in p and "Tony_backup" not in p and "ft_cache" not in p and "deprecated" not in p, p
S = load_scores(SRC[0], SRC[1])
R0 = load_scores(SRC[2], SRC[3])
assert set(pd.read_csv(SRC[0]).volume) == set(M.index[M.split == "train"]) and set(pd.read_csv(SRC[1]).volume) == set(M.index[M.split == "dev"])
assert S.notna().all().all()
M["s"] = S[F]; M["s_ref"] = R0[F]
for f in FINDINGS:
    if f != F:
        M["s_" + f] = S[f]
M.to_pickle(FA + "/work/master5.pkl")

# ---- Q0 ranking of all 18 findings (original 18-class labels, uncertain masked)
rows = []
for f in FINDINGS:
    r = {"finding": f, "疾病": ZH[f]}
    for tag in ["train", "dev"]:
        D = M[M.split == tag]
        yv = D.y if f == F else D["y_" + f]; sv = D.s if f == F else D["s_" + f]
        ok = yv.notna()
        r[f"{tag} n陽性"] = int(yv[ok].sum())
        r[f"{tag} AUROC"] = auroc(yv[ok].values, sv[ok].values)
        r[f"{tag} 年齡配對"] = matched_auc(yv[ok].values, sv[ok].values, D.age[ok].values)
        r[f"{tag} stack5 AUROC"] = auroc(yv[ok].values, (D.s_ref if f == F else R0.loc[D.index, f])[ok].values)
    rows.append(r)
Q0 = pd.DataFrame(rows).sort_values("train AUROC").reset_index(drop=True)
Q0["OOF 名次（低→高）"] = np.arange(1, len(Q0) + 1)
Q0["dev 名次"] = Q0["dev AUROC"].rank().astype(int)
Q0["年齡配對名次（OOF）"] = Q0["train 年齡配對"].rank().astype(int)
Q0.to_csv(FA + "/tables/a0_ranking_5mm.csv", index=False)
print(md_table(Q0[["疾病", "train n陽性", "train AUROC", "dev AUROC", "train 年齡配對", "dev 年齡配對", "OOF 名次（低→高）", "dev 名次", "年齡配對名次（OOF）"]]))

tr = M[M.split == "train"]
print(M.shape, tr.y.notna().sum(), int(tr.y.sum()))
print("OOF AUROC best", auroc(tr.y, tr.s), "ref", auroc(tr.y, tr.s_ref))
dv = M[M.split == "dev"]
print("dev AUROC best", auroc(dv.y, dv.s), "ref", auroc(dv.y, dv.s_ref))
print(tr[tr.y == 1].grp.value_counts())
print(tr[tr.y == 1].dtype.value_counts())
print(tr[tr.y == 1].sev.value_counts()); print(tr[tr.y == 1].zone.value_counts()); print(tr[tr.y == 1].side.value_counts())
print(tr.neg_type.value_counts())
print(pd.crosstab(tr.status, tr.y.fillna(-1)))
print(tr.kernel.value_counts().head(20)); print(tr.kern_sharp.mean())
for k in ["emph", "subcut", "bulla", "cyst", "hyperinf", "airtrap", "mosaic"]:
    c = "rep_" + k
    print(k, "neg", int(((tr.y == 0) & (tr[c] != "")).sum()), "pos", int(((tr.y == 1) & (tr[c] != "")).sum()))
