"""小葉間隔增厚 (interlobular_septal_thickening): per-case master table, PURE 5 mm scores only.
Structure adapted from septal_thickening_analysis/st_build.py (11-18, VOID numbers; only code reused).
Scores read (all pure 5 mm lineage, verified in check_lineage below and in report section 1):
  - opt6 final 5 mm 18-class calibrated:  redo5mm/atelectasis/opt6_5mm/final/scores_{train_oof,dev}_prob.csv
  - stack_radar5_owl3 5 mm (re-trained on 5 mm bases by atel5_pure.py): redo5mm/atelectasis/opt6_5mm/final/stack_radar5_owl3_*
  - the 8 all5mm 5 mm base heads (U3 RADAR x5 on radar5.h5, U4 OWL x3 on emb_matrix_5mm.npz)
NOT read: ft_cache, opt6/final/v6 (thin), owl_probe/full stack_radar5_owl3 (thin), any thin feature/mask/quant pickle.
Labels / text: split.csv, labels_disease18(.csv/_status.csv), full_v6_merged.jsonl (filtered by train/dev text_id BEFORE
parsing), official TRAIN reports + TRAIN predicted labels (train/dev rows only).  test_locked / official valid never opened.
Writes work/master.pkl"""
import json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sa_common import *

R5 = O + "/redo5mm/atelectasis/opt6_5mm/final"
A5 = O + "/all5mm/heads"
BASES = {f"radar:{b}": f"{A5}/U3_radar_base/out5mm/{b}" for b in ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"]}
BASES |= {f"owl:{b}": f"{A5}/U4_owl_probe/out5mm/{b}" for b in ["E2__sel__stdunit", "E3_late__sel__stdunit", "E0__sel__stdunit"]}
FORBID = ("ft_cache", "/opt6/final/v6", "owl_probe/full", "septal_thickening_analysis/work", "quant.pkl", "out_thin")
for p in [R5] + list(BASES.values()):
    assert not any(x in p for x in FORBID), p

sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"} and len(sp) == 23868
ids = sp.index
M = sp[["patient_id", "text_id", "split", "fold", "age", "sex"]].copy()
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
# same labels as the 5 mm training (U5 data5mm labels_traindev.csv) -> assert identical
l5 = pd.read_csv(O + "/all5mm/heads/U5_opt6/data5mm/labels_traindev.csv", index_col="volume").reindex(ids)[FINDINGS]
assert ((l5 == lab[FINDINGS]) | (l5.isna() & lab[FINDINGS].isna())).all().all()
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
                                    d=r["answer"][f]["detail"], flag=f in (r.get("review_flags") or []))
                            for f in (F, "lung_opacity")}
print("v6 found", len(v6), "of", len(need), flush=True)
M["v6_missing"] = ~M.text_id.isin(v6)
g = lambda t, k, dflt=None, f=F: v6.get(t, {}).get(f, {}).get(k, dflt)
M["st_json"] = M.text_id.map(lambda t: g(t, "st"))
M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", []) or []))
M["why"] = M.text_id.map(lambda t: g(t, "why", ""))
M["detail"] = M.text_id.map(lambda t: json.dumps(g(t, "d", {}) or {}, ensure_ascii=False))
M["side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
M["op_quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", [], "lung_opacity") or []))
M["op_pattern"] = M.text_id.map(lambda t: (g(t, "d", {}, "lung_opacity") or {}).get("pattern", "not_stated"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()), flush=True)

# ---- reports (official TRAIN file, train/dev rows only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")

# ---- positive sub-types from v6 quotes
q = M.quotes.str.lower()
TXT = (M.findings + " " + M.impression).str.lower()
R = {"crazy": r"craz|crazy[- ]?pav", "kerley": r"kerley",
     "nodular": r"nodular (interlobular |septal |interstitial )?(septal )?thicken|beaded|irregular (interlobular |septal )?(septal )?thicken",
     "interst": r"interstitial"}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)
M["kw_septal"] = q.str.contains(r"sept")
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"


def kw_sent(txt, kw, neg=True):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(kw, s, re.I) and not (neg and re.search(NEG, s, re.I)):
            out.append(s.strip())
    return " || ".join(out)


CTX = {"ggo": r"ground[- ]?glass|frosted glass|buzlu",
       "covid": r"covid|corona|viral pneumon|sars|atypical pneumon",
       "edema": r"edema|oedema|congesti|stasis|fluid overload|heart failure|cardiac decompens",
       "ild": r"honeycomb|interstitial lung disease|\bild\b|\buip\b|\bnsip\b|pulmonary fibrosis|interstitial fibrosis|reticul",
       "lymphang": r"lymphang|carcinomatos"}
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
MILD = r"\b(minimal|mild|mildly|slight|slightly|minor|few|tiny|subtle|minimally|limited|small|sparse|occasional|faint)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|severe|marked|massive|widespread|prominent|significant|advanced|pronounced|moderate|moderately|widely|increased)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度字眼", np.where(M.severe & ~M.mild, "中重度字眼",
                    np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["loc_diffuse"] = q.str.contains(r"diffuse|both lungs|bilateral|widespread|all lobes|each lung|both hemithora")
M["loc_focal"] = q.str.contains(r"\b(focal|localized|localised|segment|lobe|lobar|lingul|apex|apical|basal|base)\b")
M["extent"] = np.where(M.loc_diffuse, "瀰漫／雙側字眼", np.where(M.loc_focal, "局部／指定肺葉", "未寫範圍"))

# ---- negatives: explicit denial vs blanket normal sentence
spec = q.str.contains(r"sept|interstiti|kerley|craz")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_整體正常句", "unmentioned", "uncertain"], default="")

# ---- non-negated septal-type keywords anywhere in report text (for 'possibly unreported in label' check)
KWS = (r"(?<!para)(?<!para-)septa(l)? (thicken|prominen|thickness|line)|thicken\w* (of|in) (the )?(interlobular |interlobar )?septa|"
       r"interlobular|craz\w* pav|kerley|interstitial (thicken|prominen|increase|change|pattern|marking|densit|sign|tissue)|"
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
M["rep_reticular"] = (M.findings + " " + M.impression).map(lambda t: kw_sent(t, r"reticul"))
M["rep_ggo"] = (M.findings + " " + M.impression).map(lambda t: kw_sent(t, CTX["ggo"]))


# ---- PURE 5 mm scores
def load_scores(oof, dev, cols=FINDINGS):
    a = pd.read_csv(oof, index_col="volume"); b = pd.read_csv(dev, index_col="volume")
    assert set(a.index) == set(ids[M.split == "train"]) and set(b.index) == set(ids[M.split == "dev"])
    return pd.concat([a[cols], b[cols]]).reindex(ids)


S = load_scores(R5 + "/scores_train_oof_prob.csv", R5 + "/scores_dev_prob.csv")
K = load_scores(R5 + "/stack_radar5_owl3_oof_scores.csv", R5 + "/stack_radar5_owl3_dev_scores.csv")
assert S.notna().all().all() and K.notna().all().all()
fo = pd.read_csv(R5 + "/stack_radar5_owl3_oof_scores.csv", index_col="volume").fold.reindex(ids[M.split == "train"])
assert (fo.values == M.loc[M.split == "train", "fold"].values).all(), "fold mismatch"
for f in FINDINGS:
    M["s_" + f] = S[f]; M["k_" + f] = K[f]
for b, p in BASES.items():
    M["b_" + b] = load_scores(p + "/oof_scores.csv", p + "/dev_scores.csv", [F])[F]
M["s"] = M["s_" + F]
M.to_pickle(FA + "/work/master.pkl")

tr = M[M.split == "train"]; dv = M[M.split == "dev"]
print(M.shape, "train labelled", tr.y.notna().sum(), "pos", int(tr.y.sum()), "| dev pos", int(dv.y.sum()))
print("OOF final", round(auroc(tr.y, tr.s), 4), "stack", round(auroc(tr.y, tr["k_" + F]), 4),
      "| dev final", round(auroc(dv.y, dv.s), 4), "stack", round(auroc(dv.y, dv["k_" + F]), 4))
print("rank corr final vs stack (septal):", tr.s.rank().corr(tr["k_" + F].rank()))
print(tr[tr.y == 1].grp.value_counts()); print(tr[tr.y == 1].sev.value_counts()); print(tr[tr.y == 1].extent.value_counts())
print(tr[tr.y == 1].side.value_counts()); print(tr.neg_type.value_counts())
for k in CTX:
    print("ctx", k, "pos", tr[tr.y == 1]["ctx_" + k].mean().round(3), "neg", tr[tr.y == 0]["ctx_" + k].mean().round(3))
print("neg with non-negated kw:", int(((tr.y == 0) & (tr.rep_kw != "")).sum()))
