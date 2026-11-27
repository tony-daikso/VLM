#!/usr/bin/env python3
"""Descriptive only (does NOT change the approved atel3 definition): report-text cues that separate linear atelectasis
from fibrotic scar, extracted per case from the official TRAIN report text (findings + impression, train/dev rows only)
and the v6 detail lobes. Writes atel3/atel3_text_features_v1.csv and tables/cues_*.csv.
  scar cues : traction bronchiectasis; pleural retraction / puckering / tethering; calcified granuloma / parenchymal
              calcification; sequelae / old TB / granulomatous; irregular / reticular / spiculated
  atel cues : dependent / posterior / basal; near diaphragm; postoperative / bedridden / immobile (whole report)
  location  : upper (RUL code or non-lingular 'upper lobe' / apex wording; v6 LUL includes the lingula) / middle-lingula
              (RML code or middle lobe / lingula wording) / lower (RLL / LLL code or lower lobe / basal wording)
Cues (except postoperative) are searched only in RELEVANT sentences (mentioning atelectasis, linear / band / strand /
plate densities, sequelae, fibrosis, scar, retraction, traction, granuloma, reticulation), non-negated (no negation word
in the 40 characters before the match)."""
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import auroc, fmt  # noqa: E402

A = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel"
B = A + "/atel3"
L = pd.read_csv(B + "/labels_atel3_v1.csv", index_col="volume")
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").reindex(L.index).copy()
TXT = (M.findings.fillna("") + " " + M.impression.fillna(""))
REL = re.compile(r"atelect|collaps|linear|band|strand|stria|plate|discoid|sequel|fibro|scar|recession|retract|traction|tether|pucker|"
                 r"granulom|calcified nodul|reticul|subpleural line", re.I)
NEGW = re.compile(r"\b(no|not|without|nor|neither|negative for|free of)\b")


def sents(t):
    return [s for s in re.split(r"(?<=[.;])\s+", str(t)) if s.strip()]


def hit(text, pat):
    for m in re.finditer(pat, text):
        pre = re.split(r"[.;|]", text[max(0, m.start() - 40):m.start()])[-1]
        if not NEGW.search(pre):
            return True
    return False


CUES = {
    "scar_traction_bx": r"traction (?:bronchiectas|bronchiolectas)",
    "scar_pleural_retraction": r"retract|pucker|tether|pleural (?:traction|pulling)|pulling (?:of|on) the pleura",
    "scar_calcified_granuloma": r"calcified (?:granulom|nodul|focus|foci|lesion|densit)|granulom|parenchymal calcif|calcific (?:nodul|focus|foci|densit)",
    "scar_sequela_tb": r"sequel|old tb|tubercul|granulomatous|post-?inflammatory|post-?tubercul|fibrocalcific|fibronodular",
    "scar_irregular_reticular": r"irregular|reticul|spiculat",
    "atel_dependent_post_basal": r"dependent|posterior|posterobasal|basal|\bbases?\b",
    "atel_near_diaphragm": r"diaphragm|costophrenic|phrenic",
}
POSTOP = r"post-?operative|post-?surgical|operated|surgery|thoracotomy|sternotomy|lobectomy|pneumonectomy|resection|bedridden|immobil|intubat|mechanical ventil"
rel_txt = TXT.map(lambda t: " || ".join(s for s in sents(t) if REL.search(s)).lower())
full_txt = TXT.str.lower()
X = pd.DataFrame(index=L.index)
for k, p in CUES.items():
    X[k] = [hit(t, p) for t in rel_txt]
X["atel_postop_bedridden"] = [hit(t, POSTOP) for t in full_txt]
lob = (M.lobes.fillna("") + "," + M.f_lobes.fillna("")).str.upper()


def upper_kw(t):
    """'upper lobe' / apex wording that is not the lingula (v6 lobe code LUL also covers the lingula)."""
    if re.search(r"apex|apical|apices", t):
        return True
    return any(not re.search("lingul", t[max(0, m.start() - 50):m.end() + 50]) for m in re.finditer(r"upper lobe", t))


X["loc_upper"] = lob.str.contains("RUL") | rel_txt.map(upper_kw)
X["loc_middle_lingula"] = lob.str.contains("RML") | rel_txt.str.contains(r"middle lobe|lingul")
X["loc_lower"] = lob.str.contains("RLL|LLL") | rel_txt.str.contains(r"lower lobe|basal|\bbases?\b")
X["any_scar_cue"] = X[[k for k in CUES if k.startswith("scar_")]].any(axis=1)
X["any_atel_cue"] = X[["atel_dependent_post_basal", "atel_near_diaphragm", "atel_postop_bedridden"]].any(axis=1)
X = X.astype(int)
X.insert(0, "split", L.split.values); X.insert(1, "atel3", L.atel3.values); X.insert(2, "grey", L.grey.values)
X.to_csv(B + "/atel3_text_features_v1.csv")

# ---- descriptive distributions (train; dev in parentheses columns)
sel = __import__("json").load(open(B + "/work/selection.json"))["selection"]
P = pd.read_csv(B + f"/work/probs_v7_grey{sel['grey']}.csv", index_col="volume").reindex(L.index)
S7 = pd.concat([pd.read_csv(A + "/root_v7atel/opt6/final/v7_atel/calibrated/scores_train_oof_prob.csv", index_col="volume"),
                pd.read_csv(A + "/root_v7atel/opt6/final/v7_atel/calibrated/scores_dev_prob.csv", index_col="volume")]).reindex(L.index)
fibro = L.reason == "纖維性塌陷"
groups = {"灰區（陰性，線狀／帶狀密度未寫塌陷）": L.grey == 1, "不嚴重（全部）": L.atel3 == 1, "　其中纖維性塌陷": fibro,
          "　其中線狀": L.reason == "線狀", "嚴重": L.atel3 == 2, "其他陰性（非灰區）": (L.atel3 == 0) & (L.grey == 0)}
cols = list(CUES) + ["atel_postop_bedridden", "loc_upper", "loc_middle_lingula", "loc_lower", "any_scar_cue", "any_atel_cue"]
rows = []
for sp in ("train", "dev"):
    for g, m in groups.items():
        mm = m & (L.split == sp)
        rows.append({"split": sp, "組": g, "n": int(mm.sum()), **{c: X.loc[mm, c].mean() for c in cols}})
D = pd.DataFrame(rows); D.to_csv(B + "/tables/cues_distribution.csv", index=False)

# ---- grey zone: scar cue vs no scar cue -> model scores
srows = []
for sp in ("train", "dev"):
    gm = (L.grey == 1) & (L.split == sp)
    for nm, s in (("三類頭 P(任一陽性)", P.p1_mild + P.p2_severe), ("三類頭 P(嚴重)", P.p2_severe), ("舊二元 v6", M.s), ("第一階段二元 v7", S7["atelectasis"])):
        a = s[gm & (X.any_scar_cue == 1)].values; b = s[gm & (X.any_scar_cue == 0)].values
        y = np.r_[np.ones(len(a)), np.zeros(len(b))]
        srows.append({"split": sp, "分數": nm, "有疤痕線索 n": len(a), "無疤痕線索 n": len(b), "有 平均": a.mean(), "無 平均": b.mean(),
                      "有 中位數": np.median(a), "無 中位數": np.median(b),
                      "AUROC（有 對 無）": auroc(y, np.r_[a, b]), "Mann-Whitney p": mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan})
    # reference: where do grey rows sit relative to positives / clean negatives (P any)
G = pd.DataFrame(srows); G.to_csv(B + "/tables/cues_grey_scores.csv", index=False)
ref = []
for sp in ("train", "dev"):
    s = P.p1_mild + P.p2_severe
    for g, m in groups.items():
        mm = m & (L.split == sp)
        ref.append({"split": sp, "組": g, "n": int(mm.sum()), "P(任一陽性) 平均": s[mm].mean(), "P(嚴重) 平均": P.p2_severe[mm].mean()})
pd.DataFrame(ref).to_csv(B + "/tables/cues_group_scores.csv", index=False)
# per-cue within grey (train): mean P(any) with / without each cue
pc = []
gm = (L.grey == 1) & (L.split == "train"); s = P.p1_mild + P.p2_severe
for c in cols:
    a = s[gm & (X[c] == 1)]; b = s[gm & (X[c] == 0)]
    pc.append({"線索": c, "灰區有此線索 n": len(a), "P(任一陽性) 有": a.mean() if len(a) else np.nan, "P(任一陽性) 無": b.mean(),
               "AUROC 有 對 無": auroc(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a.values, b.values]) if len(a) else np.nan})
pd.DataFrame(pc).to_csv(B + "/tables/cues_grey_per_cue.csv", index=False)
pd.set_option("display.width", 250)
print(D.round(3).to_string()); print(G.round(4).to_string()); print(pd.DataFrame(ref).round(3).to_string()); print(pd.DataFrame(pc).round(3).to_string())
