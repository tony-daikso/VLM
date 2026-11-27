#!/usr/bin/env python3
"""atel3 v1: three-class atelectasis (肺塌陷) label on top of the v7_atel pleural-effusion rule. train + dev rows only
(test_locked / official valid never opened). Report-text fields only (v6 detail type + v6 quotes + report sentences that
mention atelectasis / collapse), so the rule can be re-applied to test later unchanged.
  2 嚴重   : v6 positive with segmental_lobar / passive_compressive detail type, or (non-negated, non-hedged) lobar /
             segmental (not sub-segmental, not "linear segmental") / collapse / whole-lung / QUALIFIED volume loss
             ("marked / significant ... volume loss") / passive / compressive / atelectasis adjacent to an effusion;
             plus the 154 (dev 14) rows that v7 made positive from moderate / large pleural effusion.
  1 不嚴重 : every other v6 positive (linear, plate / discoid, subsegmental, band, dependent, fibroatelectatic, generic
             "atelectasis" with no extent). A report with both kinds -> 2.
  0 陰性   : v7 negatives (unmentioned + absent), INCLUDING the grey-zone rows (unmentioned, report has linear / band
             density, parenchymal band, dependent density, hypoventilation wording; flag grey=1).
  NaN      : v7 uncertain (the 761 / 102 effusion rows + original uncertain).
Writes atel3/labels_atel3_v1.csv, atel3/tables/label_counts.csv, label_reasons.csv, atel3/work/audit50.csv."""
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import md_table  # noqa: E402

A = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel"
B = A + "/atel3"
F = "atelectasis"
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").copy()
import warnings; warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
L7 = pd.read_csv(A + "/labels/labels_disease18_v7_atel.csv", index_col="volume").reindex(M.index)
S7 = pd.read_csv(A + "/labels/labels_disease18_status_v7_atel.csv", index_col="volume").reindex(M.index)
M["y6"] = M.y; M["y7"] = L7[F]; M["st7"] = S7[F]

# ---- text used for the severity rule: v6 quotes + report sentences that mention atelectasis / collapse
TXT = (M.findings.fillna("") + " " + M.impression.fillna(""))


def atel_sents(t):
    return " || ".join(s.strip() for s in re.split(r"(?<=[.;])\s+", str(t)) if re.search(r"atelect|collaps", s, re.I))


M["atel_sent"] = TXT.map(atel_sents)
TX = (M.quotes.fillna("") + " || " + M.atel_sent).str.lower()

NEGW = re.compile(r"\b(no|not|without|nor|neither|negative for|free of|resolved|regressed|disappeared|may|might|or|possibl\w*|probabl\w*|suspicio\w*|differential)\b")
LINQ = re.compile(r"(linear|band|plate|discoid|strip|subsegmental|sub-segmental)[\w -]{0,12}$")
SEV = {
    "lobar_segmental": r"\blobar\b|(?<!sub)(?<!sub-)(?<!sub )\bsegmental\b|(?:total|complete) (?:lobar |lobe |segmental )?atelect",
    "collapse": r"collaps",
    "whole_lung": r"(?:entire|whole|total|complete) (?:right |left )?lung|(?:total|complete) atelect|hemithorax (?:opacif|white)|white lung",
    "volume_loss": r"(?:marked|significant|prominent|severe|evident|apparent|obvious|considerable|pronounced|substantial) "
                   r"(?:volume loss|loss of volume|volume reduction|decrease in volume|reduction in volume)",
    "passive_compressive": r"\bpassive|compress|relaxation atelect|adjacent to (?:the )?(?:pleural )?effusion|accompanying (?:the )?effusion|"
                           r"secondary to (?:the )?(?:pleural )?effusion|due to (?:the )?(?:pleural )?effusion|"
                           r"effusion[^.|;]{0,100}adjacent (?:lung |parenchym\w* |areas? )*atelect|"
                           r"effusion[^.|;]{0,100}atelect\w*(?: changes?)? (?:in|of) (?:the )?adjacent",
}
VERT = re.compile(r"vertebra|corpus|compression fracture|height loss|spine|thoracic \d|t\d+\b|l\d\b")


def hit(t, pat):
    """non-negated match: no negation word within the 40 characters before the match in the same clause; matches inside
    a vertebral-compression context are ignored."""
    for m in re.finditer(pat, t):
        pre = t[max(0, m.start() - 40):m.start()]
        pre = re.split(r"[.;|]", pre)[-1]
        ctx = t[max(0, m.start() - 60):m.end() + 40]
        if NEGW.search(pre) or VERT.search(ctx):
            continue
        if pat is SEV["lobar_segmental"] and LINQ.search(t[max(0, m.start() - 25):m.start()]):
            continue                                   # "linear segmental atelectasis" -> linear
        return True
    return False


for k, p in SEV.items():
    M["sev_" + k] = [hit(t, p) for t in TX]
M["sev_dtype_lobar"] = M["dtype"] == "segmental_lobar"
M["sev_dtype_compress"] = M["dtype"] == "passive_compressive"
M["pe_rule_pos"] = M.st7 == "present_pe_rule"
sev_cols = ["sev_dtype_lobar", "sev_dtype_compress"] + ["sev_" + k for k in SEV]
M["severe_any"] = M[sev_cols].any(axis=1)

M["grey"] = ((M.status == "unmentioned") & (M.y7 == 0) & (M.rep_grey.fillna("") != "")).astype(int)
a3 = np.full(len(M), np.nan)
a3[(M.y7 == 0).values] = 0
pos6 = (M.y6 == 1).values
a3[pos6] = np.where(M.severe_any.values[pos6], 2, 1)
a3[M.pe_rule_pos.values] = 2
assert np.isnan(a3[M.y7.isna().values]).all()
M["atel3"] = a3


def reason(r):
    if r.pe_rule_pos:
        return "v7 積液規則（中量／大量積液）"
    if r.y6 != 1:
        return ""
    for c, nm in (("sev_dtype_lobar", "detail type＝segmental_lobar"), ("sev_lobar_segmental", "字眼：lobar／segmental"),
                  ("sev_collapse", "字眼：collapse"), ("sev_whole_lung", "字眼：整側肺／total"),
                  ("sev_dtype_compress", "detail type＝passive_compressive"), ("sev_passive_compressive", "字眼：被動／壓迫性"),
                  ("sev_volume_loss", "字眼：體積縮小")):
        if r[c]:
            return nm
    return {"fibroatel": "纖維性塌陷", "dependent": "dependent／低通氣", "plate": "盤狀／帶狀", "linear": "線狀", "subseg": "亞節段",
            "generic": "只寫 atelectasis（未寫範圍）", "lobar": "其他", "compress": "其他", "obstruct": "其他"}.get(r.grp, "其他")


M["reason"] = M.apply(reason, axis=1)
out = M[["split", "fold", "patient_id", "age", "y6", "y7", "st7", "atel3", "grey", "reason", "dtype"] + sev_cols].copy()
out.index.name = "volume"
out.to_csv(B + "/labels_atel3_v1.csv")

# ---- counts
rows = []
for s in ("train", "dev"):
    d = M[M.split == s]
    rows += [{"split": s, "類別": "2 嚴重", "n": int((d.atel3 == 2).sum())},
             {"split": s, "類別": "　其中 v7 積液規則推論", "n": int(((d.atel3 == 2) & d.pe_rule_pos).sum())},
             {"split": s, "類別": "1 不嚴重", "n": int((d.atel3 == 1).sum())},
             {"split": s, "類別": "0 陰性", "n": int((d.atel3 == 0).sum())},
             {"split": s, "類別": "　其中灰區（線狀／帶狀密度等，未寫塌陷）", "n": int(((d.atel3 == 0) & (d.grey == 1)).sum())},
             {"split": s, "類別": "　其中 absent", "n": int(((d.atel3 == 0) & (d.status == "absent")).sum())},
             {"split": s, "類別": "NaN（v7 積液規則 uncertain）", "n": int((d.st7 == "uncertain_pe_rule").sum())},
             {"split": s, "類別": "NaN（原本 uncertain）", "n": int((d.atel3.isna() & (d.st7 != "uncertain_pe_rule")).sum())},
             {"split": s, "類別": "合計", "n": len(d)}]
C = pd.DataFrame(rows).pivot(index="類別", columns="split", values="n").reindex([r["類別"] for r in rows[:9]])[["train", "dev"]]
C.to_csv(B + "/tables/label_counts.csv")
print(C.to_string())
R = pd.crosstab(M.loc[M.atel3.isin([1, 2]), "reason"], M.loc[M.atel3.isin([1, 2]), "split"])[["train", "dev"]].sort_values("train", ascending=False)
R.to_csv(B + "/tables/label_reasons.csv"); print(R.to_string())
print("severe flags (train v6 pos):", M.loc[(M.split == "train") & pos6, sev_cols].sum().to_dict())
print("generic group -> severe:", int(((M.grp == "generic") & (M.atel3 == 2) & (M.split == "train")).sum()), "of", int(((M.grp == "generic") & (M.split == "train")).sum()))

# ---- audit samples (train): 25 severe (non-PE-rule) + 25 non-severe. seed 0 = rule development (rules were revised after
# reading it), seed 1 = independent sample drawn after the rules were frozen -> the accuracy reported in README.
tr = M[(M.split == "train")]
sv = tr[(tr.atel3 == 2) & ~tr.pe_rule_pos]; ns = tr[tr.atel3 == 1]
for seed, nm in ((0, "audit50_dev_rules.csv"), (1, "audit50.csv")):
    rng = np.random.default_rng(seed)
    pick = list(rng.choice(sv.index, 25, replace=False)) + list(rng.choice(ns.index, 25, replace=False))
    au = tr.loc[pick, ["atel3", "reason", "dtype", "lobes", "quotes", "atel_sent"]].copy()
    au["audit_cls"] = ""; au["audit_note"] = ""
    au.index.name = "volume"
    au.to_csv(B + "/work/" + nm)
print("audit samples written")
