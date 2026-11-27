#!/usr/bin/env python3
"""H2 馬賽克衰減錯誤分析（報告文字）: 選例 + 匯出逐例文字。
Inputs: A_labels_age/work/master.pkl (v6 label/status/quotes/why + 報告文字, train+dev only),
        official TRAIN reports re-read under owl18/hdd.lock (text only, consistency check),
        shared/scores/D_best_oof.csv (train 5-fold OOF, 5 mm), F_MIL/runs/pilot_spark/oof.csv (5 mm MIL pilot OOF, optional).
No images, no thin products, no test_locked / official valid."""
import io, os, re, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/A_labels_age/src")
from ma5_common import *
guard()
MO = O + "/mosaic_5mm"; H = MO + "/H_error/H2_text"
M = pd.read_pickle(MO + "/A_labels_age/work/master.pkl")
rep = pd.read_csv(io.BytesIO(read_locked("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv")),
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep.drop_duplicates("volume").set_index("volume").reindex(M.index)
assert (rep.Findings_EN.fillna("") == M.findings).mean() > .999
D = pd.read_csv(MO + "/shared/scores/D_best_oof.csv", index_col="volume_name")
T = M.loc[D.index].copy(); T["score"] = D.score; T["fold"] = D.fold
mil_p = MO + "/F_MIL/runs/pilot_spark/oof.csv"
if os.path.exists(mil_p):
    mi = pd.read_csv(mil_p, index_col="volume"); T["mil"] = mi.logit.reindex(T.index)
L = T[T.y.notna()].copy()
print("labelled train", len(L), "pos", int(L.y.sum()), "D AUROC", round(auroc(L.y, L.score), 4))
# thresholds for MIL right/wrong: Youden-free rule = threshold at same positive rate as label prevalence (top-k)
prev = L.y.mean()
def thr_prev(s): return np.nanquantile(s, 1 - prev)
L["d_rank_pct"] = L.score.rank(pct=True)
if "mil" in L:
    m = L.mil.notna(); print("MIL rows", int(m.sum()), "MIL AUROC on overlap", round(auroc(L.y[m], L.mil[m]), 4),
                             "D on overlap", round(auroc(L.y[m], L.score[m]), 4))
    L["mil_rank_pct"] = L.mil.rank(pct=True)
neg, pos = L[L.y == 0], L[L.y == 1]
fp = neg.nlargest(150, "score").assign(grp="FP")
fn = pos.nsmallest(150, "score").assign(grp="FN")
rng = np.random.default_rng(0)
tp = pos[pos.score >= pos.score.quantile(.5)].sample(30, random_state=1).assign(grp="TP")
tn = neg[neg.score <= neg.score.quantile(.5)].sample(30, random_state=1).assign(grp="TN")
S = pd.concat([fp, fn, tp, tn])
S["d_thr_prev"] = thr_prev(L.score)
if "mil" in L:
    t = thr_prev(L.mil)
    def milstat(r):
        if pd.isna(r.mil): return "MIL無分數"
        right = (r.mil >= t) == (r.y == 1)
        return "D錯但MIL對" if right else "兩者都錯"
    S["mil_vs_d"] = [milstat(r) if g in ("FP", "FN") else "" for g, (_, r) in zip(S.grp, S.iterrows())]
    S["mil_thr_prev"] = t
KW = r"lung|parenchym|pulmon|ground|glass|attenuat|densit|mosaic|air|trap|emphysem|fibro|consolid|atelect|nodul|septal|" \
     r"bronch|opacit|infiltr|effusion|inspir|expir|perfusion|heterogen|homogen|pneumon|covid|viral|hypo|hyper|lucen|interstit|reticul|edema|oedema|mass|tumou?r|lesion"
def lung_sents(t):
    return " ".join(s.strip() for s in re.split(r"(?<=[.;])\s+", str(t)) if re.search(KW, s, re.I))
S["find_lung"] = S.findings.map(lung_sents)
keep = ["grp", "split", "fold", "y", "status", "score", "d_rank_pct"] + (["mil", "mil_rank_pct", "mil_vs_d"] if "mil" in S else []) + \
       ["age", "sex", "lung_ml", "quotes", "why", "rep_kw", "find_lung", "impression", "findings"]
S[keep].to_csv(H + "/work/cases_selected.csv")
with open(H + "/work/cases_dump.txt", "w") as fh:
    for g in ["FP", "FN", "TP", "TN"]:
        for v, r in S[S.grp == g].iterrows():
            fh.write(f"### {g} {v} s={r.score:.3f} pct={r.d_rank_pct:.4f} st={r.status} lungml={r.lung_ml:.0f}"
                     + (f" mil={r.get('mil_vs_d','')}" if "mil" in S else "") + "\n")
            if r.quotes: fh.write(f"  Q: {r.quotes[:300]} | WHY: {str(r.why)[:200]}\n")
            fh.write(f"  F: {r.find_lung[:900]}\n  I: {str(r.impression)[:500]}\n")
print(S.grp.value_counts()); 
if "mil" in S: print(S.groupby(["grp", "mil_vs_d"]).size())
