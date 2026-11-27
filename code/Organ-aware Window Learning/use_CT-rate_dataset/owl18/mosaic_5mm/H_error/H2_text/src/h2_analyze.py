#!/usr/bin/env python3
"""H2 馬賽克衰減錯誤分析（報告文字）: 合併人工逐例分類 → 比例 + Wilson 95% CI、標籤錯修正後 AUROC 上限、全 train 字眼外推、dev 少量確認。
Inputs: work/cases_selected.csv (h2_select.py), src/cls_{fp,fn,ctrl}.txt (人工逐例讀報告後的分類, 格式 volume|主類別|次類別|依據原句),
        A_labels_age/work/master.pkl (報告文字 + v6), shared/scores/D_best_{oof,dev}.csv. 只讀文字與 5 mm 分數。"""
import re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/A_labels_age/src")
from ma5_common import *
guard()
MO = O + "/mosaic_5mm"; H = MO + "/H_error/H2_text"
S = pd.read_csv(H + "/work/cases_selected.csv", index_col=0)
rows = []
for fn in ("cls_fp.txt", "cls_fn.txt", "cls_ctrl.txt"):
    for l in open(f"{H}/src/{fn}", encoding="utf-8"):
        if l.strip():
            v, c, sub, ev = l.rstrip("\n").split("|", 3); rows.append((v, c, sub, ev))
C = pd.DataFrame(rows, columns=["volume", "主類別", "次類別", "依據原句"]).set_index("volume")
assert C.index.is_unique and set(C.index) == set(S.index), (len(C), len(S))
T = S.join(C)
# MIL: prefer H1's full 5-fold MIL OOF (shared/errors, Youden threshold set on train OOF) over the Spark pilot used at selection
EF = MO + "/shared/errors/errors_D_best_oof.csv"
import os
if os.path.exists(EF):
    E = pd.read_csv(EF, index_col="volume_name", usecols=["volume_name", "score_MIL", "cat_MIL_youden", "cat_D_best_youden"]).reindex(T.index)
    assert (E.cat_D_best_youden[T.grp == "FP"] == "FP").all() and (E.cat_D_best_youden[T.grp == "FN"] == "FN").all()
    T["mil_pilot_vs_d"] = T.mil_vs_d; T["mil"] = E.score_MIL; T["cat_MIL"] = E.cat_MIL_youden
    T["mil_vs_d"] = np.where(T.grp.isin(["FP", "FN"]),
                             np.where(E.cat_MIL_youden.isna(), "MIL無分數",
                                      np.where(E.cat_MIL_youden.isin(["TN", "TP"]), "D錯但MIL對", "兩者都錯")), "")
    print("MIL source: H1 full OOF;", T[T.grp.isin(["FP", "FN"])].groupby(["grp", "mil_vs_d"]).size().to_dict())
cols = ["grp", "主類別", "次類別", "依據原句", "score", "d_rank_pct", "mil", "mil_vs_d", "mil_pilot_vs_d", "status", "age", "sex", "lung_ml", "quotes", "impression"]
T[cols].to_csv(H + "/tables/h2_cases_classified.csv", encoding="utf-8-sig")

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h
out = []
for g in ["FP", "FN", "TP", "TN"]:
    d = T[T.grp == g]; n = len(d)
    for c, k in d["主類別"].value_counts().items():
        p, lo, hi = wilson(k, n); out.append((g, "全部", c, k, n, p, lo, hi))
    if g in ("FP", "FN"):
        for mg in ["D錯但MIL對", "兩者都錯"]:
            dd = d[d.mil_vs_d == mg]
            for c, k in dd["主類別"].value_counts().items():
                p, lo, hi = wilson(k, len(dd)); out.append((g, mg, c, k, len(dd), p, lo, hi))
P = pd.DataFrame(out, columns=["組", "MIL子群", "主類別", "n", "N", "比例", "CI_lo", "CI_hi"])
P.to_csv(H + "/tables/h2_category_props.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(P[P.MIL子群 == "全部"].round(3).to_string(index=False))
print(P[P.MIL子群 != "全部"].round(3).to_string(index=False))
# secondary tags (any mention) for FP / FN
for g in ["FP", "FN"]:
    tags = T[T.grp == g]["次類別"].fillna("").str.split(";").explode().str.strip()
    print(g, "次類別 top:", tags[tags != ""].value_counts().head(20).to_dict())
# similar-lesion subtype breakdown for FP
fp = T[T.grp == "FP"]
sub1 = fp[fp["主類別"] == "相似病灶"]["次類別"].str.split(";").str[0]
print("FP 相似病灶 首要子類:", sub1.value_counts().to_dict())
print("lung_ml median by grp:", T.groupby("grp").lung_ml.median().round(0).to_dict())

# ---- label-fix AUROC ceiling (train OOF, D_best)
M = pd.read_pickle(MO + "/A_labels_age/work/master.pkl")
D = pd.read_csv(MO + "/shared/scores/D_best_oof.csv", index_col="volume_name")
L = M.loc[D.index, ["y", "status", "findings", "impression", "lung_ml"]].copy(); L["s"] = D.score
L = L[L.y.notna()]
base = auroc(L.y, L.s)
fp_miss = list(T[(T.grp == "FP") & ((T["主類別"] == "標籤可能漏標") | T["次類別"].fillna("").str.contains("標籤可能漏標"))].index)
fn_err = list(T[(T.grp == "FN") & (T["主類別"] == "疑似標籤錯")].index)
def auc_mod(flip_pos=(), flip_neg=(), drop=()):
    y = L.y.copy(); y.loc[list(flip_pos)] = 1; y.loc[list(flip_neg)] = 0
    keep = ~L.index.isin(list(drop)); return auroc(y[keep], L.s[keep])
res = [("基準 D_best train OOF", base, len(L))]
res.append(("讀過的 FP 漏標改陽性", auc_mod(flip_pos=fp_miss), len(fp_miss)))
res.append(("讀過的 FN 標籤錯改陰性", auc_mod(flip_neg=fn_err), len(fn_err)))
res.append(("兩者都改", auc_mod(flip_pos=fp_miss, flip_neg=fn_err), len(fp_miss) + len(fn_err)))
res.append(("兩者都刪除", auc_mod(drop=fp_miss + fn_err), len(fp_miss) + len(fn_err)))
# extrapolation: full-train negatives with an unnegated alternative-wording sentence (the phrase family found by reading)
ALT = r"aeration differen|ventilation differen|parenchymal attenuation differen|attenuation differences in (?:the )?lung|" \
      r"air[- ]?trap|aeration trap|trapping|increased aeration (?:secondary|due) to small airway|aeration differences? secondary"
# strict family = the alternative wordings that, on manual reading of the top-FP reports, actually described mosaic / air trapping
# (a broad "small airway disease?" / "density difference" family was tried first and is dominated by centriacinar nodules,
#  gallbladder / thyroid heterogeneity etc. -> not used).
NEG = r"\b(no|not|without|neither|nor|absent|free of)\b"
EXCL = r"thyroid|liver|hepat|kidney|renal|spleen|bone|breast|mediastin|lymph|adrenal|pancrea"
def alt_sent(t):
    return " || ".join(s.strip() for s in re.split(r"(?<=[.;])\s+", str(t))
                       if re.search(ALT, s, re.I) and not re.search(NEG, s, re.I) and not re.search(EXCL, s, re.I))
L["alt"] = (L.findings.fillna("") + " " + L.impression.fillna("")).map(alt_sent)
negalt = L[(L.y == 0) & (L.alt != "")]
negalt[["status", "s", "lung_ml", "alt"]].assign(pct=L.s.rank(pct=True).reindex(negalt.index)).sort_values("s", ascending=False) \
    .to_csv(H + "/tables/h2_train_neg_altwording.csv", encoding="utf-8-sig")
n_neg = int((L.y == 0).sum())
print(f"全 train 陰性中有替代字眼(未否定) {len(negalt)} / {n_neg} = {len(negalt)/n_neg:.4f}; 分數中位百分位 "
      f"{L.s.rank(pct=True).reindex(negalt.index).median():.3f}")
res.append(("全 train 替代字眼陰性 全改陽性", auc_mod(flip_pos=negalt.index), len(negalt)))
res.append(("全 train 替代字眼陰性 全刪除", auc_mod(drop=negalt.index), len(negalt)))
res.append(("替代字眼陰性刪除 + FN 標籤錯改陰性", auc_mod(flip_neg=fn_err, drop=negalt.index), len(negalt) + len(fn_err)))
# FN side extrapolation: positives whose v6 quote has no mosaic/perfusion/aeration word (LLM inferred from other wording)
q = M.loc[L.index, "quotes"].fillna("").str.lower()
pos_weird = L[(L.y == 1) & ~q.str.contains(r"mosaic|perfusion|aeration|attenuation diff|density diff|air[- ]?trap|trapping")]
pos_weird.assign(q=q.reindex(pos_weird.index), pct=L.s.rank(pct=True).reindex(pos_weird.index))[["status", "s", "pct", "q"]] \
    .to_csv(H + "/tables/h2_train_pos_nonmosaic_quote.csv", encoding="utf-8-sig")
print(f"全 train 陽性 quote 無馬賽克類字眼: {len(pos_weird)} / {int(L.y.sum())}")
R = pd.DataFrame(res, columns=["情境", "AUROC", "改動例數"]); R["ΔAUROC"] = R.AUROC - base
R.to_csv(H + "/tables/h2_labelfix_auroc.csv", index=False, encoding="utf-8-sig"); print(R.round(4).to_string(index=False))
# bootstrap CI of the main label-fix delta (patient-level)
pid = M.loc[L.index, "patient_id"].values; W = boot_counts(pid, 300, 0)
y0 = L.y.values; y1 = L.y.copy(); y1.loc[fp_miss] = 1; y1.loc[fn_err] = 0; y1 = y1.values
keep2 = ~L.index.isin(list(negalt.index)); 
d1 = [auroc(y1, L.s.values, w) - auroc(y0, L.s.values, w) for w in W]
d2 = [auroc(y0[keep2], L.s.values[keep2], w[keep2]) - auroc(y0, L.s.values, w) for w in W]
print("Δ(讀過的FP/FN修正) 95%CI", np.round(ci(d1), 4), " Δ(替代字眼陰性刪除) 95%CI", np.round(ci(d2), 4))
# lung volume vs score (context for text categories)
print("train OOF AUROC of -lung_ml alone:", round(auroc(L.y, -L.lung_ml), 4))
# ---- dev: small confirmation (top-30 FP / bottom-30 FN by D_best dev score, wording only)
Dd = pd.read_csv(MO + "/shared/scores/D_best_dev.csv", index_col="volume_name")
V = M.loc[Dd.index, ["y", "status", "quotes", "findings", "impression", "lung_ml"]].copy(); V["s"] = Dd.score; V = V[V.y.notna()]
V["alt"] = (V.findings.fillna("") + " " + V.impression.fillna("")).map(alt_sent)
vfp = V[V.y == 0].nlargest(30, "s"); vfn = V[V.y == 1].nsmallest(30, "s")
GGO = r"ground[- ]?glass|covid|viral|pneumon|emphysem|septal|fibro|edema|stasis|congest"
print("dev AUROC", round(auroc(V.y, V.s), 4), "| dev top30 FP 替代字眼:", int((vfp.alt != "").sum()),
      "| 相似病灶字眼:", int((vfp.findings + vfp.impression).str.contains(GGO, case=False).sum()),
      "| lung_ml 中位 FP/FN", int(vfp.lung_ml.median()), int(vfn.lung_ml.median()))
print("dev bottom30 FN minimal/mild 字眼:", int(vfn.quotes.str.contains(r"(?i)minimal|mild|slight").sum()),
      "| 制式 (small airway disease? small vessel disease?):", int((vfn.findings + vfn.impression).str.contains(r"(?i)small (?:airway|vessel) disease\?").sum()))
pd.concat([vfp.assign(grp="devFP"), vfn.assign(grp="devFN")])[["grp", "status", "s", "lung_ml", "quotes", "alt"]] \
    .to_csv(H + "/tables/h2_dev_check.csv", encoding="utf-8-sig")
