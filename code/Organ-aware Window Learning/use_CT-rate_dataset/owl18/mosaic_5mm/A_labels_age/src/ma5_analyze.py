#!/usr/bin/env python3
"""馬賽克衰減 5 mm A 組 analyses (labels / age / lung volume / clean definitions / gap decomposition / FP-FN profile).
Input: work/master.pkl (ma5_build.py).  Score = s5 (opt6 final 5 mm calibrated; for this finding = stack_radar5_owl3 5 mm +
Platt).  train 5-fold OOF = main evidence; dev = direction.  Patient bootstrap 1000.  test_locked / official valid never read."""
import sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/A_labels_age/src")
from ma5_common import *
guard()
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
M = pd.read_pickle(A + "/work/master.pkl")
T = A + "/tables"
NB = 1000
M["sexM"] = (M.sex == "M").astype(float).where(M.sex.notna())
M["lv"] = M.lung_raw_ml
M["lgs"] = logit(M.s5)
LUNG = ["emphysema", "atelectasis", "lung_nodule", "lung_opacity", "pleural_effusion", "peribronchial_thickening",
        "consolidation", "bronchiectasis", "interlobular_septal_thickening", "pulmonary_fibrotic_sequela"]
M["n_lung_other"] = sum((M["y_" + f] == 1).astype(int) for f in LUNG)
BW = {}
for sp in ("train", "dev"):
    BW[sp] = boot_counts(M[M.split == sp].patient_id.values, NB, seed=0 if sp == "train" else 1)


def sub(sp):
    return M[M.split == sp]


def auc_ci(d, score, sp, pos_mask=None, neg_mask=None, matched=None):
    """AUROC of score on rows of split sp: positives = y==1 & pos_mask, negatives = y==0 & neg_mask; CI by patient bootstrap."""
    full = sub(sp); W = BW[sp]
    keep = np.ones(len(full), bool)
    if pos_mask is not None:
        keep &= ~((full.y == 1).values & ~pos_mask.reindex(full.index).fillna(False).values)
    if neg_mask is not None:
        keep &= ~((full.y == 0).values & ~neg_mask.reindex(full.index).fillna(False).values)
    keep &= full.y.notna().values
    sv = full[score].values if isinstance(score, str) else pd.Series(score).reindex(full.index).values.astype(float)
    y = full.y.values[keep]; s = sv[keep]
    Wk = W[:, keep]
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if matched is None:
        v = auroc(y, s); bs = [auroc(y, s, w) for w in Wk]
        return dict(n陽=npos, n陰=nneg, AUROC=v, lo=ci(bs)[0], hi=ci(bs)[1])
    covs, tols = matched
    mm = MatchedAUC(y, s, [full[c].values[keep] for c in covs], tols)
    v = mm(); bs = [mm(w) for w in Wk]
    return dict(n陽=npos, n陰=nneg, AUROC=v, lo=ci(bs)[0], hi=ci(bs)[1], 配到陽=mm.npos_matched)


def row(name, r, extra=None):
    o = {"組": name, "n陽": r["n陽"], "n陰": r["n陰"], "AUROC [CI]": fci(r["AUROC"], r["lo"], r["hi"])}
    if "配到陽" in r:
        o["有配對的陽性"] = r["配到陽"]
    if extra:
        o.update(extra)
    return o


def save(df, name):
    df.to_csv(f"{T}/{name}.csv", index=False)
    open(f"{T}/{name}.md", "w").write(md_table(df) + "\n")
    print(f"\n## {name}\n" + md_table(df), flush=True)


AGE = (["age"], [2.0]); LV = (["lv"], [150.0]); AGELV = (["age", "lv"], [2.0, 150.0])
SEXAGE = (["age", "sexM"], [2.0, 0.0])

# ------------------------------------------------------------------ Q1 18-class ranking
R = []
for f in FINDINGS:
    c = "s5" if f == F else "s5_" + f; yc = "y" if f == F else "y_" + f
    o = {}
    for sp in ("train", "dev"):
        d = sub(sp); o[sp] = auroc(d[yc], d[c])
        o[sp + "_age"] = MatchedAUC(d[yc].values, d[c].values, [d.age.values], [2.0])()
    R.append({"疾病": ZH[f], "train n陽": int((sub("train")[yc] == 1).sum()), "OOF AUROC": o["train"], "OOF 年齡配對": o["train_age"],
              "dev AUROC": o["dev"], "dev 年齡配對": o["dev_age"]})
R = pd.DataFrame(R).sort_values("OOF AUROC", ascending=False).reset_index(drop=True)
R.insert(0, "名次", np.arange(1, len(R) + 1))
save(R, "q1_rank18")
r0 = auc_ci(M, "s5", "train"); r0a = auc_ci(M, "s5", "train", matched=AGE)
d0 = auc_ci(M, "s5", "dev"); d0a = auc_ci(M, "s5", "dev", matched=AGE)
save(pd.DataFrame([row("OOF D0", r0), row("OOF D0 年齡配對", r0a), row("dev D0", d0), row("dev D0 年齡配對", d0a)]), "q1_mosaic_ci")
log("q1 done")

# ------------------------------------------------------------------ Q2 labels
S = []
for sp in ("train", "dev"):
    d = sub(sp); vc = d.status.value_counts()
    for k in ["present", "probable", "absent", "unmentioned", "uncertain"]:
        S.append({"split": sp, "status": k, "n": int(vc.get(k, 0)), "%": 100 * vc.get(k, 0) / len(d),
                  "v6 標籤": {"present": "1", "probable": "1", "absent": "0", "unmentioned": "0", "uncertain": "空值（排除）"}[k]})
save(pd.DataFrame(S), "q2_status")
POS = sub("train")[sub("train").y == 1]
pg = [("全部陽性", None),
      ("制式句（≥20 例共用的同一句）", M.template), ("非制式句", ~M.template),
      ("字眼：mosaic only", M.grp == "mosaic only"), ("字眼：mosaic＋perfusion", M.grp == "mosaic+perfusion"),
      ("字眼：其他（無 mosaic 字）", M.grp.isin(["other", "air trapping only"])),
      ("雙側／全肺", M.loc_both), ("非雙側（局部／未寫）", ~M.loc_both),
      ("有寫肺葉／區域", M.loc_lobar),
      ("嚴重度：瀰漫／重度字眼", M.sev == "瀰漫／重度字眼"), ("嚴重度：輕度／局部字眼", M.sev == "輕度／局部字眼"),
      ("嚴重度：無程度字眼", M.sev == "無程度字眼"),
      ("引句含 small airway／small vessel", M.quotes.str.lower().str.contains("small airway|small vessel")),
      ("伴隨 肺氣腫", M.y_emphysema == 1), ("伴隨 支氣管周圍增厚", M.y_peribronchial_thickening == 1),
      ("伴隨 小葉間隔增厚", M.y_interlobular_septal_thickening == 1), ("伴隨 肺浸潤", M.y_lung_opacity == 1),
      ("四者皆無", (M.y_emphysema != 1) & (M.y_peribronchial_thickening != 1) & (M.y_interlobular_septal_thickening != 1) & (M.y_lung_opacity != 1)),
      ("其他肺部發現 0 個", M.n_lung_other == 0), ("其他肺部發現 ≥2 個", M.n_lung_other >= 2)]
P = []
for name, m in pg:
    rr = auc_ci(M, "s5", "train", pos_mask=m); ra = auc_ci(M, "s5", "train", pos_mask=m, matched=AGE)
    rd = auc_ci(M, "s5", "dev", pos_mask=m)
    P.append(row(name, rr, {"陽性占比%": 100 * rr["n陽"] / len(POS), "年齡配對 [CI]": fci(ra["AUROC"], ra["lo"], ra["hi"]),
                            "dev n陽": rd["n陽"], "dev AUROC": rd["AUROC"]}))
save(pd.DataFrame(P), "q2_pos_subgroups")
log("q2 pos done")
# negatives
NEGT = sub("train")[sub("train").y == 0]
ng = [("全部陰性（D0）", None), ("absent：整體正常句", M.neg_type == "整體正常句"), ("absent：明確否認", M.neg_type == "明確否認"),
      ("unmentioned", M.neg_type == "未提及"),
      ("報告有未否定的相關字眼（疑漏標）", M.rep_kw != ""), ("其中 mosaic／air trapping 字眼", M.rep_kw_strong),
      ("報告無相關字眼", M.rep_kw == ""),
      ("陰性且其他肺部發現 0 個", M.n_lung_other == 0), ("陰性且其他肺部發現 ≥1 個", M.n_lung_other >= 1)]
N = []
for name, m in ng:
    rr = auc_ci(M, "s5", "train", neg_mask=m); rd = auc_ci(M, "s5", "dev", neg_mask=m)
    N.append(row(name, rr, {"陰性占比%": 100 * rr["n陰"] / len(NEGT), "dev n陰": rd["n陰"], "dev AUROC": rd["AUROC"]}))
# uncertain scored as positives vs negatives
U = M.copy(); U["yu"] = np.where(U.status == "uncertain", 1, np.where(U.y == 0, 0, np.nan))
tru = U[U.split == "train"]
N.append({"組": "uncertain（只寫 air trapping）當陽性 對 全部陰性", "n陽": int((tru.yu == 1).sum()), "n陰": int((tru.yu == 0).sum()),
          "AUROC [CI]": fmt(auroc(tru.yu, tru.s5)), "陰性占比%": np.nan, "dev n陰": np.nan, "dev AUROC": np.nan})
save(pd.DataFrame(N), "q2_neg_subgroups")
# missed-label audit samples
tr = sub("train")
mis = tr[(tr.y == 0) & (tr.rep_kw != "")]
mis[["status", "s5", "age", "lv", "rep_kw", "quotes"]].sort_values("s5", ascending=False).to_csv(f"{T}/q2_neg_with_keywords.csv")
log("neg with kw", len(mis), "strong", int(tr[(tr.y == 0)].rep_kw_strong.sum()))
# top-scoring negatives: how many have keywords
top = tr[tr.y == 0].sort_values("s5", ascending=False)
K = []
for k in (100, 300, 1000):
    t = top.head(k)
    K.append({"OOF 分數最高的陰性": k, "報告有相關字眼%": 100 * (t.rep_kw != "").mean(), "mosaic／air trapping 字眼%": 100 * t.rep_kw_strong.mean(),
              "ground-glass 字眼%": 100 * t.rep_ggo.mean(), "COVID 字眼%": 100 * t.rep_covid.mean(), "中位年齡": t.age.median(),
              "中位肺容積 mL": t.lv.median()})
K.append({"OOF 分數最高的陰性": "全部陰性", "報告有相關字眼%": 100 * (top.rep_kw != "").mean(), "mosaic／air trapping 字眼%": 100 * top.rep_kw_strong.mean(),
          "ground-glass 字眼%": 100 * top.rep_ggo.mean(), "COVID 字眼%": 100 * top.rep_covid.mean(), "中位年齡": top.age.median(),
          "中位肺容積 mL": top.lv.median()})
save(pd.DataFrame(K), "q2_topneg_keywords")
log("q2 done")

# ------------------------------------------------------------------ Q3 age / sex / lung volume / density
COV = {"年齡": ("age", 1), "性別（男）": ("sexM", 1), "肺容積（5 mm mask）": ("lv", -1), "全肺平均 HU": ("whole_mean", 1),
       "全肺 Perc15 HU": ("whole_p15", 1), "全肺中位 HU": ("whole_p50", 1), "LAA-950": ("whole_laa950", -1)}
C = []
for name, (c, sg) in COV.items():
    o = {"變項": name, "方向（train 固定）": "高→陽" if sg > 0 else "低→陽"}
    for sp in ("train", "dev"):
        d = sub(sp)
        o[f"{sp} 陽性中位"] = d[d.y == 1][c].median(); o[f"{sp} 陰性中位"] = d[d.y == 0][c].median()
    rr = auc_ci(M, sg * M[c], "train"); o["OOF AUROC [CI]"] = fci(rr["AUROC"], rr["lo"], rr["hi"])
    if c != "age":
        ra = auc_ci(M, sg * M[c], "train", matched=AGE); o["年齡配對 [CI]"] = fci(ra["AUROC"], ra["lo"], ra["hi"])
    if c != "lv":
        rl = auc_ci(M, sg * M[c], "train", matched=LV); o["肺容積配對 [CI]"] = fci(rl["AUROC"], rl["lo"], rl["hi"])
    o["dev AUROC"] = auroc(sub("dev").y, sg * sub("dev")[c])
    C.append(o)
save(pd.DataFrame(C), "q3_single_covariates")
log("q3 single done")

# combined covariate models + fusion with s5 (LR, split.csv folds; dev = full-train fit)
M["lv_l"] = np.log(M.lv); M["age2"] = (M.age - 50) ** 2 / 100
M["sexM0"] = M.sexM.fillna(0.5); M["age0"] = M.age.fillna(M.age.median())
M["age20"] = (M.age0 - 50) ** 2 / 100
FEATS = {"年齡＋性別": ["age0", "age20", "sexM0"], "肺容積": ["lv_l"], "年齡＋性別＋肺容積": ["age0", "age20", "sexM0", "lv_l"],
         "全肺密度（平均、P15、P50、LAA-950）": ["whole_mean", "whole_p15", "whole_p50", "whole_laa950"],
         "年齡＋性別＋肺容積＋全肺密度": ["age0", "age20", "sexM0", "lv_l", "whole_mean", "whole_p15", "whole_p50", "whole_laa950"],
         "s5": ["lgs"], "s5＋年齡＋性別": ["lgs", "age0", "age20", "sexM0"], "s5＋肺容積": ["lgs", "lv_l"],
         "s5＋年齡＋性別＋肺容積": ["lgs", "age0", "age20", "sexM0", "lv_l"],
         "s5＋年齡＋性別＋肺容積＋全肺密度": ["lgs", "age0", "age20", "sexM0", "lv_l", "whole_mean", "whole_p15", "whole_p50", "whole_laa950"]}
trm = (M.split == "train").values; dvm = (M.split == "dev").values; yok = M.y.notna().values
fold = M.fold.values


def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")).fit(X, y)


PRED = {}
for name, cols in FEATS.items():
    X = M[cols].values.astype(float); y = M.y.values
    p = np.full(len(M), np.nan)
    for k in range(5):
        a = trm & yok & (fold != k); b = trm & (fold == k)
        p[b] = fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    p[dvm] = fit(X[trm & yok], y[trm & yok]).predict_proba(X[dvm])[:, 1]
    PRED[name] = p; M["p_" + name] = p
G = []
for name in FEATS:
    c = "p_" + name
    rr = auc_ci(M, c, "train"); ra = auc_ci(M, c, "train", matched=AGE); rl = auc_ci(M, c, "train", matched=LV)
    G.append({"模型": name, "OOF AUROC [CI]": fci(rr["AUROC"], rr["lo"], rr["hi"]), "年齡配對": fci(ra["AUROC"], ra["lo"], ra["hi"]),
              "肺容積配對": fci(rl["AUROC"], rl["lo"], rl["hi"]), "dev AUROC": auroc(sub("dev").y, sub("dev")[c])})
save(pd.DataFrame(G), "q3_models")
# paired deltas vs s5 (OOF, patient bootstrap) + dev
Dl = []
trn = sub("train"); okk = trn.y.notna().values; W = BW["train"][:, okk]; yy = trn.y.values[okk]
base = trn["p_s5"].values[okk]; bb = np.array([auroc(yy, base, w) for w in W])
for name in FEATS:
    if not name.startswith("s5＋"):
        continue
    s = trn["p_" + name].values[okk]; bs = np.array([auroc(yy, s, w) for w in W]) - bb
    da = MatchedAUC(yy, s, [trn.age.values[okk]], [2.0]); db = MatchedAUC(yy, base, [trn.age.values[okk]], [2.0])
    dd = np.array([da(w) - db(w) for w in W[:300]])
    Dl.append({"融合": name, "OOF Δ AUROC [CI]": fci(auroc(yy, s) - auroc(yy, base), *ci(bs), sign=True),
               "年齡配對 Δ [CI，300 次]": fci(da() - db(), *ci(dd), sign=True),
               "dev Δ": auroc(sub("dev").y, sub("dev")["p_" + name]) - auroc(sub("dev").y, sub("dev")["p_s5"])})
save(pd.DataFrame(Dl), "q3_fusion_delta")
log("q3 models done")
# matched AUROC table of s5
MT = []
for nm, mt in [("不配對（D0）", None), ("年齡 ±2 歲", AGE), ("年齡 ±2＋同性別", SEXAGE), ("肺容積 ±150 mL", LV),
               ("年齡 ±2＋肺容積 ±150 mL", AGELV), ("年齡 ±2＋同性別＋肺容積 ±150 mL", (["age", "sexM", "lv"], [2.0, 0.0, 150.0]))]:
    rr = auc_ci(M, "s5", "train", matched=mt); rd = auc_ci(M, "s5", "dev", matched=mt)
    rq = auc_ci(M, "s5", "train", neg_mask=~M.mask_qc_bad, pos_mask=~M.mask_qc_bad, matched=mt)
    MT.append(row(nm, rr, {"dev": fci(rd["AUROC"], rd["lo"], rd["hi"]), "排除 mask QC 不良 OOF": fmt(rq["AUROC"])}))
save(pd.DataFrame(MT), "q3_matched_s5")
# age strata
AS = []
M["age_bin"] = pd.cut(M.age, AGE_BINS, labels=AGE_LAB, right=False)
for b in AGE_LAB:
    m = M.age_bin == b
    rr = auc_ci(M, "s5", "train", pos_mask=m, neg_mask=m); rl = auc_ci(M, "s5", "train", pos_mask=m, neg_mask=m, matched=LV)
    rv = auc_ci(M, -M.lv, "train", pos_mask=m, neg_mask=m)
    dd = sub("dev"); dm = (dd.age_bin == b).values if "age_bin" in dd else None
    AS.append(row(b, rr, {"陽性率%": 100 * rr["n陽"] / (rr["n陽"] + rr["n陰"]), "層內＋肺容積配對": fci(rl["AUROC"], rl["lo"], rl["hi"]),
                          "肺容積單獨（層內）": fci(rv["AUROC"], rv["lo"], rv["hi"]),
                          "dev": auroc(M[(M.split == "dev") & m].y, M[(M.split == "dev") & m].s5)}))
save(pd.DataFrame(AS), "q3_age_strata")
# lung-volume strata
M["lv_bin"] = pd.cut(M.lv, [0, 3000, 4000, 5000, 6000, 1e9], labels=["<3 L", "3–4 L", "4–5 L", "5–6 L", "≥6 L"], right=False)
LS = []
for b in M.lv_bin.cat.categories:
    m = M.lv_bin == b
    rr = auc_ci(M, "s5", "train", pos_mask=m, neg_mask=m); ra = auc_ci(M, "s5", "train", pos_mask=m, neg_mask=m, matched=AGE)
    LS.append(row(b, rr, {"陽性率%": 100 * rr["n陽"] / max(1, rr["n陽"] + rr["n陰"]), "層內＋年齡配對": fci(ra["AUROC"], ra["lo"], ra["hi"]),
                          "陽性中位年齡": M[m & (M.split == "train") & (M.y == 1)].age.median(),
                          "陰性中位年齡": M[m & (M.split == "train") & (M.y == 0)].age.median()}))
save(pd.DataFrame(LS), "q3_lungvol_strata")
log("q3 done")

# ------------------------------------------------------------------ Q4 clean definitions
clean_neg = (M.neg_type == "整體正常句") & (M.rep_kw == "")
noLung = M.n_lung_other == 0
strong_pos = M.loc_both & (M.grp != "other") & (M.sev != "輕度／局部字眼")
DEF = [("D0 現行（陽 對 absent＋unmentioned）", None, None),
       ("D1 陰性去掉報告有相關字眼者", None, M.rep_kw == ""),
       ("D2 陽 對 整體正常句", None, M.neg_type == "整體正常句"),
       ("D3 陽 對 整體正常句且無相關字眼且其他肺部發現 0 個", None, clean_neg & noLung),
       ("D4 雙側、非輕度陽性 對 D3 陰性", strong_pos, clean_neg & noLung),
       ("D5 制式句陽性 對 D3 陰性", M.template, clean_neg & noLung),
       ("D6 陽性其他肺部發現 0 個 對 陰性其他肺部發現 0 個", noLung, noLung),
       ("D7 瀰漫／重度字眼陽性 對 D3 陰性", M.sev == "瀰漫／重度字眼", clean_neg & noLung)]
Q4 = []
for nm, pm, nm_ in DEF:
    rr = auc_ci(M, "s5", "train", pos_mask=pm, neg_mask=nm_); ra = auc_ci(M, "s5", "train", pos_mask=pm, neg_mask=nm_, matched=AGE)
    rl = auc_ci(M, "s5", "train", pos_mask=pm, neg_mask=nm_, matched=AGELV); rd = auc_ci(M, "s5", "dev", pos_mask=pm, neg_mask=nm_)
    Q4.append(row(nm, rr, {"年齡配對": fci(ra["AUROC"], ra["lo"], ra["hi"]), "年齡＋肺容積配對": fci(rl["AUROC"], rl["lo"], rl["hi"]),
                          "dev": fci(rd["AUROC"], rd["lo"], rd["hi"]), "dev n陽": rd["n陽"]}))
save(pd.DataFrame(Q4), "q4_clean_definitions")
log("q4 clean done")

# gap decomposition: 1-AUC(D0) = sum_g (n_g/Npos)(1-AUC_g vs all neg) = sum_h (n_h/Nneg)(1-AUC_all-pos vs h)
tr = sub("train").copy(); tr = tr[tr.y.notna()]
pos = tr[tr.y == 1]; neg = tr[tr.y == 0]
gap = 1 - auroc(tr.y, tr.s5)
sn = np.sort(neg.s5.values); sp_ = np.sort(pos.s5.values)


def miss_pos(s):  # fraction of negatives scoring >= positive s (ties 1/2)
    lo = np.searchsorted(sn, s, "left"); hi = np.searchsorted(sn, s, "right")
    return 1 - (lo + .5 * (hi - lo)) / len(sn)


def miss_neg(s):
    lo = np.searchsorted(sp_, s, "left"); hi = np.searchsorted(sp_, s, "right")
    return (lo + .5 * (hi - lo)) / len(sp_)


pos = pos.assign(mp=miss_pos(pos.s5.values)); neg = neg.assign(mn=miss_neg(neg.s5.values))
assert abs(pos.mp.mean() - gap) < 1e-9 and abs(neg.mn.mean() - gap) < 1e-9
pos["sev_tpl"] = np.where(pos.sev == "瀰漫／重度字眼", "瀰漫／重度字眼", np.where(pos.sev.isin(["輕度／局部字眼", "兩者皆有"]), "輕度／局部字眼",
                          np.where(pos.template, "無程度＋制式句", "無程度＋非制式句")))
pos["cof"] = np.where(pos.y_lung_opacity == 1, "伴肺浸潤", np.where(pos.n_lung_other > 0, "伴其他肺部發現（無肺浸潤）", "孤立（其他肺部發現 0）"))
neg["ntype"] = np.where(neg.rep_kw_strong, "報告有 mosaic／air trapping 字眼", np.where(neg.rep_kw != "", "報告有其他相關字眼",
                        np.where(neg.neg_type == "整體正常句", "整體正常句", "未提及")))
neg["cof"] = np.where(neg.y_lung_opacity == 1, "伴肺浸潤", np.where(neg.n_lung_other > 0, "伴其他肺部發現（無肺浸潤）", "其他肺部發現 0"))
for d in (pos, neg):
    d["age_bin"] = pd.cut(d.age, AGE_BINS, labels=AGE_LAB, right=False).astype(str)
    d["lv_bin"] = pd.cut(d.lv, [0, 3000, 4000, 5000, 6000, 1e9], labels=["<3 L", "3–4 L", "4–5 L", "5–6 L", "≥6 L"], right=False).astype(str)
GD = []
for side, d, col, mcol, N_ in (("陽性", pos, "sev_tpl", "mp", len(pos)), ("陽性", pos, "cof", "mp", len(pos)),
                               ("陽性", pos, "age_bin", "mp", len(pos)), ("陽性", pos, "lv_bin", "mp", len(pos)),
                               ("陰性", neg, "ntype", "mn", len(neg)), ("陰性", neg, "cof", "mn", len(neg)),
                               ("陰性", neg, "age_bin", "mn", len(neg)), ("陰性", neg, "lv_bin", "mn", len(neg))):
    for k, g in d.groupby(col):
        contrib = g[mcol].sum() / N_
        # AUROC if this subgroup were removed
        if side == "陽性":
            rest = tr[~tr.index.isin(g.index)]
        else:
            rest = tr[~tr.index.isin(g.index)]
        GD.append({"側": side, "切法": col, "子群": k, "n": len(g), "占該側%": 100 * len(g) / N_, "子群 AUROC（對另一側全部）": 1 - g[mcol].mean(),
                   "占缺口%": 100 * contrib / gap, "移除後 D0 AUROC": auroc(rest.y, rest.s5)})
GD = pd.DataFrame(GD); GD["切法"] = GD["切法"].map({"sev_tpl": "字眼／制式句", "cof": "伴隨發現", "age_bin": "年齡層", "lv_bin": "肺容積",
                                                   "ntype": "陰性類型"})
save(GD, "q4_gap_decomposition")
log("gap", gap)

# FP / FN profile at the OOF operating point sens = 0.80 (FP) and spec = 0.90 (FN)
thr_s = np.quantile(pos.s5, 0.20); thr_f = np.quantile(neg.s5, 0.90)
tr["FPgrp"] = np.where(tr.y == 0, np.where(tr.s5 >= thr_s, "偽陽性", "真陰性"), np.where(tr.s5 < thr_f, "漏判", "真陽性"))
PR = []
for k, g in tr.groupby("FPgrp"):
    PR.append({"組": k, "n": len(g), "中位年齡": g.age.median(), "≥60 歲%": 100 * (g.age >= 60).mean(), "男性%": 100 * (g.sex == "M").mean(),
               "中位肺容積 mL": g.lv.median(), "肺容積 <3.5 L%": 100 * (g.lv < 3500).mean(), "全肺平均 HU 中位": g.whole_mean.median(),
               "mask QC 不良%": 100 * g.mask_qc_bad.mean(), "伴肺浸潤%": 100 * (g.y_lung_opacity == 1).mean(),
               "伴肺氣腫%": 100 * (g.y_emphysema == 1).mean(), "伴支氣管周圍增厚%": 100 * (g.y_peribronchial_thickening == 1).mean(),
               "其他肺部發現≥1%": 100 * (g.n_lung_other >= 1).mean(), "報告有相關字眼%": 100 * (g.rep_kw != "").mean(),
               "mosaic／air trapping 字眼%": 100 * g.rep_kw_strong.mean(), "整體正常句%": 100 * (g.neg_type == "整體正常句").mean(),
               "制式句%（陽性）": 100 * g.template.mean() if (g.y == 1).all() else np.nan,
               "輕度字眼%（陽性）": 100 * (g.sev == "輕度／局部字眼").mean() if (g.y == 1).all() else np.nan,
               "雙側%（陽性）": 100 * g.loc_both.mean() if (g.y == 1).all() else np.nan,
               "Siemens%": 100 * g.manufacturer.str.contains("SIEMENS", case=False).mean(),
               "Philips%": 100 * g.manufacturer.str.contains("Philips", case=False).mean()})
PR = pd.DataFrame(PR).set_index("組").loc[["偽陽性", "真陰性", "漏判", "真陽性"]].reset_index()
save(PR, "q4_fp_fn_profile")
open(f"{T}/q4_thresholds.txt", "w").write(f"FP threshold (sens .80) s5 >= {thr_s:.4f}; FN threshold (spec .90) s5 < {thr_f:.4f}\n")
tr[tr.FPgrp == "偽陽性"].sort_values("s5", ascending=False)[["s5", "age", "sex", "lv", "whole_mean", "status", "n_lung_other", "rep_kw"]].head(300).to_csv(f"{T}/q4_top_fp.csv")
tr[tr.FPgrp == "漏判"].sort_values("s5")[["s5", "age", "sex", "lv", "whole_mean", "quotes", "sev", "template", "n_lung_other"]].to_csv(f"{T}/q4_fn_list.csv")
M.to_pickle(A + "/work/master_scored.pkl")
log("all done")
