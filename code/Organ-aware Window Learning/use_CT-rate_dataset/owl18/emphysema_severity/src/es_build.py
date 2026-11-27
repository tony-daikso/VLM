"""肺氣腫 severity split (嚴重 / 輕微 / 未寫程度) for CT-RATE train + dev.  Report-derived only.
Reads emphysema_analysis/work/master.pkl (v6 quotes, status, age, sex, opt6 final v6 calibrated scores) and the read-only
quant table fibrosis_analysis/work/quant_raw.pkl (7,402 train/dev cases) for the LAA kernel-normalised percentile.
Does NOT touch labels_disease18*.csv.  test_locked / official valid never opened.
Writes emphysema_severity/emphysema_severity_labels.csv, tables/*.csv, examples/*.csv"""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_analysis/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_severity/src")
from em_common import auroc, matched_auc, boot_counts, fmt, md_table, O, FA
from es_rules import parse, report_sentences, supplement, type_tag

ES = O + "/emphysema_severity"
M = pd.read_pickle(FA + "/work/master.pkl")
assert set(M.split) == {"train", "dev"}
M["sexM"] = (M.sex == "M").astype(float); M.loc[M.sex.isna(), "sexM"] = np.nan

rows = []
for vol, r in M.iterrows():
    d = {"volume": vol}
    if r.y == 1:
        q = parse(r.quotes)
        rep = report_sentences(r.findings, r.impression)
        sup = supplement(q, parse(rep))
        tt, td = type_tag(r.quotes, r.dtype)
        d.update(severity=q["sev"], severity_intensity_only=q["sev_B"], severity_no_diffuse=q["sev_C"],
                 severity_words=q["words"], sev_source="quote", report_severity_words="", type_tag=tt, type_detail=td,
                 notes=q["notes"], ambiguous_reason=q["amb"])
        if sup and sup["sev"] != "未寫程度":
            d.update(severity=sup["sev"], severity_intensity_only=sup["sev_B"], severity_no_diffuse=sup["sev_C"],
                     sev_source="report_sentence", report_severity_words=sup["words"],
                     ambiguous_reason=" | ".join(x for x in [q["amb"], sup["amb"]] if x))
        d["report_emph_sentences"] = rep
    elif r.y == 0:
        d.update(severity="陰性", severity_intensity_only="陰性", severity_no_diffuse="陰性", sev_source="", type_tag="",
                 type_detail="", severity_words="", report_severity_words="", notes="", ambiguous_reason="", report_emph_sentences="")
    else:
        tt, td = type_tag(r.quotes, r.dtype)
        d.update(severity="遮罩(uncertain)", severity_intensity_only="遮罩(uncertain)", severity_no_diffuse="遮罩(uncertain)",
                 sev_source="", type_tag="", type_detail="", severity_words="", report_severity_words="", notes="",
                 ambiguous_reason="", report_emph_sentences="")
    rows.append(d)
L = pd.DataFrame(rows).set_index("volume")
L["ambiguous"] = L.ambiguous_reason.fillna("") != ""
# detail: was the group decided by an intensity word or only by an extent word (diffuse / focal ...)?
L["severity_detail"] = np.where(L.severity.isin(["嚴重", "輕微"]),
                                L.severity + np.where(L.severity_intensity_only == L.severity, "-程度字", "-僅範圍字"), L.severity)
out = pd.concat([M[["text_id", "patient_id", "split", "fold", "status"]], M.y.rename("emph_binary"), L,
                 M.quotes.rename("quote"), M.age, M.sex], axis=1)
out.index.name = "volume"
cols = ["text_id", "patient_id", "split", "fold", "status", "emph_binary", "severity", "severity_intensity_only",
        "severity_no_diffuse", "severity_detail", "sev_source", "severity_words", "report_severity_words", "type_tag", "type_detail", "quote",
        "ambiguous", "ambiguous_reason", "notes", "report_emph_sentences", "age", "sex"]
out = out[cols]
out.loc[out.emph_binary != 1, "quote"] = out.loc[out.emph_binary != 1, "quote"].where(out.status == "uncertain", "")
out.to_csv(ES + "/emphysema_severity_labels.csv")
print(pd.crosstab(out.severity, out.split, margins=True))
for c in ["severity_intensity_only", "severity_no_diffuse"]:
    print(pd.crosstab(out[c], out.split))
print(pd.crosstab(out.sev_source, out.severity))
print(out[out.emph_binary == 1].ambiguous.sum())

# =============== numbers with the current model score
M = M.join(out[["severity", "severity_intensity_only", "severity_no_diffuse", "severity_detail", "type_tag", "ambiguous"]])
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
M["sev_noamb"] = M.severity.where(~M.ambiguous.fillna(False).astype(bool), "ambiguous")
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)
lab = tr.y.notna()


def thr_f1(y, s):
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    return s[o][int(np.argmax(2 * tp / (tp + fp + ys.sum())))]


TF1 = thr_f1(tr.y[lab].values, tr.s[lab].values)

# quant subset: LAA950 kernel-normalised percentile (same recipe as em_quant.py: kernel groups with >=100 cases else 其他,
# label-free within-kernel percentile rank over all subset cases)
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
Q = Q[Q.index.isin(M.index)]
W = M.loc[Q.index]
kg = W.kernel.where(W.kernel.map(W.kernel.value_counts()) >= 100, "其他")
KN = Q.d_lung_laa950.groupby(kg).rank(pct=True)
KNp = Q.d_lung_p15.groupby(kg).rank(pct=True)
M["kn_laa950"] = KN.reindex(M.index); M["laa950"] = (100 * Q.d_lung_laa950).reindex(M.index)
M["kn_p15"] = KNp.reindex(M.index)
M["kn_up_laa950"] = Q.d_upper_laa950.groupby(kg).rank(pct=True).reindex(M.index)
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
print("quant subset", len(Q), W.split.value_counts().to_dict())


def grp_rows(col, groups):
    R = []
    for g in groups:
        r = {"定義": col, "組": g}
        for D, Wb, tag in [(tr, Wtr, "train"), (dv, Wdv, "dev")]:
            P = (D[col] == g).values; N = (D.y == 0).values; m = P | N
            x = D[P]
            r[f"{tag} n"] = int(P.sum())
            if tag == "train":
                r["年齡中位數[IQR]"] = f"{x.age.median():.0f} [{x.age.quantile(.25):.0f}–{x.age.quantile(.75):.0f}]"
                r["男性%"] = 100 * x.sexM.mean()
                r["分數中位數[IQR]"] = f"{fmt(x.s.median())} [{fmt(x.s.quantile(.25))}–{fmt(x.s.quantile(.75))}]"
                r["敏感度@t_f1"] = (x.s >= TF1).mean()
            if P.sum() < 10:
                continue
            y_ = P[m].astype(float); s_ = D.s.values[m]
            r[f"{tag} AUROC 對全部陰性"] = auroc(y_, s_)
            lo, hi = np.nanpercentile([auroc(y_, s_, w[m]) for w in Wb], [2.5, 97.5])
            r[f"{tag} 95% CI"] = f"[{fmt(lo)}, {fmt(hi)}]"
            r[f"{tag} 年齡配對（±2 歲）"] = matched_auc(y_, s_, D.age.values[m])
        R.append(r)
    # all positives / negatives reference
    return R


GR = ["嚴重", "輕微", "未寫程度"]
R = grp_rows("severity", GR) + grp_rows("severity_intensity_only", GR) + grp_rows("severity_no_diffuse", GR) + \
    grp_rows("severity_detail", ["嚴重-程度字", "嚴重-僅範圍字", "輕微-程度字", "輕微-僅範圍字"]) + \
    [dict(r, 組="嚴重（不含 ambiguous）") for r in grp_rows("sev_noamb", ["嚴重"])] + \
    [dict(r, 組="輕微（不含 ambiguous）") for r in grp_rows("sev_noamb", ["輕微"])] + \
    [dict(r, 組="未寫程度（不含 ambiguous）") for r in grp_rows("sev_noamb", ["未寫程度"])]
# reference rows
for nm, f in [("全部陽性", lambda D: D.y == 1)]:
    r = {"定義": "原始二元", "組": nm}
    for D, Wb, tag in [(tr, Wtr, "train"), (dv, Wdv, "dev")]:
        P = f(D).values; N = (D.y == 0).values; m = P | N; x = D[P]
        r[f"{tag} n"] = int(P.sum())
        if tag == "train":
            r["年齡中位數[IQR]"] = f"{x.age.median():.0f} [{x.age.quantile(.25):.0f}–{x.age.quantile(.75):.0f}]"
            r["男性%"] = 100 * x.sexM.mean(); r["分數中位數[IQR]"] = f"{fmt(x.s.median())} [{fmt(x.s.quantile(.25))}–{fmt(x.s.quantile(.75))}]"
            r["敏感度@t_f1"] = (x.s >= TF1).mean()
        y_ = P[m].astype(float); s_ = D.s.values[m]
        r[f"{tag} AUROC 對全部陰性"] = auroc(y_, s_)
        lo, hi = np.nanpercentile([auroc(y_, s_, w[m]) for w in Wb], [2.5, 97.5]); r[f"{tag} 95% CI"] = f"[{fmt(lo)}, {fmt(hi)}]"
        r[f"{tag} 年齡配對（±2 歲）"] = matched_auc(y_, s_, D.age.values[m])
    R.append(r)
x = tr[tr.y == 0]
R.append({"定義": "原始二元", "組": "全部陰性", "train n": len(x), "dev n": int((dv.y == 0).sum()),
          "年齡中位數[IQR]": f"{x.age.median():.0f} [{x.age.quantile(.25):.0f}–{x.age.quantile(.75):.0f}]", "男性%": 100 * x.sexM.mean(),
          "分數中位數[IQR]": f"{fmt(x.s.median())} [{fmt(x.s.quantile(.25))}–{fmt(x.s.quantile(.75))}]", "敏感度@t_f1": (x.s >= TF1).mean()})
S = pd.DataFrame(R); S.to_csv(ES + "/tables/score_by_group.csv", index=False)
print(md_table(S))

# =============== does 未寫程度 resemble 輕微 or 嚴重?
res = []
for col in ["severity", "severity_intensity_only", "severity_no_diffuse"]:
    for D, tag in [(tr, "train"), (dv, "dev")]:
        r = {"定義": col, "資料": tag}
        for g in GR:
            x = D[D[col] == g]
            r[f"{g} n"] = len(x); r[f"{g} 分數中位數"] = x.s.median(); r[f"{g} 年齡中位數"] = x.age.median()
            r[f"{g} 男性%"] = 100 * x.sexM.mean()
            r[f"{g} quant n"] = int(x.kn_laa950.notna().sum())
            r[f"{g} LAA950 kernel 百分位中位數"] = x.kn_laa950.median()
            r[f"{g} LAA950 原始中位數%"] = x.laa950.median()
            r[f"{g} Perc15 kernel 百分位中位數"] = x.kn_p15.median()
        x = D[D.y == 0]
        r["陰性 分數中位數"] = x.s.median(); r["陰性 LAA950 kernel 百分位中位數"] = x.kn_laa950.median()
        r["陰性 年齡中位數"] = x.age.median()

        # pairwise AUROC (0.5 = indistinguishable)
        def pa(a, b, v):
            xa = D[D[col] == a][v].dropna(); xb = D[D[col] == b][v].dropna()
            if len(xa) < 10 or len(xb) < 10: return np.nan
            return auroc(np.r_[np.ones(len(xa)), np.zeros(len(xb))], np.r_[xa.values, xb.values])
        for v, vn in [("s", "分數"), ("kn_laa950", "LAA950百分位"), ("age", "年齡")]:
            r[f"{vn}：未寫 對 輕微 AUROC"] = pa("未寫程度", "輕微", v)
            r[f"{vn}：嚴重 對 未寫 AUROC"] = pa("嚴重", "未寫程度", v)
            r[f"{vn}：嚴重 對 輕微 AUROC"] = pa("嚴重", "輕微", v)
        res.append(r)
RES = pd.DataFrame(res); RES.to_csv(ES + "/tables/unstated_resemblance.csv", index=False)
print(RES.T.to_string())

# type mix per group (train+dev positives)
P = M[M.y == 1]
TM = pd.crosstab(P.severity, P.type_tag, normalize="index").mul(100).round(1)
TM["n"] = P.severity.value_counts()
TM.to_csv(ES + "/tables/type_mix_by_group.csv"); print(TM)
TMb = pd.crosstab(P.severity_intensity_only, P.type_tag, normalize="index").mul(100).round(1)
TMb.to_csv(ES + "/tables/type_mix_by_group_intensity_only.csv"); print(TMb)
# score by type within groups
print(P.groupby(["severity_detail"]).agg(n=("s", "size"), s_med=("s", "median"), age=("age", "median"),
      kn=("kn_laa950", "median"), nq=("kn_laa950", "count")).round(3))
print(P.groupby(["severity", "type_tag"]).agg(n=("s", "size"), s_med=("s", "median"), kn=("kn_laa950", "median")).round(3))
# score deciles distribution per group
qs = np.quantile(tr[tr.y.notna()].s, np.linspace(0, 1, 6))
dist = pd.crosstab(tr.severity, pd.cut(tr.s, qs, include_lowest=True, labels=["Q1 最低", "Q2", "Q3", "Q4", "Q5 最高"]), normalize="index").mul(100).round(1)
dist.to_csv(ES + "/tables/score_quintile_by_group.csv"); print(dist)
# ambiguous counts
amb = out[out.emph_binary == 1].ambiguous_reason.str.split(r" \| ").explode()
amb = amb[amb != ""].value_counts(); amb.to_csv(ES + "/tables/ambiguous_reason_counts.csv"); print(amb)
# vocabulary actually used
w = out[out.emph_binary == 1].severity_words.str.split("; ").explode()
w2 = out[out.emph_binary == 1].report_severity_words.str.split("; ").explode()
V = pd.concat([w, w2]); V = V[V != ""].value_counts(); V.to_csv(ES + "/tables/severity_vocabulary_counts.csv"); print(V.to_string())
json.dump({"t_f1": float(TF1)}, open(ES + "/work/meta.json", "w"))
