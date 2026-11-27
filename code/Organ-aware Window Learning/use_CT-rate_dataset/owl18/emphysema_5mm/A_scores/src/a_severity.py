"""PART A 5 mm: 肺氣腫 overall D0 + severity groups (rules A/B/C) + type_tag subtypes + top-20% composition +
未寫程度 resemblance, re-scored with the pure 5 mm opt6 final (master5.pkl from a_build.py).
Severity / type labels = emphysema_severity/emphysema_severity_labels.csv (report text only; read, never rewritten).
Score-based only: no LAA / quant (Part B), no OWL lobe features (Part C).  es_build.py / es_resemble_age.py logic, minus quant.
test_locked / official valid never opened (master5 = train + dev only, asserted)."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_5mm/A_scores/src")
from a_common import auroc, matched_auc, boot_counts, fmt, md_table, O, FA, AgeM

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master5.pkl")
assert set(M.split) == {"train", "dev"} and len(M) == 23868
L = pd.read_csv(O + "/emphysema_severity/emphysema_severity_labels.csv", index_col="volume")
L = L.reindex(M.index)
assert ((L.emph_binary.fillna(-1) == M.y.fillna(-1))).all(), "severity file binary != labels_disease18 emphysema"
COLS = ["severity", "severity_intensity_only", "severity_no_diffuse", "severity_detail", "type_tag", "ambiguous"]
M = M.join(L[COLS])
M["sexM"] = (M.sex == "M").astype(float); M.loc[M.sex.isna(), "sexM"] = np.nan
M["sev_noamb"] = M.severity.where(~M.ambiguous.fillna(False).astype(bool), "ambiguous")
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)
OUT = {}


def ci(v):
    lo, hi = np.nanpercentile(v, [2.5, 97.5]); return f"[{fmt(lo)}, {fmt(hi)}]"


def full_eval(D, Wb, P, N, col="s"):
    """AUROC, age-matched, age+sex matched, each with patient-bootstrap CI."""
    m = (P | N).values
    y_ = P[m].astype(float).values; s_ = D[col].values[m]; a_ = D.age.values[m]; sx = D.sexM.values[m]
    W = Wb[:, m]
    am = AgeM(y_, s_, a_); asx = AgeM(y_, s_, a_, strata=sx)
    r = {"n陽性": int(P.sum()), "n陰性": int(N.sum()), "AUROC": auroc(y_, s_), "AUROC CI": ci([auroc(y_, s_, w) for w in W]),
         "年齡配對": am(), "年齡配對 CI": ci([am(w) for w in W]), "年齡+性別配對": asx(), "年齡+性別配對 CI": ci([asx(w) for w in W])}
    assert abs(r["年齡配對"] - matched_auc(y_, s_, a_)) < 1e-9
    return r


# ---------------- D0 overall
rows = []
for col, nm in [("s", "opt6 final 5 mm"), ("s_ref", "stack_radar5_owl3 5 mm")]:
    for D, Wb, tag in [(tr, Wtr, "OOF"), (dv, Wdv, "dev")]:
        rows.append({"分數": nm, "資料": tag, **full_eval(D, Wb, D.y == 1, D.y == 0, col)})
D0 = pd.DataFrame(rows); D0.to_csv(T + "a1_d0_overall.csv", index=False); print(md_table(D0))


def thr_f1(y, s):
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    return s[o][int(np.argmax(2 * tp / (tp + fp + ys.sum())))]


lab = tr.y.notna()
TF1 = thr_f1(tr.y[lab].values, tr.s[lab].values); OUT["t_f1"] = float(TF1)


def desc(x):
    return {"年齡中位數[IQR]": f"{x.age.median():.0f} [{x.age.quantile(.25):.0f}–{x.age.quantile(.75):.0f}]", "男性%": 100 * x.sexM.mean(),
            "分數中位數[IQR]": f"{fmt(x.s.median())} [{fmt(x.s.quantile(.25))}–{fmt(x.s.quantile(.75))}]", "敏感度@t_f1": (x.s >= TF1).mean()}


def grp_rows(col, groups, label=None):
    R = []
    for g in groups:
        r = {"定義": col, "組": label or g}
        for D, Wb, tag in [(tr, Wtr, "OOF"), (dv, Wdv, "dev")]:
            P = (D[col] == g); N = (D.y == 0)
            r[f"{tag} n"] = int(P.sum())
            if tag == "OOF":
                r.update(desc(D[P]))
            if P.sum() < 10:
                continue
            e = full_eval(D, Wb, P, N)
            r[f"{tag} AUROC 對全部陰性"] = e["AUROC"]; r[f"{tag} 95% CI"] = e["AUROC CI"]
            r[f"{tag} 年齡配對"] = e["年齡配對"]; r[f"{tag} 年齡配對 CI"] = e["年齡配對 CI"]
            if tag == "OOF":
                r["OOF 年齡+性別配對"] = e["年齡+性別配對"]
        R.append(r)
    return R


GR = ["嚴重", "輕微", "未寫程度"]
R = grp_rows("severity", GR) + grp_rows("severity_intensity_only", GR) + grp_rows("severity_no_diffuse", GR) + \
    grp_rows("severity_detail", ["嚴重-程度字", "嚴重-僅範圍字", "輕微-程度字", "輕微-僅範圍字"]) + \
    grp_rows("sev_noamb", ["嚴重"], "嚴重（不含 ambiguous）") + grp_rows("sev_noamb", ["輕微"], "輕微（不含 ambiguous）") + \
    grp_rows("sev_noamb", ["未寫程度"], "未寫程度（不含 ambiguous）")
M["_allpos"] = np.where(M.y == 1, "全部陽性", ""); tr = M[M.split == "train"]; dv = M[M.split == "dev"]
R += grp_rows("_allpos", ["全部陽性"])
x = tr[tr.y == 0]
R.append({"定義": "原始二元", "組": "全部陰性", "OOF n": len(x), "dev n": int((dv.y == 0).sum()), **desc(x)})
S = pd.DataFrame(R); S.to_csv(T + "a2_severity_groups.csv", index=False); print(md_table(S))

# ---------------- type_tag subtypes (text-derived type from es_rules)
TT = ["centrilobular", "paraseptal", "mixed", "panlobular", "bullous", "generic"]
ST = pd.DataFrame(grp_rows("type_tag", TT)); ST.to_csv(T + "a3_type_tag.csv", index=False); print(md_table(ST))
P = M[M.y == 1]
TM = pd.crosstab(P.severity, P.type_tag, normalize="index").mul(100).round(1); TM["n"] = P.severity.value_counts()
TM.to_csv(T + "a3_type_mix_by_severity.csv"); print(TM)
print(P.groupby(["severity", "type_tag"]).agg(n=("s", "size"), s_med=("s", "median"), age=("age", "median")).round(3))

# ---------------- top-20% composition (threshold = train OOF 80th percentile over labelled train cases; dev uses the same cut)
cut = float(np.quantile(tr.s[lab], 0.8)); OUT["top20_cut"] = cut


def cat(D, col):
    return np.where(D.y == 1, D[col], np.where(D.y == 0, "陰性：" + D.neg_type.str.replace("absent_", "absent ", regex=False), "遮罩(uncertain)"))


rows = []
for col in ["severity", "severity_intensity_only", "severity_no_diffuse"]:
    for D, tag in [(tr, "OOF"), (dv, "dev")]:
        c = pd.Series(cat(D, col), index=D.index); top = D.s >= cut
        for g in ["嚴重", "輕微", "未寫程度", "陰性：unmentioned", "陰性：absent 整體正常句", "陰性：absent 明確否認", "遮罩(uncertain)"]:
            gm = c == g
            rows.append({"定義": col, "資料": tag, "組": g, "n": int(gm.sum()), "前 20% 內 n": int((gm & top).sum()),
                         "佔前 20%": 100 * (gm & top).sum() / top.sum(), "此組落入前 20%": 100 * (gm & top).sum() / max(gm.sum(), 1),
                         "此組平均年齡（前 20% 內）": D.age[gm & top].mean()})
TOP = pd.DataFrame(rows); TOP.to_csv(T + "a4_top20_composition.csv", index=False); print(md_table(TOP))
# top-20% age profile vs rest
OUT["top20_age_median_train"] = float(tr.age[tr.s >= cut].median()); OUT["rest_age_median_train"] = float(tr.age[tr.s < cut].median())
OUT["top20_neg_share_train"] = float(((tr.s >= cut) & (tr.y == 0)).sum() / (tr.s >= cut).sum())
OUT["top20_neg_unmentioned_age_ge65_share"] = float(((tr.s >= cut) & (tr.neg_type == "unmentioned") & (tr.age >= 65)).sum() / (tr.s >= cut).sum())

# ---------------- does 未寫程度 resemble 輕微 or 嚴重? (score / age only)
res = []; resm = []
for col in ["severity", "severity_intensity_only", "severity_no_diffuse"]:
    for D, Wb, tag in [(tr, Wtr, "OOF"), (dv, Wdv, "dev")]:
        r = {"定義": col, "資料": tag}
        for g in GR:
            x = D[D[col] == g]
            r[f"{g} n"] = len(x); r[f"{g} 分數中位數"] = x.s.median(); r[f"{g} 年齡中位數"] = x.age.median(); r[f"{g} 男性%"] = 100 * x.sexM.mean()
        r["陰性 分數中位數"] = D.s[D.y == 0].median(); r["陰性 年齡中位數"] = D.age[D.y == 0].median()
        for a, b in [("未寫程度", "輕微"), ("嚴重", "未寫程度"), ("嚴重", "輕微")]:
            mm = D[col].isin([a, b]).values
            y = (D[col][mm] == a).astype(float).values
            for v, vn in [("s", "分數"), ("age", "年齡")]:
                r[f"{vn}：{a} 對 {b} AUROC"] = auroc(y, D[v].values[mm])
            sv = D.s.values[mm]; am = AgeM(y, sv, D.age.values[mm])
            resm.append({"定義": col, "資料": tag, "比較": f"{a} 對 {b}", "n_a": int(y.sum()), "n_b": int((1 - y).sum()),
                         "分數 AUROC": auroc(y, sv), "CI": ci([auroc(y, sv, w) for w in Wb[:, mm]]),
                         "分數 年齡配對": am(), "年齡配對 CI": ci([am(w) for w in Wb[:, mm]]), "年齡 AUROC": auroc(y, D.age.values[mm])})
        res.append(r)
RES = pd.DataFrame(res); RES.to_csv(T + "a5_unstated_resemblance.csv", index=False); print(RES.T.to_string())
RM = pd.DataFrame(resm); RM.to_csv(T + "a5_unstated_resemblance_agematched.csv", index=False); print(md_table(RM))
# position of 未寫程度 between 輕微 and 嚴重 on the score axis: (median_unstated - median_mild) / (median_severe - median_mild)
for col in ["severity", "severity_intensity_only", "severity_no_diffuse"]:
    med = {g: tr.s[tr[col] == g].median() for g in GR}
    OUT[f"unstated_position_{col}"] = float((med["未寫程度"] - med["輕微"]) / (med["嚴重"] - med["輕微"]))

qs = np.quantile(tr.s[lab], np.linspace(0, 1, 6))
dist = pd.crosstab(tr.severity, pd.cut(tr.s, qs, include_lowest=True, labels=["Q1 最低", "Q2", "Q3", "Q4", "Q5 最高"]), normalize="index").mul(100).round(1)
dist.to_csv(T + "a6_score_quintile_by_group.csv"); print(dist)
json.dump(OUT, open(FA + "/work/a_severity_out.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(OUT, ensure_ascii=False, indent=1, default=float))
