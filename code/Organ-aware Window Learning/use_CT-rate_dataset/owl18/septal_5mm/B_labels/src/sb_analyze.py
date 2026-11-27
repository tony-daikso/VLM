"""小葉間隔增厚 label audit: Q1–Q6 tables from work/master.pkl.  Report text + labels only; NO model scores."""
import re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/septal_5mm/B_labels/src")
from sb_build import OUT, F, FINDINGS

ZH = {"medical_material": "醫療器材", "arterial_wall_calcification": "動脈壁鈣化", "cardiomegaly": "心臟肥大",
      "pericardial_effusion": "心包膜積液", "coronary_artery_wall_calcification": "冠狀動脈鈣化", "hiatal_hernia": "食道裂孔疝氣",
      "lymphadenopathy": "淋巴結腫大", "emphysema": "肺氣腫", "atelectasis": "肺塌陷", "lung_nodule": "肺結節",
      "lung_opacity": "肺浸潤", "pulmonary_fibrotic_sequela": "纖維化後遺症", "pleural_effusion": "肋膜積液",
      "mosaic_attenuation_pattern": "馬賽克衰減", "peribronchial_thickening": "支氣管周圍增厚", "consolidation": "實質化",
      "bronchiectasis": "支氣管擴張", "interlobular_septal_thickening": "小葉間隔增厚"}
LUNG_OTHER = ["emphysema", "atelectasis", "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion",
              "mosaic_attenuation_pattern", "peribronchial_thickening", "consolidation", "bronchiectasis"]
T = OUT + "/tables/"
M = pd.read_pickle(OUT + "/work/master.pkl")
TXT = (M.findings + " " + M.impression)
q = M.quotes.str.lower()
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
OLD = r"\b(previous|prior|earlier|regress\w*|resolv\w*|disappear\w*|decreas\w*)\b"
CARD = r"atrial|ventric|nasal|cardiac sept|interatrial|interventricular|paraseptal|para-septal|septal (wall|myocard)"


def sents(t):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", str(t)) if s.strip()]


def neg_before(s, m, win=6):
    """negation word within `win` words before the match, same clause (no comma/'and' break check kept simple)."""
    pre = s[:m.start()]
    pre = re.split(r"[,:]|\bbut\b|\bhowever\b|\balthough\b", pre)[-1]
    return bool(re.search(NEG, " ".join(pre.split()[-win:]), re.I))


def hits(t, kw, mode="strict", excl=None):
    """strict: keyword sentence without any negation word; loose: no negation in the 6 words before keyword (same clause)."""
    out = []
    for s in sents(t):
        m = re.search(kw, s, re.I)
        if not m or (excl and re.search(excl, s, re.I)):
            continue
        if mode == "strict" and re.search(NEG, s, re.I):
            continue
        if mode == "loose" and neg_before(s, m):
            continue
        out.append(s)
    return " || ".join(out)


def tab(rows, name):
    d = pd.DataFrame(rows); d.to_csv(T + name, index=False); print("\n##", name); print(d.to_string(index=False)); return d


S = {"train": M.split == "train", "dev": M.split == "dev", "合計": M.split.notna()}

# ================= Q1 status distribution
spec = q.str.contains(r"sept|interstiti|kerley|craz|reticul")
normal_sent = q.str.contains(r"aeration|ventilation|no mass|infiltrat|parenchym\w* (is|are|was|were) normal|lungs? (is|are|was|were) (normal|natural)|unremarkable|normal")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec],
                          ["absent_明確否認間隔／間質", "absent_整體肺正常句"], default=M.status)
rows = []
for k in ["present", "absent", "absent_明確否認間隔／間質", "absent_整體肺正常句", "unmentioned", "uncertain"]:
    r = {"狀態": k}
    for sn, sm in S.items():
        col = M.status if k in ("present", "absent", "unmentioned", "uncertain") else M.neg_type
        n = int(((col == k) & sm).sum()); r[sn + "_n"] = n; r[sn + "_%"] = round(100 * n / sm.sum(), 2)
    rows.append(r)
q1 = tab(rows, "q1_status.csv")
neg = M.y == 0
print("negatives:", int(neg.sum()), "absent share of negatives %.1f%%" % (100 * (M.status == "absent").sum() / neg.sum()),
      "normal-lung sentence share of negatives %.1f%% / of absent %.1f%%" % (
          100 * (M.neg_type == "absent_整體肺正常句").sum() / neg.sum(),
          100 * (M.neg_type == "absent_整體肺正常句").sum() / (M.status == "absent").sum()))
print("absent quotes recognised as normal-lung-type sentence: %d / %d" % (((M.status == "absent") & ~spec & normal_sent).sum(), ((M.status == "absent") & ~spec).sum()))
M[M.neg_type == "absent_明確否認間隔／間質"][["split", "quotes"]].to_csv(T + "q1_explicit_denial_quotes.csv")
print("unique reports / patients: pos", M[M.y == 1].text_id.nunique(), M[M.y == 1].patient_id.nunique(),
      "| all", M.text_id.nunique(), M.patient_id.nunique())
M[M.status == "uncertain"][["split", "quotes", "why"]].to_csv(T + "q1_uncertain_quotes.csv")

# ================= Q2 phrasing of positives
P = M.y == 1
CTXR = {
    "ggo": r"ground[- ]?glass|frosted glass|buzlu",
    "edema": r"(pulmonary|interstitial|alveolar|lung|parenchym\w*) (o)?edema|(o)?edema (in|of) (the )?(lung|pulmonary|interstiti)|congesti|\bstasis\b|fluid overload|heart failure|cardiac decompens|vascular redistribution|cephalization",
    "ild": r"honeycomb|interstitial lung disease|\bild\b|\buip\b|\bnsip\b|pulmonary fibrosis|interstitial fibrosis|fibrotic|reticul|traction bronchiect",
    "lymphang": r"lymphang",
    "covid": r"covid|coronavirus|corona virus|viral pneumon|\bsars\b|atypical pneumon|co-?rads",
    "pneumonia_any": r"pneumon|infect",
}
for k, r in CTXR.items():
    M["ctx_" + k] = TXT.map(lambda t, r=r: bool(hits(t, r, "loose")))
PH = {
    "crazy_paving（碎石路徑）": r"craz|crayz",
    "kerley": r"kerley",
    "nodular／beaded／irregular（結節狀／不規則）": r"nodular|beaded|irregular",
    "smooth／uniform／regular（平滑）": r"smooth|uniform|regular(?!ity)",
    "提及 intralobular": r"intralobul",
    "提及 interstitial": r"interstiti",
    "用 prominen（突顯）而非 thicken": None,
    "只提 interlobar／fissure、無 interlobular": None,
    "與 GGO 同句": r"ground[- ]?glass|frosted|buzlu",
    "與 consolidation 同句": r"consolid",
    "與 peribronch／bronchovascular 同句": r"peribronch|bronchovasc",
    "與 honeycomb／reticular／fibro 同句": r"honeycomb|reticul|fibro",
    "與 emphysema 同句": r"emphysem",
}
rows = []
for k, r in PH.items():
    if k.startswith("用 prominen"):
        m = q.str.contains(r"prominen") & ~q.str.contains(r"thick")
    elif k.startswith("只提 interlobar"):
        m = q.str.contains(r"interlobar|fissur") & ~q.str.contains(r"interlobul|craz|kerley|septal thick|septa thick")
    else:
        m = q.str.contains(r, regex=True)
    rows.append({"類別": "措辭（v6 引句）", "子型": k, "n": int((P & m).sum()), "%陽性": round(100 * (P & m).sum() / P.sum(), 1)})
    M["ph_" + str(len(rows))] = m
for k, lab in [("ggo", "報告中有 GGO（未否定）"), ("edema", "報告中有肺水腫／鬱血／心衰竭"), ("ild", "報告中有 ILD／纖維化／網狀／蜂巢"),
               ("lymphang", "報告中有淋巴管癌轉移字眼"), ("covid", "報告中有 COVID／病毒性／非典型肺炎"), ("pneumonia_any", "報告中有任何肺炎／感染字眼")]:
    n = int((P & M["ctx_" + k]).sum()); nn = int(((M.y == 0) & M["ctx_" + k]).sum())
    rows.append({"類別": "整份報告脈絡", "子型": lab, "n": n, "%陽性": round(100 * n / P.sum(), 1), "陰性中 n": nn, "%陰性": round(100 * nn / (M.y == 0).sum(), 2)})
# extent / laterality / location / severity
M["focal"] = q.str.contains(r"\b(focal|local|localized|localised|in places|places|occasional|area|areas|segment|patchy|few)\b")
M["diffuse"] = q.str.contains(r"diffuse|widespread|all (lobes|zones)|extensive|both lung|bilateral|each lung")
ext = np.where(M.focal & ~M.diffuse, "局部字眼", np.where(M.diffuse & ~M.focal, "瀰漫／雙側字眼", np.where(M.focal & M.diffuse, "兩者皆有", "無範圍字眼")))
M["extent"] = ext
for v in ["局部字眼", "瀰漫／雙側字眼", "兩者皆有", "無範圍字眼"]:
    n = int((P & (M.extent == v)).sum()); rows.append({"類別": "範圍（引句）", "子型": v, "n": n, "%陽性": round(100 * n / P.sum(), 1)})
for v, lab in [("bilateral", "雙側"), ("right", "只右側"), ("left", "只左側"), ("not_stated", "未寫側別")]:
    n = int((P & (M.side == v)).sum()); rows.append({"類別": "側別（v6 detail.side）", "子型": lab, "n": n, "%陽性": round(100 * n / P.sum(), 1)})
other_side = P & ~M.side.isin(["bilateral", "right", "left", "not_stated"])
if other_side.any():
    rows.append({"類別": "側別（v6 detail.side）", "子型": "其他:" + ",".join(M[other_side].side.unique()), "n": int(other_side.sum()), "%陽性": round(100 * other_side.sum() / P.sum(), 1)})
LOC = {"下葉／基底／後側": r"lower|basal|base|posterior|dependent", "上葉／肺尖": r"upper|apex|apical|apices",
       "中葉／舌葉": r"middle|lingul", "胸膜下／周邊": r"subpleural|peripher", "中央／支氣管血管周圍": r"central|peribronch|bronchovasc|perihilar|hilar"}
for k, r in LOC.items():
    n = int((P & q.str.contains(r)).sum()); rows.append({"類別": "位置（引句，可複選）", "子型": k, "n": n, "%陽性": round(100 * n / P.sum(), 1)})
MILD = r"\b(minimal|mild|mildly|slight|slightly|minor|few|tiny|subtle|focal|minimally|limited|small|sparse|occasional|faint|localized|localised|thin)\b"
SEV = r"\b(extensive|diffuse|diffusely|severe|marked|massive|widespread|prominent|significant|advanced|pronounced|moderate|moderately|widely|evident|increased)\b"
mi, se = q.str.contains(MILD), q.str.contains(SEV)
M["sev"] = np.where(mi & ~se, "輕度字眼", np.where(se & ~mi, "中重度字眼", np.where(mi & se, "兩者皆有", "無程度字眼")))
for v in ["輕度字眼", "中重度字眼", "兩者皆有", "無程度字眼"]:
    n = int((P & (M.sev == v)).sum()); rows.append({"類別": "程度（引句）", "子型": v, "n": n, "%陽性": round(100 * n / P.sum(), 1)})
q2 = tab(rows, "q2_positive_phrasing.csv")


# exclusive main group
def grp(i):
    s = q[i]
    if re.search(r"craz|crayz", s): return "碎石路徑"
    if "kerley" in s: return "Kerley 線"
    if re.search(r"nodular|beaded|irregular", s): return "結節狀／不規則間隔增厚"
    if re.search(r"interlobul|septa", s) and re.search(r"ground[- ]?glass|frosted|buzlu", s): return "間隔增厚＋同句 GGO"
    if re.search(r"interlobul|septa", s): return "單純間隔增厚／突顯"
    if re.search(r"interlobar|fissur", s): return "只提 interlobar／fissure（可疑）"
    if "interstiti" in s: return "只提間質（interstitial）"
    return "其他"


M["grp"] = None
M.loc[P, "grp"] = [grp(i) for i in M.index[P]]
g = M[P].groupby(["grp"]).size().rename("n").reset_index()
g["%陽性"] = (100 * g.n / P.sum()).round(1)
for sn in ["train", "dev"]:
    g[sn] = g.grp.map(M[P & S[sn]].grp.value_counts()).fillna(0).astype(int)
tab(g.sort_values("n", ascending=False), "q2_positive_group_exclusive.csv")
# samples of questionable positives
M[P & M.grp.isin(["只提 interlobar／fissure（可疑）", "只提間質（interstitial）", "其他"])][["split", "grp", "quotes"]].to_csv(T + "q2_questionable_positive_quotes.csv")
pos_old = P & TXT.map(lambda t: bool(hits(t, r"sept|craz|kerley", "loose"))) & ~TXT.map(lambda t: bool(re.search(r"sept|craz|kerley", " ".join(s for s in sents(t) if not re.search(OLD, s, re.I)), re.I)))
print("positives whose septal sentences all carry previous/regressed wording:", int(pos_old.sum()))
M["pos_hist_only"] = pos_old
M[pos_old][["split", "grp", "quotes"]].to_csv(T + "q2_positive_history_only.csv")

# ================= Q3 missed labels among negatives
KWS = (r"(?<!para)(?<!para-)septa(l)?\s*(thicken|prominen|thickness|line|increase)|thicken\w* (of|in) (the )?(interlobular |interlobar )?(septa|septum)|"
       r"interlobular|craz\w* pav|crayz|kerley|septal (and|or) \w+ thicken|interlobular septa")
FISS = r"interlobular fissure|fissure|interlobar"
KWS2 = r"(?<!para)(?<!para-)septa(l)?\s*(thicken|prominen|thickness|line|increase)|thicken\w* (of|in) (the )?(interlobular |interlobar )?(septa|septum)|craz\w* pav|crayz|kerley|interlobular (septa|septal|thicken)|interlobular-|(prominen|clarifica)\w* (in|of) (the )?(bilateral )?(interlobular )?septa"
KWS = KWS2
M["miss_strict"] = TXT.map(lambda t: hits(t, KWS, "strict", CARD + "|" + OLD))
M["miss_loose"] = TXT.map(lambda t: hits(t, KWS, "loose", CARD + "|" + OLD))
M["hist_only"] = (TXT.map(lambda t: hits(t, KWS, "loose", CARD)) != "") & (M.miss_loose == "")
M["fiss_only"] = TXT.str.contains(r"interlobular fissure", case=False) & (M.miss_loose == "")
M["kw_any"] = TXT.str.contains(KWS, case=False, regex=True)
N = M.y == 0
rows = []
for k in ["absent", "unmentioned"]:
    m = N & (M.status == k)
    rows.append({"狀態": k, "n": int(m.sum()), "報告含關鍵字（任何，含否定）": int((m & M.kw_any).sum()),
                 "loose 未否定命中": int((m & (M.miss_loose != "")).sum()), "strict 未否定命中": int((m & (M.miss_strict != "")).sum())})
m = N
rows.append({"狀態": "陰性合計", "n": int(m.sum()), "報告含關鍵字（任何，含否定）": int((m & M.kw_any).sum()),
             "loose 未否定命中": int((m & (M.miss_loose != "")).sum()), "strict 未否定命中": int((m & (M.miss_strict != "")).sum()),
             "只出現在過去／消退句": int((m & M.hist_only).sum())})
print("negatives where 'interlobular' only = fissure (not counted):", int((N & M.fiss_only).sum()))
M[N & M.hist_only][["split", "status", "quotes"]].assign(hist=TXT[N & M.hist_only].map(lambda t: hits(t, KWS, "loose", CARD))).to_csv(T + "q3_history_only_negatives.csv")
tab(rows, "q3_missed_counts.csv")
cand = M[N & (M.miss_loose != "")]
print("loose candidates unique reports:", cand.text_id.nunique(), "train/dev", cand.split.value_counts().to_dict())
cand[["split", "status", "miss_loose", "miss_strict", "quotes", "why"]].to_csv(T + "q3_missed_candidates_all.csv")
samp = cand.drop_duplicates("text_id").sample(min(30, cand.text_id.nunique()), random_state=0)
samp[["split", "status", "miss_loose", "quotes", "why"]].to_csv(T + "q3_missed_sample30.csv")
pd.set_option("display.max_colwidth", 400); pd.set_option("display.width", 400)
print(samp[["status", "miss_loose", "why"]].to_string())
# also: positives under the same regex (recall of regex vs v6 positives — sanity)
print("v6 positives with loose kw hit: %d / %d" % ((P & (M.miss_loose != "")).sum(), P.sum()))

# ================= Q4 v6 vs official
M["v6lab"] = np.select([M.y == 1, M.y == 0, M.status == "uncertain"], ["v6 陽性", "v6 陰性", "v6 uncertain"], "?")
ct = pd.crosstab([M.v6lab], M.y_official.map({1: "官方陽性", 0: "官方陰性"}), margins=True, margins_name="合計")
ct.to_csv(T + "q4_v6_vs_official_crosstab.csv"); print(ct)
for sn in ["train", "dev"]:
    print(sn); print(pd.crosstab(M[S[sn]].v6lab, M[S[sn]].y_official))
d = M[M.y.notna()]
tp = ((d.y == 1) & (d.y_official == 1)).sum(); fp = ((d.y == 1) & (d.y_official == 0)).sum(); fn = ((d.y == 0) & (d.y_official == 1)).sum()
po = (d.y == d.y_official).mean(); pe = d.y.mean() * d.y_official.mean() + (1 - d.y.mean()) * (1 - d.y_official.mean())
print("agreement %.4f kappa %.3f; v6+ off- %d ; v6- off+ %d; off+ total %d" % (po, (po - pe) / (1 - pe), fp, fn, (d.y_official == 1).sum()))
# breakdown v6+/off-
a = M[(M.y == 1) & (M.y_official == 0)]
b = M[(M.y == 1) & (M.y_official == 1)]
gb = pd.DataFrame({"v6+官方-": a.grp.value_counts(), "v6+官方+": b.grp.value_counts()}).fillna(0).astype(int)
gb["官方漏標率%"] = (100 * gb["v6+官方-"] / (gb["v6+官方-"] + gb["v6+官方+"])).round(1)
gb.index.name = "v6 陽性子型"; gb = gb.reset_index(); tab(gb, "q4_v6pos_official_by_group.csv")
# v6-/off+
c = M[(M.y == 0) & (M.y_official == 1)].copy()
c["有未否定間隔關鍵字"] = c.miss_loose != ""
c["報告有 interstitial／reticular（未否定）"] = (c.findings + " " + c.impression).map(lambda t: bool(hits(t, r"interstiti|reticul", "loose")))
c["報告有 GGO（未否定）"] = c.ctx_ggo
c["報告任何位置有 sept/craz/kerley 字"] = c.kw_any
rows = [{"子集": "v6 陰性／官方陽性", "n": len(c)}]
for k in ["absent", "unmentioned"]:
    rows.append({"子集": "其中 v6 status=" + k, "n": int((c.status == k).sum())})
for k in ["有未否定間隔關鍵字", "報告任何位置有 sept/craz/kerley 字", "報告有 interstitial／reticular（未否定）", "報告有 GGO（未否定）"]:
    rows.append({"子集": "其中 " + k, "n": int(c[k].sum())})
rows.append({"子集": "其中 以上皆無（報告無任何相關字）", "n": int((~c["報告任何位置有 sept/craz/kerley 字"] & ~c["報告有 interstitial／reticular（未否定）"] & ~c["報告有 GGO（未否定）"]).sum())})
u = M[(M.status == "uncertain")]
rows.append({"子集": "v6 uncertain 中官方陽性", "n": int((u.y_official == 1).sum())})
rows.append({"子集": "v6 uncertain 中官方陰性", "n": int((u.y_official == 0).sum())})
tab(rows, "q4_v6neg_officialpos_breakdown.csv")
c["kw_sent"] = (c.findings + " " + c.impression).map(lambda t: hits(t, r"sept|craz|kerley|interstiti|reticul|ground", "loose"))
c[["split", "status", "kw_sent", "quotes"]].to_csv(T + "q4_v6neg_officialpos_all.csv")
print(c.drop_duplicates("text_id").sample(min(15, len(c)), random_state=1)[["status", "kw_sent"]].to_string())
a[["split", "grp", "quotes"]].to_csv(T + "q4_v6pos_officialneg_all.csv")
print(a.drop_duplicates("text_id").sample(min(10, len(a)), random_state=1)[["grp", "quotes"]].to_string())

# ================= Q5 co-occurrence
rows = []
d = M[M.y.notna()]
for f in FINDINGS:
    if f == F:
        continue
    e = d[d["y_" + f].notna()]
    a_ = ((e.y == 1) & (e["y_" + f] == 1)).sum(); b_ = ((e.y == 1) & (e["y_" + f] == 0)).sum()
    c_ = ((e.y == 0) & (e["y_" + f] == 1)).sum(); d_ = ((e.y == 0) & (e["y_" + f] == 0)).sum()
    OR = ((a_ + .5) * (d_ + .5)) / ((b_ + .5) * (c_ + .5)); se = np.sqrt(1 / (a_ + .5) + 1 / (b_ + .5) + 1 / (c_ + .5) + 1 / (d_ + .5))
    rows.append({"疾病": ZH[f], "key": f, "陽性中盛行%": round(100 * a_ / (a_ + b_), 1), "陰性中盛行%": round(100 * c_ / (c_ + d_), 1),
                 "OR": round(OR, 2), "OR_95CI": f"{np.exp(np.log(OR) - 1.96 * se):.2f}–{np.exp(np.log(OR) + 1.96 * se):.2f}",
                 "雙陽性 n": int(a_), "小葉間隔增厚陽性時另一病 uncertain 而排除 n": int(((d.y == 1) & d["y_" + f].isna()).sum())})
q5 = tab(sorted(rows, key=lambda r: -r["OR"]), "q5_cooccurrence.csv")
Pm = M[P]
oth = Pm[["y_" + f for f in LUNG_OTHER]].fillna(0)
iso = (oth.sum(1) == 0)
print("isolated (no other lung finding of 10):", int(iso.sum()), "of", len(Pm))
OPQ = ["lung_opacity", "consolidation", "pulmonary_fibrotic_sequela", "mosaic_attenuation_pattern"]
iso2 = Pm[["y_" + f for f in OPQ]].fillna(0).sum(1) == 0
nlung = oth.sum(1)
rows = [{"定義": "孤立：其他 10 個肺部發現全為 0（uncertain 視為 0）", "n": int(iso.sum()), "%陽性": round(100 * iso.mean(), 1)},
        {"定義": "孤立（寬）：無肺浸潤／實質化／纖維化後遺症／馬賽克衰減", "n": int(iso2.sum()), "%陽性": round(100 * iso2.mean(), 1)},
        {"定義": "伴 1 個其他肺部發現", "n": int((nlung == 1).sum()), "%陽性": round(100 * (nlung == 1).mean(), 1)},
        {"定義": "伴 2 個", "n": int((nlung == 2).sum()), "%陽性": round(100 * (nlung == 2).mean(), 1)},
        {"定義": "伴 ≥3 個", "n": int((nlung >= 3).sum()), "%陽性": round(100 * (nlung >= 3).mean(), 1)}]
for sn in ["train", "dev"]:
    rows.append({"定義": f"孤立（嚴格）於 {sn}", "n": int((iso & (Pm.split == sn)).sum()), "%陽性": round(100 * iso[Pm.split == sn].mean(), 1)})
tab(rows, "q5_isolated.csv")
print(pd.crosstab(Pm.grp, iso))
Pm[iso][["split", "grp", "quotes"]].to_csv(T + "q5_isolated_positive_quotes.csv")

# ================= Q6 grey zone among negatives
GZ = {
    "瀰漫／融合／廣泛 GGO 或不透明": (r"ground[- ]?glass|frosted|opacit|consolidat|infiltrat", r"diffuse|widespread|confluen|extensive|coalesc|massive|in all (lobes|zones)|multilobar|all lobes"),
    "肺水腫／鬱血／心衰竭": (CTXR["edema"], None),
    "COVID／病毒性／非典型肺炎": (CTXR["covid"], None),
    "間質／網狀（未提間隔）": (r"interstiti|reticul(?!onodul)", None),
    "蜂巢／ILD／纖維化（非後遺症條索）": (r"honeycomb|interstitial lung disease|\bild\b|\buip\b|\bnsip\b|pulmonary fibrosis|interstitial fibrosis|traction bronchiect", None),
    "淋巴管癌轉移": (CTXR["lymphang"], None),
}


GZX = r"liver|hepat|mesenter|peritone|bone|vertebr|soft tissue|subcutan|sequela|breast|thyroid|kidney|renal|adrenal|spleen"


def gz(t, a, b):
    out = []
    for s in sents(t):
        if re.search(a, s, re.I) and (b is None or re.search(b, s, re.I)) and not re.search(OLD, s, re.I) \
                and not re.search(GZX, s, re.I):
            m = re.search(a, s, re.I)
            if not neg_before(s, m):
                out.append(s)
    return " || ".join(out)


for k, (a, b) in GZ.items():
    M["gz_" + k] = TXT.map(lambda t, a=a, b=b: gz(t, a, b))
gcols = ["gz_" + k for k in GZ]
M["gz_any"] = (M[gcols] != "").any(axis=1)
M["gz_core"] = (M[["gz_瀰漫／融合／廣泛 GGO 或不透明", "gz_肺水腫／鬱血／心衰竭", "gz_COVID／病毒性／非典型肺炎"]] != "").any(axis=1)
M["missed_kw"] = M.miss_loose != ""
rows = []
for k in GZ:
    m = N & (M["gz_" + k] != "")
    rows.append({"灰區類別（陰性中，未否定句）": k, "train": int((m & S["train"]).sum()), "dev": int((m & S["dev"]).sum()), "合計": int(m.sum()),
                 "%陰性": round(100 * m.sum() / N.sum(), 2), "陽性中同類 n（對照）": int((P & (M["gz_" + k] != "")).sum())})
for lab, m0 in [("核心灰區聯集（瀰漫不透明＋水腫＋COVID）", M.gz_core), ("全部灰區聯集（上列 6 類）", M.gz_any),
                ("全部灰區 ∪ Q3 漏標關鍵字（loose）", M.gz_any | M.missed_kw)]:
    m = N & m0
    rows.append({"灰區類別（陰性中，未否定句）": lab, "train": int((m & S["train"]).sum()), "dev": int((m & S["dev"]).sum()), "合計": int(m.sum()),
                 "%陰性": round(100 * m.sum() / N.sum(), 2), "陽性中同類 n（對照）": int((P & m0).sum())})
tab(rows, "q6_greyzone_counts.csv")
M[N & M.gz_any][["split", "status"] + gcols].to_csv(T + "q6_greyzone_negatives_all.csv")
for k in GZ:
    ex = M[N & (M["gz_" + k] != "")].drop_duplicates("text_id")
    print("--", k); print(ex.sample(min(4, len(ex)), random_state=2)["gz_" + k].to_string())

# candidate definitions
unc = M.status == "uncertain"
mk = M.missed_kw & N
weak = P & M.grp.isin(["只提 interlobar／fissure（可疑）", "只提間質（interstitial）", "其他"])
DEF = {
    "D0 現行：present=1；absent+unmentioned=0；uncertain 遮罩": (P, N),
    "D1 遮罩灰區（核心）：陰性去掉瀰漫不透明／水腫／COVID": (P, N & ~M.gz_core),
    "D2 遮罩灰區（全部 6 類）＋遮罩 Q3 漏標候選": (P, N & ~M.gz_any & ~mk),
    "D3 三分類：陽性／灰區（全部＋漏標候選＋uncertain）／乾淨陰性": (P, N & ~M.gz_any & ~mk),
    "D4 嚴格陽性：去掉只提 interlobar／interstitial 的弱陽性（遮罩），陰性同 D2": (P & ~weak, N & ~M.gz_any & ~mk),
    "D5 寬鬆陽性：present＋uncertain＋Q3 漏標候選=1，陰性同 D2": (P | unc | mk, N & ~M.gz_any & ~mk),
    "D6 只用明確陰性：陰性只取 absent（含整體正常句），unmentioned 遮罩": (P, N & (M.status == "absent")),
}
rows = []
for k, (pm, nm) in DEF.items():
    r = {"定義": k}
    for sn in ["train", "dev"]:
        p_, n_ = int((pm & S[sn]).sum()), int((nm & S[sn]).sum())
        r[sn + "_陽性"] = p_; r[sn + "_陰性"] = n_; r[sn + "_遮罩或灰區"] = int(S[sn].sum() - p_ - n_); r[sn + "_陽性率%"] = round(100 * p_ / (p_ + n_), 2)
    rows.append(r)
tab(rows, "q6_candidate_definitions.csv")
M.drop(columns=["findings", "impression"]).to_pickle(OUT + "/work/master_annot.pkl")
cols = ["split", "patient_id", "text_id", "status", "y", "y_official", "neg_type", "grp", "extent", "side", "sev", "missed_kw", "gz_core", "gz_any"]
M[cols].to_csv(T + "per_volume_labels_annot.csv")
