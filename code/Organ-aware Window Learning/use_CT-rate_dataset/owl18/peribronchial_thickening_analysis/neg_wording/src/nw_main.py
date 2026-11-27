"""neg_wording: 支氣管周圍增厚 — 為什麼同樣有肺部病變，有些報告寫了（present）有些沒寫（unmentioned）；
unmentioned 陰性中的隱含氣道描述；報告模板句。
train 為主（study level，text_id 去重），dev 只看方向。只讀 work/master.pkl（內含報告原文、標籤、metadata、OOF 分數）。
不讀影像、不用 GPU、不改標籤、不訓練模型（只有描述性 logistic / KMeans）。test_locked 從不開啟。"""
import re, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import FA, F, LUNG10, auroc

OUT = FA + "/neg_wording"; T = OUT + "/tables/"; WK = OUT + "/work/"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 120)

M = pd.read_pickle(FA + "/work/master.pkl")
M = M[M.status.isin(["present", "absent", "unmentioned"]) & M.split.isin(["train", "dev"])].copy()
M = M.sort_index().drop_duplicates("text_id")          # study level: one row per report
M["y"] = (M.status == "present").astype(int)
KER = ["YA", "Br40f", "Bl56f", "EA", "A", "B", "Bl57d"]
M["kcat"] = M.kernel.where(M.kernel.isin(KER), "其他")
M["age"] = M.age.astype(float)
print("rows", M.groupby("split").status.value_counts().unstack(), flush=True)

NEGX = re.compile(r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural|open|patent|preserved|clear)\b", re.I)
PBTX = re.compile(r"peribronch|bronch\w*\s+wall|cuffing|wall thick\w*[^.;]{0,30}bronch", re.I)


def sents(t):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+", str(t)) if len(s.strip()) > 2]


def norm_s(s):
    s = s.lower(); s = re.sub(r"\d+(?:[.,]\d+)?", "#", s); s = re.sub(r"[^a-z# ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def clauses(s):
    return [c for c in re.split(r",|;|:|\bbut\b|\bhowever\b|\bwhile\b|\bwhereas\b", s.lower()) if c.strip()]


M["SF"] = M.findings.map(sents); M["SI"] = M.impression.map(sents)
QU = M.quotes.fillna("").map(lambda q: [x.strip().lower()[:40] for x in q.split(" || ") if len(x.strip()) > 10])


def is_pbt(s, qs):
    sl = s.lower()
    return bool(PBTX.search(s)) or any(q in sl for q in qs)


M["SF_x"] = [[s for s in sf if not is_pbt(s, q)] for sf, q in zip(M.SF, QU)]     # findings without PBT-type sentences
tr_mask = M.split == "train"

# ================= templates (train findings, document frequency) =================
NF = [list(dict.fromkeys(norm_s(s) for s in sf)) for sf in M.SF_x]
M["NF"] = NF
from collections import Counter
dfc = Counter()
for nf in M.loc[tr_mask, "NF"]:
    dfc.update(set(n for n in nf if len(n) >= 12))
NTR = int(tr_mask.sum())
TMPL = {s: c for s, c in dfc.items() if c >= 0.005 * NTR}
print("template sentences (df>=0.5%)", len(TMPL), flush=True)
M["n_sent"] = M.SF_x.map(len)
M["tmpl_share"] = M.NF.map(lambda nf: np.mean([n in TMPL for n in nf]) if nf else np.nan)
CLX = r",|;|:|\band\b|\bbut\b|\bhowever\b|\bwhile\b|\bwhereas\b"


def strip_pbt_clauses(t):
    """remove only the clauses that describe PBT (keeps co-described comorbidity text, symmetric for pos/neg)"""
    return " ".join(c for c in re.split(CLX, str(t)) if not PBTX.search(c))


M["len_excl"] = M.findings.map(lambda t: len(strip_pbt_clauses(t)))
M["len_imp"] = M.impression.str.len()

TXT_F = M.findings.fillna("")          # template / ordering features on the full findings text
M["T_central"] = TXT_F.str.contains(r"trache\w*[^.;]{0,80}bronch[^.;]{0,60}\b(?:open|patent|natural|normal)\b", case=False, regex=True)
M["T_occl"] = TXT_F.str.contains(r"no occlusive pathology", case=False)
M["T_lungwin"] = TXT_F.str.contains(r"lung parenchyma window|parenchymal window|lung window", case=False)
M["T_noncon"] = TXT_F.str.contains(r"unenhanced|contrast material is not given|non.?contrast|without contrast|evaluated as suboptimal", case=False)


def first_pos(t, pat):
    m = re.search(pat, t, re.I)
    return m.start() if m else 10 ** 6


M["lung_first"] = [first_pos(t, r"lung|parenchym") < first_pos(t, r"mediastin|heart|cardi|aort") for t in TXT_F]
AIR_PAR = re.compile(r"bronch|airway", re.I)
M["airway_parench"] = M.SF_x.map(lambda ss: any(AIR_PAR.search(s) and not re.search(r"trache|main bronch", s, re.I) for s in ss))

# ================= comorbidity groups =================
GRP = {
    "肺氣腫": M.y_emphysema == 1,
    "支氣管擴張": M.y_bronchiectasis == 1,
    "樹芽／細支氣管炎": M.c_tib_any | M.c_bronchitis_any,
    "馬賽克衰減": M.y_mosaic_attenuation_pattern == 1,
    "小葉間隔增厚": M.y_interlobular_septal_thickening == 1,
    "肺浸潤／毛玻璃": M.y_lung_opacity == 1,
    "實質化": M.y_consolidation == 1,
    "肺塌陷": M.y_atelectasis == 1,
}
OWN = {"肺氣腫": "emphysema", "支氣管擴張": "bronchiectasis", "馬賽克衰減": "mosaic_attenuation_pattern",
       "小葉間隔增厚": "interlobular_septal_thickening", "肺浸潤／毛玻璃": "lung_opacity", "實質化": "consolidation", "肺塌陷": "atelectasis"}
GKW = {"肺氣腫": r"emphysem", "支氣管擴張": r"bronchiecta", "樹芽／細支氣管炎": r"tree.in.bud|budd|\bbud\b|centri.?acinar|centrilobular|bronchiolit|small airway|bronchitis",
       "馬賽克衰減": r"mosaic", "小葉間隔增厚": r"septa", "肺浸潤／毛玻璃": r"ground.glass|frosted|opacit|infiltrat|densit",
       "實質化": r"consolidat", "肺塌陷": r"atelecta"}
MILD = r"\b(minimal|mild|mildly|slight|slightly|minor|few|tiny|subtle|focal|minimally|limited|faint|small|millimetric|linear|subsegmental|band)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|severe|marked|markedly|significant|prominent|advanced|widespread|evident|obvious|large|massive|confluent|multiple|numerous|common|widespread)\b"
EXT = r"\b(both lungs|bilateral|bilaterally|both|diffuse|diffusely|widespread|throughout|all lobes|generali[sz]ed)\b"
LUNG_OTHER = [f for f in LUNG10 if f != F]
ALLTXT = (M.findings + " " + M.impression)


def comorbid_clauses(txt, kw):
    out = []
    for s in sents(txt):
        for c in re.split(CLX, s.lower()):
            if PBTX.search(c):                   # drop only the PBT clause itself (symmetry pos/neg)
                continue
            if re.search(kw, c, re.I) and not NEGX.search(c):
                out.append(c)
    return " | ".join(out)


def group_features(g):
    sub = M[GRP[g]] if g in GRP else M
    own = OWN.get(g)
    kw = GKW.get(g, r"emphysem|bronchiecta|mosaic|septa|ground.glass|opacit|infiltrat|consolidat|atelecta|tree.in.bud|centri.?acinar")
    cc = ALLTXT[sub.index].map(lambda t: comorbid_clauses(t, kw))
    f = pd.DataFrame(index=sub.index)
    f["sev_mild"] = cc.str.contains(MILD, regex=True, case=False) & ~cc.str.contains(SEVERE, regex=True, case=False)
    f["sev_severe"] = cc.str.contains(SEVERE, regex=True, case=False)
    f["extent"] = cc.str.contains(EXT, regex=True, case=False)
    oth = [x for x in LUNG_OTHER if x != own]
    f["n_other_lung"] = sub[["y_" + x for x in oth]].fillna(0).sum(1)
    return sub, f


# ================= logistic helper (Newton, tiny ridge, Wald CI) =================
def logit_fit(X, y, l2=1e-2):
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)]); y = np.asarray(y, float)
    b = np.zeros(X.shape[1]); R = np.eye(X.shape[1]) * l2; R[0, 0] = 0
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + R
        g = X.T @ (y - p) - R @ b
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max() < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b[1:], se[1:]


def or_table(Xdf, y, label):
    Xdf = Xdf.astype(float)
    b, se = logit_fit(Xdf.values, y)
    z = b / se
    return pd.DataFrame({"model": label, "term": Xdf.columns, "OR": np.exp(b), "lo": np.exp(b - 1.96 * se),
                         "hi": np.exp(b + 1.96 * se), "p": 2 * norm.sf(np.abs(z))})


def cv_auc(Xdf, y, groups, k=5):
    Xv = Xdf.astype(float).values; Xv = (Xv - Xv.mean(0)) / (Xv.std(0) + 1e-9)
    y = np.asarray(y); oof = np.zeros(len(y))
    for a, b in GroupKFold(k).split(Xv, y, groups):
        if len(np.unique(y[a])) < 2:
            return np.nan
        oof[b] = LogisticRegression(C=1.0, max_iter=3000).fit(Xv[a], y[a]).predict_proba(Xv[b])[:, 1]
    return roc_auc_score(y, oof)


def kdum(s, ref="YA"):
    d = pd.get_dummies(s, prefix="k").astype(float)
    return d.drop(columns=["k_" + ref]) if "k_" + ref in d else d


# ================= Q1: within each comorbid group, written vs not written =================
tr = M[tr_mask]
groups_all = list(GRP) + ["全部"]
rows, orrows, aucrows, krows = [], [], [], []
for g in groups_all:
    sub, f = group_features(g)
    sub = sub[sub.split == "train"]; f = f.loc[sub.index]
    pos = sub.status == "present"; un = sub.status == "unmentioned"; ab = sub.status == "absent"
    D = pd.concat([sub, f], axis=1)
    def mrow(name, fn):
        a, b = fn(D[pos]), fn(D[un])
        rows.append(dict(group=g, metric=name, 有寫_present=a, 沒寫_unmentioned=b, diff=a - b))
    rows.append(dict(group=g, metric="n", 有寫_present=int(pos.sum()), 沒寫_unmentioned=int(un.sum()), diff=np.nan))
    rows.append(dict(group=g, metric="n_absent(整體正常句)", 有寫_present=np.nan, 沒寫_unmentioned=int(ab.sum()), diff=np.nan))
    mrow("寫出率 present/(present+unmentioned)", lambda d: np.nan)
    rows[-1].update(有寫_present=pos.sum() / (pos.sum() + un.sum()), 沒寫_unmentioned=np.nan, diff=np.nan)
    for k in KER + ["其他"]:
        mrow(f"%kernel={k}", lambda d, k=k: (d.kcat == k).mean())
    mrow("%Philips iCT 256", lambda d: (d.model == "iCT 256").mean())
    mrow("%SOMATOM go.All", lambda d: (d.model == "SOMATOM go.All").mean())
    mrow("年齡 mean", lambda d: d.age.mean())
    mrow("報告長度(字元, 去增厚句) median", lambda d: d.len_excl.median())
    mrow("findings 句數 median", lambda d: d.n_sent.median())
    mrow("impression 長度 median", lambda d: d.len_imp.median())
    mrow("模板句占比 mean", lambda d: d.tmpl_share.mean())
    mrow("%中央氣道模板句(trachea+main bronchi open)", lambda d: d.T_central.mean())
    mrow("%'no occlusive pathology'句", lambda d: d.T_occl.mean())
    mrow("%'lung parenchyma window'句", lambda d: d.T_lungwin.mean())
    mrow("%肺先於縱膈描述", lambda d: d.lung_first.mean())
    mrow("%非增厚句中另提支氣管/氣道", lambda d: d.airway_parench.mean())
    mrow("%共病輕度字眼", lambda d: d.sev_mild.mean())
    mrow("%共病重度/廣泛字眼", lambda d: d.sev_severe.mean())
    mrow("%雙側/瀰漫字眼", lambda d: d.extent.mean())
    mrow("其他肺病數 mean", lambda d: d.n_other_lung.mean())
    mrow("模型分數 s mean", lambda d: d.s.mean())
    # kernel-specific written rate within group
    for k in KER + ["其他"]:
        kk = D.kcat == k
        n = int((kk & (pos | un)).sum())
        krows.append(dict(group=g, kernel=k, n=n, n_present=int((kk & pos).sum()),
                          寫出率=(kk & pos).sum() / n if n else np.nan))
    # logistic present vs unmentioned
    E = D[pos | un].copy()
    yy = (E.status == "present").astype(int).values
    if yy.sum() < 15:
        continue
    X = pd.concat([kdum(E.kcat), pd.DataFrame({
        "age_per10y": (E.age.fillna(E.age.median()) - 60) / 10,
        "log_len_z": (np.log1p(E.len_excl) - np.log1p(E.len_excl).mean()) / np.log1p(E.len_excl).std(),
        "tmpl_share_z": (E.tmpl_share.fillna(E.tmpl_share.mean()) - E.tmpl_share.mean()) / E.tmpl_share.std(),
        "T_central": E.T_central, "T_occl": E.T_occl, "T_lungwin": E.T_lungwin, "lung_first": E.lung_first,
        "n_other_lung": E.n_other_lung,
        "sev_mild": E.sev_mild, "sev_severe": E.sev_severe, "extent": E.extent}, index=E.index)], axis=1)
    X = X.loc[:, X.astype(float).std() > 0]
    X = X.loc[:, [c for c in X if not (c.startswith("k_") and X[c].sum() < 10)]]
    t = or_table(X, yy, "full"); t.insert(0, "group", g); orrows.append(t)
    blocks = {"kernel": [c for c in X if c.startswith("k_")],
              "style": ["log_len_z", "tmpl_share_z", "T_central", "T_occl", "T_lungwin", "lung_first"],
              "clinical": ["age_per10y", "n_other_lung", "sev_mild", "sev_severe", "extent"]}
    blocks = {k: [c for c in v if c in X] for k, v in blocks.items()}
    a = dict(group=g, n=len(E), n_pos=int(yy.sum()))
    for k, cols in blocks.items():
        a["AUC_" + k] = cv_auc(X[cols], yy, E.patient_id.values)
    a["AUC_kernel+style"] = cv_auc(X[blocks["kernel"] + blocks["style"]], yy, E.patient_id.values)
    a["AUC_all"] = cv_auc(X, yy, E.patient_id.values)
    a["AUC_model_s"] = auroc(yy, E.s.values)
    aucrows.append(a)
    print(g, a, flush=True)

q1 = pd.DataFrame(rows); q1.to_csv(T + "q1_written_vs_not_by_group.csv", index=False)
q1k = pd.DataFrame(krows); q1k.to_csv(T + "q1_written_rate_by_kernel_in_group.csv", index=False)
q1o = pd.concat(orrows); q1o.to_csv(T + "q1_logistic_or_by_group.csv", index=False)
q1a = pd.DataFrame(aucrows); q1a.to_csv(T + "q1_block_cv_auc.csv", index=False)
print(q1k.pivot(index="group", columns="kernel", values="寫出率").round(3))
print(q1k.pivot(index="group", columns="kernel", values="n"))
print(q1a.round(3))
print(q1o[q1o.p < 0.01].round(3).to_string())

# ================= Q2: airway sentences in unmentioned negatives =================
AIRX = re.compile(r"bronch|airway|(?<!para)(?<!para-)trache", re.I)
OPAC = r"opacit|ground.glass|frosted|infiltrat|consolid|densit|nodul|reticul|septal|interstiti|fibro|atelecta"
NEGH = re.compile(r"\b(no|not|nor|neither|negative|absent|free of|normal|natural|unremarkable|open|patent|clear)\b|without (?:any |significant |evidence|patholog|thicken)", re.I)
THICK = re.compile(r"bronch(?!iecta|ogram)\w*\s+(?:\w+\s+){0,3}(?:thicken|thickness|thick|wall irregular)|(?:thicken\w*|thickness|thick)\s+(?:\w+\s+){0,4}bronch(?!iecta|ogram)", re.I)
BRONCHITIS = re.compile(r"bronchitis|bronchiolitis|reactive airway|bronchial (?:inflam|disease|pathology)|airway inflam", re.I)
SAD = re.compile(r"airway (?:disease|obstruct|patholog)|small airway", re.I)
PROM = re.compile(r"(?:prominen|accentuat|coars|increas|marked|evident)\w*\s+(?:\w+\s+){0,4}(?:bronch(?!iecta)|bronchovascular)"
                  r"|(?:bronchovascular|bronchial|bronchi|bronchus)\s+(?:\w+\s+){0,4}(?:prominen|accentuat|coars|increas|evident)", re.I)
AMBIG = re.compile(r"peribronch|bronchovascular|bronchocentric|along the bronch|around the bronch", re.I)
EXCL_HINT = r"lymph|arter|dilat|ectas|ectat|bronchiecta|calcif|osteochondro|mass|tumou?r|lesion|esophag|septa|pleura|interlobular|aort"


def classify_sentence(s):
    sl = s.lower()
    if not AIRX.search(sl):
        return None
    cl = [c for c in clauses(sl) if AIRX.search(c)] or [sl]
    for c in cl:                                         # 1. wall thickening / irregularity words (non-negated)
        if THICK.search(c) and not re.search(EXCL_HINT, c) and not NEGH.search(c):
            return "可能增厚_壁增厚/不規則字眼"
    if SAD.search(sl) and re.search(r"small vessel|mosaic|air trapping", sl):
        return "模糊_小氣道疾病(馬賽克鑑別用語)"
    for c in cl:
        if BRONCHITIS.search(c) and not NEGH.search(c):
            return "可能增厚_支氣管炎/細支氣管炎"
    for c in cl:
        if PROM.search(c) and not re.search(OPAC + "|" + EXCL_HINT, c) and not NEGH.search(c):
            return "可能增厚_支氣管/血管紋路明顯"
    if SAD.search(sl) and not NEGH.search(sl):
        return "模糊_小氣道疾病(馬賽克鑑別用語)"
    if AMBIG.search(sl) and re.search(OPAC, sl) and not re.search(r"lymph|mass", sl):
        return "模糊_支氣管周圍分布浸潤"
    if re.search(r"trache", sl) and re.search(r"bronch", sl) and re.search(r"\b(open|patent|natural|normal|clear)\b|no (?:occlusive|obstruct)|no patholog", sl):
        return "正常_中央氣道模板句"
    for c in cl:
        if re.search(r"bronch(?!iecta)|airway|bronchovascular|bronchiol", c) and not re.search(r"bronchiecta|bronchogram|" + OPAC, c) and \
                re.search(r"\b(open|patent|clear|normal|natural|unremarkable)\b|\bno\b[^.]{0,40}(?:thicken|patholog|lesion|obstruct)", c):
            return "正常_周邊支氣管/氣道正常"
    if re.search(r"bronchiecta|ectas|ectatic", sl):
        return "無關_支氣管擴張"
    if re.search(r"bronchogram", sl):
        return "無關_空氣支氣管徵"
    if re.search(r"mucus|mucoid|secretion|plug", sl):
        return "無關_黏液/分泌物"
    if re.search(r"calcif|osteochondro", sl):
        return "無關_氣道壁鈣化(TO)"
    if re.search(r"lymph", sl):
        return "無關_淋巴結位置參照"
    if re.search(r"mass|tumou?r|lesion|nodul|narrow|obstruct", sl):
        return "無關_腫塊/結節/狹窄"
    if re.search(r"trache", sl) and not re.search(r"bronch", sl):
        return "無關_氣管其他(管路/偏移/口徑)"
    return "無關_其他(位置參照等)"


def ROLL(c):
    if not isinstance(c, str):
        return "無氣道句"
    if c == "正常_中央氣道模板句":
        return "僅中央氣道模板"
    if c.startswith("正常"):
        return "隱含正常(周邊)"
    return c.split("_")[0]


PRI = ["可能增厚_壁增厚/不規則字眼", "可能增厚_支氣管炎/細支氣管炎", "可能增厚_支氣管/血管紋路明顯", "模糊_小氣道疾病(馬賽克鑑別用語)",
       "模糊_支氣管周圍分布浸潤", "正常_周邊支氣管/氣道正常", "無關_支氣管擴張", "無關_空氣支氣管徵", "無關_黏液/分泌物",
       "無關_氣道壁鈣化(TO)", "無關_腫塊/結節/狹窄", "無關_氣管其他(管路/偏移/口徑)", "無關_其他(位置參照等)", "無關_淋巴結位置參照",
       "正常_中央氣道模板句"]
sent_rows = []
for v, r in M[M.status.isin(["unmentioned", "absent"])].iterrows():
    for src, ss in (("findings", r.SF), ("impression", r.SI)):
        for s in ss:
            c = classify_sentence(s)
            if c:
                sent_rows.append(dict(volume=v, split=r.split, status=r.status, src=src, cls=c, sentence=s))
SR = pd.DataFrame(sent_rows)
SR.to_csv(WK + "airway_sentences_classified.csv", index=False)
casecls = SR.groupby("volume").cls.apply(lambda x: min(x, key=PRI.index))
M["air_cls"] = casecls.reindex(M.index)
M["air_roll"] = M.air_cls.map(ROLL)
M.loc[M.status == "present", ["air_cls", "air_roll"]] = np.nan

# thresholds on train OOF (all labeled studies)
fpr_y = tr.y.values; s_tr = tr.s.values
from sklearn.metrics import roc_curve
fp, tp, th = roc_curve(fpr_y, s_tr); thr_y = th[np.argmax(tp - fp)]
thr_med = np.median(s_tr[fpr_y == 1])
print("Youden thr", thr_y, "pos median", thr_med, flush=True)


def score_stats(d, posd):
    return dict(n=len(d), s_mean=d.s.mean(), s_median=d.s.median(), 誤判率_youden=(d.s >= thr_y).mean(),
                誤判率_陽性中位數=(d.s >= thr_med).mean(),
                AUC_present_vs_this=auroc(np.r_[np.ones(len(posd)), np.zeros(len(d))], np.r_[posd.s.values, d.s.values]) if len(d) else np.nan)


q2 = []
for sp in ["train", "dev"]:
    D = M[M.split == sp]; posd = D[D.status == "present"]
    un = D[D.status == "unmentioned"]
    for level, col in (("roll", "air_roll"), ("fine", "air_cls")):
        for c, d in un.groupby(col):
            st = score_stats(d, posd); st.update(split=sp, level=level, cls=c, pct_of_unmentioned=len(d) / len(un)); q2.append(st)
    q2.append(dict(split=sp, level="ref", cls="present(陽性)", **score_stats(posd, posd)))
    q2.append(dict(split=sp, level="ref", cls="unmentioned 全部", **score_stats(un, posd), pct_of_unmentioned=1.0))
    q2.append(dict(split=sp, level="ref", cls="absent(整體正常句)", **score_stats(D[D.status == "absent"], posd)))
q2 = pd.DataFrame(q2)[["split", "level", "cls", "n", "pct_of_unmentioned", "s_mean", "s_median", "誤判率_youden", "誤判率_陽性中位數", "AUC_present_vs_this"]]
q2.to_csv(T + "q2_airway_implicit_class_stats.csv", index=False)
print(q2.round(3).to_string(), flush=True)

# sentence-level counts
q2s = SR[SR.split == "train"].groupby(["status", "cls"]).agg(n_sent=("sentence", "size"), n_case=("volume", "nunique")).reset_index()
q2s.to_csv(T + "q2_airway_sentence_counts.csv", index=False)

# within comorbid groups (train unmentioned)
q2g = []
for g in groups_all:
    sub = M[(GRP[g] if g in GRP else True) & (M.split == "train")]
    un = sub[sub.status == "unmentioned"]; posd = sub[sub.status == "present"]
    for c in ["可能增厚", "模糊", "隱含正常(周邊)", "無關", "僅中央氣道模板", "無氣道句"]:
        d = un[un.air_roll == c]
        q2g.append(dict(group=g, cls=c, n=len(d), pct=len(d) / max(len(un), 1), s_mean=d.s.mean(),
                        誤判率_youden=(d.s >= thr_y).mean() if len(d) else np.nan,
                        present_n=len(posd), present_s_mean=posd.s.mean(), present_hit_youden=(posd.s >= thr_y).mean()))
q2g = pd.DataFrame(q2g); q2g.to_csv(T + "q2_airway_class_by_group.csv", index=False)
print(q2g.pivot(index="group", columns="cls", values="pct").round(3))
print(q2g.pivot(index="group", columns="cls", values="誤判率_youden").round(3))

# examples (10 per class, train unmentioned)
ex = []
U = SR[(SR.split == "train") & (SR.status == "unmentioned")].merge(M[["s"]], left_on="volume", right_index=True)
for c in PRI:
    d = U[U.cls == c]
    ex.append(d.sample(min(10, len(d)), random_state=0).assign(n_total_sent=len(d)))
ex = pd.concat(ex)[["cls", "volume", "s", "src", "sentence", "n_total_sent"]]
ex.to_csv(T + "q2_airway_examples.csv", index=False)
for c, d in ex.groupby("cls", sort=False):
    print("###", c, "n_sent", d.n_total_sent.iloc[0])
    for _, r in d.iterrows():
        print(f"  [{r.volume} s={r.s:.2f}] {r.sentence[:220]}")

# ================= Q3: templates =================
top = sorted(TMPL.items(), key=lambda x: -x[1])[:60]
HAS = pd.DataFrame({s: M.NF.map(lambda nf, s=s: s in nf) for s, _ in top}, index=M.index)
M["lung_abn"] = M[["y_" + x for x in LUNG_OTHER]].fillna(0).sum(1) > 0
M["n_other_lung"] = M[["y_" + x for x in LUNG_OTHER]].fillna(0).sum(1)
tr = M[tr_mask]; Htr = HAS[tr_mask]
base = pd.concat([kdum(tr.kcat), pd.DataFrame({"age_per10y": (tr.age.fillna(tr.age.median()) - 60) / 10,
                                               "n_other_lung": tr.n_other_lung}, index=tr.index)], axis=1)
q3 = []
for i, (s, c) in enumerate(top):
    h = Htr[s]
    la = tr.lung_abn
    t = or_table(pd.concat([base, h.rename("has")], axis=1), tr.y.values, "adj")
    o = t[t.term == "has"].iloc[0]
    kd = tr[h].kcat.value_counts(normalize=True)
    q3.append(dict(rank=i + 1, sentence=s, df=c, df_pct=c / NTR, 主要kernel=", ".join(f"{k}:{v:.0%}" for k, v in kd.head(3).items()),
                   陽性率_有=tr[h].y.mean(), 陽性率_無=tr[~h].y.mean(),
                   肺異常者陽性率_有=tr[h & la].y.mean(), 肺異常者陽性率_無=tr[~h & la].y.mean(),
                   adjOR=o.OR, lo=o.lo, hi=o.hi, p=o.p))
q3 = pd.DataFrame(q3); q3.to_csv(T + "q3_template_sentences.csv", index=False)
print(q3.drop(columns=["sentence"]).round(3).to_string())
for _, r in q3.head(60).iterrows():
    print(r["rank"], r.sentence[:150])

pq = tr[tr.status == "present"].quotes.fillna("").map(lambda q: norm_s(q.split(" || ")[0])[:80])
pqt = tr[tr.status == "present"].assign(phr=pq).groupby("phr").agg(n=("y", "size"),
        kernels=("kcat", lambda x: ", ".join(f"{k}:{v:.0%}" for k, v in x.value_counts(normalize=True).head(3).items()))).sort_values("n", ascending=False).head(25)
pqt.to_csv(T + "q3_pbt_phrasing_top.csv"); print(pqt.to_string())

# kernel share of key template features
q3k = tr.groupby("kcat").agg(n=("y", "size"), 陽性率=("y", "mean"), 肺異常比例=("lung_abn", "mean"),
                             肺異常者陽性率=("y", lambda x: tr.loc[x.index][tr.loc[x.index].lung_abn].y.mean()),
                             中央氣道模板=("T_central", "mean"), no_occlusive=("T_occl", "mean"), lung_window=("T_lungwin", "mean"),
                             肺先於縱膈=("lung_first", "mean"), 模板句占比=("tmpl_share", "mean"), 長度中位=("len_excl", "median"),
                             model=("model", lambda x: x.value_counts().index[0]))
q3k.to_csv(T + "q3_kernel_style_profile.csv"); print(q3k.round(3).to_string())

# template families (KMeans on presence of df>=1% template sentences)
fam_cols = [s for s, c in TMPL.items() if c >= 0.01 * NTR]
Hf = pd.DataFrame({s: M.NF.map(lambda nf, s=s: s in nf) for s in fam_cols}, index=M.index).astype(float)
print("family features", len(fam_cols), flush=True)
km = KMeans(n_clusters=8, n_init=10, random_state=0).fit(Hf[tr_mask].values)
M["family"] = ["F" + str(x) for x in km.predict(Hf.values)]
tr = M[tr_mask]
fr = []
for fam, d in tr.groupby("family"):
    lift = (Hf.loc[d.index].mean() - Hf[tr_mask].mean()).sort_values(ascending=False)
    fr.append(dict(family=fam, n=len(d), 陽性率=d.y.mean(), 肺異常比例=d.lung_abn.mean(), 肺異常者陽性率=d[d.lung_abn].y.mean(),
                   unmentioned率=(d.status == "unmentioned").mean(), absent率=(d.status == "absent").mean(),
                   kernel組成=", ".join(f"{k}:{v:.0%}" for k, v in d.kcat.value_counts(normalize=True).head(4).items()),
                   中央氣道模板=d.T_central.mean(), 長度中位=d.len_excl.median(),
                   特徵句1=lift.index[0][:90], 特徵句2=lift.index[1][:90], 特徵句3=lift.index[2][:90]))
fr = pd.DataFrame(fr); fr.to_csv(T + "q3_template_families.csv", index=False); print(fr.round(3).to_string())
ct = pd.crosstab(tr.family, tr.kcat); ct.to_csv(T + "q3_family_x_kernel.csv"); print(ct)
ctr = pd.crosstab(tr.family, tr.kcat, values=tr.y, aggfunc="mean").round(3)
ctr.to_csv(T + "q3_family_x_kernel_posrate.csv"); print(ctr)

# kernel effect attenuation by template family (all labeled train studies: y = present)
lungX = pd.DataFrame({("L_" + x): tr["y_" + x].fillna(0) for x in LUNG_OTHER}, index=tr.index)
lungX["L_tib_bronchitis"] = (tr.c_tib_any | tr.c_bronchitis_any).astype(float)
agex = ((tr.age.fillna(tr.age.median()) - 60) / 10).rename("age_per10y")
big = fr.sort_values("n", ascending=False).family.iloc[0]
famd = pd.get_dummies(tr.family, prefix="fam").astype(float).drop(columns=["fam_" + big])
specs = {"A_kernel+lung+age": [kdum(tr.kcat), lungX, agex], "B_kernel+family+lung+age": [kdum(tr.kcat), famd, lungX, agex],
         "C_family+lung+age": [famd, lungX, agex]}
att = []
for name, parts in specs.items():
    X = pd.concat(parts, axis=1)
    t = or_table(X, tr.y.values, name); att.append(t)
att = pd.concat(att); att.to_csv(T + "q3_kernel_vs_family_logistic.csv", index=False)
print(att[att.term.str.startswith(("k_", "fam_"))].round(3).to_string())
cvr = {}
for name, parts in {"lung+age": [lungX, agex], "+kernel": [kdum(tr.kcat), lungX, agex], "+family": [famd, lungX, agex],
                    "+kernel+family": [kdum(tr.kcat), famd, lungX, agex],
                    "+kernel+family+style": [kdum(tr.kcat), famd, lungX, agex,
                                             tr[["T_central", "T_occl", "T_lungwin", "lung_first", "tmpl_share"]].fillna(0),
                                             np.log1p(tr.len_excl).rename("loglen")]}.items():
    cvr[name] = cv_auc(pd.concat(parts, axis=1), tr.y.values, tr.patient_id.values)
cvr = pd.Series(cvr, name="CV_AUC")
# standardized reporting ratio: observed / expected from lung findings + age only (in-sample logistic)
XL = pd.concat([lungX, agex], axis=1).astype(float)
bL, _ = logit_fit(XL.values, tr.y.values)
b0 = np.log(tr.y.mean() / (1 - tr.y.mean()))
# refit with intercept to get predictions
Xi = np.column_stack([np.ones(len(XL)), XL.values]); bb = np.zeros(Xi.shape[1])
for _ in range(50):
    pp = 1 / (1 + np.exp(-Xi @ bb)); H = Xi.T @ (Xi * (pp * (1 - pp))[:, None]) + 1e-2 * np.eye(Xi.shape[1]); bb += np.linalg.solve(H, Xi.T @ (tr.y.values - pp))
tr = tr.assign(expct=1 / (1 + np.exp(-Xi @ bb)))
srr = []
for col in ["kcat", "family", "model"]:
    for k, d in tr.groupby(col):
        un = d[d.status == "unmentioned"]; ps = d[d.status == "present"]
        srr.append(dict(by=col, level=k, n=len(d), observed=int(d.y.sum()), expected=d.expct.sum(), SRR=d.y.sum() / d.expct.sum(),
                        present_s_mean=ps.s.mean(), unmentioned_s_mean=un.s.mean(), unmentioned_誤判率_youden=(un.s >= thr_y).mean(),
                        unmentioned_可能增厚或模糊=un.air_roll.isin(["可能增厚", "模糊"]).mean()))
srr = pd.DataFrame(srr); srr.to_csv(T + "q3_reporting_ratio_by_kernel_family.csv", index=False); print(srr.round(3).to_string()); cvr.to_csv(T + "q3_cv_auc_nested.csv"); print(cvr.round(3))

# ================= dev direction =================
dv = M[M.split == "dev"]
dvr = []
for k, d in dv.groupby("kcat"):
    dvr.append(dict(what="kernel", level=k, n=len(d), 陽性率=d.y.mean(), 肺異常者陽性率=d[d.lung_abn].y.mean(),
                    train_陽性率=tr[tr.kcat == k].y.mean()))
for k, d in dv.groupby("family"):
    dvr.append(dict(what="family", level=k, n=len(d), 陽性率=d.y.mean(), 肺異常者陽性率=d[d.lung_abn].y.mean(),
                    train_陽性率=tr[tr.family == k].y.mean()))
for k in ["T_central", "T_occl", "T_lungwin", "lung_first"]:
    for v in [True, False]:
        d = dv[dv[k] == v]
        dvr.append(dict(what=k, level=str(v), n=len(d), 陽性率=d.y.mean(), 肺異常者陽性率=d[d.lung_abn].y.mean(),
                        train_陽性率=tr[tr[k] == v].y.mean()))
dvr = pd.DataFrame(dvr); dvr.to_csv(T + "q4_dev_direction.csv", index=False); print(dvr.round(3).to_string())

M[["patient_id", "text_id", "split", "status", "kcat", "model", "age", "s", "family", "air_cls", "air_roll", "T_central", "T_occl",
   "T_lungwin", "lung_first", "tmpl_share", "len_excl", "n_other_lung", "lung_abn"]].to_pickle(WK + "nw_case.pkl")
print("done")
