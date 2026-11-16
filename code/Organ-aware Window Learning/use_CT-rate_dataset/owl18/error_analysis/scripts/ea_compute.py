"""Per-disease error analysis of stack_radar5_owl3 (calibrated) on CT-RATE 18 classes.
Main analysis on train OOF (21,484). dev (2,384) only for aggregate confirmation. test_locked never touched.
Writes per-class JSON blobs + CSV tables + FP/FN sample CSVs into OUT."""
import json, re, sys, os, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")

D = sys.argv[1]          # scratch data dir
LOC = sys.argv[2]        # owl18 dir
OUT = os.path.join(LOC, "error_analysis")
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
os.makedirs(os.path.join(OUT, "samples"), exist_ok=True)

F = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
     "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
     "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
     "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
ZH = dict(zip(F, ["醫療器材", "動脈壁鈣化", "心臟肥大", "心包膜積液", "冠狀動脈鈣化", "食道裂孔疝氣", "淋巴結腫大", "肺氣腫",
                  "肺塌陷", "肺結節", "肺浸潤", "纖維化後遺症", "肋膜積液", "馬賽克衰減", "支氣管周圍增厚", "實質化", "支氣管擴張",
                  "小葉間隔增厚"]))

# ---------------- load ----------------
split = pd.read_csv(os.path.join(LOC, "split.csv"))
split = split[split.split.isin(["train", "dev"])].copy()          # test_locked / exclude dropped here
lab = pd.read_csv(os.path.join(LOC, "labels_disease18.csv"))
lab = lab[lab.volume.isin(split.volume)]
oof = pd.read_csv(os.path.join(D, "scores/cal/scores_train_oof_prob.csv"))
dev = pd.read_csv(os.path.join(D, "scores/cal/scores_dev_prob.csv"))
md = pd.read_csv(os.path.join(D, "train_metadata.csv"))
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(split.volume)]
rep = pd.read_csv(os.path.join(D, "train_reports.csv"))
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(split.volume)][["volume", "Technique_EN", "Findings_EN", "Impressions_EN"]]
v6 = {}
with open(os.path.join(D, "v6_train_compact.jsonl")) as f:
    for line in f:
        r = json.loads(line); v6[r["text_id"]] = r

BASES = {"RADAR lin_gate": "radar_lin_gate", "RADAR mlp_gate": "radar_mlp_gate", "RADAR shared_mlp": "radar_shared_mlp",
         "RADAR organ_attn": "radar_organ_attn", "RADAR xgb": "radar_xgb", "OWL E2 多窗": "E2__sel__stdunit",
         "OWL E3_late": "E3_late__sel__stdunit", "OWL E0 單窗": "E0__sel__stdunit"}
WIN = {"OWL E1 肺窗": "E1_lung__sel__stdunit", "OWL E1 縱膈窗": "E1_mediastinal__sel__stdunit", "OWL E1 骨窗": "E1_bone__sel__stdunit"}
base_oof = {k: pd.read_csv(os.path.join(D, "scores", v, "oof_scores.csv")).set_index("volume") for k, v in {**BASES, **WIN}.items()}
base_dev = {k: pd.read_csv(os.path.join(D, "scores", v, "dev_scores.csv")).set_index("volume") for k, v in BASES.items()}

def build(scores, name):
    df = scores.merge(split[["volume", "text_id", "patient_id", "age", "sex", "split"]], on="volume", how="left")
    df = df.merge(lab[["volume"] + F].rename(columns={f: "y_" + f for f in F}), on="volume", how="left")
    df = df.merge(md[["volume", "Manufacturer", "ConvolutionKernel", "ZSpacing", "XYSpacing", "NumberofSlices", "CTDIvol",
                      "ManufacturerModelName"]], on="volume", how="left")
    df = df.merge(rep, on="volume", how="left")
    assert len(df) == len(scores), name
    return df

T = build(oof, "oof"); V = build(dev, "dev")
assert (T.split == "train").all() and (V.split == "dev").all()

# ---------------- covariates ----------------
def kgroup(k):
    k = str(k)
    m = re.search(r"'(\w+)'", k); k = m.group(1) if m else k
    sharp = {"YA", "YB", "YC", "L", "LungB", "D", "E", "EA", "B70s", "Br60f", "Bl56f", "Bl57d", "Bl64f", "Br64f"}
    soft = {"A", "B", "C", "Br40f", "Br36d", "Br36f", "Br44f", "B31s", "Bv44f", "Qr40d", "UB"}
    return ("銳利/肺" if k in sharp else "平滑/標準" if k in soft else "其他"), k

def covars(df):
    df["kernel_grp"], df["kernel"] = zip(*df.ConvolutionKernel.map(kgroup))
    df["vendor"] = df.Manufacturer.replace({"SIEMENS": "Siemens", "Siemens Healthineers": "Siemens"})
    df["slice_bin"] = pd.cut(df.ZSpacing, [0, 0.8, 1.25, 1.5, 9], labels=["≤0.8", "0.8–1.25", "1.25–1.5", ">1.5"])
    df["age_bin"] = pd.cut(df.age, [0, 40, 60, 75, 200], right=False, labels=["<40", "40–59", "60–74", "≥75"])
    df["sex2"] = df.sex.fillna("未知")
    t = df.Technique_EN.fillna("").str.lower()
    nonc = t.str.contains(r"non-?contrast|without contrast|contrast[- ]free|unenhanced|no contrast|non-enhanced")
    df["contrast"] = np.where(nonc, "無顯影", np.where(t.str.contains("contrast"), "顯影", "未寫"))
    df["xy"] = df.XYSpacing.astype(str).str.extract(r"\[([\d.]+)").astype(float)[0]
    df["xy_bin"] = pd.cut(df.xy, [0, 0.65, 0.75, 0.85, 9], labels=["<0.65", "0.65–0.75", "0.75–0.85", "≥0.85"])
    df["model"] = df.ManufacturerModelName.fillna("?")
    return df
T = covars(T); V = covars(V)

def status(df, f):
    return df.text_id.map(lambda t: v6[t]["ans"][f]["s"] if t in v6 else None)
def detail(df, f):
    return df.text_id.map(lambda t: v6[t]["ans"][f]["d"] if t in v6 else {})
def quotes(df, f):
    return df.text_id.map(lambda t: v6[t]["ans"][f]["q"] if t in v6 else [])
def flags(df, f):
    return df.text_id.map(lambda t: f in v6[t]["review_flags"] if t in v6 else False)
def qbad(df, f):
    return df.text_id.map(lambda t: any(f in str(x) for x in v6[t]["quotes_bad"]) if t in v6 else False)

def norm(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()

def impression_only(row, f):
    qs = row["_q"]
    if not qs: return None
    fi, im = norm(row.Findings_EN), norm(row.Impressions_EN)
    inF = [norm(q) in fi for q in qs]; inI = [norm(q) in im for q in qs]
    if any(inF): return False
    if any(inI): return True
    return None

MILD = r"\b(minimal|mild|mildly|slight|slightly|small|millimetric|few|tiny|trace|subsegmental|linear|faint|minimally|focal|thin)\b"
SEVERE = r"\b(extensive|diffuse|large|severe|marked|massive|widespread|prominent|significant|advanced|multiple|numerous)\b"

KW = {
    "medical_material": r"stent|catheter|\bport\b|pacemaker|wire|suture|clip|prosthe|\btube\b|drain|metallic|graft|coil|screw|implant|sternotomy|bypass|cabg|valve replacement|operat",
    "arterial_wall_calcification": r"aort\w* \w*\s?calcif|calcif\w* \w*\s?\w*\s?(aort|vascul|arter)|atherom|atheroscler|plaque",
    "cardiomegaly": r"cardiomegal|heart size|cardiac enlarg|enlarged heart|cardiothoracic|heart (is|was) (enlarg|large)",
    "pericardial_effusion": r"pericard",
    "coronary_artery_wall_calcification": r"coronar",
    "hiatal_hernia": r"hiatal|hiatus|hernia",
    "lymphadenopathy": r"lymph|\blap\b",
    "emphysema": r"emphysem|bulla|bullae|bleb",
    "atelectasis": r"atelecta|collaps",
    "lung_nodule": r"nodul|mass|granulom|metasta",
    "lung_opacity": r"opacit|ground.glass|frosted|infiltrat|consolid|pneumon|budding|density increase|increased density",
    "pulmonary_fibrotic_sequela": r"fibro|sequel|scar|\bband|recession|honeycomb|reticul",
    "pleural_effusion": r"pleural (effusion|fluid)|effusion",
    "mosaic_attenuation_pattern": r"mosaic|air trapping",
    "peribronchial_thickening": r"peribronch|bronchial wall|bronchial thicken",
    "consolidation": r"consolid|bronchogram",
    "bronchiectasis": r"bronchiect|bronchiolect|ectatic|dilat\w* bronch|bronch\w* dilat",
    "interlobular_septal_thickening": r"septal|septa\b|interstitial|kerley|crazy",
}
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"

def kw_sentence(text, f):
    """first non-negated sentence with the class keyword; and whether any negated one exists."""
    sents = re.split(r"(?<=[.;])\s+", str(text))
    pos, neg = None, False
    for s in sents:
        if re.search(KW[f], s, re.I):
            if re.search(NEG, s, re.I): neg = True
            elif pos is None: pos = s.strip()
    return pos, neg

def tf1(y, s):
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    prec = tp / (tp + fp); rec = tp / ys.sum(); f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = int(np.argmax(f1)); return float(s[o][i]), float(f1[i])

def conf(y, s, t):
    p = s >= t
    tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum()); fn = int((~p & (y == 1)).sum()); tn = int((~p & (y == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), ppv=tp / max(tp + fp, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1))

def auc(y, s):
    y = np.asarray(y);
    if y.min() == y.max(): return np.nan
    return roc_auc_score(y, s)

def calib(y, s, nb=10):
    s = np.clip(s, 1e-6, 1 - 1e-6); lg = np.log(s / (1 - s))
    lr = LogisticRegression(C=1e6).fit(lg[:, None], y)
    q = pd.qcut(s, nb, duplicates="drop")
    g = pd.DataFrame({"y": y, "s": s, "q": q}).groupby("q", observed=True).agg(pred=("s", "mean"), obs=("y", "mean"), n=("y", "size"))
    ece = float((g.n * (g.pred - g.obs).abs()).sum() / g.n.sum())
    return dict(slope=float(lr.coef_[0, 0]), intercept=float(lr.intercept_[0]), ece=ece,
                bins=[(round(a, 3), round(b, 3)) for a, b in zip(g.pred, g.obs)])

def age_matched_auc(y, s, age):
    d = pd.DataFrame({"y": y, "s": s, "a": (age // 5)}).dropna()
    num = 0; w = 0
    for _, g in d.groupby("a"):
        if g.y.nunique() < 2: continue
        n = g.y.sum(); num += roc_auc_score(g.y, g.s) * n; w += n
    return num / w if w else np.nan

def detail_stratum(f, d, q):
    """subgroup label of a positive case from its v6 detail (and quotes)."""
    d = d or {}
    if f == "lung_nodule":
        mm = d.get("largest_mm")
        if mm is None:
            sz = "尺寸未寫" + ("（millimetric）" if any("millimetric" in x.lower() for x in q) else "")
        else:
            mm = float(mm); sz = "≤4mm" if mm <= 4 else "5–9mm" if mm < 10 else "10–19mm" if mm < 20 else "20–29mm" if mm < 30 else "≥30mm（腫塊）"
        return {"尺寸": sz, "密度": d.get("attenuation", "not_stated"), "側別": d.get("side", "not_stated"),
                "肺葉數": str(min(len(d.get("lobes", [])), 3)) + ("+" if len(d.get("lobes", [])) >= 3 else "")}
    if f == "emphysema":
        return {"類型": d.get("type", "not_stated"), "側別": d.get("side", "not_stated")}
    if f == "pleural_effusion":
        return {"量": d.get("amount", "not_stated"), "側別": d.get("side", "not_stated")}
    if f == "atelectasis":
        return {"範圍": d.get("type", "not_stated"), "側別": d.get("side", "not_stated"),
                "肺葉數": str(min(len(d.get("lobes", [])), 3))}
    if f == "bronchiectasis":
        return {"類型": d.get("type", "not_stated"), "側別": d.get("side", "not_stated"), "肺葉數": str(min(len(d.get("lobes", [])), 3))}
    if f == "medical_material":
        t = d.get("types", []) or ["未分類"]
        return {"種類(多選取第一)": t[0], "種類數": str(min(len(d.get("types", [])), 2))}
    if f == "arterial_wall_calcification":
        s = d.get("sites", []); return {"部位": "+".join(sorted(s)) if s else "未寫", "部位數": str(min(len(s), 3))}
    if f == "cardiomegaly":
        return {"程度": d.get("degree", "not_stated"), "腔室": "+".join(d.get("chambers", [])) or "整體"}
    if f == "pericardial_effusion":
        return {"量": d.get("amount", "not_stated")}
    if f == "coronary_artery_wall_calcification":
        v = d.get("vessels", []); return {"血管數": str(min(len(v), 3)) if v else "只寫冠狀動脈"}
    if f == "hiatal_hernia":
        return {"大小": d.get("size", "not_stated"), "類型": d.get("type", "not_stated")}
    if f == "lymphadenopathy":
        mm = d.get("short_axis_mm")
        sz = "未寫" if mm is None else ("<10mm" if float(mm) < 10 else "10–14mm" if float(mm) < 15 else "15–19mm" if float(mm) < 20 else "≥20mm")
        s = d.get("sites", [])
        return {"短徑": sz, "部位(第一)": s[0] if s else "未寫", "部位數": str(min(len(s), 3))}
    if f == "lung_opacity":
        return {"型態": d.get("pattern", "not_stated"), "側別": d.get("side", "not_stated"), "肺葉數": str(min(len(d.get("lobes", [])), 3))}
    if f == "pulmonary_fibrotic_sequela":
        return {"類型": d.get("type", "not_stated"), "側別": d.get("side", "not_stated"), "肺葉數": str(min(len(d.get("lobes", [])), 3))}
    if f in ("consolidation", "peribronchial_thickening"):
        return {"側別": d.get("side", "not_stated"), "肺葉數": str(min(len(d.get("lobes", [])), 3))}
    return {"側別": d.get("side", "not_stated")}

def strat_table(df, f, col, t, minpos=30):
    y = df["y_" + f]; m = y.notna(); d = df[m]; yy = d["y_" + f].values.astype(int); s = d[f].values
    rows = []
    for g, sub in d.groupby(col, observed=True):
        ys = sub["y_" + f].values.astype(int); ss = sub[f].values
        npos = int(ys.sum()); nneg = int(len(ys) - npos)
        r = dict(group=str(g), n=len(ys), npos=npos, prev=npos / len(ys) if len(ys) else np.nan)
        r["auc"] = auc(ys, ss) if npos >= minpos and nneg >= minpos else np.nan
        c = conf(ys, ss, t); r["sens"] = c["sens"] if npos >= minpos else np.nan; r["spec"] = c["spec"] if nneg >= minpos else np.nan
        rows.append(r)
    return pd.DataFrame(rows)

# ---------------- stacker: base AUROC, coefficients, leave-one-out ----------------
import pickle
stk = pickle.load(open(os.path.join(D, "scores/stack_radar5_owl3/model_full.pkl"), "rb"))
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def stack_cv(X, y, fold):
    out = np.full(len(y), np.nan)
    for k in np.unique(fold):
        tr = (fold != k); te = fold == k
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)).fit(X[tr], y[tr])
        out[te] = m.decision_function(X[te])
    return out

# ---------------- main loop ----------------
labels_T = T[["y_" + f for f in F]].values
ALL = {}
score_corr = T[F].corr(method="spearman")
label_corr = T[["y_" + f for f in F]].corr()
score_corr.to_csv(os.path.join(OUT, "tables", "oof_score_spearman.csv"))
label_corr.to_csv(os.path.join(OUT, "tables", "oof_label_corr.csv"))

only = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else F
for f in only:
    R = {"f": f, "zh": ZH[f]}
    for nm, df in (("oof", T), ("dev", V)):
        df["_st"] = status(df, f); df["_d"] = detail(df, f); df["_q"] = quotes(df, f)
        df["_flag"] = flags(df, f); df["_qbad"] = qbad(df, f)
    m = T["y_" + f].notna(); d = T[m].copy(); y = d["y_" + f].values.astype(int); s = d[f].values
    mv = V["y_" + f].notna(); dv = V[mv].copy(); yv = dv["y_" + f].values.astype(int); sv = dv[f].values
    t, f1 = tf1(y, s)
    R["n"] = int(len(y)); R["npos"] = int(y.sum()); R["prev"] = float(y.mean()); R["masked"] = int((~m).sum())
    R["auc"] = auc(y, s); R["prauc"] = float(average_precision_score(y, s)); R["t_f1"] = t
    R["conf"] = conf(y, s, t); R["calib"] = calib(y, s)
    R["age_auc"] = auc(y, d.age.fillna(d.age.median()).values); R["age_matched_auc"] = age_matched_auc(y, s, d.age.values)
    neg = y == 0
    R["sp_age_neg"] = float(spearmanr(s[neg], d.age.values[neg], nan_policy="omit")[0])
    c = conf(y, s, t)
    fpmask = (s >= t) & (y == 0); tnmask = (s < t) & (y == 0)
    R["age_fp_tn"] = (float(np.nanmean(d.age.values[fpmask])), float(np.nanmean(d.age.values[tnmask])))
    # dev confirmation (aggregate)
    R["dev"] = dict(n=int(len(yv)), npos=int(yv.sum()), auc=auc(yv, sv), prauc=float(average_precision_score(yv, sv)),
                    conf=conf(yv, sv, t), t_f1_dev_own=tf1(yv, sv)[0], calib=calib(yv, sv, 5))
    # ---- status-level (label quality) ----
    st = d["_st"].values
    rows = []
    for k in ["present", "probable", "absent", "unmentioned"]:
        mk = st == k
        if mk.sum() == 0: continue
        rows.append(dict(status=k, n=int(mk.sum()), mean=float(s[mk].mean()), med=float(np.median(s[mk])),
                         above_t=float((s[mk] >= t).mean())))
    unc = T[~m]; su = unc[f].values
    if len(su): rows.append(dict(status="uncertain(遮罩)", n=len(su), mean=float(su.mean()), med=float(np.median(su)), above_t=float((su >= t).mean())))
    R["status_rows"] = rows
    pres = st == "present"; prob = st == "probable"; ab = st == "absent"; un = st == "unmentioned"
    def a2(pm, nm_):
        yy = np.r_[np.ones(pm.sum()), np.zeros(nm_.sum())]; ss = np.r_[s[pm], s[nm_]]
        return auc(yy, ss) if pm.sum() >= 20 and nm_.sum() >= 20 else np.nan
    R["auc_pres_vs_abs"] = a2(pres, ab); R["auc_pres_vs_unm"] = a2(pres, un); R["auc_prob_vs_abs"] = a2(prob, ab)
    R["auc_prob_vs_all"] = a2(prob, ab | un)
    R["auc_pos_vs_abs"] = a2(pres | prob, ab); R["auc_pos_vs_unm"] = a2(pres | prob, un)
    R["n_abs"] = int(ab.sum()); R["n_unm"] = int(un.sum()); R["n_prob"] = int(prob.sum())
    # uncertain AUROC vs negatives: where do masked cases sit
    if len(su) >= 20:
        R["auc_unc_vs_neg"] = auc(np.r_[np.ones(len(su)), np.zeros(neg.sum())], np.r_[su, s[neg]])
        R["auc_pos_vs_unc"] = auc(np.r_[np.ones(y.sum()), np.zeros(len(su))], np.r_[s[y == 1], su])
    # dev version of the absent / unmentioned contrast
    stv = dv["_st"].values
    def a2v(pm, nm_):
        yy = np.r_[np.ones(pm.sum()), np.zeros(nm_.sum())]; ss = np.r_[sv[pm], sv[nm_]]
        return auc(yy, ss) if pm.sum() >= 10 and nm_.sum() >= 10 else np.nan
    R["dev"]["auc_pos_vs_abs"] = a2v(np.isin(stv, ["present", "probable"]), stv == "absent")
    R["dev"]["auc_pos_vs_unm"] = a2v(np.isin(stv, ["present", "probable"]), stv == "unmentioned")
    # impression-only, flags, quotes_bad among positives
    pos = y == 1
    d["_imp"] = d.apply(lambda r: impression_only(r, f) if r["y_" + f] == 1 else None, axis=1)
    imp = d["_imp"].values
    def subrow(mask, name):
        mk = pos & mask
        if mk.sum() == 0: return dict(group=name, npos=0)
        yy = np.r_[np.ones(mk.sum()), np.zeros(neg.sum())]
        return dict(group=name, npos=int(mk.sum()), sens=float((s[mk] >= t).mean()), med=float(np.median(s[mk])),
                    auc=auc(yy, np.r_[s[mk], s[neg]]) if mk.sum() >= 15 else np.nan)
    impT = np.array([x is True for x in imp]); impF = np.array([x is False for x in imp])
    flg = d["_flag"].values.astype(bool); qb = d["_qbad"].values.astype(bool)
    qtxt = d["_q"].map(lambda q: " ".join(q).lower()).values
    mild = np.array([bool(re.search(MILD, q)) for q in qtxt]); sev = np.array([bool(re.search(SEVERE, q)) for q in qtxt])
    R["sub_label"] = [subrow(np.ones(len(y), bool), "全部陽性"), subrow(pres, "present"), subrow(prob, "probable"),
                      subrow(impF, "Findings 有寫"), subrow(impT, "只寫在 Impression"),
                      subrow(flg, "review_flags"), subrow(~flg, "無 review_flag"), subrow(qb, "quotes_bad"),
                      subrow(mild & ~sev, "輕度字眼（minimal/small/linear…）"), subrow(sev & ~mild, "重度字眼（diffuse/multiple…）")]
    # negative side flags (FP rate): review flags on negatives irrelevant; impression-only n
    # dev confirmation of impression-only and mild
    dv["_imp"] = dv.apply(lambda r: impression_only(r, f) if r["y_" + f] == 1 else None, axis=1)
    posv = yv == 1
    qtv = dv["_q"].map(lambda q: " ".join(q).lower()).values
    mildv = np.array([bool(re.search(MILD, q)) for q in qtv]) & ~np.array([bool(re.search(SEVERE, q)) for q in qtv])
    impv = np.array([x is True for x in dv["_imp"].values])
    R["dev"]["sens_imp_only"] = (int((posv & impv).sum()), float((sv[posv & impv] >= t).mean()) if (posv & impv).sum() else np.nan)
    R["dev"]["sens_mild"] = (int((posv & mildv).sum()), float((sv[posv & mildv] >= t).mean()) if (posv & mildv).sum() else np.nan)
    R["dev"]["sens_nonmild"] = (int((posv & ~mildv).sum()), float((sv[posv & ~mildv] >= t).mean()) if (posv & ~mildv).sum() else np.nan)
    # ---- detail strata among positives ----
    ds = [detail_stratum(f, dd, qq) if yy_ == 1 else None for dd, qq, yy_ in zip(d["_d"], d["_q"], y)]
    keys = list(next(x for x in ds if x).keys())
    dtabs = {}
    for k in keys:
        lab_k = np.array([x[k] if x else None for x in ds], dtype=object)
        rows = []
        for g in pd.Series(lab_k[pos]).value_counts().index:
            mk = pos & (lab_k == g)
            rr = subrow(mk, str(g)); rows.append(rr)
        dtabs[k] = rows
    R["detail"] = dtabs
    # dev confirmation of detail strata (first key only)
    dsv = [detail_stratum(f, dd, qq) if yy_ == 1 else None for dd, qq, yy_ in zip(dv["_d"], dv["_q"], yv)]
    k0 = keys[0]; lv = np.array([x[k0] if x else None for x in dsv], dtype=object)
    R["dev"]["detail0"] = {str(g): (int((posv & (lv == g)).sum()), float((sv[posv & (lv == g)] >= t).mean()))
                           for g in pd.Series(lv[posv]).value_counts().index}
    # ---- imaging / demographic strata ----
    st_tabs = {}
    for col, nmz in [("slice_bin", "切片厚度(ZSpacing mm)"), ("xy_bin", "平面解析度(mm)"), ("kernel_grp", "kernel 分組"), ("kernel", "kernel"),
                     ("vendor", "廠牌"), ("age_bin", "年齡"), ("sex2", "性別"), ("contrast", "顯影劑(報告 Technique)")]:
        tb = strat_table(d, f, col, t)
        if col == "kernel": tb = tb[tb.n >= 300]
        tbv = strat_table(dv, f, col, t, minpos=15)
        tb = tb.merge(tbv[["group", "npos", "auc", "sens"]].rename(columns={"npos": "dev_npos", "auc": "dev_auc", "sens": "dev_sens"}), on="group", how="left")
        st_tabs[nmz] = tb.to_dict("records")
    R["strata"] = st_tabs
    # ---- comorbidity: FP at t vs TN ----
    rows = []
    for g in F:
        if g == f: continue
        yg = d["y_" + g].values
        okm = ~np.isnan(yg)
        pfp = np.nanmean(yg[fpmask & okm]) if (fpmask & okm).sum() else np.nan
        ptn = np.nanmean(yg[tnmask & okm]) if (tnmask & okm).sum() else np.nan
        rows.append(dict(other=ZH[g], p_fp=pfp, p_tn=ptn, lift=pfp / max(ptn, 1e-6), score_rho=float(score_corr.loc[f, g]),
                         label_r=float(label_corr.loc["y_" + f, "y_" + g])))
    co = pd.DataFrame(rows).sort_values("lift", ascending=False)
    R["comorb"] = co.head(6).to_dict("records")
    top3 = [ZH_ for ZH_ in co.head(3).other]
    inv = {v: k for k, v in ZH.items()}
    anyco = np.zeros(len(y), bool)
    for z in top3:
        yg = d["y_" + inv[z]].values; anyco |= (yg == 1)
    R["fp_with_top3_comorb"] = float(anyco[fpmask].mean()) if fpmask.sum() else np.nan
    R["tn_with_top3_comorb"] = float(anyco[tnmask].mean())
    R["n_fp"] = int(fpmask.sum())
    # mean other-label count FP vs TN
    other_cnt = np.nansum(d[["y_" + g for g in F if g != f]].values, axis=1)
    R["other_cnt_fp_tn"] = (float(other_cnt[fpmask].mean()), float(other_cnt[tnmask].mean()))
    # ---- base models ----
    brow = []
    Xl = []
    for k in BASES:
        b = base_oof[k].loc[d.volume, f].values; Xl.append(logit(b))
        bv = base_dev[k].loc[dv.volume, f].values
        brow.append(dict(base=k, oof_auc=auc(y, b), dev_auc=auc(yv, bv)))
    for k in WIN:
        b = base_oof[k].loc[d.volume, f].values
        brow.append(dict(base=k, oof_auc=auc(y, b), dev_auc=np.nan))
    X = np.vstack(Xl).T; fold = d.fold.values if "fold" in d else oof.set_index("volume").loc[d.volume, "fold"].values
    full_cv = stack_cv(X, y, fold); R["stack_recv_auc"] = auc(y, full_cv)
    coef = stk["models"][f].named_steps["logisticregression"].coef_[0]
    for i, k in enumerate(BASES):
        keep = [j for j in range(X.shape[1]) if j != i]
        brow[i]["loo_drop"] = R["stack_recv_auc"] - auc(y, stack_cv(X[:, keep], y, fold))
        brow[i]["coef_std"] = float(coef[i])
    radar_idx = [0, 1, 2, 3, 4]; owl_idx = [5, 6, 7]
    R["radar_only_auc"] = auc(y, stack_cv(X[:, radar_idx], y, fold)); R["owl_only_auc"] = auc(y, stack_cv(X[:, owl_idx], y, fold))
    R["bases"] = brow
    # disagreement: cases where radar and owl disagree
    # ---- FP / FN samples (top 30 each) ----
    d["_score"] = s
    negd = d[y == 0].sort_values("_score", ascending=False).head(30)
    posd = d[y == 1].sort_values("_score", ascending=True).head(30)
    def srow(r, kind):
        qtext = " | ".join(x[:110] for x in r["_q"])[:260]
        txt = f"{r.Findings_EN} {r.Impressions_EN}"
        kpos, kneg = kw_sentence(txt, f)
        return dict(kind=kind, volume=r.volume, score=round(r._score, 3), status=r._st, quotes=qtext,
                    detail=json.dumps(r._d, ensure_ascii=False)[:140], review_flag=bool(r._flag), imp_only=r._imp,
                    kw_pos_sentence=(kpos or "")[:220], kw_neg_any=kneg, age=r.age, kernel=r.kernel, slice=r.ZSpacing,
                    other_pos=",".join(ZH[g] for g in F if g != f and r["y_" + g] == 1))
    samp = pd.DataFrame([srow(r, "FP") for _, r in negd.iterrows()] + [srow(r, "FN") for _, r in posd.iterrows()])
    samp.to_csv(os.path.join(OUT, "samples", f"{f}_fp_fn.csv"), index=False)
    # automatic summary of samples
    fp = samp[samp.kind == "FP"]; fn = samp[samp.kind == "FN"]
    R["samp_fp_status"] = fp.status.value_counts().to_dict(); R["samp_fp_kwpos"] = int((fp.kw_pos_sentence != "").sum())
    R["samp_fn_imp"] = int((fn.imp_only == True).sum()); R["samp_fn_flag"] = int(fn.review_flag.sum()); R["samp_fn_status"] = fn.status.value_counts().to_dict()
    # same stats over ALL FPs at t (not only top-30): keyword positive sentence in report while label 0
    allfp = d[fpmask]
    kwhits = [kw_sentence(f"{a} {b}", f)[0] is not None for a, b in zip(allfp.Findings_EN, allfp.Impressions_EN)]
    alltn = d[tnmask].sample(min(3000, int(tnmask.sum())), random_state=0)
    kwtn = [kw_sentence(f"{a} {b}", f)[0] is not None for a, b in zip(alltn.Findings_EN, alltn.Impressions_EN)]
    R["fp_kw_rate"] = float(np.mean(kwhits)) if len(kwhits) else np.nan; R["tn_kw_rate"] = float(np.mean(kwtn))
    R["fp_status"] = pd.Series(allfp["_st"]).value_counts(normalize=True).to_dict()
    R["tn_status"] = pd.Series(d[tnmask]["_st"]).value_counts(normalize=True).to_dict()
    fnd = d[(s < t) & (y == 1)]
    R["fn_status"] = pd.Series(fnd["_st"]).value_counts(normalize=True).to_dict()
    R["n_fn"] = int(len(fnd))
    ALL[f] = R
    with open(os.path.join(OUT, "tables", f"{f}.json"), "w") as g:
        json.dump(R, g, ensure_ascii=False, indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else (o.item() if hasattr(o, "item") else str(o)))
    print(f, "done", round(R["auc"], 3), flush=True)
