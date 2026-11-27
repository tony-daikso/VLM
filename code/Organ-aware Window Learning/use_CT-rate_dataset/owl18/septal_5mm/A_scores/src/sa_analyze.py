"""小葉間隔增厚 pure-5 mm score analysis: steps 2-5.  Input work/master.pkl (sa_build.py).  CPU only.
train 5-fold OOF = main evidence (all selection on train OOF only); dev = direction only.  No thin-slice input anywhere."""
import json, os, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sa_common import *

T = FA + "/tables/"
NB = 1000
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
M = pd.read_pickle(FA + "/work/master.pkl")
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
Wtr = boot_counts(tr.patient_id.values, NB, 0); Wdv = boot_counts(dv.patient_id.values, NB, 1)
OUT = {}


def ci(y, s, W, mask=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    if mask is not None:
        y, s, W = y[mask], s[mask], W[:, mask]
    v = np.array([auroc(y, s, w) for w in W])
    return auroc(y, s), np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def dci(y, s1, s2, W, mask=None):
    y = np.asarray(y, float); s1 = np.asarray(s1, float); s2 = np.asarray(s2, float)
    if mask is not None:
        y, s1, s2, W = y[mask], s1[mask], s2[mask], W[:, mask]
    v = np.array([auroc(y, s1, w) - auroc(y, s2, w) for w in W])
    return auroc(y, s1) - auroc(y, s2), np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


def f3(x):
    return fmt(x, 3)


def cis(a):
    return f"{f3(a[0])} [{f3(a[1])}, {f3(a[2])}]"


# =============================================================== step 2: 18-finding ranking (5 mm)
def one_finding(f):
    yo, so = tr["y_" + f].values, tr["s_" + f].values
    yd, sd = dv["y_" + f].values, dv["s_" + f].values
    a = ci(yo, so, Wtr); d = ci(yd, sd, Wdv)
    return {"finding": f, "疾病": ZH[f], "train 陽性": int(np.nansum(yo)), "train 陰性": int((yo == 0).sum()),
            "OOF AUROC": a[0], "OOF lo": a[1], "OOF hi": a[2], "dev AUROC": d[0], "dev lo": d[1], "dev hi": d[2],
            "OOF 年齡配對(±2y)": matched_auc(yo, so, tr.age.values), "OOF 年齡分層(5y)": strat_auc(yo, so, tr.age.values),
            "dev 年齡配對(±2y)": matched_auc(yd, sd, dv.age.values)}


rk = pd.DataFrame(Parallel(n_jobs=3)(delayed(one_finding)(f) for f in FINDINGS)).sort_values("OOF AUROC", ascending=False)
rk.insert(0, "排名", np.arange(1, 19))
rk["dev 排名"] = rk["dev AUROC"].rank(ascending=False).astype(int)
rk["年齡配對排名"] = rk["OOF 年齡配對(±2y)"].rank(ascending=False).astype(int)
rk.to_csv(T + "t1_rank18_5mm.csv", index=False, float_format="%.4f")
r = rk[rk.finding == F].iloc[0]
OUT["rank"] = {"oof_rank": int(r["排名"]), "dev_rank": int(r["dev 排名"]), "age_rank": int(r["年齡配對排名"]),
               "macro_oof": float(rk["OOF AUROC"].mean()), "macro_dev": float(rk["dev AUROC"].mean())}
log("rank", OUT["rank"])
print(rk[["排名", "疾病", "train 陽性", "OOF AUROC", "dev AUROC", "OOF 年齡配對(±2y)"]].to_string())

# =============================================================== step 3: septal detail
y, s, age = tr.y.values, tr.s.values, tr.age.values
lab = ~np.isnan(y)
main = {"OOF": ci(y, s, Wtr), "dev": ci(dv.y.values, dv.s.values, Wdv),
        "OOF age-matched ±2y": matched_auc(y, s, age), "OOF age-strat 5y": strat_auc(y, s, age),
        "dev age-matched ±2y": matched_auc(dv.y.values, dv.s.values, dv.age.values)}
OUT["main"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in main.items()}
log("main", OUT["main"])
# base-model AUROCs (5 mm) for septal, for context
bt = []
for c in [c for c in M.columns if c.startswith("b_")] + ["k_" + F, "s"]:
    bt.append({"模型": {"k_" + F: "stack_radar5_owl3 5 mm", "s": "opt6 final 5 mm（校準）"}.get(c, c[2:]),
               "OOF AUROC": auroc(y, tr[c].values), "dev AUROC": auroc(dv.y.values, dv[c].values),
               "OOF 年齡配對": matched_auc(y, tr[c].values, age)})
pd.DataFrame(bt).to_csv(T + "t2_septal_bases_5mm.csv", index=False, float_format="%.4f")

# age bands
rows = []
band = pd.cut(tr.age, AGE_BINS, right=False, labels=AGE_LAB)
for b in AGE_LAB:
    m = (band == b).values & lab
    a = ci(y, s, Wtr, m)
    rows.append({"年齡帶": b, "陽性": int(y[m].sum()), "陰性": int((y[m] == 0).sum()), "陽性率": y[m].mean(),
                 "AUROC": a[0], "lo": a[1], "hi": a[2]})
m = tr.age.isna().values & lab
rows.append({"年齡帶": "年齡缺", "陽性": int(y[m].sum()), "陰性": int((y[m] == 0).sum()), "陽性率": y[m].mean() if m.any() else np.nan,
             "AUROC": auroc(y[m], s[m]) if m.any() else np.nan, "lo": np.nan, "hi": np.nan})
pd.DataFrame(rows).to_csv(T + "t3_age_band.csv", index=False, float_format="%.4f")
OUT["age_pos_mean"] = float(tr.age[tr.y == 1].mean()); OUT["age_neg_mean"] = float(tr.age[tr.y == 0].mean())
OUT["age_alone_auroc"] = auroc(y, age)

# co-finding strata
CO = [("lung_opacity", "肺浸潤"), ("consolidation", "實質化"), ("pleural_effusion", "肋膜積液"), ("cardiomegaly", "心臟肥大"),
      ("pulmonary_fibrotic_sequela", "纖維化後遺症"), ("emphysema", "肺氣腫"), ("mosaic_attenuation_pattern", "馬賽克衰減"),
      ("peribronchial_thickening", "支氣管周圍增厚"), ("ctx_edema", "報告提到水腫／鬱血"), ("ctx_covid", "報告提到 COVID／病毒性肺炎"),
      ("ctx_ggo", "報告提到毛玻璃")]
rows = []
for c, zh in CO:
    v = tr[c if c.startswith("ctx_") else "y_" + c].astype(float).values
    for val, nm in ((1, "有"), (0, "無")):
        m = (v == val) & lab
        a = ci(y, s, Wtr, m)
        rows.append({"共病": zh, "分層": nm, "病例數": int(m.sum()), "陽性": int(y[m].sum()), "陰性": int((y[m] == 0).sum()),
                     "陽性率": y[m].mean(), "AUROC": a[0], "lo": a[1], "hi": a[2]})
co = pd.DataFrame(rows)
co.to_csv(T + "t4_cofinding_strata.csv", index=False, float_format="%.4f")
log("co-finding done")

# ---- gap decomposition: negative groups (mutually exclusive, priority order)
neg = tr.y == 0
lo, cov = tr.y_lung_opacity == 1, tr.ctx_covid
card = (tr.y_consolidation == 1) | (tr.y_pleural_effusion == 1) | (tr.y_cardiomegaly == 1) | tr.ctx_edema
paren = (tr.y_pulmonary_fibrotic_sequela == 1) | (tr.y_emphysema == 1) | (tr.y_mosaic_attenuation_pattern == 1) | \
        (tr.y_bronchiectasis == 1) | (tr.y_peribronchial_thickening == 1) | (tr.y_atelectasis == 1)
NG = np.select([tr.status == "absent", lo & cov, lo & ~cov, card, paren],
               ["N1 報告寫肺部正常／否認（absent）", "N2 肺浸潤＋COVID／病毒字眼，未提間隔", "N3 肺浸潤（無 COVID 字眼），未提間隔",
                "N4 實質化／積液／心臟肥大／水腫字眼，無肺浸潤", "N5 其他肺部發現（纖維化、肺氣腫、馬賽克、支擴…）"],
               default="N6 未提間隔，且無上述發現")
tr["neg_grp"] = np.where(neg, NG, None)
P = s[y == 1]; Ps = np.sort(P)
tot_mis = 0.0; rows = []
for g in sorted(tr.neg_grp.dropna().unique()):
    m = (tr.neg_grp == g).values
    sn = s[m]
    # misordered pair mass: for each negative, #positives scored below it (+ half ties)
    mis = (np.searchsorted(Ps, sn, "left") + 0.5 * (np.searchsorted(Ps, sn, "right") - np.searchsorted(Ps, sn, "left"))).sum()
    tot_mis += mis
    mm = (y == 1) | m
    a = ci(y, s, Wtr, mm)
    keep = lab & ~m
    rows.append({"陰性分組": g, "陰性數": int(m.sum()), "占陰性%": 100 * m.mean() / neg.mean(), "分數中位數": np.median(sn),
                 "高於陽性中位數 %": 100 * (sn > np.median(P)).mean(),
                 "AUROC（全部陽性 vs 此組）": a[0], "lo": a[1], "hi": a[2], "_mis": mis,
                 "移除此組後整體 AUROC": auroc(y[keep], s[keep])})
gd = pd.DataFrame(rows)
gd["占錯序對 %"] = 100 * gd._mis / tot_mis
gd = gd.drop(columns="_mis")
gd.to_csv(T + "t5_gap_negative_groups.csv", index=False, float_format="%.4f")
print(gd.to_string())
# positive side: with / without lung opacity / covid
PG = np.select([(tr.y == 1) & lo & cov, (tr.y == 1) & lo & ~cov, (tr.y == 1) & ~lo], ["P1 陽性＋肺浸潤＋COVID字眼", "P2 陽性＋肺浸潤（無COVID字眼）", "P3 陽性、無肺浸潤"], default=None)
tr["pos_grp"] = PG
Ns = np.sort(s[y == 0]); rows = []; tot = 0.0
for g in ["P1 陽性＋肺浸潤＋COVID字眼", "P2 陽性＋肺浸潤（無COVID字眼）", "P3 陽性、無肺浸潤"]:
    m = (tr.pos_grp == g).values
    sp_ = s[m]
    mis = (len(Ns) - np.searchsorted(Ns, sp_, "right") + 0.5 * (np.searchsorted(Ns, sp_, "right") - np.searchsorted(Ns, sp_, "left"))).sum()
    tot += mis
    a = ci(y, s, Wtr, m | (y == 0))
    rows.append({"陽性分組": g, "陽性數": int(m.sum()), "AUROC（此組 vs 全部陰性）": a[0], "lo": a[1], "hi": a[2], "_mis": mis})
pg = pd.DataFrame(rows); pg["占錯序對 %"] = 100 * pg._mis / tot; pg = pg.drop(columns="_mis")
pg.to_csv(T + "t6_gap_positive_groups.csv", index=False, float_format="%.4f")
print(pg.to_string())
# 2x2: within lung-opacity present / absent cross-tab
OUT["within_lo"] = list(ci(y, s, Wtr, lo.values & lab)); OUT["without_lo"] = list(ci(y, s, Wtr, (~lo).values & lab))
log("gap done")

# ---- how much is other findings' 5 mm scores?
others = [f for f in FINDINGS if f != F]
rows = []
for f in others:
    rows.append({"疾病分數": ZH[f], "finding": f, "對小葉間隔增厚 OOF AUROC": auroc(y, tr["s_" + f].values),
                 "dev AUROC": auroc(dv.y.values, dv["s_" + f].values)})
sg = pd.DataFrame(rows).sort_values("對小葉間隔增厚 OOF AUROC", ascending=False)
sg.to_csv(T + "t7_other_scores_single.csv", index=False, float_format="%.4f")
folds = sorted(tr.fold.dropna().unique().astype(int)); fold = tr.fold.values


def cv_lr(cols, C):
    X = logit(tr[cols].values); Xd = logit(dv[cols].values)
    P_ = np.full(len(tr), np.nan)
    for k in folds:
        fit = lab & (fold != k)
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[fit], y[fit])
        P_[fold == k] = mdl.predict_proba(X[fold == k])[:, 1]
    full = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[lab], y[lab])
    return P_, full.predict_proba(Xd)[:, 1], full


res = {}
for nm, cols in (("17 其他分數", ["s_" + f for f in others]), ("18（17 其他＋自身）", ["s_" + f for f in FINDINGS]),
                 ("肺浸潤＋實質化＋毛玻璃相關 3 分數", ["s_lung_opacity", "s_consolidation", "s_mosaic_attenuation_pattern"])):
    best = None
    for C in (0.01, 0.1, 1.0):            # C chosen on train OOF only
        Po, Pd, mdl = cv_lr(cols, C)
        a = auroc(y, Po)
        if best is None or a > best[0]:
            best = (a, C, Po, Pd, mdl)
    res[nm] = best
    tr["stk_" + nm] = best[2]; dv["stk_" + nm] = best[3]
rows = [{"分數": "小葉間隔增厚自身 5 mm 分數", "C": "", "OOF": cis(ci(y, s, Wtr)), "dev": f3(auroc(dv.y.values, dv.s.values)),
         "OOF 年齡配對": f3(matched_auc(y, s, age))},
        {"分數": "肺浸潤 5 mm 分數單獨", "C": "", "OOF": cis(ci(y, tr.s_lung_opacity.values, Wtr)),
         "dev": f3(auroc(dv.y.values, dv.s_lung_opacity.values)), "OOF 年齡配對": f3(matched_auc(y, tr.s_lung_opacity.values, age))}]
for nm, b in res.items():
    rows.append({"分數": "堆疊：" + nm, "C": b[1], "OOF": cis(ci(y, b[2], Wtr)), "dev": f3(auroc(dv.y.values, b[3])),
                 "OOF 年齡配對": f3(matched_auc(y, b[2], age))})
d1 = dci(y, res["18（17 其他＋自身）"][2], res["17 其他分數"][2], Wtr)
d2 = dci(y, s, res["17 其他分數"][2], Wtr)
d3 = dci(y, s, tr.s_lung_opacity.values, Wtr)
rows += [{"分數": "Δ 18 − 17（自身分數的增量）", "C": "", "OOF": cis(d1),
          "dev": f3(auroc(dv.y.values, res["18（17 其他＋自身）"][3]) - auroc(dv.y.values, res["17 其他分數"][3])), "OOF 年齡配對": ""},
         {"分數": "Δ 自身 − 17 其他堆疊", "C": "", "OOF": cis(d2),
          "dev": f3(auroc(dv.y.values, dv.s.values) - auroc(dv.y.values, res["17 其他分數"][3])), "OOF 年齡配對": ""},
         {"分數": "Δ 自身 − 肺浸潤單獨", "C": "", "OOF": cis(d3),
          "dev": f3(auroc(dv.y.values, dv.s.values) - auroc(dv.y.values, dv.s_lung_opacity.values)), "OOF 年齡配對": ""}]
oth = pd.DataFrame(rows); oth.to_csv(T + "t8_other_scores_stack.csv", index=False)
print(oth.to_string())
coef = res["18（17 其他＋自身）"][4][-1].coef_[0]
pd.DataFrame({"疾病分數": [ZH[f] for f in FINDINGS], "標準化係數": coef}).sort_values("標準化係數", key=np.abs, ascending=False) \
    .to_csv(T + "t8b_stack18_coef.csv", index=False, float_format="%.4f")
# within lung-opacity present: own score vs lung-opacity score vs 17-stack
m = (lo.values & lab)
OUT["within_lo_compare"] = {"own": auroc(y[m], s[m]), "lung_opacity_score": auroc(y[m], tr.s_lung_opacity.values[m]),
                            "stack17": auroc(y[m], res["17 其他分數"][2][m]), "stack18": auroc(y[m], res["18（17 其他＋自身）"][2][m])}
log("other-score stacks done", OUT["within_lo_compare"])

# =============================================================== step 5: subtypes (positives subgroup vs ALL train negatives)
def sub_rows(col, order, title):
    out = []
    for v in order:
        m = ((tr[col] == v) & (tr.y == 1)).values
        if m.sum() < 5:
            continue
        mm = m | (y == 0)
        a = ci(y, s, Wtr, mm)
        out.append({"維度": title, "子類": v, "陽性數": int(m.sum()), "AUROC（vs 全部陰性）": a[0], "lo": a[1], "hi": a[2],
                    "年齡配對": matched_auc(y[mm], s[mm], age[mm]), "陽性分數中位數": np.median(s[m])})
    return out


GZ = {"crazy": "crazy paving（碎石路徵）", "kerley": "Kerley 線", "nodular": "結節狀／串珠狀增厚", "septal_ggo": "間隔增厚＋毛玻璃（非 crazy paving）",
      "septal": "只寫間隔增厚", "interst": "只寫間質增厚", "other": "其他寫法"}
tr["grp_zh"] = tr.grp.map(GZ)
tr["side_zh"] = tr.side.map({"bilateral": "雙側", "right": "單側（右）", "left": "單側（左）", "not_stated": "未寫側別"})
tr["uni"] = tr.side.map({"bilateral": "雙側", "right": "單側", "left": "單側", "not_stated": "未寫側別"})
tr["covid_zh"] = np.where(tr.ctx_covid, "報告有 COVID／病毒字眼", "報告無 COVID／病毒字眼")
tr["lo_zh"] = np.where(tr.y_lung_opacity == 1, "同時有肺浸潤", "無肺浸潤")
sub = []
sub += sub_rows("grp_zh", list(GZ.values()), "型態")
sub += sub_rows("extent", ["瀰漫／雙側字眼", "局部／指定肺葉", "未寫範圍"], "範圍")
sub += sub_rows("sev", ["中重度字眼", "輕度字眼", "兩者皆有", "無程度字眼"], "程度字眼")
sub += sub_rows("uni", ["雙側", "單側", "未寫側別"], "側別")
sub += sub_rows("side_zh", ["單側（右）", "單側（左）"], "側別細分")
sub += sub_rows("covid_zh", ["報告有 COVID／病毒字眼", "報告無 COVID／病毒字眼"], "臨床脈絡")
sub += sub_rows("lo_zh", ["同時有肺浸潤", "無肺浸潤"], "臨床脈絡")
sb = pd.DataFrame(sub); sb.to_csv(T + "t9_subtypes.csv", index=False, float_format="%.4f")
print(sb.to_string())
# key paired contrasts (positives subgroup A vs B, both vs all negatives): diffuse vs focal, severe vs mild, bilateral vs unilateral, crazy vs septal-only
OUT["sub_counts"] = {"grp": tr[tr.y == 1].grp.value_counts().to_dict()}

# =============================================================== step 4: error analysis (train only)
tr["pct"] = tr.s.rank(pct=True)
thr_pos_med = np.median(P)
CUT = 320


LUNGKW = r"lung|parenchym|ground|glass|septa|interstiti|reticul|consolid|infiltrat|effusion|pneumon|opacit|density|crazy|kerley|fibro|honeycomb|edema|covid|viral"


def excerpt(r, n=480):
    """lung-relevant sentences only (Findings, then Impression), capped at n chars."""
    import re as _re
    out = []
    for part, tag in ((r.findings, ""), (r.impression, "IMP: ")):
        ss = [x.strip() for x in _re.split(r"(?<=[.;])\s+", str(part).replace("\n", " ")) if _re.search(LUNGKW, x, _re.I)]
        if ss:
            out.append(tag + " ".join(ss))
    return " ‖ ".join(out)[:n]


def cat_fn(r):
    c = []
    if r.mild:
        c.append("輕微字眼")
    if r.side in ("left", "right") or r.extent == "局部／指定肺葉":
        c.append("單側／局部")
    if r.grp in ("interst", "other", "nodular"):
        c.append("非典型寫法（間質／其他）")
    if r.y_lung_opacity != 1 and not r.rep_ggo:
        c.append("無伴隨肺浸潤／毛玻璃")
    if r.ctx_covid and r.y_lung_opacity == 1:
        c.append("COVID 型但分數低")
    return "；".join(c) or "未歸類"


def cat_fp(r):
    c = []
    if r.rep_kw or r.rep_reticular:
        c.append("報告有間隔／間質／網狀字眼但標籤為陰性（可能漏標，僅依報告、未驗證）")
    if r.y_lung_opacity == 1 and r.ctx_covid:
        c.append("COVID／病毒性肺浸潤")
    elif r.y_lung_opacity == 1:
        c.append("肺浸潤")
    if r.y_consolidation == 1:
        c.append("實質化")
    if r.y_pleural_effusion == 1 or r.ctx_edema:
        c.append("積液／水腫")
    if r.y_pulmonary_fibrotic_sequela == 1 or r.ctx_ild:
        c.append("纖維化／ILD")
    return "；".join(c) or "未歸類"


fn = tr[tr.y == 1].nsmallest(30, "s").copy()
fn["分類"] = fn.apply(cat_fn, axis=1)
fp = tr[tr.y == 0].nlargest(30, "s").copy()
fp["分類"] = fp.apply(cat_fp, axis=1)
cols = ["s", "pct", "age", "grp", "sev", "side", "y_lung_opacity", "y_consolidation", "y_pleural_effusion", "ctx_covid", "ctx_edema", "status"]
fn_out = fn[cols + ["分類", "quotes"]].assign(報告摘錄=fn.apply(excerpt, axis=1))
fp_out = fp[cols + ["分類", "rep_kw", "rep_reticular", "rep_ggo"]].assign(報告摘錄=fp.apply(excerpt, axis=1))
fn_out.to_csv(T + "t10_top30_FN.csv", float_format="%.4f"); fp_out.to_csv(T + "t11_top30_FP.csv", float_format="%.4f")


def tally(df):
    from collections import Counter
    c = Counter()
    for v in df["分類"]:
        for x in v.split("；"):
            c[x] += 1
    return dict(c.most_common())


OUT["fn_tally"] = tally(fn); OUT["fp_tally"] = tally(fp)
OUT["fn30_age"] = {"median": float(fn.age.median()), "lt40": int((fn.age < 40).sum())}
OUT["fp30_age"] = {"median": float(fp.age.median()), "ge60": int((fp.age >= 60).sum())}
OUT["pos_age_median"] = float(tr[tr.y == 1].age.median()); OUT["neg_age_median"] = float(tr[tr.y == 0].age.median())
# population-level: among top-500 FP, share with possible-unreported keywords, and FN-share with mild words
fp500 = tr[tr.y == 0].nlargest(500, "s")
OUT["fp500"] = {"rep_kw_or_reticular": float(((fp500.rep_kw != "") | (fp500.rep_reticular != "")).mean()),
                "lung_opacity": float((fp500.y_lung_opacity == 1).mean()), "covid": float(fp500.ctx_covid.mean()),
                "all_neg_rep_kw_or_reticular": float(((tr[tr.y == 0].rep_kw != "") | (tr[tr.y == 0].rep_reticular != "")).mean())}
fn500 = tr[tr.y == 1].nsmallest(300, "s")
OUT["fn300"] = {"mild": float(fn500.mild.mean()), "all_pos_mild": float(tr[tr.y == 1].mild.mean()),
                "unilateral": float(fn500.side.isin(["left", "right"]).mean()), "all_pos_unilateral": float(tr[tr.y == 1].side.isin(["left", "right"]).mean()),
                "no_lo": float((fn500.y_lung_opacity != 1).mean()), "all_pos_no_lo": float((tr[tr.y == 1].y_lung_opacity != 1).mean()),
                "covid": float(fn500.ctx_covid.mean()), "all_pos_covid": float(tr[tr.y == 1].ctx_covid.mean())}
log("errors", OUT["fn_tally"], OUT["fp_tally"], OUT["fp500"], OUT["fn300"])
tr[["y", "s", "age", "neg_grp", "pos_grp", "grp", "sev", "extent", "side", "y_lung_opacity", "ctx_covid"] +
   [c for c in tr.columns if c.startswith("stk_")]].to_pickle(FA + "/work/analysis_train.pkl")
json.dump(OUT, open(FA + "/work/analyze_out.json", "w"), ensure_ascii=False, indent=1, default=float)
log("done")
