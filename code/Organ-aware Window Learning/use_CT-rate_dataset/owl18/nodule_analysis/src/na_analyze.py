"""Lung-nodule label vs detector analysis (pilot 3,500; main = train OOF 3,000; dev 500 direction only).
Reads work/master.pkl, comps.pkl, comps_thr.pkl, nodule_feats/features_pilot.csv. Writes tables/*.csv + work/*.json + audit candidates."""
import json, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

O = Path("/media/daikso/Tony/CT-rate/owl18")
A = O / "nodule_analysis"; W = A / "work"; TB = A / "tables"
TB.mkdir(exist_ok=True)
HC = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8     # high-confidence: component mean prob
M = pd.read_pickle(W / "master.pkl"); C = pd.read_pickle(W / "comps.pkl"); TH = pd.read_pickle(W / "comps_thr.pkl")
RES = {}

# ---------------- per-case detector summary (argmax components inside lungs)
L = C[(C.src == "comps") & (C.lobe > 0)].copy()
L["hc"] = L.pmean >= HC
g = L.groupby("id")
D = pd.DataFrame(index=M.index)
D["d_n"] = g.size().reindex(M.index).fillna(0)
D["d_maxeq"] = g.eqd_mm.max().reindex(M.index).fillna(0)
D["d_maxext"] = g.ext_max_mm.max().reindex(M.index).fillna(0)
for t in (3, 5, 8, 10):
    D[f"d_n{t}"] = L[L.eqd_mm >= t].groupby("id").size().reindex(M.index).fillna(0)
    D[f"d_hc{t}"] = L[(L.eqd_mm >= t) & L.hc].groupby("id").size().reindex(M.index).fillna(0)
Lc = L[(L.hu_max < 200)]   # non-calcified components only
D["d_maxeq_noncalc"] = Lc.groupby("id").eqd_mm.max().reindex(M.index).fillna(0)
D["d_maxeq_ext30"] = L[L.ext_max_mm <= 30].groupby("id").eqd_mm.max().reindex(M.index).fillna(0)   # drop very elongated / huge blobs
# lobe-matched max (reported lobes)
def lobe_match(i):
    lobes = M.at[i, "rep_lobes"]
    if not lobes:
        return np.nan
    s = L[(L.id == i) & L.lobe_name.isin(lobes.split(","))]
    return s.eqd_mm.max() if len(s) else 0.0
Lid = set(L.id)
D["d_lobe_maxeq"] = [lobe_match(i) if (M.at[i, "rep_lobes"] and i in Lid) else (np.nan if not M.at[i, "rep_lobes"] else 0.0) for i in M.index]
M = M.join(D)
M.to_pickle(W / "master_det.pkl")
tr = M[M.split == "train"]; dv = M[M.split == "dev"]

pm = L.pmean.values
RES["hc_def"] = dict(HC=HC, pmean_pct={q: float(np.percentile(pm[L.eqd_mm >= 5], q)) for q in (10, 25, 50, 75, 90)},
                     frac_hc_ge5=float((L[L.eqd_mm >= 5].pmean >= HC).mean()))

ORDER = ["≤4 mm", "5–9 mm", "10–19 mm", "≥20 mm", "未寫大小·微小", "未寫大小·其他", "uncertain", "absent", "unmentioned"]
def q1a(df):
    rows = []
    for k in ORDER + ["present（全部）"]:
        s = df[df.status == "present"] if k == "present（全部）" else df[df.size_bin == k]
        if not len(s):
            continue
        rows.append(dict(group=k, n=len(s), y_rate=s.y0.mean(), no_any=(s.d_n == 0).mean(), no_ge3=(s.d_n3 == 0).mean(),
                         no_ge5=(s.d_n5 == 0).mean(), hc5=(s.d_hc5 > 0).mean(), hc8=(s.d_hc8 > 0).mean(), ge10=(s.d_n10 > 0).mean(),
                         med_maxeq=s.d_maxeq.median(), med_maxext=s.d_maxext.median(), mean_n3=s.d_n3.mean(),
                         R3_mean=s.s_R3.mean()))
    return pd.DataFrame(rows)
T1 = q1a(tr); T1.to_csv(TB / "q1_detector_by_label.csv", index=False)
q1a(dv).to_csv(TB / "q1_detector_by_label_dev.csv", index=False)

# attenuation strata among present
rows = []
for k, s in tr[tr.status == "present"].groupby("atten"):
    rows.append(dict(atten=k, n=len(s), no_ge3=(s.d_n3 == 0).mean(), no_ge5=(s.d_n5 == 0).mean(), med_maxeq=s.d_maxeq.median(),
                     stated_ge5=(s.rep_mm >= 5).mean()))
pd.DataFrame(rows).to_csv(TB / "q1_detector_by_attenuation.csv", index=False)

# correlation report size vs detector size
P = tr[(tr.status == "present") & tr.rep_mm.notna()]
cor = {}
for c in ("d_maxeq", "d_maxext", "d_lobe_maxeq", "d_maxeq_noncalc"):
    s = P[[c, "rep_mm"]].dropna()
    r = spearmanr(s.rep_mm, s[c])
    cor[c] = dict(n=len(s), spearman=float(r.correlation))
s = P[P.d_lobe_maxeq > 0]
cor["d_lobe_maxeq_detected_only"] = dict(n=len(s), spearman=float(spearmanr(s.rep_mm, s.d_lobe_maxeq).correlation),
                                         median_ratio=float((s.d_lobe_maxeq / s.rep_mm).median()))
RES["corr"] = cor
rows = []
for k in ["≤4 mm", "5–9 mm", "10–19 mm", "≥20 mm"]:
    s = P[P.size_bin == k]; sl = s[s.rep_lobes != ""]
    rows.append(dict(size_bin=k, n=len(s), rep_mm_med=s.rep_mm.median(), det_maxeq_med=s.d_maxeq.median(),
                     det_maxext_med=s.d_maxext.median(), det_ge3=(s.d_n3 > 0).mean(), n_lobe_stated=len(sl),
                     det_ge3_in_rep_lobe=(sl.d_lobe_maxeq >= 3).mean(), lobe_maxeq_med=sl.d_lobe_maxeq.median(),
                     det_ge_half_rep_in_lobe=(sl.d_lobe_maxeq >= 0.5 * sl.rep_mm).mean()))
pd.DataFrame(rows).to_csv(TB / "q1_size_agreement.csv", index=False)

# ---------------- AUROC helpers
def auc(y, s):
    y = np.asarray(y); return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
def boot(df, sc, yc, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    pids = df.patient_id.values; up = np.unique(pids)
    idx = pd.Series(np.arange(len(df))).groupby(pids).apply(list).to_dict()
    y, s = df[yc].values, df[sc].values
    v = []
    for _ in range(B):
        jj = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if 0 < y[jj].sum() < len(jj):
            v.append(roc_auc_score(y[jj], s[jj]))
    return np.percentile(v, [2.5, 97.5])

small_pos = lambda d: (d.status == "present") & ((d.rep_mm < 5) | (d.rep_mm.isna() & d.millimetric))
neg = lambda d: d.status.isin(["absent", "unmentioned"])
def defs(d):
    """returns dict name -> (mask of rows kept, y)"""
    pres = d.status == "present"
    o = {}
    o["D0 目前標籤（present=1；absent+unmentioned=0）"] = (d.status.isin(["present", "absent", "unmentioned"]), pres)
    o["D1 陽性 vs 明確否認（absent）"] = (d.status.isin(["present", "absent"]), pres)
    o["D2 排除 ≤4 mm 與 millimetric 陽性"] = ((pres & ~small_pos(d)) | neg(d), pres)
    o["D2b 同 D2，再排除鈣化陽性"] = ((pres & ~small_pos(d) & (d.atten != "calcified")) | neg(d), pres)
    o["D3 只留報告 ≥5 mm 陽性（vs 全部陰性）"] = ((pres & (d.rep_mm >= 5)) | neg(d), pres)
    o["D3b 報告 ≥5 mm 陽性 vs 明確否認"] = ((pres & (d.rep_mm >= 5)) | (d.status == "absent"), pres)
    o["D4 只留報告 ≥10 mm 陽性（vs 全部陰性）"] = ((pres & (d.rep_mm >= 10)) | neg(d), pres)
    disputed = (pres & (d.d_n3 == 0)) | (neg(d) & (d.d_hc8 > 0))
    o["D5 剔除偵測器-標籤矛盾例（陽性無 ≥3 mm；陰性有 ≥8 mm 高信心）※循環"] = ((pres | neg(d)) & ~disputed, pres)
    o["D6 D3b 再剔除矛盾例 ※循環"] = (((pres & (d.rep_mm >= 5)) | (d.status == "absent")) & ~disputed, pres)
    return o
MODELS = {"R3": "s_R3", "R3+Sn": "s_R3Sn", "R3+S(GBM)": "s_R3S", "Sn 單獨": "s_Sn", "偵測器最大徑": "d_maxeq"}
rows = []
for dn in defs(tr):
    for mn, sc in MODELS.items():
        r = dict(definition=dn, model=mn)
        for nm, d in (("oof", tr), ("dev", dv)):
            keep, y = defs(d)[dn]
            dd = d[keep].assign(_y=y[keep].astype(int))
            r[f"{nm}_n"], r[f"{nm}_pos"] = len(dd), int(dd._y.sum())
            r[f"{nm}_auc"] = auc(dd._y, dd[sc])
            if nm == "oof" and mn in ("R3", "R3+Sn"):
                lo, hi = boot(dd, sc, "_y", B=500)
                r["oof_lo"], r["oof_hi"] = lo, hi
        rows.append(r)
AU = pd.DataFrame(rows); AU.to_csv(TB / "q3_auroc_clean_definitions.csv", index=False)

# per-stratum AUROC vs ALL negatives (sensitivity-free view)
rows = []
for k in ["≤4 mm", "5–9 mm", "10–19 mm", "≥20 mm", "未寫大小·微小", "未寫大小·其他"]:
    for negset, nmask in (("全部陰性", neg(tr)), ("absent", tr.status == "absent"), ("unmentioned", tr.status == "unmentioned")):
        d = tr[(tr.size_bin == k) | nmask]; y = (d.size_bin == k).astype(int)
        rows.append(dict(pos_stratum=k, neg=negset, n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
                         R3=auc(y, d.s_R3), R3Sn=auc(y, d.s_R3Sn), det=auc(y, d.d_maxeq)))
pd.DataFrame(rows).to_csv(TB / "q3_auroc_by_stratum.csv", index=False)

# ---------------- Q4 detector by kernel / vendor / slice thickness
tr = tr.assign(zbin=pd.cut(tr.zsp, [0, 0.8, 1.25, 1.6, 9], labels=["≤0.8", "0.8–1.25", "1.25–1.6", ">1.6"]).astype(str))
rows = []
for gcol in ("kcat", "vendor", "zbin"):
    for k, s in tr.groupby(gcol):
        if len(s) < 40:
            continue
        p5 = s[(s.status == "present") & (s.rep_mm >= 5)]
        p5l = p5[p5.rep_lobes != ""]
        ab = s[s.status == "absent"]
        k0 = defs(s)["D0 目前標籤（present=1；absent+unmentioned=0）"]; d0 = s[k0[0]]; y0 = k0[1][k0[0]].astype(int)
        k3 = defs(s)["D3b 報告 ≥5 mm 陽性 vs 明確否認"]; d3 = s[k3[0]]; y3 = k3[1][k3[0]].astype(int)
        rows.append(dict(by=gcol, group=k, n=len(s), pos_rate=s.y0.mean(), n_pos5=len(p5), recall3_pos5=(p5.d_n3 > 0).mean(),
                         recall_lobe_pos5=(p5l.d_lobe_maxeq >= 3).mean() if len(p5l) else np.nan,
                         size_ratio_med=(p5.d_maxeq / p5.rep_mm).median(),
                         n_absent=len(ab), fp_hc5_absent=(ab.d_hc5 > 0).mean(), fp_hc8_absent=(ab.d_hc8 > 0).mean(),
                         n3_absent_mean=ab.d_n3.mean(), any_comp_absent=(ab.d_n > 0).mean(),
                         auc_R3_D0=auc(y0, d0.s_R3), auc_det_D0=auc(y0, d0.d_maxeq), auc_R3Sn_D0=auc(y0, d0.s_R3Sn),
                         auc_R3_D3b=auc(y3, d3.s_R3), auc_det_D3b=auc(y3, d3.d_maxeq), n_D3b_pos=int(y3.sum())))
pd.DataFrame(rows).to_csv(TB / "q4_detector_by_scanner.csv", index=False)

# ---------------- detector threshold sweep (sparse probs, p>=.1 stored; includes extrapulmonary components)
rows = []
for t, s in TH.groupby("thr"):
    g = s.groupby("id")
    mx = g.eqd_mm.max().reindex(tr.index).fillna(0)
    n3 = s[s.eqd_mm >= 3].groupby("id").size().reindex(tr.index).fillna(0)
    n5 = s[s.eqd_mm >= 5].groupby("id").size().reindex(tr.index).fillna(0)
    r = dict(thr=t)
    for k in ["≤4 mm", "5–9 mm", "10–19 mm", "未寫大小·微小"]:
        m = tr.size_bin == k
        r[f"recall3_{k}"] = (n3[m] > 0).mean()
    r["absent_any_ge5"] = (n5[tr.status == "absent"] > 0).mean()
    r["absent_mean_n3"] = n3[tr.status == "absent"].mean()
    keep, y = defs(tr)["D0 目前標籤（present=1；absent+unmentioned=0）"]
    r["auc_maxeq_D0"] = auc(y[keep].astype(int), mx[keep])
    r["auc_n3_D0"] = auc(y[keep].astype(int), n3[keep] + mx[keep] / 1000)
    keep, y = defs(tr)["D3b 報告 ≥5 mm 陽性 vs 明確否認"]
    r["auc_maxeq_D3b"] = auc(y[keep].astype(int), mx[keep])
    rows.append(r)
pd.DataFrame(rows).to_csv(TB / "q5_threshold_sweep.csv", index=False)

# ---------------- audit candidates (train only)
rng = np.random.default_rng(20261116)
def pick(df, n):
    return df.loc[rng.choice(df.index, min(n, len(df)), replace=False)] if len(df) else df
G1a = pick(tr[(tr.status == "absent") & (tr.d_hc8 > 0)], 10)
G1b = pick(tr[(tr.status == "unmentioned") & (tr.d_hc8 > 0)], 10)
G2 = pick(tr[(tr.status == "present") & (tr.d_n3 == 0)], 20)
KW = r"nodul|mass|lesion|opacit|granulom|calcif|plaque|lymph|atelect|consolid|ground|densit|metasta|scar|fibro|band|cyst|bulla"
def sents(t):
    return [x.strip() for x in re.split(r"(?<=[.;])\s+", t) if re.search(KW, x, re.I)]
with open(W / "audit_candidates.txt", "w") as f:
    for gname, G in (("G1a 偵測器 ≥8mm 高信心 / 標籤 absent", G1a), ("G1b 偵測器 ≥8mm 高信心 / 標籤 unmentioned", G1b),
                     ("G2 標籤 present / 偵測器無 ≥3mm", G2)):
        f.write(f"\n######## {gname}  (pool n={'?'})\n")
        for i, r in G.iterrows():
            cc = L[L.id == i].sort_values("eqd_mm", ascending=False).head(4)
            f.write(f"\n=== {i} | status={r.status} size_bin={r.size_bin} rep_mm={r.rep_mm} atten={r.atten} lobes={r.rep_lobes} "
                    f"kernel={r.kcat} z={r.zsp} R3={r.s_R3:.2f} flag={r.review_flag}\n")
            f.write(f"  QUOTES: {r.quotes}\n")
            for _, c in cc.iterrows():
                f.write(f"  COMP eqd={c.eqd_mm:.1f} ext={c.ext_max_mm:.1f} pmean={c.pmean:.2f} hu_mean={c.hu_mean:.0f} hu_max={c.hu_max:.0f} lobe={c.lobe_name} xyz=({c.cx:.0f},{c.cy:.0f},{c.cz:.0f})\n")
            f.write("  FIND: " + " | ".join(sents(r.findings)) + "\n")
            f.write("  IMPR: " + " | ".join(sents(r.impression)) + "\n")
pd.concat([G1a.assign(group="G1a"), G1b.assign(group="G1b"), G2.assign(group="G2")])[
    ["group", "status", "size_bin", "rep_mm", "atten", "rep_lobes", "kcat", "d_maxeq", "d_maxext", "d_n3", "s_R3"]].to_csv(W / "audit_ids.csv")
RES["pools"] = dict(G1a=int(((tr.status == "absent") & (tr.d_hc8 > 0)).sum()), n_absent=int((tr.status == "absent").sum()),
                    G1b=int(((tr.status == "unmentioned") & (tr.d_hc8 > 0)).sum()), n_unm=int((tr.status == "unmentioned").sum()),
                    G2=int(((tr.status == "present") & (tr.d_n3 == 0)).sum()), n_present=int((tr.status == "present").sum()))
json.dump(RES, open(W / "res.json", "w"), ensure_ascii=False, indent=1, default=float)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(json.dumps(RES, ensure_ascii=False, indent=1, default=float))
print(T1.round(3).to_string())
print(pd.read_csv(TB / "q1_size_agreement.csv").round(3).to_string())
print(AU.round(3).to_string())
