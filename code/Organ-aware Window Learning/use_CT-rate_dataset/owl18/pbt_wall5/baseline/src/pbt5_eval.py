"""pbt_wall5/baseline eval (copied from pbt3/eval_existing/src/pbt3_eval.py; only change: the evaluated score column `s` is
replaced by the env score CSV/column when given -> the 5 mm baseline or the thin H.B reference go through IDENTICAL
tables t0-t6).  Original docstring follows.
pbt3 eval_existing: re-evaluate the CURRENT best score (opt6 final v6 calibrated, OWL+RADAR stack + opt6 heads; column `s`
of peribronchial_thickening_analysis/work/master.pkl) against the new 3-class 支氣管周圍增厚 labels (pbt3_labels.csv).
No retraining, labels untouched.  train 5-fold OOF = main evidence; dev = direction only.  test_locked never read
(label rows are restricted to master.pkl train/dev volumes immediately after loading).
Writes eval_existing/tables/*.csv, tables/summary.md, logs/eval_out.json"""
import sys, json, os, re
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *

E = os.environ["PBT3_E"]; LD = os.environ.get("PBT3_LD", O + "/pbt3/labels")  # E = output dir (required)
T = E + "/tables/"; os.makedirs(E + "/logs", exist_ok=True)
os.makedirs(T, exist_ok=True)
DONE = json.load(open(LD + "/DONE.json"))
print("DONE.json:", json.dumps(DONE, ensure_ascii=False)[:1500], flush=True)
VERSION = str(DONE.get("version", DONE.get("ver", "?")))

M = pd.read_pickle(FA + "/work/master.pkl")
_SC = os.environ.get("PBT5_SCORE_CSV"); _COL = os.environ.get("PBT5_SCORE_COL"); TAGNAME = os.environ.get("PBT5_TAG", "opt6 final v6 calibrated")
if _SC:
    _x = pd.read_csv(_SC)
    _x = _x.set_index("volume") if "volume" in _x.columns else _x.set_index(_x.columns[0])
    M["s"] = _x.reindex(M.index)[_COL].values.astype(float)
    assert M.s.notna().all(), "score missing for some train/dev rows"
    print("score replaced by", _SC, _COL, flush=True)
L = pd.read_csv(LD + "/pbt3_labels.csv")
idc = "volume" if "volume" in L.columns else L.columns[0]
L = L.set_index(idc)
n_lab_all = len(L)
L = L[L.index.isin(M.index)]                      # train/dev only; any other rows dropped unread-for-analysis
print(f"labels rows {n_lab_all} -> train/dev {len(L)} (master {len(M)})", flush=True)
L = L.rename(columns={c: "L_" + c for c in L.columns})
D = M.join(L, how="left")
Y3 = sorted([c for c in D.columns if re.fullmatch(r"L_y3_L\d+", c)], key=lambda c: int(c.split("_L")[-1]))
LAB = {"L0": "L_y_L0", **{"L" + c.split("_L")[-1]: c for c in Y3}}
VERS = list(LAB)
print("label versions:", LAB, flush=True)
for c in LAB.values():
    D[c] = pd.to_numeric(D[c], errors="coerce")


def as_bool(x):
    if x.dtype == bool:
        return x
    return x.astype(str).str.lower().isin(["1", "1.0", "true", "t", "yes"])


D["L_mild"] = as_bool(D["L_mild"]); D["L_clear"] = as_bool(D["L_clear"])
OUT = {"label_version": VERSION, "done_json": DONE}
OUT["y_L0_vs_master_y_mismatch"] = int(((D.L_y_L0 != D.y) & D.y.notna() & D.L_y_L0.notna()).sum())
if "L_age" in D:
    OUT["age_mismatch"] = int((pd.to_numeric(D.L_age, errors="coerce").sub(D.age).abs() > .5).sum())
if "L_kernel" in D:
    OUT["kernel_mismatch"] = int((D.L_kernel.astype(str) != D.kernel.astype(str)).sum())
for v in VERS:
    OUT["missing_" + v] = int(D[LAB[v]].isna().sum())
print({k: v for k, v in OUT.items() if k != "done_json"}, flush=True)

OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
D["n_oth"] = D[["y_" + f for f in OTH]].fillna(0).sum(1)
D["iso"] = D.n_oth == 0
D["noth_b"] = D.n_oth.clip(upper=5)

tr = D[D.split == "train"].copy(); dv = D[D.split == "dev"].copy()
NB = int(os.environ.get("PBT3_NBOOT", 1000)); OUT["n_boot"] = NB
Wtr = boot_counts(tr.patient_id.values, NB, 0); Wdv = boot_counts(dv.patient_id.values, NB, 1)

# ---------- crosstab of label versions
ct = []
for nm, d in (("train", tr), ("dev", dv)):
    g = d.groupby([d[LAB[v]].fillna(-1) for v in VERS]).size().rename("n").reset_index()
    g.insert(0, "set", nm); ct.append(g)
CT = pd.concat(ct); CT.columns = ["set"] + [LAB[v][2:] for v in VERS] + ["n"]; CT.to_csv(T + "t0_label_crosstab.csv", index=False)
print(CT.to_string(), flush=True)
for nm, d in (("train", tr), ("dev", dv)):
    for c in [LAB[v] for v in VERS[1:]]:
        OUT[f"{nm}_{c}_counts"] = {str(k): int(v) for k, v in d[c].value_counts(dropna=False).items()}
    OUT[f"{nm}_clear_n"] = int(d.L_clear.sum()); OUT[f"{nm}_y0_pos"] = int((d.L_y_L0 == 1).sum())


# ---------- metric helpers
def strata_auc(y, s, st, w=None, minp=20, minn=20):
    """mean of within-stratum AUROC weighted by (weighted) #positives; returns (value, share of positives covered)."""
    w = np.ones(len(y)) if w is None else w
    num = den = tot = 0.
    for k in np.unique(st):
        m = st == k
        wp = (w[m] * (y[m] == 1)).sum(); wn = (w[m] * (y[m] == 0)).sum()
        tot += wp
        if (y[m] == 1).sum() < minp or (y[m] == 0).sum() < minn or wp == 0 or wn == 0:
            continue
        num += auroc(y[m], s[m], w[m]) * wp; den += wp
    return (num / den if den else np.nan), (den / tot if tot else np.nan)


def matched_counts(y, p, age, tol=AGE_TOL):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.0
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]
        near = np.abs(age[c][:, None] - age[neg][None]) <= tol
        d = p[c][:, None] - p[neg][None]
        num += ((d > 0) & near).sum() + 0.5 * ((d == 0) & near).sum(); den += near.sum()
    return num, den


def age_noth_matched(y, p, age, nb):
    num = den = 0.
    for k in np.unique(nb):
        m = nb == k
        a, b = matched_counts(y[m], p[m], age[m]); num += a; den += b
    return num / den if den else np.nan


BOOT = {}


def evaluate(d, W, P, N, key=None, full=True, minp=20):
    """P, N boolean masks over d.  Returns metrics dict; stores bootstrap AUROC (and noth/kernel) vectors under key."""
    P = P.fillna(False).values.astype(bool) if hasattr(P, "fillna") else P
    N = N.fillna(False).values.astype(bool) if hasattr(N, "fillna") else N
    m = (P | N) & d.s.notna().values & ~(P & N)
    y = P[m].astype(float); s = d.s.values[m]; age = d.age.values[m]
    r = {"n陽性": int((y == 1).sum()), "n陰性": int((y == 0).sum())}
    if r["n陽性"] < 5 or r["n陰性"] < 5:
        return r
    r["AUROC"] = auroc(y, s)
    Wm = W[:, m]
    bv = np.array([auroc(y, s, w) for w in Wm]); r["CI_lo"], r["CI_hi"] = np.nanpercentile(bv, [2.5, 97.5])
    ok = ~np.isnan(age)
    r["年齡配對"] = matched_auc(y[ok], s[ok], age[ok])
    if full:
        kern = d.kernel.astype(str).values[m]; nb = d.noth_b.values[m]
        r["kernel層內"], r["kernel涵蓋"] = strata_auc(y, s, kern, minp=minp, minn=minp)
        r["肺病數配對"], r["肺病數涵蓋"] = strata_auc(y, s, nb, minp=5, minn=5)
        r["年齡+肺病數配對"] = age_noth_matched(y[ok], s[ok], age[ok], nb[ok])
        r["5歲層內"] = strat_auc(y, s, age)
        if key is not None:
            BOOT[key] = dict(auc=bv,
                             kern=np.array([strata_auc(y, s, kern, w, minp, minp)[0] for w in Wm]),
                             noth=np.array([strata_auc(y, s, nb, w, 5, 5)[0] for w in Wm]))
    elif key is not None:
        BOOT[key] = dict(auc=bv)
    return r




def masks(d, v):
    c = d[LAB[v]]
    sure = (c == 1) if v == "L0" else (c == 2)
    poss = pd.Series(False, index=d.index) if v == "L0" else (c == 1)
    neg = c == 0
    return sure, poss, neg


rows = []
for setn, d, W in (("OOF", tr, Wtr), ("dev", dv, Wdv)):
    for v in VERS:
        S, Pq, N = masks(d, v)
        lung = d.n_oth > 0
        C = [("主：確定 vs 陰性", S, N, True),
             ("防捷徑：確定 vs 有其他肺病的陰性", S, N & lung, True),
             ("防捷徑：確定（單純，無其他肺病）vs 陰性", S & d.iso, N, True),
             ("防捷徑：確定（單純）vs 無其他肺病的陰性", S & d.iso, N & d.iso, False),
             ("防捷徑：確定（有其他肺病）vs 有其他肺病的陰性", S & lung, N & lung, False),
             ("明確增厚（clear）vs 陰性", S & d.L_clear, N, True),
             ("確定（非輕度）vs 陰性", S & ~d.L_mild, N, False),
             ("確定（輕度字眼）vs 陰性", S & d.L_mild, N, False)]
        if v != "L0":
            C += [("確定 vs 可能", S, Pq, False), ("可能 vs 陰性", Pq, N, True),
                  ("確定＋可能 vs 陰性（可能算陽性）", S | Pq, N, True)]
        for nm, P_, N_, full in C:
            r = {"label": v, "set": setn, "比較": nm}
            r.update(evaluate(d, W, P_, N_, key=(setn, v, nm), full=full))
            rows.append(r); print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
R = pd.DataFrame(rows)

# delta vs L0 (same bootstrap replicates; L0 reference = same contrast under L0, main contrast if absent)
for col, bk in (("AUROC", "auc"), ("kernel層內", "kern"), ("肺病數配對", "noth")):
    R["Δ" + col + "_vs_L0"] = np.nan; R["Δ" + col + "_lo"] = np.nan; R["Δ" + col + "_hi"] = np.nan
for i, r in R.iterrows():
    if r.label == "L0":
        continue
    ref_nm = r["比較"] if (r.set, "L0", r["比較"]) in BOOT else "主：確定 vs 陰性"
    ref = R[(R.set == r.set) & (R.label == "L0") & (R["比較"] == ref_nm)].iloc[0]
    for col, bk in (("AUROC", "auc"), ("kernel層內", "kern"), ("肺病數配對", "noth")):
        a = BOOT.get((r.set, r.label, r["比較"]), {}).get(bk); b = BOOT.get((r.set, "L0", ref_nm), {}).get(bk)
        if a is None or b is None or col not in r or pd.isna(r.get(col)):
            continue
        R.loc[i, "Δ" + col + "_vs_L0"] = r[col] - ref[col]
        R.loc[i, ["Δ" + col + "_lo", "Δ" + col + "_hi"]] = np.nanpercentile(a - b, [2.5, 97.5])
for c in ("年齡配對", "年齡+肺病數配對", "5歲層內"):
    R["Δ" + c + "_vs_L0"] = np.nan
    for i, r in R.iterrows():
        if r.label == "L0" or pd.isna(r.get(c)):
            continue
        ref_nm = r["比較"] if ((R.set == r.set) & (R.label == "L0") & (R["比較"] == r["比較"])).any() else "主：確定 vs 陰性"
        ref = R[(R.set == r.set) & (R.label == "L0") & (R["比較"] == ref_nm)].iloc[0]
        R.loc[i, "Δ" + c + "_vs_L0"] = r[c] - ref[c]
R.to_csv(T + "t1_contrasts.csv", index=False)

# ---------- ordinal concordance (3-class) for L1/L2
for setn, d in (("OOF", tr), ("dev", dv)):
    for v in VERS[1:]:
        c = d[LAB[v]].values; s = d.s.values; num = den = 0.
        for a, b in ((2, 1), (2, 0), (1, 0)):
            m = (c == a) | (c == b); np_ = (c == a).sum() * (c == b).sum()
            num += auroc((c[m] == a).astype(float), s[m]) * np_; den += np_
        OUT[f"{setn}_{v}_ordinal_C"] = num / den

# ---------- per-kernel table
rows = []
for setn, d in (("OOF", tr), ("dev", dv)):
    for k, g in d.groupby("kernel"):
        if len(g) < 300 and setn == "OOF" or len(g) < 100:
            continue
        r = {"set": setn, "kernel": k, "n": len(g)}
        for v in VERS:
            S, Pq, N = masks(g, v); m = (S | N).values
            y = S.values[m].astype(float); s = g.s.values[m]
            r[f"{v}_n確定"] = int(S.sum()); r[f"{v}_盛行率(確定/(確定+陰性))"] = y.mean()
            r[f"{v}_AUROC"] = auroc(y, s) if y.sum() >= 10 else np.nan
            r[f"{v}_年齡配對"] = matched_auc(y, s, g.age.values[m]) if y.sum() >= 10 else np.nan
            if v != "L0":
                r[f"{v}_n可能"] = int(Pq.sum())
        rows.append(r)
K = pd.DataFrame(rows); K.to_csv(T + "t2_kernel.csv", index=False); print(K.round(3).to_string(), flush=True)
for v in VERS:
    S, _, N = masks(tr, v); m = (S | N).values
    yk = pd.Series(S.values[m].astype(float), index=tr.index[m])
    OUT[f"OOF_{v}_kernel_only_auc"] = auroc(yk.values, yk.groupby(tr.kernel[m].astype(str)).transform("mean").values)

# ---------- spec .80 operating point (thresholds from train OOF negatives of each label version)
thr = {}
for v in VERS:
    _, _, N = masks(tr, v); thr[v] = float(np.quantile(tr.s[N], .80))
OUT["thr_spec80"] = thr
rows = []
for setn, d in (("OOF", tr), ("dev", dv)):
    for v in VERS:
        S, Pq, N = masks(d, v)
        for tv in sorted({v, "L0"}):
            t = thr[tv]
            r = {"set": setn, "label": v, "門檻來源": f"{tv} 陰性 spec .80 ({t:.4f})",
                 "敏感度_確定": (d.s[S] >= t).mean(), "特異度_陰性": (d.s[N] < t).mean(),
                 "誤判率_陰性": (d.s[N] >= t).mean(),
                 "誤判率_有其他肺病陰性": (d.s[N & (d.n_oth > 0)] >= t).mean(),
                 "誤判率_無其他肺病陰性": (d.s[N & d.iso] >= t).mean(),
                 "敏感度_確定單純": (d.s[S & d.iso] >= t).mean(), "敏感度_確定有肺病": (d.s[S & (d.n_oth > 0)] >= t).mean(),
                 "敏感度_clear": (d.s[S & d.L_clear] >= t).mean(),
                 "可能_高於門檻比例": (d.s[Pq] >= t).mean() if Pq.sum() else np.nan,
                 "n確定": int(S.sum()), "n陰性": int(N.sum()), "n可能": int(Pq.sum())}
            rows.append(r)
S80 = pd.DataFrame(rows); S80.to_csv(T + "t3_spec80.csv", index=False); print(S80.round(3).to_string(), flush=True)

# ---------- score distribution by group
rows = []
negall = {v: tr.s[masks(tr, v)[2]].values for v in VERS}
for setn, d in (("OOF", tr), ("dev", dv)):
    for v in VERS:
        S, Pq, N = masks(d, v); lung = d.n_oth > 0
        G = [("確定", S), ("確定：單純", S & d.iso), ("確定：有其他肺病", S & lung), ("確定：clear", S & d.L_clear),
             ("確定：輕度字眼", S & d.L_mild), ("可能", Pq), ("陰性", N), ("陰性：有其他肺病", N & lung), ("陰性：無其他肺病", N & d.iso)]
        for nm, m in G:
            x = d.s[m].values
            if len(x) == 0:
                continue
            rows.append({"set": setn, "label": v, "組": nm, "n": len(x), "年齡中位數": d.age[m].median(),
                         "平均其他肺病數": d.n_oth[m].mean(), "分數平均": x.mean(), "分數中位數": np.median(x),
                         "Q1": np.quantile(x, .25), "Q3": np.quantile(x, .75),
                         "中位數在train陰性的百分位": (negall[v] < np.median(x)).mean(),
                         "≥L0門檻比例": (x >= thr["L0"]).mean()})
G = pd.DataFrame(rows); G.to_csv(T + "t4_group_scores.csv", index=False); print(G.round(3).to_string(), flush=True)

# ---------- t5 proxy (no-image) models: does the label change reward co-label shortcuts as much as the score?
from sklearn.linear_model import LogisticRegression
oth17 = [f for f in FINDINGS if f != F]


def cv_proxy(X, y, fo):
    oof = np.full(len(y), np.nan)
    for k in np.unique(fo):
        m = fo == k
        oof[m] = LogisticRegression(max_iter=3000).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return oof


rows = []
for v in VERS:
    S, _, N = masks(tr, v); m = ((S | N).values) & tr.s.notna().values
    d = tr[m]; y = S.values[m].astype(int); fo = d.fold.values
    Xl = d[["y_" + f for f in oth17]].fillna(0).values
    Xs = logit(d[["s_" + f for f in oth17]].values); ag = d.age.fillna(50).values[:, None] / 50
    P1 = cv_proxy(Xl, y, fo); P2 = cv_proxy(Xs, y, fo); P3 = cv_proxy(np.c_[Xs, ag], y, fo)
    P4 = cv_proxy(np.c_[Xs, ag, logit(d.s.values)], y, fo)
    dec = pd.qcut(pd.Series(P3).rank(method="first"), 10, labels=False).values
    pat = d[["y_" + f for f in OTH]].fillna(0).astype(int).astype(str).agg("".join, axis=1).values
    yf = y.astype(float)
    r = {"label": v, "n確定": int(y.sum()), "n陰性": int((y == 0).sum()), "本類分數AUROC": auroc(yf, d.s.values),
         "proxy_其他17類真實標籤(不看影像)": auroc(yf, P1), "proxy_其他17類模型分數": auroc(yf, P2),
         "proxy_其他17類分數+年齡": auroc(yf, P3), "本類分數+proxy(17類分數+年齡)": auroc(yf, P4)}
    r["本類分數_在proxy十分位層內"], _ = strata_auc(yf, d.s.values, dec, minp=10, minn=10)
    r["本類分數_其他肺病標籤組合相同層內"], r["組合層涵蓋"] = strata_auc(yf, d.s.values, pat, minp=5, minn=5)
    rows.append(r)
P5 = pd.DataFrame(rows)
for c in P5.columns[3:]:
    if c != "組合層涵蓋":
        P5["Δ" + c] = P5[c] - P5[c].iloc[0]
P5.to_csv(T + "t5_proxy_shortcut.csv", index=False); print(P5.round(4).to_string(), flush=True)

# ---------- t6 where does the gain come from (negative-side vs positive-side, and by "possible" reason)
rows = []
S0, _, N0 = masks(tr, "L0"); base = auroc(np.r_[np.ones(S0.sum()), np.zeros(N0.sum())], np.r_[tr.s[S0], tr.s[N0]])


def a2(Pm, Nm):
    return auroc(np.r_[np.ones(Pm.sum()), np.zeros(Nm.sum())], np.r_[tr.s[Pm], tr.s[Nm]])


for v in VERS[1:]:
    S, Pq, N = masks(tr, v)
    rows.append({"label": v, "項目": "全部改動（確定 vs 陰性）", "n": int(S.sum()), "AUROC": a2(S, N), "ΔvsL0": a2(S, N) - base})
    rows.append({"label": v, "項目": "只改陰性側（L0 陽性 vs 新陰性）", "n": int(N.sum()), "AUROC": a2(S0, N), "ΔvsL0": a2(S0, N) - base})
    rows.append({"label": v, "項目": "只改陽性側（新確定 vs L0 陰性）", "n": int(S.sum()), "AUROC": a2(S, N0), "ΔvsL0": a2(S, N0) - base})
    mv = N0 & (Pq | S)
    rows.append({"label": v, "項目": "L0 陰性→可能（移出）", "n": int(mv.sum()), "平均分數": tr.s[mv].mean(), "L0陽性對此組AUROC": a2(S0, mv)})
    mvp = S0 & ~S
    rows.append({"label": v, "項目": "L0 陽性→可能（移出）", "n": int(mvp.sum()), "平均分數": tr.s[mvp].mean(), "此組對L0陰性AUROC": a2(mvp, N0)})
    rcols = [c for c in tr.columns if (c.startswith("L_r3_") if v == "L3" else (c.startswith("L_r_")))]
    for c in rcols:
        g = mv & (pd.to_numeric(tr[c], errors="coerce").fillna(0) > 0)
        if g.sum() < 20:
            continue
        rows.append({"label": v, "項目": f"移出原因 {c[2:]}", "n": int(g.sum()), "平均分數": tr.s[g].mean(),
                     "L0陽性對此組AUROC": a2(S0, g), "只移出此組的ΔvsL0": a2(S0, N0 & ~g) - base,
                     "此組平均其他肺病數": tr.n_oth[g].mean()})
G6 = pd.DataFrame(rows); G6.to_csv(T + "t6_gain_decomposition.csv", index=False); print(G6.round(4).to_string(), flush=True)

# ---------- summary markdown
def cell(r, c, ci=False):
    if c not in r or pd.isna(r[c]):
        return "–"
    s = fmt(r[c])
    if ci and "CI_lo" in r and pd.notna(r["CI_lo"]):
        s += f" [{fmt(r['CI_lo'])}, {fmt(r['CI_hi'])}]"
    return s


L_ = [f"# 支氣管周圍增厚分數（{TAGNAME}）× 三分類標籤 L0–L3", "",
      f"標籤版本：{VERSION}（DONE.json）；train OOF 為主、dev 只看方向；test_locked 未讀。", "",
      "| 比較 | 標籤 | OOF n陽/陰 | OOF AUROC [95% CI] | ΔAUROC vs L0 [CI] | 年齡配對 | kernel 層內 | 肺病數配對 | 年齡+肺病數配對 | dev AUROC | dev 年齡配對 |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for nm in R["比較"].unique():
    for v in VERS:
        o = R[(R.set == "OOF") & (R.label == v) & (R["比較"] == nm)]
        dd = R[(R.set == "dev") & (R.label == v) & (R["比較"] == nm)]
        if o.empty:
            continue
        o = o.iloc[0]; dd = dd.iloc[0] if len(dd) else pd.Series(dtype=float)
        dl = "–" if pd.isna(o.get("ΔAUROC_vs_L0")) else f"{o['ΔAUROC_vs_L0']:+.3f} [{o['ΔAUROC_lo']:+.3f}, {o['ΔAUROC_hi']:+.3f}]"
        L_.append(f"| {nm} | {v} | {o['n陽性']}/{o['n陰性']} | {cell(o, 'AUROC', True)} | {dl} | {cell(o, '年齡配對')} | "
                  f"{cell(o, 'kernel層內')} | {cell(o, '肺病數配對')} | {cell(o, '年齡+肺病數配對')} | {cell(dd, 'AUROC')} | {cell(dd, '年齡配對')} |")
L_ += ["", "ordinal C（3 級一致性）：" + ", ".join(f"{k}={v:.3f}" for k, v in OUT.items() if k.endswith("ordinal_C")), "",
       "## spec .80", md_table(S80[["set", "label", "門檻來源", "敏感度_確定", "特異度_陰性", "誤判率_有其他肺病陰性", "誤判率_無其他肺病陰性",
                                   "敏感度_確定單純", "敏感度_clear", "可能_高於門檻比例"]]),
       "", "## 各組分數（train OOF）", md_table(G[G.set == "OOF"].drop(columns="set")),
       "", "## 不看影像的 proxy 與層內 AUROC（train OOF）", md_table(P5), "", "## 增益來源拆解（train OOF）", md_table(G6)]
open(T + "summary.md", "w").write("\n".join(L_))
OUT["versions"] = VERS
json.dump(OUT, open(E + "/logs/eval_out.json", "w"), ensure_ascii=False, indent=1, default=float)
print("\n".join(L_[:60]), flush=True)
print("DONE ok")
