"""pbt_wall5 measure evaluation: 5 mm-sim wall features vs thin-slice wall features on the SAME ids (train only; labels
read-only; test_locked / official valid never read; dev ids are measured but not used here).
Groups / contrasts = pbt_wall/measure/src/eval_pilot.py:
  C1 確定(clear) vs 無肺病陰性 ; C2 確定 vs unmentioned 共病陰性 (C2a 支擴 / C2b 肺氣腫)
AUROC: pooled, kernel-stratified (pos-neg pairs in the same kernel), kernel + age (|dage| <= 5 y);
paired 95% CI: 1,000 patient-cluster bootstraps, the SAME resample for thin and 5 mm -> Δ(5mm - thin) CI.
Case sets: "same3567" = train ids of the 3,567 with both thin and 5 mm features; "pilot143" = the pilot-303 overlap.
Incremental (incr_pilot.py recipe, pre-specified 5 wall features, z within kernel, 20 x 5-fold LR):
  H·B only / H·B + wall(thin) / H·B + wall(5mm) / wall only; also the 5 mm baseline (pbt_wall5/baseline) if its OOF exists.
Writes tables/{features_same.csv, auc5_vs_thin.csv, auc5_vs_thin_by_kernel.csv, agreement_thin_vs_5mm.csv,
incremental5.csv, qc50_decomposition.csv, timing5.csv}, figs/*.png."""
import glob, json, os, sys
import numpy as np, pandas as pd
O = "/media/daikso/Tony/CT-rate/owl18"
ME = O + "/pbt_wall5/measure"
THIN = O + "/pbt_wall/measure/work/feat"
T0 = ME + "/tables/"
T = T0 + os.environ.get("OUTSUB", "")          # OUTSUB=full_train/ -> separate output folder for the later full run
FG = ME + "/figs/" + os.environ.get("OUTSUB", "")
os.makedirs(T, exist_ok=True); os.makedirs(FG, exist_ok=True)
rng = np.random.default_rng(0)
NB = int(os.environ.get("NBOOT", "1000"))


def load_feats(d):
    rows, tms = [], []
    for f in glob.glob(d + "/*.json"):
        j = json.load(open(f))
        if j.get("status") != "ok":
            continue
        rows.append(dict(volume=j["volume"], **{k: (np.nan if v is None else v) for k, v in j["feat"].items()},
                         max_gen=j["meta"]["max_gen"], n_branch_graph=j["meta"]["n_branch"]))
        tms.append(dict(volume=j["volume"], **{k: v for k, v in j["tm"].items() if isinstance(v, (int, float))}))
    return pd.DataFrame(rows).set_index("volume"), pd.DataFrame(tms).set_index("volume")


man = pd.read_csv(T0 + "manifest_3567.csv", index_col="volume")
assert not man.index.str.startswith(("test", "valid")).any()
F5, TM5 = load_feats(ME + "/work/feat")
FT, _ = load_feats(THIN)
ids = man.index[man.index.isin(F5.index) & man.index.isin(FT.index)]
print("5mm feats", len(F5), "thin feats", len(FT), "both (3567)", len(ids))

NEW = ["Pi10", "Pi10int", "WT_all", "WT_d1_3", "WT_d3_5", "WTint_all", "WTint_d1_3", "WTint_d3_5", "WAp_all", "WAp_d1_3",
       "WAp_d3_5", "WTr_all", "WT_p90", "WTint_p90", "WT_at_Di3", "WTint_at_Di3", "WT_Da", "WTint_Da", "Do_Da", "Di_Da",
       "Do_Da_gt1", "Di_Da_gt1", "Pp_all", "Pp_d1_3", "mWT_all", "Di_all", "n_xs", "B_med"]
ZH = {"Pi10": "Pi10（FWHM）", "Pi10int": "Pi10（積分法）", "WT_all": "WT FWHM 全部", "WT_d1_3": "WT FWHM 內徑1–3mm",
      "WT_d3_5": "WT FWHM 內徑3–5mm", "WTint_all": "WT 積分 全部", "WTint_d1_3": "WT 積分 內徑1–3mm",
      "WTint_d3_5": "WT 積分 內徑3–5mm", "WAp_all": "WA% 全部", "WAp_d1_3": "WA% 1–3mm", "WAp_d3_5": "WA% 3–5mm",
      "WTr_all": "WT/外徑", "WT_p90": "WT FWHM p90", "WTint_p90": "WT 積分 p90", "WT_at_Di3": "WT@內徑3mm（回歸）",
      "WTint_at_Di3": "WT積分@內徑3mm", "WT_Da": "WT/伴行動脈徑", "WTint_Da": "WT積分/伴行動脈徑", "Do_Da": "外徑/動脈徑",
      "Di_Da": "內徑/動脈徑", "Do_Da_gt1": "外徑>動脈 比例", "Di_Da_gt1": "內徑>動脈 比例", "Pp_all": "壁峰值HU−背景",
      "Pp_d1_3": "壁峰值HU−背景 1–3mm", "mWT_all": "TS 壁標籤 EDT 壁厚", "Di_all": "內徑中位", "n_xs": "有效剖面數",
      "B_med": "壁外背景HU"}
D = man.loc[ids, ["split", "patient_id", "age", "kernel", "group", "comorbid", "in_pilot303"]].copy()
for f in NEW:
    D["thin_" + f] = FT[f].reindex(ids) if f in FT else np.nan
    D["mm5_" + f] = F5[f].reindex(ids) if f in F5 else np.nan
H = pd.read_csv(O + "/pbt3/train3/oof/scores_train_oof_and_dev.csv", index_col=0)
D["ref_HB_oof"] = H.H_B_p.reindex(ids)
B5 = None
for p in sorted(glob.glob(O + "/pbt_wall5/baseline/oof/*.csv")):
    try:
        x = pd.read_csv(p, index_col=0)
    except Exception:
        continue
    num = [c for c in x.columns if x[c].dtype.kind == "f" and x[c].between(0, 1).all() and "y" not in c.lower()]
    if len(x.index.intersection(ids)) > 1000 and num:
        B5 = (p, num); break
D.to_csv(T + "features_same.csv")
Dt = D[(D.split == "train") & D.kernel.notna() & D.age.notna()]   # kernel / age needed for the stratified AUROCs
POS = Dt[Dt.group == "pos_definite_clear"]
CON = [("C1 確定 vs 無肺病陰性", Dt[Dt.group == "neg_clean"]),
       ("C2 確定 vs 共病unmentioned", Dt[Dt.group == "unment_comorbid"]),
       ("C2a 確定 vs 支擴unmentioned", Dt[(Dt.group == "unment_comorbid") & (Dt.comorbid == "bronchiectasis")]),
       ("C2b 確定 vs 肺氣腫unmentioned", Dt[(Dt.group == "unment_comorbid") & (Dt.comorbid == "emphysema")])]


def wauc(G, W):
    s = W.sum()
    return (W * G).sum() / s if s > 0 else np.nan


def paired(p, n, f, nboot=NB):
    """AUROCs for thin_f and mm5_f on the same pos/neg cases (both non-missing) + paired patient bootstrap."""
    cols = ["thin_" + f, "mm5_" + f]
    p = p.dropna(subset=cols); n = n.dropna(subset=cols)
    if len(p) < 10 or len(n) < 10:
        return {}
    Wk = (p.kernel.to_numpy(str)[:, None] == n.kernel.to_numpy(str)[None, :]).astype(float)
    Wa = Wk * (np.abs(p.age.to_numpy(float)[:, None] - n.age.to_numpy(float)[None, :]) <= 5)
    o = dict(n_pos=len(p), n_neg=len(n), pairs_kernel_age=int(Wa.sum()))
    Gs = {}
    for c, tag in zip(cols, ("thin", "5mm")):
        d = p[c].to_numpy(float)[:, None] - n[c].to_numpy(float)[None, :]
        G = (d > 0) + 0.5 * (d == 0)
        Gs[tag] = G
        o[f"{tag}_pooled"] = G.mean(); o[f"{tag}_kernel"] = wauc(G, Wk); o[f"{tag}_kernel_age"] = wauc(G, Wa)
    o["d_kernel"] = o["5mm_kernel"] - o["thin_kernel"]; o["d_kernel_age"] = o["5mm_kernel_age"] - o["thin_kernel_age"]
    pats = pd.Index(pd.concat([p.patient_id, n.patient_id]).unique())
    ip = pats.get_indexer(p.patient_id); inn = pats.get_indexer(n.patient_id)
    bt, b5, bk_t, bk_5 = [], [], [], []
    for _ in range(nboot):
        c = np.bincount(rng.integers(0, len(pats), len(pats)), minlength=len(pats)).astype(float)
        Wb = Wa * c[ip][:, None] * c[inn][None, :]
        Wkb = Wk * c[ip][:, None] * c[inn][None, :]
        bt.append(wauc(Gs["thin"], Wb)); b5.append(wauc(Gs["5mm"], Wb))
        bk_t.append(wauc(Gs["thin"], Wkb)); bk_5.append(wauc(Gs["5mm"], Wkb))
    bt, b5, bk_t, bk_5 = map(np.array, (bt, b5, bk_t, bk_5))
    q = lambda x: np.nanpercentile(x, [2.5, 97.5])
    o["thin_ka_lo"], o["thin_ka_hi"] = q(bt); o["5mm_ka_lo"], o["5mm_ka_hi"] = q(b5)
    o["d_ka_lo"], o["d_ka_hi"] = q(b5 - bt)
    o["thin_k_lo"], o["thin_k_hi"] = q(bk_t); o["5mm_k_lo"], o["5mm_k_hi"] = q(bk_5)
    o["d_k_lo"], o["d_k_hi"] = q(bk_5 - bk_t)
    # direction-free separation |AUC-.5| (a feature may flip sign at 5 mm)
    return o


R = []
for sname, sub in [("same3567", Dt), ("pilot143", Dt[Dt.in_pilot303])]:
    pp = POS[POS.index.isin(sub.index)]
    for cname, neg in CON:
        nn = neg[neg.index.isin(sub.index)]
        for f in NEW:
            o = paired(pp, nn, f, nboot=NB if sname == "same3567" else 500)
            if o:
                R.append(dict(caseset=sname, contrast=cname, feature=f, name=ZH.get(f, f), **o))
A = pd.DataFrame(R)
A.to_csv(T + "auc5_vs_thin.csv", index=False)
pd.set_option("display.width", 260)
for (s, c), a in A.groupby(["caseset", "contrast"], sort=False):
    a = a.assign(sep_thin=(a.thin_kernel_age - .5).abs()).sort_values("sep_thin", ascending=False)
    print(f"\n== {s} | {c}")
    print(a[["name", "n_pos", "n_neg", "thin_kernel", "5mm_kernel", "d_kernel", "thin_kernel_age", "thin_ka_lo", "thin_ka_hi",
             "5mm_kernel_age", "5mm_ka_lo", "5mm_ka_hi", "d_kernel_age", "d_ka_lo", "d_ka_hi"]].round(3).head(16).to_string(index=False))

# ---------------- per-kernel AUROC (key features)
def auc_plain(a, b):
    d = a[:, None] - b[None, :]
    return ((d > 0) + 0.5 * (d == 0)).mean()


K = []
for cname, neg in CON[:2]:
    for k in sorted(Dt.kernel.dropna().unique()):
        for f in ["Pi10int", "WTint_d1_3", "WTint_all", "WTint_p90", "WTint_Da", "WT_d1_3", "WAp_d1_3", "Pp_all", "Do_Da"]:
            for tag in ("thin", "mm5"):
                p = POS[POS.kernel == k][[f"thin_{f}", f"mm5_{f}"]].dropna()[f"{tag}_{f}"]
                n = neg[neg.kernel == k][[f"thin_{f}", f"mm5_{f}"]].dropna()[f"{tag}_{f}"]
                if len(p) >= 8 and len(n) >= 8:
                    K.append(dict(contrast=cname, kernel=k, feature=f, name=ZH[f], src="thin" if tag == "thin" else "5mm",
                                  n_pos=len(p), n_neg=len(n), AUC=auc_plain(p.to_numpy(float), n.to_numpy(float))))
KK = pd.DataFrame(K)
if len(KK):
    KK = KK.pivot_table(index=["contrast", "kernel", "feature", "name", "n_pos", "n_neg"], columns="src", values="AUC").reset_index()
    KK["d"] = KK["5mm"] - KK["thin"]
KK.to_csv(T + "auc5_vs_thin_by_kernel.csv", index=False)

# ---------------- agreement thin vs 5 mm (all measured ids incl. dev; no labels)
ag = []
allid = man.index[man.index.isin(F5.index) & man.index.isin(FT.index)]
for f in NEW:
    if f not in F5 or f not in FT:
        continue
    a, b = FT[f].reindex(allid), F5[f].reindex(allid)
    ok = a.notna() & b.notna()
    ag.append(dict(feature=f, name=ZH[f], n=int(ok.sum()), n_thin=int(a.notna().sum()), n_5mm=int(b.notna().sum()),
                   med_thin=a[ok].median(), med_5mm=b[ok].median(), med_diff=(b - a)[ok].median(),
                   spearman=a[ok].corr(b[ok], method="spearman"),
                   spearman_within_kernel=pd.concat([a[ok], b[ok], man.kernel.reindex(allid)[ok]], axis=1, keys=["a", "b", "k"])
                   .groupby("k").apply(lambda g: g.a.corr(g.b, method="spearman") if len(g) > 20 else np.nan).median()))
AG = pd.DataFrame(ag); AG.to_csv(T + "agreement_thin_vs_5mm.csv", index=False)
print("\nagreement\n", AG.round(3).to_string(index=False))
TM5.describe().round(2).to_csv(T + "timing5.csv")

# ---------------- incremental over H·B (incr_pilot.py recipe)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
WALL = ["WTint_Da", "WTint_p90", "Pi10int", "Pp_all", "WAp_d1_3"]
X = Dt.copy()
X["lhb"] = np.log(X.ref_HB_oof / (1 - X.ref_HB_oof))
base_cols = {"H·B": "lhb"}
if B5 is not None:
    bx = pd.read_csv(B5[0], index_col=0)
    for c in B5[1][:3]:
        X["b5_" + c] = np.log(np.clip(bx[c].reindex(X.index), 1e-6, 1 - 1e-6) / (1 - np.clip(bx[c].reindex(X.index), 1e-6, 1 - 1e-6)))
        base_cols[f"5mm 基準 {c}"] = "b5_" + c
zc = [f"{t}_{c}" for t in ("thin", "mm5") for c in WALL] + list(base_cols.values())
for c in zc:
    X[c + "_z"] = X.groupby("kernel")[c].transform(lambda s: (s - s.median()) / (s.std() + 1e-9))


def kauc(y, s, k, a, age_tol=None, w=None):
    y, s, k, a = map(np.asarray, (y, s, k, a)); P = y == 1; N = y == 0
    d = s[P][:, None] - s[N][None]; W = (k[P][:, None] == k[N][None]).astype(float)
    if age_tol: W *= np.abs(a[P][:, None] - a[N][None]) <= age_tol
    if w is not None: W = W * w[P][:, None] * w[N][None, :]
    return (W * ((d > 0) + .5 * (d == 0))).sum() / W.sum()


rows = []
for cname, neg in [("C1 確定 vs 無肺病陰性", "neg_clean"), ("C2 確定 vs 共病unmentioned", "unment_comorbid")]:
    d = X[X.group.isin(["pos_definite_clear", neg])].copy()
    d = d[d[[b + "_z" for b in base_cols.values()]].notna().all(1)]
    d["y"] = (d.group == "pos_definite_clear").astype(int)
    zc_ = [c + "_z" for c in zc if c not in base_cols.values()]
    d[zc_] = d[zc_].fillna(0)
    sets = {}
    for bn, bc in base_cols.items():
        sets[f"{bn} only"] = [bc + "_z"]
        sets[f"{bn} + wall5(thin)"] = [bc + "_z"] + [f"thin_{c}_z" for c in WALL]
        sets[f"{bn} + wall5(5mm)"] = [bc + "_z"] + [f"mm5_{c}_z" for c in WALL]
    sets["wall5(thin) only"] = [f"thin_{c}_z" for c in WALL]
    sets["wall5(5mm) only"] = [f"mm5_{c}_z" for c in WALL]
    OOF = {}
    for nm, cols in sets.items():
        ka, kaa, oo = [], [], np.zeros(len(d))
        for rep in range(20):
            oof = np.zeros(len(d))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(d, d.y):
                m = LogisticRegression(C=1.0, max_iter=1000).fit(d.iloc[tr][cols], d.y.iloc[tr])
                oof[te] = m.decision_function(d.iloc[te][cols])
            ka.append(kauc(d.y, oof, d.kernel, d.age)); kaa.append(kauc(d.y, oof, d.kernel, d.age, 5)); oo += oof / 20
        OOF[nm] = oo
        rows.append(dict(contrast=cname, model=nm, n_pos=int(d.y.sum()), n_neg=int((1 - d.y).sum()), AUC_kernel=np.mean(ka),
                         AUC_kernel_age=np.mean(kaa), sd_rep=np.std(kaa)))
    # paired bootstrap of Δ (rep-averaged OOF) vs the base-only model
    pats = pd.Index(d.patient_id.unique()); ip = pats.get_indexer(d.patient_id)
    BW = [np.bincount(rng.integers(0, len(pats), len(pats)), minlength=len(pats))[ip].astype(float) for _ in range(NB)]
    for r in rows:
        if r["contrast"] != cname:
            continue
        bn = next((b for b in base_cols if r["model"].startswith(b + " ")), None)
        ref = f"{bn} only" if bn else "H·B only"
        if r["model"] == ref:
            continue
        dd = [kauc(d.y, OOF[r["model"]], d.kernel, d.age, 5, w) - kauc(d.y, OOF[ref], d.kernel, d.age, 5, w) for w in BW[:300]]
        r["vs"] = ref
        r["d_ka_avgOOF"] = kauc(d.y, OOF[r["model"]], d.kernel, d.age, 5) - kauc(d.y, OOF[ref], d.kernel, d.age, 5)
        r["d_lo"], r["d_hi"] = np.percentile(dd, [2.5, 97.5])
R2 = pd.DataFrame(rows); R2.to_csv(T + "incremental5.csv", index=False)
print("\nincremental\n", R2.round(3).to_string(index=False))
if B5:
    print("5mm baseline used:", B5)

# ---------------- QC decomposition (ids_qc50; native thin / thin on VS / 5mm image + thin seg / thin image + 5mm seg / 5mm)
arms = {"thin_native": THIN, "thin_VS": ME + "/work/feat_thinvs", "img5_segthin": ME + "/work/feat_img5",
        "imgthin_seg5": ME + "/work/feat_seg5", "5mm": ME + "/work/feat"}
Q = {k: load_feats(v)[0] for k, v in arms.items() if os.path.isdir(v) and glob.glob(v + "/*.json")}
if "thin_VS" in Q:
    qids = Q["thin_VS"].index
    rows = []
    for f in ["WT_all", "WT_d1_3", "WTint_all", "WTint_d1_3", "WTint_p90", "Pi10", "Pi10int", "WAp_all", "Pp_all", "WT_Da",
              "WTint_Da", "Do_Da", "Di_all", "n_xs", "n_art_pairs"]:
        ref = Q["thin_native"][f].reindex(qids) if f in Q["thin_native"] else None
        for k, q in Q.items():
            if f not in q:
                continue
            v = q[f].reindex(qids)
            ok = v.notna() & ref.notna()
            rows.append(dict(feature=f, name=ZH.get(f, f), arm=k, n=int(ok.sum()), median=v[ok].median(),
                             med_diff_vs_native=(v - ref)[ok].median(), spearman_vs_native=v[ok].corr(ref[ok], method="spearman")))
    QC = pd.DataFrame(rows); QC.to_csv(T + "qc50_decomposition.csv", index=False)
    print("\nQC50\n", QC.pivot_table(index=["feature"], columns="arm", values="med_diff_vs_native").round(3).to_string())
    print(QC.pivot_table(index=["feature"], columns="arm", values="spearman_vs_native").round(2).to_string())

# ---------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
CT_, C5 = "#2a78d6", "#eb6834"
a = A[(A.caseset == "same3567")]
for cname in a.contrast.unique()[:2]:
    b = a[a.contrast == cname].copy()
    b["sep"] = (b.thin_kernel_age - .5).abs().clip(lower=(b["5mm_kernel_age"] - .5).abs())
    b = b.sort_values("sep", ascending=True).tail(16)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    y = np.arange(len(b))
    for off, tag, col, lab in [(-.17, "thin", CT_, "薄切"), (.17, "5mm", C5, "5 mm 模擬")]:
        ax.errorbar(b[f"{tag}_kernel_age"], y + off, xerr=[b[f"{tag}_kernel_age"] - b[f"{tag}_ka_lo"], b[f"{tag}_ka_hi"] - b[f"{tag}_kernel_age"]],
                    fmt="o", ms=6, color=col, ecolor=col, elinewidth=1.5, capsize=0, label=lab)
    ax.axvline(.5, color="#888888", lw=1, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(b.name); ax.set_xlabel("AUROC（kernel 層內＋年齡 ±5 歲；95% CI）")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color="#e5e5e5", lw=.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"{cname}：單一壁特徵，薄切 vs 5 mm（同一批病例 n={int(b.n_pos.iat[0])}/{int(b.n_neg.iat[0])}）", loc="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(FG + f"auc5_vs_thin_{cname[:2]}.png", dpi=130); plt.close(fig)
fig, axs = plt.subplots(2, 3, figsize=(12, 7.5))
for ax, f in zip(axs.ravel(), ["WTint_all", "WT_all", "Pi10int", "WAp_all", "WTint_Da", "Pp_all"]):
    s = D[[f"thin_{f}", f"mm5_{f}", "group"]].dropna()
    for g, col, lab in [("neg_clean", "#1baf7a", "無肺病陰性"), ("unment_comorbid", C5, "共病 unmentioned"), ("pos_definite_clear", CT_, "確定")]:
        z = s[s.group == g]
        ax.scatter(z[f"thin_{f}"], z[f"mm5_{f}"], s=6, alpha=.45, color=col, edgecolor="none", label=lab)
    lo, hi = np.nanpercentile(s[[f"thin_{f}", f"mm5_{f}"]].values, [1, 99])
    ax.plot([lo, hi], [lo, hi], color="#888888", lw=1, ls="--"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    r = s[f"thin_{f}"].corr(s[f"mm5_{f}"], method="spearman")
    ax.set_title(f"{ZH[f]}（Spearman {r:.2f}）", loc="left", fontsize=10); ax.set_xlabel("薄切"); ax.set_ylabel("5 mm 模擬")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e5e5e5", lw=.6)
axs[0, 0].legend(frameon=False, fontsize=8, markerscale=2)
fig.tight_layout(); fig.savefig(FG + "thin_vs_5mm_scatter.png", dpi=130); plt.close(fig)
print("done")
