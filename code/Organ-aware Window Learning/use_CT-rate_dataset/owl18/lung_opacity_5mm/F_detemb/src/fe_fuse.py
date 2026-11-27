"""肺浸潤 F_detemb step 2: stack 5 mm nodule-detector ENCODER embeddings (whole-lung pools) with the current 5 mm score.
Rows: train = det5mm/lists/rest_clean_ids.txt (patients NOT in the det5v2 fine-tune batch1_5k; asserted), dev = 2,384 (once).
Base s5 = redo5mm/atelectasis/opt6_5mm/final lung_opacity (pure 5 mm, OOF on split.csv folds).
Agent C features (5 mm detector stats + nod5 log-probs) are rebuilt from C's work/det_feats.pkl for the "with C" arms.
Embedding blocks: StandardScaler -> PCA(k) fitted INSIDE each training fold only (dev: fitted on all train rows).
Hyper-parameters (k, C) chosen on train OOF; dev scored once with the chosen setting.  No relabeling.
test_locked / official valid never opened (audit hook)."""
import json, os, sys, pickle
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

O = "/media/daikso/Tony/CT-rate/owl18"
FD = O + "/lung_opacity_5mm/F_detemb"
CD = O + "/lung_opacity_5mm/C_detector"
F = "lung_opacity"
S5 = O + "/redo5mm/atelectasis/opt6_5mm/final"
sys.path.insert(0, O + "/septal_5mm/A_scores/src")
from sa_common import auroc, matched_auc, boot_counts, logit, fmt  # noqa: E402

FORBID = ("test_locked", "/CTDATA", "/ft_cache/", "/opt6/final", "/owl_probe/", "lung_opacity_analysis/work", "master.pkl",
          "nodule_enc/cases", "det5mm/cases", "/masks/")


def guard():
    def _a(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.fsdecode(args[0])
            for f in FORBID:
                if f in p:
                    raise PermissionError("forbidden path " + p)
    sys.addaudithook(_a)


guard()
sp = pd.read_csv(O + "/split.csv").set_index("volume")
rest = set(l.strip() for l in open(O + "/det5mm/lists/rest_clean_ids.txt") if l.strip())
b1_pid = set(pd.read_csv(O + "/nod5/det5mm_ft/lists/batch1_5k.csv").patient_id)
E = pd.read_pickle(FD + "/work/emb_lung.pkl")
X = pd.read_pickle(CD + "/work/det_feats.pkl")
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume", usecols=["volume", F])[F]
so = pd.read_csv(S5 + "/scores_train_oof_prob.csv", index_col="volume")[F]
sd = pd.read_csv(S5 + "/scores_dev_prob.csv", index_col="volume")[F]
P3 = pd.concat([pd.read_csv(O + "/nod5/cls/final/pred_oof_nod5.csv", index_col="volume"),
                pd.read_csv(O + "/nod5/cls/final/pred_dev_nod5.csv", index_col="volume")])
M = pd.read_pickle(O + "/lung_opacity_5mm/A_labels/work/master5.pkl")
assert set(M.split.unique()) <= {"train", "dev"}
M = M[["grp", "mild", "nlobes", "kw_nodular", "kw_tib", "kw_ggo", "y_pleural_effusion", "y_interlobular_septal_thickening",
       "y_atelectasis", "y_consolidation", "neg_type"]]

tr_ids = sorted(v for v in E.index if sp.loc[v, "split"] == "train" and v in rest)
dv_ids = sorted(v for v in E.index if sp.loc[v, "split"] == "dev")
assert set(E.index) == set(X.index)
assert len(set(E.index) - set(tr_ids) - set(dv_ids)) == 0
assert not (set(sp.loc[tr_ids, "patient_id"]) & b1_pid), "train rows share patients with det5v2 FT set"
assert not (set(sp.loc[dv_ids, "patient_id"]) & b1_pid), "dev rows share patients with det5v2 FT set"
assert not (set(sp.loc[dv_ids, "patient_id"]) & set(sp.loc[tr_ids, "patient_id"]))
ids = tr_ids + dv_ids
D = pd.DataFrame(index=ids)
for c, s in (("split", "split"), ("fold", "fold"), ("pid", "patient_id"), ("age", "age")):
    D[c] = sp.loc[ids, s].values
D["y"] = lab.reindex(ids).values
D["s5"] = pd.concat([so, sd]).reindex(ids).values
assert D.s5.notna().all()
D["ls5"] = logit(D.s5)
p3 = ["nod5_logp0", "nod5_logp1", "nod5_logp2"]
for c in ("logp0", "logp1", "logp2"):
    D["nod5_" + c] = P3.reindex(ids)[c].values
nl = pd.read_csv(O + "/nodule_enc/labels/labels_nodule_v2_train_dev.csv", index_col="volume", usecols=["volume", "fold"])
assert (nl.reindex(tr_ids).fold.values == D.loc[tr_ids, "fold"].values).all()
D = pd.concat([D, M.reindex(ids)], axis=1)
# agent C's compact stats (same list / log1p transform as cd_fuse.py)
Xd = X.reindex(ids).astype(float)
small = [c for c in Xd.columns if any(s in c for s in ("_a_lung_n", "_a_lung_max_eqd", "_a_lung_sum_vol", "_a_lung_max_pmax", "_a_n_0_3",
         "_a_n_3_5", "_a_n_5_10", "_a_n_10_20", "_a_n_20_99", "_a_n_ggo", "_a_vol_ggo", "_a_n_lobes", "_psum_lung", "_pmax_lung"))]
for c in Xd.columns:
    if c.endswith("_n") or "_n_" in c or c.endswith("cand_n") or c.endswith("n_lobes"):
        Xd[c] = np.log1p(Xd[c])
detall = list(Xd.columns)
D = pd.concat([D, Xd], axis=1).copy()
Ev = E.reindex(ids).values.astype(np.float32)
ecols = np.array(E.columns)

tr = D.split.values == "train"; dv = D.split.values == "dev"
y = D.y.values; lab_ok = ~np.isnan(y); fold = D.fold.values; age = D.age.values
FOLDS = sorted(np.unique(fold[tr]))
print(f"train {tr.sum()} (labeled {int((tr & lab_ok).sum())}, pos {int((y[tr] == 1).sum())}), dev {dv.sum()} "
      f"(pos {int((y[dv] == 1).sum())})", flush=True)


def block(prefix_list, pools=None):
    m = np.zeros(len(ecols), bool)
    for c_i, c in enumerate(ecols):
        t, rest_ = c.split("_", 1)
        if t not in prefix_list:
            continue
        if pools is None or any(rest_.startswith(p + "_") or rest_ == p for p in pools):
            m[c_i] = True
    return np.where(m)[0]


BLOCKS = {"v2": block(["v2"]), "d913": block(["d913"]),
          "v2_bn": block(["v2"], ["bn_max", "bn_topk", "bn_mean"]),
          "v2_s8": block(["v2"], ["s8_max", "s8_topk", "s8_mean", "s8_pw"]),
          "v2_mean": block(["v2"], ["bn_mean", "s8_mean"]),
          "v2_max": block(["v2"], ["bn_max", "bn_topk", "s8_max", "s8_topk"])}
for k, v in BLOCKS.items():
    print("block", k, len(v), flush=True)
KMAX = 64
PCAC = {}   # (block, fold or 'all') -> (Z for all rows, explained var)


def pcs(bname, fk):
    key = (bname, fk)
    if key not in PCAC:
        cols = BLOCKS[bname]
        A = Ev[:, cols]
        fi = (tr & (fold != fk)) if fk != "all" else tr
        sc = StandardScaler().fit(A[fi])
        Z0 = sc.transform(A)
        pca = PCA(n_components=KMAX, random_state=0, svd_solver="randomized").fit(Z0[fi])
        Z = pca.transform(Z0).astype(np.float32)
        PCAC[key] = (Z, pca.explained_variance_ratio_, sc, pca)
    return PCAC[key][0]


def design(fk, scal, blocks, k):
    parts = [D[scal].values.astype(float)] if scal else []
    for b in blocks:
        parts.append(pcs(b, fk)[:, :k])
    Xa = np.concatenate(parts, 1)
    return Xa


def lr(Cv):
    return LogisticRegression(C=Cv, max_iter=4000)


def hgb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                          min_samples_leaf=50, random_state=0)


def fit_arm(scal, blocks, kind="lr", Ks=(8, 16, 32, 64), Cs=(0.003, 0.01, 0.03, 0.1, 1.0)):
    best = None
    grid = [(k, c) for k in (Ks if blocks else (0,)) for c in (Cs if kind == "lr" else (None,))]
    for k, Cv in grid:
        P = np.full(len(D), np.nan)
        for fk in FOLDS:
            Xa = design(fk, scal, blocks, k)
            fi = tr & lab_ok & (fold != fk); te = tr & (fold == fk)
            ss = StandardScaler().fit(Xa[fi])
            m = lr(Cv) if kind == "lr" else hgb()
            m.fit(ss.transform(Xa[fi]), y[fi]); P[te] = m.predict_proba(ss.transform(Xa[te]))[:, 1]
        sc = auroc(y[tr], P[tr])
        if best is None or sc > best[0]:
            best = (sc, k, Cv, P)
    sc, k, Cv, P = best
    Xa = design("all", scal, blocks, k)
    ss = StandardScaler().fit(Xa[tr & lab_ok])
    m = lr(Cv) if kind == "lr" else hgb()
    m.fit(ss.transform(Xa[tr & lab_ok]), y[tr & lab_ok]); P[dv] = m.predict_proba(ss.transform(Xa[dv]))[:, 1]
    return P, dict(k=k, C=Cv, kind=kind, n_scalar=len(scal), blocks="+".join(blocks)), (ss, m)


CM5 = ["ls5"] + p3 + small
ARMS = {
    "B0 基準 s5（opt6 5 mm final）": None,
    "C5 s5＋C 組 nod5 log-prob＋統計（重現 C 的 M5）": (CM5, [], "lr"),
    "E0 只用 det5v2 embedding（不含 s5，看單獨訊號）": ([], ["v2"], "lr"),
    "E0b 只用 d913 embedding（不含 s5）": ([], ["d913"], "lr"),
    "E1 s5＋det5v2 embedding": (["ls5"], ["v2"], "lr"),
    "E2 s5＋d913 embedding": (["ls5"], ["d913"], "lr"),
    "E3 s5＋兩偵測器 embedding": (["ls5"], ["v2", "d913"], "lr"),
    "E1a s5＋det5v2 bn 層": (["ls5"], ["v2_bn"], "lr"),
    "E1b s5＋det5v2 s8 層": (["ls5"], ["v2_s8"], "lr"),
    "E1c s5＋det5v2 mean 池化": (["ls5"], ["v2_mean"], "lr"),
    "E1d s5＋det5v2 max/top-k 池化": (["ls5"], ["v2_max"], "lr"),
    "E4 s5＋C 組特徵＋det5v2 embedding": (CM5, ["v2"], "lr"),
    "E5 s5＋C 組特徵＋兩偵測器 embedding": (CM5, ["v2", "d913"], "lr"),
    "E6 GBM s5＋nod5＋全部統計＋兩偵測器 embedding": (["ls5"] + p3 + detall, ["v2", "d913"], "hgb"),
}
PRED, META, MODELS = {}, {}, {}
for n, spec in ARMS.items():
    if spec is None:
        PRED[n] = D.s5.values; META[n] = {}
    else:
        scal, blocks, kind = spec
        Ks = (16, 32) if kind == "hgb" else (8, 16, 32, 64)
        P, meta, mdl = fit_arm(scal, blocks, kind, Ks=Ks)
        PRED[n], META[n], MODELS[n] = P, meta, mdl
    print(n, "OOF", fmt(auroc(y[tr], PRED[n][tr])), META[n], flush=True)

# ---------------- evaluation
W = boot_counts(D.pid.values[tr], n_boot=1000, seed=0)
Wd = boot_counts(D.pid.values[dv], n_boot=1000, seed=1)
B0 = "B0 基準 s5（opt6 5 mm final）"; C5 = "C5 s5＋C 組 nod5 log-prob＋統計（重現 C 的 M5）"


def boot_delta(Wm, yy, a, b):
    v = np.array([auroc(yy, a, w) - auroc(yy, b, w) for w in Wm])
    return np.nanpercentile(v, [2.5, 97.5])


rows = []
for n, P in PRED.items():
    r = {"arm": n, "OOF": auroc(y[tr], P[tr]), "OOF 年齡配對": matched_auc(y[tr], P[tr], age[tr]),
         "dev": auroc(y[dv], P[dv]), "dev 年齡配對": matched_auc(y[dv], P[dv], age[dv])}
    for ref, tag in ((B0, "vs基準"), (C5, "vsC")):
        rp = PRED[ref]
        r[f"ΔOOF {tag}"] = r["OOF"] - auroc(y[tr], rp[tr])
        if n not in (B0, ref) and not n.startswith("E0"):
            lo, hi = boot_delta(W, y[tr], P[tr], rp[tr]); r[f"ΔOOF {tag} 95% CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
            lo, hi = boot_delta(Wd, y[dv], P[dv], rp[dv]); r[f"Δdev {tag} 95% CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
        r[f"Δ年齡配對 {tag}"] = r["OOF 年齡配對"] - matched_auc(y[tr], rp[tr], age[tr])
        r[f"Δdev {tag}"] = r["dev"] - auroc(y[dv], rp[dv])
    r.update(META[n])
    rows.append(r)
T1 = pd.DataFrame(rows)
T1.to_csv(FD + "/tables/t1_fusion.csv", index=False)
print(T1[["arm", "OOF", "ΔOOF vs基準", "ΔOOF vs基準 95% CI", "ΔOOF vsC", "ΔOOF vsC 95% CI", "Δ年齡配對 vs基準", "dev", "Δdev vs基準",
          "Δdev vsC"]].to_string(), flush=True)

# ---------------- sub-groups: each positive group vs ALL negatives; plus all positives vs negative sub-types
ZHG = {"covid": "COVID／病毒字眼", "crazy": "crazy paving", "consol": "含實質化", "tib": "樹芽／小葉中心", "nodular": "結節狀浸潤",
       "ggo": "毛玻璃（無實質化）", "pneumon": "浸潤泛稱", "density": "密度增加泛稱", "other": "其他"}
neg = y == 0; pos = y == 1
kwn = (D.kw_nodular.fillna(False) | D.kw_tib.fillna(False)).values.astype(bool)
kwg = D.kw_ggo.fillna(False).values.astype(bool)
mild = D.mild.fillna(False).values.astype(bool)
n1 = (D.nlobes.values == 1)
eff = (D.y_pleural_effusion.values == 1); sep = (D.y_interlobular_septal_thickening.values == 1); atl = (D.y_atelectasis.values == 1)
show = [B0, C5, "E1 s5＋det5v2 embedding", "E2 s5＋d913 embedding", "E3 s5＋兩偵測器 embedding", "E4 s5＋C 組特徵＋det5v2 embedding",
        "E5 s5＋C 組特徵＋兩偵測器 embedding", "E6 GBM s5＋nod5＋全部統計＋兩偵測器 embedding"]
SG = [(ZHG[g], pos & (D.grp.values == g), neg) for g in ZHG]
SG += [("任何 nodular/樹芽字眼", pos & kwn, neg), ("毛玻璃字眼且無 nodular/樹芽", pos & kwg & ~kwn, neg),
       ("輕度（mild）", pos & mild, neg), ("單一肺葉", pos & n1, neg), ("輕度且單一肺葉", pos & mild & n1, neg),
       ("全部陽性 vs 有肋膜積液的陰性", pos, neg & eff), ("全部陽性 vs 有小葉間隔增厚的陰性", pos, neg & sep),
       ("全部陽性 vs 有肺塌陷的陰性", pos, neg & atl), ("全部陽性", pos, neg)]
CI_GROUPS = {"結節狀浸潤", "樹芽／小葉中心", "毛玻璃（無實質化）", "毛玻璃字眼且無 nodular/樹芽", "輕度（mild）", "單一肺葉",
             "全部陽性 vs 有肋膜積液的陰性", "全部陽性 vs 有小葉間隔增厚的陰性", "任何 nodular/樹芽字眼"}
rows = []
for split_, msk in (("OOF", tr), ("dev", dv)):
    for gname, gp, gn in SG:
        sel = msk & (gp | gn)
        npos, nneg = int((msk & gp).sum()), int((msk & gn).sum())
        if npos < 10 or nneg < 10:
            continue
        r = {"split": split_, "子群": gname, "n_pos": npos, "n_neg": nneg, "B0": auroc(y[sel], PRED[B0][sel])}
        for n in show[1:]:
            k = n.split(" ")[0]
            r[k] = auroc(y[sel], PRED[n][sel]); r["Δ" + k] = r[k] - r["B0"]
        if split_ == "OOF" and gname in CI_GROUPS:
            Ws = boot_counts(D.pid.values[sel], n_boot=500, seed=2)
            for n in ("E1 s5＋det5v2 embedding", "E3 s5＋兩偵測器 embedding", "E5 s5＋C 組特徵＋兩偵測器 embedding"):
                lo, hi = boot_delta(Ws, y[sel], PRED[n][sel], PRED[B0][sel]); r["Δ" + n.split(" ")[0] + " CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
            lo, hi = boot_delta(Ws, y[sel], PRED["E5 s5＋C 組特徵＋兩偵測器 embedding"][sel], PRED[C5][sel])
            r["E5−C5 CI"] = f"[{lo:+.3f}, {hi:+.3f}]"; r["E5−C5"] = r["E5"] - r["C5"]
        rows.append(r)
T2 = pd.DataFrame(rows)
T2.to_csv(FD + "/tables/t2_subgroups.csv", index=False)
print(T2.to_string(), flush=True)

# ---------------- overlap with C: correlation of the embedding-only score with C's features / nod5
e0 = PRED["E0 只用 det5v2 embedding（不含 s5，看單獨訊號）"]
ov = {"corr(E0 logit, ls5)": float(np.corrcoef(logit(e0[tr]), D.ls5.values[tr])[0, 1]),
      "corr(E0 logit, nod5_logp2)": float(np.corrcoef(logit(e0[tr]), D.nod5_logp2.values[tr])[0, 1]),
      "corr(E0 logit, v2_a_lung_n)": float(np.corrcoef(logit(e0[tr]), D.v2_a_lung_n.values[tr])[0, 1]),
      "corr(E1−B0 logit delta, C5−B0 logit delta)": float(np.corrcoef(
          logit(PRED["E1 s5＋det5v2 embedding"][tr]) - D.ls5.values[tr], logit(PRED[C5][tr]) - D.ls5.values[tr])[0, 1])}
ev = {b: [float(v) for v in np.cumsum(PCAC[(b, "all")][1])[[7, 15, 31, 63]]] for b in ("v2", "d913") if (b, "all") in PCAC}
print(ov, ev, flush=True)

pd.DataFrame(PRED, index=D.index).assign(split=D.split, y=D.y, fold=D.fold).to_csv(FD + "/work/preds.csv")
os.makedirs(FD + "/models", exist_ok=True)
for n, (ss, m) in MODELS.items():
    blocks = META[n]["blocks"].split("+") if META[n]["blocks"] else []
    pick = {"arm": n, "meta": META[n], "scalars": ARMS[n][0], "scaler": ss, "model": m,
            "pca": {b: (PCAC[(b, "all")][2], PCAC[(b, "all")][3], ecols[BLOCKS[b]].tolist()) for b in blocks},
            "lineage": "5 mm only: nod5/feats det5v2_c5 (ade2fdbf) / d913_c5 (331a0e29) on nod5/ft_cache5 (already_5mm, thick 0); "
                       "train = rest_clean (no batch1_5k patients)"}
    with open(FD + f"/models/{n.split(' ')[0]}.pkl", "wb") as fh:
        pickle.dump(pick, fh)
json.dump({"n_train": int(tr.sum()), "n_train_labeled": int((tr & lab_ok).sum()), "n_pos_train": int((y[tr] == 1).sum()),
           "n_dev": int(dv.sum()), "n_pos_dev": int((y[dv] == 1).sum()), "meta": META, "overlap": ov, "pca_cum_var": ev},
          open(FD + "/tables/meta.json", "w"), ensure_ascii=False, indent=1, default=str)
print("done")
