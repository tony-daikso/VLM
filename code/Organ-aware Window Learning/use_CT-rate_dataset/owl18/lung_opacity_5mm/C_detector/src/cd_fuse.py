"""肺浸潤 C_detector step 2: fuse 5 mm nodule-detector features with the current 5 mm lung_opacity score.
Rows: train = det5mm/lists/rest_clean_ids.txt (15,420; patients NOT in the det5v2 fine-tuning batch1_5k), dev = 2,384 (direction only).
Base score s5 = redo5mm/atelectasis/opt6_5mm/final (pure 5 mm opt6 final, Platt) lung_opacity, OOF on split.csv folds.
CV: split.csv fold (5-fold, patient-grouped), cross-fit inside rest_clean; dev = refit on all rest_clean, scored once.
Label: labels_disease18.csv lung_opacity (uncertain = NaN masked). No relabeling. test_locked / official valid never opened."""
import json, os, re, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

O = "/media/daikso/Tony/CT-rate/owl18"
C = O + "/lung_opacity_5mm/C_detector"
F = "lung_opacity"
S5 = O + "/redo5mm/atelectasis/opt6_5mm/final"
sys.path.insert(0, O + "/septal_5mm/A_scores/src")
from sa_common import auroc, matched_auc, boot_counts, logit, fmt  # noqa: E402

FORBID = ("test_locked", "/CTDATA", "/ft_cache/", "/opt6/final", "/owl_probe/", "lung_opacity_analysis/work", "master.pkl")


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
b1 = pd.read_csv(O + "/nod5/det5mm_ft/lists/batch1_5k.csv")
b1_pid = set(b1.patient_id)
X = pd.read_pickle(C + "/work/det_feats.pkl")
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume", usecols=["volume", F])[F]
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume", usecols=["volume", F])[F]
so = pd.read_csv(S5 + "/scores_train_oof_prob.csv", index_col="volume")[F]
sd = pd.read_csv(S5 + "/scores_dev_prob.csv", index_col="volume")[F]
po = pd.read_csv(O + "/nod5/cls/final/pred_oof_nod5.csv", index_col="volume")
pdv = pd.read_csv(O + "/nod5/cls/final/pred_dev_nod5.csv", index_col="volume")
P3 = pd.concat([po, pdv])

tr_ids = sorted(v for v in X.index if sp.loc[v, "split"] == "train" and v in rest)
dv_ids = sorted(v for v in X.index if sp.loc[v, "split"] == "dev")
assert len(set(X.index) - set(tr_ids) - set(dv_ids)) == 0
assert not (set(sp.loc[tr_ids, "patient_id"]) & b1_pid), "train rows share patients with det5v2 FT set"
assert not (set(sp.loc[dv_ids, "patient_id"]) & b1_pid)
assert not (set(sp.loc[dv_ids, "patient_id"]) & set(sp.loc[tr_ids, "patient_id"]))
ids = tr_ids + dv_ids
D = pd.DataFrame(index=ids)
D["split"] = sp.loc[ids, "split"]; D["fold"] = sp.loc[ids, "fold"]; D["pid"] = sp.loc[ids, "patient_id"]
D["age"] = sp.loc[ids, "age"]; D["sex"] = (sp.loc[ids, "sex"] == "M").astype(float)
D["text_id"] = sp.loc[ids, "text_id"]
D["y"] = lab.reindex(ids).values; D["status"] = st.reindex(ids).values
D["s5"] = pd.concat([so, sd]).reindex(ids).values
assert D.s5.notna().all()
# nodule label folds == split folds (so nod5 OOF log-probs are OOF on the same partition)
nl = pd.read_csv(O + "/nodule_enc/labels/labels_nodule_v2_train_dev.csv", index_col="volume", usecols=["volume", "fold"])
assert (nl.reindex(tr_ids).fold.values == D.loc[tr_ids, "fold"].values).all()
for c in ("logp0", "logp1", "logp2"):
    D["nod5_" + c] = P3.reindex(ids)[c].values
assert D[["nod5_logp0"]].notna().all().all()
Xd = X.reindex(ids).astype(float)

# ---- positive sub-groups from the v6 quotes (text only; same regex/priority as lung_opacity_analysis/lo_build.py)
need = set(D.text_id)
pat = re.compile(r'"text_id": "([0-9a-f]+)"')
Q = {}
with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
    for line in fh:
        m = pat.search(line[:80])
        if m and m.group(1) in need:
            r = json.loads(line)
            Q[r["text_id"]] = " || ".join(r["answer"][F]["quotes"] or []).lower()
q = D.text_id.map(Q).fillna("")
R = {"covid": r"covid|corona|viral pneumon|viral infect|sars|atypical pneumon", "crazy": r"crazy", "consol": r"consolid",
     "tib": r"tree.in.bud|budding|tree-like|centri?lobul|centri?acinar|bronchiolit|bronchocentric|branching",
     "nodular": r"nodular|nodule|micronodul|reticulonodul", "ggo": r"ground|frosted|glass", "pneumon": r"pneumon|infiltrat",
     "density": r"densit|opacit|attenuation"}
kw = pd.DataFrame({k: q.str.contains(r, regex=True) for k, r in R.items()})
D["grp"] = None
for i in D.index[D.y == 1]:
    g = next((k for k in R if kw.loc[i, k]), "other")
    D.loc[i, "grp"] = g
D["kw_nod_any"] = kw.nodular | kw.tib          # any nodular / tree-in-bud wording, regardless of priority group
D["kw_ggo_any"] = kw.ggo

# ---- feature sets
det = [c for c in Xd.columns]
v2 = [c for c in det if c.startswith("v2_")]
d913 = [c for c in det if c.startswith("d913_")]
small = [c for c in det if any(s in c for s in ("_a_lung_n", "_a_lung_max_eqd", "_a_lung_sum_vol", "_a_lung_max_pmax", "_a_n_0_3",
                                                  "_a_n_3_5", "_a_n_5_10", "_a_n_10_20", "_a_n_20_99", "_a_n_ggo", "_a_vol_ggo",
                                                  "_a_n_lobes", "_psum_lung", "_pmax_lung"))]
p3 = ["nod5_logp0", "nod5_logp1", "nod5_logp2"]
for c in det:   # counts -> log1p
    if c.endswith("_n") or "_n_" in c or c.endswith("cand_n") or c.endswith("n_lobes"):
        Xd[c] = np.log1p(Xd[c])
D = pd.concat([D, Xd], axis=1).copy()
D["ls5"] = logit(D.s5)
print("NaN per col:", {c: int(v) for c, v in D[["age"] + det + p3].isna().sum().items() if v}, flush=True)

tr = D.split.values == "train"; dv = D.split.values == "dev"
lab_ok = ~np.isnan(D.y.values)
fold = D.fold.values


def lr(Cv):
    return make_pipeline(StandardScaler(), LogisticRegression(C=Cv, max_iter=3000))


def hgb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                          min_samples_leaf=50, random_state=0)


def cv_fit(cols, kind, Cs=(0.01, 0.1, 1.0)):
    Xa = D[cols].values.astype(float); y = D.y.values
    med = np.nanmedian(Xa[tr], 0); bad = np.isnan(Xa)
    if bad.any():
        Xa = np.where(bad, med[None, :], Xa)   # only age has gaps (train-median fill)
    best = None
    for Cv in (Cs if kind == "lr" else (None,)):
        P = np.full(len(D), np.nan)
        for k in np.unique(fold[tr]):
            fi = tr & lab_ok & (fold != k); te = tr & (fold == k)
            m = lr(Cv) if kind == "lr" else hgb()
            m.fit(Xa[fi], y[fi]); P[te] = m.predict_proba(Xa[te])[:, 1]
        sc = auroc(y[tr], P[tr])
        if best is None or sc > best[0]:
            best = (sc, Cv, P)
    sc, Cv, P = best
    m = lr(Cv) if kind == "lr" else hgb()
    m.fit(Xa[tr & lab_ok], y[tr & lab_ok]); P[dv] = m.predict_proba(Xa[dv])[:, 1]
    return P, Cv, m


ARMS = {
    "B0 基準 s5（opt6 5 mm final）": None,
    "B1 s5＋年齡性別（對照）": (["ls5", "age", "sex"], "lr"),
    "M1 s5＋nod5 三類 log-prob": (["ls5"] + p3, "lr"),
    "M2 s5＋det5v2 統計（精簡）": (["ls5"] + [c for c in small if c.startswith("v2_")], "lr"),
    "M3 s5＋兩偵測器統計（精簡）": (["ls5"] + small, "lr"),
    "M4 s5＋兩偵測器統計（全部）": (["ls5"] + det, "lr"),
    "M5 s5＋nod5 log-prob＋統計（精簡）": (["ls5"] + p3 + small, "lr"),
    "M6 GBM s5＋nod5 log-prob＋統計（全部）": (["ls5"] + p3 + det, "hgb"),
    "M7 GBM s5＋det5v2 統計（全部）": (["ls5"] + v2, "hgb"),
}
PRED = {}; META = {}
for n, spec in ARMS.items():
    if spec is None:
        PRED[n] = D.s5.values; META[n] = {}
    else:
        P, Cv, m = cv_fit(*spec)
        PRED[n] = P; META[n] = {"C": Cv, "n_feat": len(spec[0]), "kind": spec[1]}
    print(n, fmt(auroc(D.y.values[tr], PRED[n][tr])), flush=True)

# ---- evaluation
y = D.y.values; age = D.age.values
W = boot_counts(D.pid.values[tr], n_boot=1000, seed=0)
Wd = boot_counts(D.pid.values[dv], n_boot=1000, seed=1)
base = PRED["B0 基準 s5（opt6 5 mm final）"]


def boot_delta(Wm, yy, a, b):
    v = np.array([auroc(yy, a, w) - auroc(yy, b, w) for w in Wm])
    return np.nanpercentile(v, [2.5, 97.5])


rows = []
for n, P in PRED.items():
    r = {"arm": n, "OOF": auroc(y[tr], P[tr]), "OOF 年齡配對": matched_auc(y[tr], P[tr], age[tr]),
         "dev": auroc(y[dv], P[dv]), "dev 年齡配對": matched_auc(y[dv], P[dv], age[dv])}
    r["ΔOOF"] = r["OOF"] - auroc(y[tr], base[tr])
    lo, hi = boot_delta(W, y[tr], P[tr], base[tr]) if n != "B0 基準 s5（opt6 5 mm final）" else (0, 0)
    r["ΔOOF 95% CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
    r["Δ年齡配對"] = r["OOF 年齡配對"] - matched_auc(y[tr], base[tr], age[tr])
    r["Δdev"] = r["dev"] - auroc(y[dv], base[dv])
    lo, hi = boot_delta(Wd, y[dv], P[dv], base[dv]) if n != "B0 基準 s5（opt6 5 mm final）" else (0, 0)
    r["Δdev 95% CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
    r.update(META[n])
    rows.append(r)
T1 = pd.DataFrame(rows)
T1.to_csv(C + "/tables/t1_fusion.csv", index=False)
print(T1.to_string(), flush=True)

# ---- sub-groups: each positive group vs ALL negatives
ZHG = {"covid": "COVID／病毒字眼", "crazy": "crazy paving", "consol": "含實質化", "tib": "樹芽／小葉中心", "nodular": "結節狀浸潤",
       "ggo": "毛玻璃（無實質化）", "pneumon": "浸潤泛稱", "density": "密度增加泛稱", "other": "其他"}
neg = y == 0
best_arms = [n for n in PRED if n.startswith(("M1", "M3", "M5", "M6"))]
rows = []
for split_, msk in (("OOF", tr), ("dev", dv)):
    groups = [(ZHG[g], (D.grp.values == g)) for g in ZHG] + [("任何 nodular/樹芽字眼", (y == 1) & D.kw_nod_any.values),
                                                             ("任何毛玻璃字眼", (y == 1) & D.kw_ggo_any.values), ("全部陽性", y == 1)]
    for gname, gm in groups:
        sel = msk & (gm | neg)
        npos = int((msk & gm).sum())
        if npos < 10:
            continue
        r = {"split": split_, "子群": gname, "n_pos": npos, "B0": auroc(y[sel], base[sel])}
        for n in best_arms:
            r[n[:2]] = auroc(y[sel], PRED[n][sel]); r["Δ" + n[:2]] = r[n[:2]] - r["B0"]
        rows.append(r)
T2 = pd.DataFrame(rows)
# CI for the nodular / tib / ggo groups, OOF, for M5 and M6
ci = {}
for gname, gm in (("樹芽／小葉中心", D.grp.values == "tib"), ("結節狀浸潤", D.grp.values == "nodular"),
                  ("毛玻璃（無實質化）", D.grp.values == "ggo"), ("任何 nodular/樹芽字眼", (y == 1) & D.kw_nod_any.values)):
    sel = tr & (gm | neg)
    Ws = boot_counts(D.pid.values[sel], n_boot=500, seed=2)
    for n in best_arms:
        lo, hi = boot_delta(Ws, y[sel], PRED[n][sel], base[sel])
        ci[(gname, n[:2])] = f"[{lo:+.3f}, {hi:+.3f}]"
T2["ΔM5 CI(OOF)"] = [ci.get((r.子群, "M5"), "") if r.split == "OOF" else "" for r in T2.itertuples()]
T2["ΔM6 CI(OOF)"] = [ci.get((r.子群, "M6"), "") if r.split == "OOF" else "" for r in T2.itertuples()]
T2.to_csv(C + "/tables/t2_subgroups.csv", index=False)
print(T2.to_string(), flush=True)

# ---- univariate signal of key detector features (OOF rows), incl. partial value given s5 (LR s5+feat)
rows = []
for c in small + p3:
    a = auroc(y[tr], D[c].values[tr])
    rows.append({"feature": c, "AUROC 單獨": a, "AUROC 陽性 vs 陰性(nodular群)": auroc(y[tr & ((D.grp.values == "nodular") | neg)],
                 D[c].values[tr & ((D.grp.values == "nodular") | neg)])})
pd.DataFrame(rows).sort_values("AUROC 單獨", ascending=False).to_csv(C + "/tables/t3_univariate.csv", index=False)

# ---- descriptive: detector counts by group (OOF rows)
desc = D[tr].assign(g=np.where(neg[tr], "陰性", D.grp[tr].map(ZHG).fillna("不確定"))).groupby("g").agg(
    n=("y", "size"), v2_lung_n_mean=("v2_a_lung_n", lambda s: np.expm1(s).mean()),
    v2_n_3_5=("v2_a_n_3_5", lambda s: np.expm1(s).mean()), v2_n_ggo=("v2_a_n_ggo", lambda s: np.expm1(s).mean()),
    v2_max_eqd_med=("v2_a_lung_max_eqd", "median"), s5_med=("s5", "median"))
desc.to_csv(C + "/tables/t4_counts_by_group.csv")
print(desc.to_string())
pd.DataFrame({k: v for k, v in PRED.items()}, index=D.index).assign(split=D.split, y=D.y).to_csv(C + "/work/preds.csv")
json.dump({"n_train": int(tr.sum()), "n_train_labeled": int((tr & lab_ok).sum()), "n_pos_train": int((y[tr] == 1).sum()),
           "n_dev": int(dv.sum()), "n_pos_dev": int((y[dv] == 1).sum()), "meta": {k: v for k, v in META.items()}},
          open(C + "/tables/meta.json", "w"), ensure_ascii=False, indent=1, default=str)
print("done")
