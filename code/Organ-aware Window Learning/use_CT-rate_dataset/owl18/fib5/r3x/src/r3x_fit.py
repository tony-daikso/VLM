#!/usr/bin/env python3
"""r3x_fit.py — 肺纖維化 R3 / R2 with new 5 mm-compliant feature blocks (CT-rate CPU).

Base = U6 u6_fib3.py arm A / u6_fib_r2.py (28 inputs: 8 base logits + ens8_mt_age, mt6_rules, fs_meanr2_w0 + cross17),
re-implemented here with the same files, the same recipe (StandardScaler + LogisticRegression class_weight balanced; R3 =
multinomial 3-class on fib3, grey zone / uncertain not fitted; R2 = binary on y_v6 + Platt) and the same folds
(labels_fib3_v1.csv fold = split.csv patient-grouped 5-fold). Sanity: block A at C=0.01 must reproduce the U6 out5mm R3 OOF
probabilities and the U6 R2 OOF scores.
New blocks (all 5 mm):
  X  : fs3ov / fs3mild = opt6_u5 mean_r head (OWL 5 lobes + RADAR, LBFGS, w0, std unit) retrained on fib3 明顯 vs 陰性 /
       輕微 vs 陰性 (灰區 / uncertain / other class excluded from the loss), standard OOF (like the original fs_meanr2_w0)
  B  : frozen OWL 5-lobe PCA (U4 out5mm/cache/emb_matrix.npz, 5 lobes x PCA128 = 640; = fibrosis_3class Q8 recipe)
  Q  : fib_quant5.py lung quantitative features from vol5 + 5 mm TS masks (clipped to train 0.5/99.5 pct, train-median
       imputed, + missing flag); Qn = same after a train-fitted quantile-normal transform
  Qs : properly NESTED 3-class LR on Q alone -> (ov, mild) log-ratios (outer fold k: inner OOF on the other folds)
Selection (stage oof): every choice (block set, C) by train 5-fold OOF M1 AUROC (明顯 vs 陰性, grey removed); dev untouched.
Stage final: the ONE selected R3 and ONE selected R2 -> full-train refit -> U6-compatible outputs (R3/{oof_probs.npz,
dev_probs.npz,...}, R2/{oof_scores.csv,dev_scores.csv,uncalibrated/,...}) + one dev evaluation (refuses a 2nd run).
Guards: r3x_guard audit hook; ids must be train_*; test_locked / official valid / CTDATA / thin caches refused."""
import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3x_guard as G  # noqa: E402

G.install()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

O = "/media/daikso/Tony/CT-rate/owl18"
H = O + "/all5mm/heads"
U6 = H + "/U6_stacks/out5mm"
R3X = O + "/fib5/r3x"
LABF = O + "/fibrosis_3class/labels_fib3_v1.csv"
RADAR_ROOT = H + "/U3_radar_base/out5mm"
OWL_ROOT = H + "/U4_owl_probe/out5mm"
OPT6 = H + "/U5_opt6/out5mm"
OWL_CACHE = OWL_ROOT + "/cache/emb_matrix.npz"
BASES = [("radar", "lin_gate"), ("radar", "mlp_gate"), ("radar", "shared_mlp"), ("radar", "organ_attn"), ("radar", "xgb"),
         ("owl", "E2__sel__stdunit"), ("owl", "E3_late__sel__stdunit"), ("owl", "E0__sel__stdunit")]
EXTRAS = ["ens8_mt_age", "mt6_rules", "fs_meanr2_w0"]
F = "pulmonary_fibrotic_sequela"
FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis", "lung_nodule",
            "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
            "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
FI = FINDINGS.index(F)
CLS = ["陰性", "輕微疤痕或條帶", "明顯纖維化"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def auroc(y, s, w=None):
    """= fa_common.auroc (weighted, ties 1/2)."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else np.asarray(w, float)[ok]
    if len(y) == 0 or y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


def matched_auc(y, p, age, tol=2.0):
    y = np.asarray(y, float); p = np.asarray(p, float); age = np.asarray(age, float)
    ok = ~np.isnan(y) & ~np.isnan(age) & ~np.isnan(p)
    y, p, age = y[ok], p[ok], age[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.0
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]
        near = np.abs(age[c][:, None] - age[neg][None]) <= tol
        d = p[c][:, None] - p[neg][None]
        num += ((d > 0) & near).sum() + 0.5 * ((d == 0) & near).sum()
        den += near.sum()
    return float(num / den) if den else np.nan


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"ov": lp[:, 2] - lp[:, 0], "mild": lp[:, 1] - lp[:, 0],
            "any": np.log(np.clip(1 - P[:, 0], 1e-12, 1.0)) - lp[:, 0]}


METRICS = [("M1", "明顯纖維化 vs 陰性（去灰區）【主】", "ov", lambda L: L.fib3 == 2, lambda L: L.fib3 == 0),
           ("M2", "輕微疤痕或條帶 vs 陰性", "mild", lambda L: L.fib3 == 1, lambda L: L.fib3 == 0),
           ("M1abs", "明顯纖維化 vs 明確否認（absent）陰性", "ov", lambda L: L.fib3 == 2, lambda L: (L.fib3 == 0) & (L.status_v6 == "absent")),
           ("M3", "任一陽性 vs 陰性", "any", lambda L: L.fib3.isin([1, 2]), lambda L: L.fib3 == 0)]


def metric_vals(L, S, w=None):
    out = {}
    for mid, _, key, pf, nf in METRICS:
        P_, N_ = pf(L).values, nf(L).values
        m = P_ | N_
        out[mid] = auroc(P_[m].astype(float), S[key][m], None if w is None else w[m])
    return out


# ------------------------------------------------------------------------------------------------ feature blocks
def load_labels():
    L = pd.read_csv(LABF).set_index("volume")
    L = L[L.split.isin(["train", "dev"])]
    G.guard_ids(L.index, LABF)
    return L


def rd(od, vols, cols):
    o = pd.read_csv(os.path.join(od, "oof_scores.csv")).drop(columns=["fold"], errors="ignore")
    d = pd.read_csv(os.path.join(od, "dev_scores.csv"))
    x = pd.concat([o, d]).drop_duplicates("volume").set_index("volume")
    return x.reindex(vols)[cols].values.astype(np.float64)


def block_A(vols):
    dirs = [os.path.join(RADAR_ROOT if s == "radar" else OWL_ROOT, n) for s, n in BASES]
    Z = np.stack([logit(rd(od, vols, FINDINGS)) for od in dirs], 1)
    ex = np.stack([logit(rd(os.path.join(OPT6, e), vols, [F])[:, 0]) for e in EXTRAS], 1)
    cross = np.delete(Z.mean(1), FI, 1)
    X = np.c_[Z[:, :, FI], ex, cross]
    assert np.isfinite(X).all(), "missing base scores"
    names = [f"{s}:{n}" for s, n in BASES] + EXTRAS + ["cross17:" + f for f in FINDINGS if f != F]
    return X, names


def block_X(vols, which):
    cols, names = [], []
    for w in which:
        od = os.path.join(R3X, "extras", w)
        cols.append(logit(rd(od, vols, [F])[:, 0])); names.append(w)
    X = np.stack(cols, 1)
    assert np.isfinite(X).all(), "missing extra scores"
    return X, names


def block_B(vols, trm):
    cache = os.path.join(R3X, "work", "owl5_pca640.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        assert (z["vol"] == np.asarray(vols)).all()
        return z["Z"], [f"owl_pca{i}" for i in range(z["Z"].shape[1])]
    from sklearn.decomposition import PCA
    log("arm B: reading", OWL_CACHE)
    z = np.load(OWL_CACHE)
    pos_of = {v: i for i, v in enumerate(z["vol"])}
    idx = np.array([pos_of[v] for v in vols])
    units = [str(u) for u in z["units"][:5]]
    assert units == ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right",
                     "lung_lower_lobe_right"], units
    E = z["E"][:, :5][idx].astype(np.float32)
    del z
    n = len(vols); E = E.reshape(n, 5, -1)
    mu = E[trm].reshape(-1, E.shape[2]).mean(0); sd = E[trm].reshape(-1, E.shape[2]).std(0) + 1e-6
    E = (E - mu) / sd
    pca = PCA(128, random_state=0).fit(E[trm][::3].reshape(-1, E.shape[2]))       # unsupervised, train rows only
    Zp = pca.transform(E.reshape(-1, E.shape[2])).reshape(n, -1).astype(np.float32)
    np.savez(cache, vol=np.asarray(vols), Z=Zp)
    log("arm B: PCA cached", Zp.shape)
    return Zp, [f"owl_pca{i}" for i in range(Zp.shape[1])]


def load_quant(vols):
    parts = []
    for p in ("quant/quant_spark.csv", "quant/quant_ct.csv"):
        fp = os.path.join(R3X, p)
        if os.path.exists(fp):
            parts.append(pd.read_csv(fp))
    Q = pd.concat(parts).drop_duplicates("volume").set_index("volume")
    G.guard_ids(Q.index, "quant")
    return Q.reindex(vols)


def block_Q(vols, trm, kind="clip"):
    Q = load_quant(vols)
    qc = [c for c in Q.columns if c.startswith("q_")]
    ok = (Q.status == "ok").values
    X = Q[qc].values.astype(np.float64)
    X[~ok] = np.nan
    Xt = X[trm]
    if kind == "clip":
        lo, hi = np.nanpercentile(Xt, 0.5, 0), np.nanpercentile(Xt, 99.5, 0)
        X = np.clip(X, lo, hi)
        med = np.nanmedian(X[trm], 0)
        X = np.where(np.isnan(X), med, X)
    else:
        from sklearn.preprocessing import QuantileTransformer
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10 ** 6, random_state=0)
        qt.fit(Xt[ok[trm]])
        med = np.nanmedian(Xt, 0)
        X = qt.transform(np.where(np.isnan(X), med, X))
    X = np.c_[X, (~ok).astype(float)]
    return X, [*qc, "q_missing"], ok


def fit_lr(X, y, C, multi=True):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000 if multi else 3000)).fit(X, y)


def nested_Qs(Xq, y3, trm, fold, C=0.01):
    """properly nested quant-only 3-class score: returns {k: [n,2]} (features valid for outer fold k) and 'full' [n,2]
    (train = 5-fold OOF, dev = full-train model)."""
    folds = sorted(set(fold[trm].astype(int)))
    lab = trm & ~np.isnan(y3)

    def sc(m, X):
        s = scores3(m.predict_proba(X)); return np.c_[s["ov"], s["mild"]]

    def oof_on(rows_mask, exclude):
        out = np.full((len(y3), 2), np.nan)
        inner = [j for j in folds if j not in exclude]
        for j in inner:
            fit = lab & rows_mask & (fold != j)
            m = fit_lr(Xq[fit], y3[fit].astype(int), C)
            sel = trm & (fold == j)
            out[sel] = sc(m, Xq[sel])
        return out
    res = {}
    for k in folds:
        inner_rows = trm & (fold != k)
        Z = oof_on(inner_rows, {k})                          # rows of folds != k: inner OOF without fold k labels
        m = fit_lr(Xq[lab & (fold != k)], y3[lab & (fold != k)].astype(int), C)
        sel = ~inner_rows                                     # fold k rows (+ dev rows, unused) from the folds!=k model
        Z[sel] = sc(m, Xq[sel])
        res[k] = Z
    Z = oof_on(trm, set())
    m = fit_lr(Xq[lab], y3[lab].astype(int), C)
    Z[~trm] = sc(m, Xq[~trm])
    res["full"] = Z
    return res


# ------------------------------------------------------------------------------------------------ candidates
class Design:
    """feature matrix per outer fold (nested blocks differ per fold) + 'full' (train OOF / dev rows)."""

    def __init__(self, static, static_names, nested=None, nested_names=()):
        self.S, self.names, self.N = static, list(static_names) + list(nested_names), nested

    def X(self, k):
        if self.N is None:
            return self.S
        return np.c_[self.S, self.N[k]]


def cv_probs(D, y, trm, fold, C, multi=True, n_jobs=5):
    lab = trm & ~np.isnan(y)
    folds = sorted(set(fold[trm].astype(int)))

    def one(k):
        X = D.X(k)
        return fit_lr(X[lab & (fold != k)], y[lab & (fold != k)].astype(int), C, multi)
    ms = Parallel(n_jobs=n_jobs)(delayed(one)(k) for k in folds)
    P = np.full((len(y), 3 if multi else 2), np.nan)
    for k, m in zip(folds, ms):
        sel = trm & (fold == k)
        P[sel] = m.predict_proba(D.X(k)[sel])
    return P, dict(zip(folds, ms))


def build_designs(L, trm, fold, sets):
    vols = list(L.index)
    y3 = np.where(trm, L.fib3.values, np.nan)
    blk = {}
    blk["A"] = block_A(vols)
    need = set("".join(s.split("+")) for s in sets)
    allb = set(b for s in sets for b in s.split("+"))
    if "Xov" in allb:
        blk["Xov"] = block_X(vols, ["fs3ov_meanr_w0"])
    if "Xm" in allb:
        blk["Xm"] = block_X(vols, ["fs3mild_meanr_w0"])
    if "B" in allb:
        blk["B"] = block_B(vols, trm)
    if allb & {"Q", "Qs"}:
        Xq, qn, qok = block_Q(vols, trm, "clip")
        blk["Q"] = (Xq, qn)
        log(f"quant: {qok.sum()}/{len(qok)} ok rows ({qok[trm].sum()}/{trm.sum()} train)")
    if "Qn" in allb:
        Xn, qn2, _ = block_Q(vols, trm, "normal")
        blk["Qn"] = (Xn, qn2)
    nested = None
    if "Qs" in allb:
        nested = nested_Qs(blk["Q"][0], y3, trm, fold)
    D = {}
    for s in sets:
        parts = s.split("+")
        st = [blk[p][0] for p in parts if p != "Qs"]
        nm = sum([blk[p][1] for p in parts if p != "Qs"], [])
        D[s] = Design(np.concatenate(st, 1), nm, nested if "Qs" in parts else None, ["Qs_ov", "Qs_mild"] if "Qs" in parts else ())
    del need
    return D


R3_SETS = ["A", "A+Xov", "A+Xm", "A+Xov+Xm", "A+B", "A+Q", "A+Qn", "A+Qs", "A+Xm+Qs", "A+Xov+Qs", "A+Xov+Xm+Qs", "A+Xm+Qn",
           "A+Xov+Xm+Qn"]
C_GRID = {"base": (0.003, 0.01, 0.03, 0.1), "B": (0.0003, 0.001, 0.003, 0.01)}


def cgrid(s):
    return C_GRID["B"] if "B" in s.split("+") else C_GRID["base"]


def stage_oof(a):
    L = load_labels()
    trm = (L.split == "train").values
    if a.quant_subset:          # INTERIM only: train rows that already have quant features (all candidates on the same rows)
        qv = load_quant(list(L.index))
        trm = trm & (qv.status == "ok").values
        log(f"INTERIM quant subset: {trm.sum()} train rows")
    fold = L.fold.values.astype(float)
    y3 = np.where(trm, L.fib3.values, np.nan)
    yb = np.where(trm, L.y_v6.values, np.nan)
    Lt = L[trm]
    sets = a.sets.split(",") if a.sets else R3_SETS
    tag = a.tag
    D = build_designs(L, trm, fold, sets)
    # ---- sanity: block A C=0.01 == U6 out5mm R3 / R2
    z = np.load(U6 + "/R3/oof_probs.npz", allow_pickle=True)
    Pold = pd.DataFrame(z["P"], index=z["vol"]).reindex(Lt.index).values
    r2old = pd.read_csv(U6 + "/R2/oof_scores.csv").set_index("volume")[F].reindex(Lt.index).values
    P0, _ = cv_probs(D["A"], y3, trm, fold, 0.01)
    sanity = {"R3_A_C0.01_max_abs_dP_vs_U6": float(np.nanmax(np.abs(P0[trm] - Pold))), "n_train_rows": int(trm.sum()),
              "U6_R3_oof_M1": metric_vals(Lt, scores3(Pold))["M1"], "U6_R2_oof_M1": metric_vals(Lt, {k: logit(r2old) for k in ("ov", "mild", "any")})["M1"]}
    P0b, _ = cv_probs(D["A"], yb, trm, fold, 0.01, multi=False)
    sanity["R2_A_C0.01_spearman_vs_U6_uncal"] = float(pd.Series(P0b[trm, 1]).corr(pd.Series(r2old), method="spearman"))
    log("sanity", sanity)
    rows, keep = [], {}
    for s in sets:
        for C in cgrid(s):
            P, _ = cv_probs(D[s], y3, trm, fold, C)
            mv = metric_vals(Lt, scores3(P[trm]))
            rows.append({"模型": "R3", "特徵組": s, "C": C, "維度": len(D[s].names), **{f"OOF {k}": v for k, v in mv.items()}})
            keep[("R3", s, C)] = P[trm]
            log("R3", s, C, {k: round(v, 4) for k, v in mv.items()})
            Pb, _ = cv_probs(D[s], yb, trm, fold, C if "B" in s.split("+") else C, multi=False)
            sb = logit(Pb[trm, 1])
            mv = metric_vals(Lt, {k: sb for k in ("ov", "mild", "any")})
            mv["v6"] = auroc(Lt.y_v6.values, sb)
            rows.append({"模型": "R2", "特徵組": s, "C": C, "維度": len(D[s].names), **{f"OOF {k}": v for k, v in mv.items()}})
            keep[("R2", s, C)] = Pb[trm, 1]
            log("R2", s, C, {k: round(v, 4) for k, v in mv.items()})
    R = pd.DataFrame(rows)
    os.makedirs(R3X + "/tables", exist_ok=True)
    R.to_csv(R3X + f"/tables/candidates_oof{tag}.csv", index=False)
    sel = {}
    for mdl in ("R3", "R2"):
        b = R[R["模型"] == mdl].sort_values("OOF M1", ascending=False).iloc[0]
        sel[mdl] = {"set": b["特徵組"], "C": float(b.C), "oof_M1": float(b["OOF M1"]),
                    "rule": "max train 5-fold OOF M1 AUROC (明顯 vs 陰性, grey removed); dev not used"}
    json.dump({"selection": sel, "sanity": sanity, "sets": sets}, open(R3X + f"/work/selection{tag}.json", "w"), indent=1, ensure_ascii=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(R.round(4).to_string())
    print(json.dumps(sel, ensure_ascii=False, indent=1))


# ------------------------------------------------------------------------------------------------ final
def boot_w(pid, B, seed):
    u, inv = np.unique(pid, return_inverse=True)
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(B)]).astype(float)


def compare_table(Lx, S_new, S_old, tag, seed, B=1000):
    W = boot_w(Lx.patient_id.values, B, seed)
    rows = []
    for mid, nm, key, pf, nf in METRICS:
        P_, N_ = pf(Lx).values, nf(Lx).values
        m = P_ | N_
        y = P_[m].astype(float)
        a_new, a_old = auroc(y, S_new[key][m]), auroc(y, S_old[key][m])
        bn = np.array([auroc(y, S_new[key][m], w[m]) for w in W]); bo = np.array([auroc(y, S_old[key][m], w[m]) for w in W])
        rows.append({"資料": tag, "指標": mid, "指標名稱": nm, "n 陽": int(P_.sum()), "n 陰": int(N_.sum()),
                     "新 AUROC": a_new, "新 CI 低": np.percentile(bn, 2.5), "新 CI 高": np.percentile(bn, 97.5),
                     "舊 AUROC": a_old, "Δ 新−舊": a_new - a_old,
                     "Δ CI 低": np.percentile(bn - bo, 2.5), "Δ CI 高": np.percentile(bn - bo, 97.5),
                     "新 ±2歲配對": matched_auc(y, S_new[key][m], Lx.age.values[m]),
                     "舊 ±2歲配對": matched_auc(y, S_old[key][m], Lx.age.values[m])})
    return rows


def stage_final(a):
    done = R3X + "/work/dev.done"
    root = R3X + "/dryrun_final" if a.dry else R3X       # --dry: full flow into dryrun_final/, OOF only, NO dev metric, no lock
    assert a.dry or not os.path.exists(done), "dev already evaluated once (work/dev.done)"
    J = json.load(open(R3X + f"/work/selection{a.tag}.json"))
    sel = J["selection"]
    L = load_labels()
    trm = (L.split == "train").values; dvm = (L.split == "dev").values
    fold = L.fold.values.astype(float)
    y3 = np.where(trm, L.fib3.values, np.nan)
    yb = np.where(trm, L.y_v6.values, np.nan)
    D = build_designs(L, trm, fold, sorted({sel["R3"]["set"], sel["R2"]["set"]}))
    Lt, Ld = L[trm], L[dvm]
    vt, vd = np.array(Lt.index), np.array(Ld.index)
    ft = fold[trm].astype(int)
    lab3 = trm & ~np.isnan(y3); labb = trm & ~np.isnan(yb)
    # ---------------- R3
    s, C = sel["R3"]["set"], sel["R3"]["C"]
    od = root + "/R3"; os.makedirs(od + "/tables", exist_ok=True)
    P, fms = cv_probs(D[s], y3, trm, fold, C)
    Xf = D[s].X("full")
    full = fit_lr(Xf[lab3], y3[lab3].astype(int), C)
    Pd = full.predict_proba(Xf[dvm])
    np.savez(od + "/oof_probs.npz", vol=vt, P=P[trm])
    np.savez(od + "/dev_probs.npz", vol=vd, P=Pd)
    pickle.dump({"full_model": full, "fold_models": fms, "selection": sel["R3"], "features": D[s].names, "classes": CLS},
                open(od + "/models.pkl", "wb"))
    json.dump({"model": "R3x fibrosis 3-class softmax head (r3x_fit.py; U6 u6_fib3 recipe + new 5 mm blocks)", "selection": sel["R3"],
               "features": D[s].names, "n_train": int(trm.sum()), "n_dev": int(dvm.sum()), "sanity": J["sanity"],
               "note": "oof_probs.npz = train 5-fold OOF (split.csv folds); dev_probs.npz = full-train refit; same format as U6 out5mm/R3"},
              open(od + "/meta.json", "w"), indent=1, ensure_ascii=False, default=float)
    json.dump({"selection": sel["R3"]}, open(od + "/selection.json", "w"), indent=1, ensure_ascii=False)
    # ---------------- R2
    s2, C2 = sel["R2"]["set"], sel["R2"]["C"]
    od2 = root + "/R2"; os.makedirs(od2 + "/uncalibrated", exist_ok=True)
    Pb, fmb = cv_probs(D[s2], yb, trm, fold, C2, multi=False)
    Xf2 = D[s2].X("full")
    fullb = fit_lr(Xf2[labb], yb[labb].astype(int), C2, multi=False)
    po, pdv = Pb[trm, 1], fullb.predict_proba(Xf2[dvm])[:, 1]
    yo = yb[trm]; ok = ~np.isnan(yo)
    pm = LogisticRegression(C=1e6, max_iter=2000).fit(logit(po[ok])[:, None], yo[ok])
    co, cd = pm.predict_proba(logit(po)[:, None])[:, 1], pm.predict_proba(logit(pdv)[:, None])[:, 1]
    pd.DataFrame({"volume": vt, "fold": ft, F: po}).to_csv(od2 + "/uncalibrated/oof_scores.csv", index=False, float_format="%.6f")
    pd.DataFrame({"volume": vd, F: pdv}).to_csv(od2 + "/uncalibrated/dev_scores.csv", index=False, float_format="%.6f")
    pd.DataFrame({"volume": vt, "fold": ft, F: co}).to_csv(od2 + "/oof_scores.csv", index=False, float_format="%.6f")
    pd.DataFrame({"volume": vd, F: cd}).to_csv(od2 + "/dev_scores.csv", index=False, float_format="%.6f")
    platt = {"a": float(pm.coef_[0, 0]), "b": float(pm.intercept_[0])}
    pickle.dump({"finding": F, "inputs": D[s2].names, "C": C2, "fold_models": fmb, "full_model": fullb, "platt_model": pm, "platt": platt},
                open(od2 + "/stacker.pkl", "wb"))
    json.dump({"finding": F, "selection": sel["R2"], "C": C2, "n_train": int(trm.sum()), "n_dev": int(dvm.sum()), "inputs": D[s2].names,
               "platt": platt, "target": "y_v6 binary (as U6 R2); selection on OOF M1",
               "protocol": "C / block set on train nested OOF M1; dev = full-train refit; test_locked never read"},
              open(od2 + "/meta.json", "w"), indent=1, ensure_ascii=False, default=float)
    # ---------------- metrics: OOF (CI) + the ONE dev evaluation, vs U6 out5mm R3 / R2 on the same rows
    def old(split, idx):
        z = np.load(U6 + f"/R3/{'oof' if split == 'train' else 'dev'}_probs.npz", allow_pickle=True)
        P_ = pd.DataFrame(z["P"], index=z["vol"]).reindex(idx).values
        r = pd.read_csv(U6 + f"/R2/{'oof' if split == 'train' else 'dev'}_scores.csv").set_index("volume")[F].reindex(idx).values
        return P_, r
    Po_t, r_t = old("train", Lt.index); Po_d, r_d = old("dev", Ld.index)
    assert np.isfinite(Po_t).all() and np.isfinite(Po_d).all()
    rows = []
    rows += [{"模型": "R3", **r} for r in compare_table(Lt, scores3(P[trm]), scores3(Po_t), "train OOF", 0)]
    rows += [{"模型": "R2", **r} for r in compare_table(Lt, {k: logit(co) for k in ("ov", "mild", "any")}, {k: logit(r_t) for k in ("ov", "mild", "any")}, "train OOF", 0)]
    if not a.dry:
        rows += [{"模型": "R3", **r} for r in compare_table(Ld, scores3(Pd), scores3(Po_d), "dev（一次）", 1)]
        rows += [{"模型": "R2", **r} for r in compare_table(Ld, {k: logit(cd) for k in ("ov", "mild", "any")}, {k: logit(r_d) for k in ("ov", "mild", "any")}, "dev（一次）", 1)]
    R = pd.DataFrame(rows)
    os.makedirs(root + "/tables", exist_ok=True)
    R.to_csv(root + "/tables/final_oof_dev.csv", index=False)
    if not a.dry:
        open(done, "w").write(time.strftime("%F %T") + f" selection={json.dumps(sel, ensure_ascii=False)}\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(R.drop(columns=["指標名稱"]).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["oof", "final"])
    ap.add_argument("--sets", default="")
    ap.add_argument("--tag", default="", help="suffix for candidates / selection files (final reads the untagged selection.json)")
    ap.add_argument("--dry", action="store_true", help="final: dry run (outputs to dryrun_final/, OOF only, no dev metric, no lock)")
    ap.add_argument("--quant-subset", action="store_true", help="INTERIM: restrict train rows to those with quant features")
    a = ap.parse_args()
    {"oof": stage_oof, "final": stage_final}[a.stage](a)
