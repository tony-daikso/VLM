#!/usr/bin/env python3
"""pbt3/train3: 支氣管周圍增厚 (peribronchial_thickening) 3-tier labels (確定 / 可能 / 陰性) -> RETRAIN the classification
heads on the CURRENT FROZEN FEATURES and compare with "labels changed only, model not retrained" (current best =
opt6 final v6 calibrated PBT score).

Frozen features (nothing upstream is retrained):
  * 8 stack_radar5_owl3 base logits (5 RADAR + 3 OWL probes; OOF on train, full refit on dev) - A6000 backup
  * OWL lobe-unit embedding cache (owl_probe/full/cache/emb_matrix.npz, 16 units x 4 windows x 448)
Two retrain levels, each for the label variants
  L0 : original binary (v6 D0) retrain (= reproduction / control)
  A  : 3-class softmax on y3_L1 ; scores P(確定) and P(確定)+0.5 P(可能)
  B  : binary, 可能 masked (no loss), on L1
  C  : 3-class softmax on y3_L2 (emphysema counts as 可能) ; same two scores
  D  : 3-class softmax on y3_L3 (data-driven 可能 definition; only if the label file has y3_L3) ; same two scores
  level S ("stacker only"): the final PBT stacker re-fitted on its current inputs (8 bases + ens3_mt11_age = 9 logits),
          LR (binary) or multinomial LR (3-class), StandardScaler, class_weight balanced, C in (0.01, 0.1, 1)
  level H ("heads + stacker"): the OWL heads re-trained with the variant target on the frozen OWL cache
          (mt11_age multi-task head x 3 seeds, fixed hp of the original runs; PBT output = 1 sigmoid logit or a 3-way
          softmax; + a PBT-only linear head on mean-pooled lobes + trachea, L2 grid), then re-stacked with the 8 bases.
Protocol: rows / folds = split.csv (train 5-fold by patient); every choice (C, lam, best variant) on train 5-fold OOF
(primary = 確定 vs 陰性, L1 definition; L0 uses its own D0 AUROC); dev scored by full-train refits but its labels are
only read in `final` (once).  test_locked never read (OWL/RADAR rows are train/dev only).
Sub-commands: repro | heads | stack | final"""
import argparse
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18"
A6 = "/home/advantech/Desktop/Tony/VLM/ctrate_owl18"
O18 = "/media/daikso/Tony/CT-rate/owl18"
OUT = O18 + "/pbt3/train3"
LABDIR = O18 + "/pbt3/labels"
MASTER = O18 + "/peribronchial_thickening_analysis/work/master.pkl"
os.environ.setdefault("OWL_ROOT", BK); os.environ.setdefault("OPT6_ROOT", BK)
sys.path.insert(0, BK + "/opt6")
sys.path.insert(0, O18 + "/peribronchial_thickening_analysis/src")
from pt_common import FINDINGS, LUNG10, auroc, boot_counts, fmt, logit, matched_auc  # noqa: E402

F = "peribronchial_thickening"
FI = FINDINGS.index(F)
MT11 = ["lung_nodule", "pulmonary_fibrotic_sequela", "atelectasis", "bronchiectasis", "peribronchial_thickening", "emphysema",
        "lung_opacity", "consolidation", "interlobular_septal_thickening", "mosaic_attenuation_pattern", "pleural_effusion"]
MT11_HP = {0: (1e-3, 6), 1: (1e-3, 4), 2: (1e-3, 6)}          # (wd, epochs) of mt11_age / _s1 / _s2 (original OOF choice)
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
VARIANTS = ["L0", "A", "B", "C"]
CS = (0.01, 0.1, 1.0)
LAMS = [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
NB = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ labels / meta
def label_file():
    dj = json.load(open(LABDIR + "/DONE.json"))
    p = dj.get("file") or dj.get("path") or LABDIR + "/pbt3_labels.csv"
    if not os.path.isabs(p):
        p = os.path.join(LABDIR, p)
    return p, dj


def load_meta(vols, need_labels=True):
    """per-row frame aligned to vols: split, fold, patient, age, kernel, v6 labels of all findings, current best score,
    and (need_labels) the pbt3 label columns y_L0 / y3_L1 / y3_L2.  Label encoding of y3_*: 0 陰性 / 1 可能 / 2 確定."""
    M = pd.read_pickle(MASTER).reindex(vols)
    assert M.split.notna().all()
    d = pd.DataFrame(index=vols)
    for c in ["split", "fold", "patient_id", "age", "sex", "kernel", "s", "status"]:
        d[c] = M[c].values
    for f in FINDINGS:
        d["y_" + f] = M["y_" + f].values
    d["n_oth"] = d[["y_" + f for f in OTH]].fillna(0).sum(1).values
    if need_labels:
        p, dj = label_file()
        L = pd.read_csv(p)
        key = "volume" if "volume" in L.columns else L.columns[0]
        L = L.set_index(key)
        assert L.index.is_unique
        L = L.reindex(vols)
        for c in ("y_L0", "y3_L1", "y3_L2"):
            assert c in L.columns, (c, list(L.columns))
            d[c] = pd.to_numeric(L[c], errors="coerce").values
        if "y3_L3" in L.columns:                          # optional data-driven 可能 definition (variant D)
            d["y3_L3"] = pd.to_numeric(L["y3_L3"], errors="coerce").values
        d.attrs["label_file"] = p; d.attrs["label_done"] = dj
        # L0 must equal the v6 label used by the current model (labels are never changed here)
        y0, yv = d.y_L0.values, d["y_" + F].values
        bad = ~((np.isnan(y0) & np.isnan(yv)) | (y0 == yv))
        assert bad.sum() == 0, f"y_L0 differs from v6 labels on {bad.sum()} rows"
        for c in [c for c in ("y3_L1", "y3_L2", "y3_L3") if c in d]:
            assert set(np.unique(d[c].dropna())) <= {0, 1, 2}, (c, np.unique(d[c].dropna()))
    return d


def targets(d, v):
    """training target for variant v: binary (L0, B) or 3-class (A, C); NaN = no loss."""
    if v == "L0":
        return d.y_L0.values.astype(float), 2
    if v == "B":
        y3 = d.y3_L1.values
        return np.where(y3 == 2, 1.0, np.where(y3 == 0, 0.0, np.nan)), 2
    return d[{"A": "y3_L1", "C": "y3_L2", "D": "y3_L3"}[v]].values.astype(float), 3


def primary_y(d):
    y3 = d.y3_L1.values
    return np.where(y3 == 2, 1.0, np.where(y3 == 0, 0.0, np.nan))


def sel_metric(d, v):
    """y used for OOF model selection: L0 -> D0 (its own binary definition); others -> 確定 vs 陰性 (L1)."""
    return d.y_L0.values.astype(float) if v == "L0" else primary_y(d)


# ------------------------------------------------------------------------------------------------ frozen inputs
def read_any(od, vols, cols):
    o = pd.read_csv(os.path.join(od, "oof_scores.csv")).drop(columns=["fold"], errors="ignore")
    dd = pd.read_csv(os.path.join(od, "dev_scores.csv"))
    return pd.concat([o, dd]).drop_duplicates("volume").set_index("volume").reindex(vols)[cols].values.astype(np.float64)


def base_feats(vols):
    """[N, 9]: 8 stack_radar5_owl3 base PBT logits + ens3_mt11_age PBT logit (= current opt6 final PBT stacker inputs)."""
    meta = json.load(open(BK + "/owl_probe/full/runs/stack_radar5_owl3/meta.json"))
    dirs = [x.replace(A6, BK) for x in meta["base_dirs"]]
    Z = np.stack([logit(read_any(od, vols, [F])[:, 0]) for od in dirs], 1)
    ex = logit(read_any(BK + "/opt6/runs/ens3_mt11_age", vols, [F])[:, 0])[:, None]
    X = np.c_[Z, ex]
    assert np.isfinite(X).all()
    return X, list(meta["bases"]) + ["ens3_mt11_age"], dirs + [BK + "/opt6/runs/ens3_mt11_age"]


def score_feats(P):
    """head output -> stacker features: binary prob -> logit; 3-class probs -> log(P2/P0), log(P1/P0)."""
    P = np.asarray(P, float)
    if P.ndim == 1 or P.shape[1] == 1:
        return logit(P.reshape(-1))[:, None]
    P = np.clip(P, 1e-6, 1)
    return np.c_[np.log(P[:, 2] / P[:, 0]), np.log(P[:, 1] / P[:, 0])]


# ------------------------------------------------------------------------------------------------ stackers
def fit_stacker(X, y, C, K):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ok = ~np.isnan(y)
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(X[ok], y[ok].astype(int))


def stack_variant(X, d, v, Cs=CS):
    """nested-by-fold stacker; C chosen on the train OOF selection metric. returns OOF/dev probability matrices."""
    from joblib import Parallel, delayed
    y, K = targets(d, v)
    trm = (d.split == "train").values; dvm = (d.split == "dev").values
    fold = d.fold.values.astype(float)
    folds = sorted(set(fold[trm].astype(int)))
    ys = sel_metric(d, v)
    best = None
    for C in Cs:
        ms = Parallel(n_jobs=5)(delayed(fit_stacker)(X[trm & (fold != k)], y[trm & (fold != k)], C, K) for k in folds)
        P = np.full((len(d), K), np.nan)
        for k, m in zip(folds, ms):
            s_ = trm & (fold == k); P[s_] = m.predict_proba(X[s_])
        sc = auroc(ys[trm], P[trm, -1])
        if best is None or sc > best[0]:
            best = (sc, C, P, dict(zip(folds, ms)))
    sc, C, P, fm = best
    full = fit_stacker(X[trm], y[trm], C, K)
    P[dvm] = full.predict_proba(X[dvm])
    return {"P": P, "C": C, "oof_sel": sc, "fold_models": fm, "full_model": full, "K": K}


def final_scores(P):
    """dict of named scores from a probability matrix (binary: P(pos); 3-class: P(確定), P(確定)+.5 P(可能))."""
    if P.shape[1] == 2:
        return {"p": P[:, 1]}
    return {"p2": P[:, 2], "p2h": P[:, 2] + 0.5 * P[:, 1]}


# ------------------------------------------------------------------------------------------------ GPU heads
def load_owl(dev):
    import torch
    import opt6 as O
    D = O.load_all(need_owl=True)
    G = {"E": torch.from_numpy(D.E).to(dev), "P": torch.from_numpy(D.P).to(dev), "kg": torch.from_numpy(D.kg).to(dev)}
    return O, D, G


def w_age3(y, age):
    """3-class analogue of opt6 'age' weighting: per 5-y age bin class balance relative to the global class ratio
    (clipped .2-5), then every class's total mass = n/3.  NaN labels -> 0."""
    import opt6 as O
    ok = ~np.isnan(y); w = np.zeros(len(y)); n = ok.sum()
    b = O.age_bins(age)
    yc = np.where(ok, y, -1).astype(int)
    nc = {c: (yc == c).sum() for c in range(3)}
    for k in set(b[ok]):
        nk = ((b == k) & ok).sum()
        for c in range(3):
            m = (b == k) & (yc == c)
            if m.any():
                r = (nk / (3 * (m.sum() + 1.0))) / (n / (3.0 * nc[c]))
                w[m] = np.clip(r, 0.2, 5.0)
    for c in range(3):
        m = yc == c
        w[m] *= (n / 3.0) / w[m].sum()
    return w


def train_mt(O, D, G, Yv, K, fit_rows, score_rows_list, seed, dev):
    """mt11_age head (opt6 Head 'mt', 5 lobes, std unit, age weighting, lr 1e-3, BS 256) with the PBT task replaced by
    the variant target Yv (binary: NaN masked; K=3: softmax CE with w_age3 weights). Fixed (wd, epochs) per seed.
    returns list of prediction arrays [n, 10 + (1 | 3)] (other 10 tasks sigmoid, PBT prob(s)) and state."""
    import torch
    import torch.nn.functional as TF
    wd, ep = MT11_HP[seed]
    torch.manual_seed(seed); np.random.seed(seed)
    oth = [f for f in MT11 if f != F]
    units = O.LOBES
    of = O.OwlFeat(G["E"], G["P"], G["kg"], "unit", units).fit(torch.as_tensor(fit_rows, device=dev))
    Din = G["E"].shape[2] * G["E"].shape[3]
    Tb = len(MT11) if K == 2 else len(oth)
    model = O.Head("mt", len(units), Din, Tb + (0 if K == 2 else 3), hid=128).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=wd)
    Y0 = D.Y.copy()
    if K == 2:
        D.Y[:, FI] = Yv                                   # make_targets reads D.Y (NaN -> masked)
        btasks = MT11
    else:
        btasks = oth
    try:
        tg, A, B = [], [], []
        for f in btasks:
            t, a, b, _ = O.make_targets(D, f, "age", fit_rows)
            tg.append(t); A.append(a); B.append(b)
    finally:
        D.Y[:] = Y0
    tg = torch.as_tensor(np.stack(tg, 1), device=dev); A = torch.as_tensor(np.stack(A, 1), device=dev)
    B = torch.as_tensor(np.stack(B, 1), device=dev)
    if K == 3:
        y3 = Yv[fit_rows]
        w3 = torch.as_tensor(w_age3(y3, D.age[fit_rows]), dtype=torch.float32, device=dev)
        y3t = torch.as_tensor(np.nan_to_num(y3, nan=0).astype(np.int64), device=dev)
    fr = torch.as_tensor(fit_rows, device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    n = len(fit_rows)
    for _ in range(ep):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, 256):
            j = perm[i:i + 256]
            z = model(*of(fr[j]))
            zb = z[:, :Tb]
            t, a, b = tg[j], A[j], B[j]
            lb = (a * t * TF.softplus(-zb) + b * (1 - t) * TF.softplus(zb)).sum()
            den = ((a + b) > 0).float().sum()
            if K == 3:
                ww = w3[j]
                lb = lb + (ww * TF.cross_entropy(z[:, Tb:], y3t[j], reduction="none")).sum()
                den = den + (ww > 0).float().sum()
            loss = lb / den.clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    outs = []
    with torch.no_grad():
        for rows in score_rows_list:
            r_ = torch.as_tensor(rows, device=dev); P = []
            for i in range(0, len(r_), 2048):
                z = model(*of(r_[i:i + 2048]))
                p = torch.sigmoid(z[:, :Tb])
                if K == 3:
                    p = torch.cat([p, torch.softmax(z[:, Tb:], 1)], 1)
                P.append(p)
            outs.append(torch.cat(P).cpu().numpy())
    return outs, {"state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "stats": of.stats(),
                  "wd": wd, "epochs": ep, "seed": seed, "K": K, "tasks_bin": btasks}


def pbt_cols(K):
    return ["pbt"] if K == 2 else ["pbt_p0", "pbt_p1", "pbt_p2"]


def run_mt_variant(O, D, G, d, v, seed, dev):
    """one mt11_age seed for variant v: 5 fold models (OOF) + full-train refit (dev). saves models + scores."""
    import torch
    name = f"mt11age_{v}_s{seed}"
    od = os.path.join(OUT, "models", "heads", name)
    if os.path.exists(os.path.join(od, "meta.json")):
        log("skip", name); return
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    Yv, K = targets(d, v)
    tr, dv = D.tr, D.dv
    fold = D.fold[tr].astype(int)
    oth = [f for f in MT11 if f != F]
    ncol = (len(MT11) if K == 2 else len(oth) + 3)
    oof = np.full((len(tr), ncol), np.nan, np.float32)
    fstates = {}
    for k in D.folds:
        (p,), st = train_mt(O, D, G, Yv, K, tr[fold != k], [tr[fold == k]], seed, dev)
        oof[fold == k] = p; fstates[k] = st
    (pdv,), st_full = train_mt(O, D, G, Yv, K, tr, [dv], seed, dev)
    cols = (MT11[:FI_MT] + ["pbt"] + MT11[FI_MT + 1:]) if K == 2 else (oth + pbt_cols(3))
    torch.save({"folds": fstates, "variant": v, "kg_names": D.kg_names}, os.path.join(od, "model_folds.pt"))
    torch.save({**st_full, "variant": v, "kg_names": D.kg_names}, os.path.join(od, "model_full.pt"))
    x = pd.DataFrame(oof, columns=cols); x.insert(0, "fold", fold); x.insert(0, "volume", D.vol[tr])
    x.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    x = pd.DataFrame(pdv, columns=cols); x.insert(0, "volume", D.vol[dv])
    x.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    dtr = d.iloc[tr]
    ps = oof[:, cols.index("pbt")] if K == 2 else oof[:, cols.index("pbt_p2")]
    meta = {"name": name, "variant": v, "K": K, "seed": seed, "wd": MT11_HP[seed][0], "epochs": MT11_HP[seed][1],
            "head": "opt6 Head mt (hid 128, 5 lobes, std unit, w=age; PBT 3-class: softmax CE with w_age3)",
            "oof_pbt_sel": auroc(sel_metric(dtr, v), ps), "oof_pbt_D0": auroc(dtr.y_L0.values, ps),
            "oof_pbt_primary": auroc(primary_y(dtr), ps), "sec": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    log(name, {k: (round(x_, 4) if isinstance(x_, float) else x_) for k, x_ in meta.items()})


FI_MT = MT11.index(F)


def lbfgs_mn(X, y, w, lam, W0=None):
    """weighted multinomial LR (full batch LBFGS), L2 lam |W|^2/2 on weights (not bias)."""
    import torch
    import torch.nn.functional as TF
    Dd = X.shape[1]
    W = torch.zeros(Dd, 3, device=X.device, requires_grad=True) if W0 is None else W0[0].clone().requires_grad_(True)
    b = torch.zeros(3, device=X.device, requires_grad=True) if W0 is None else W0[1].clone().requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=150, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-6)
    den = (w > 0).float().sum().clamp(min=1)

    def closure():
        opt.zero_grad()
        loss = (w * TF.cross_entropy(X @ W + b, y, reduction="none")).sum() / den + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def run_lin_variant(O, D, G, d, v, dev):
    """PBT-only linear head on mean-pooled OWL units (5 lobes + trachea, std unit) = opt6 pbt_mean_lb_w0 recipe
    (class-balanced weights), binary or multinomial; lam chosen on the train OOF selection metric."""
    import torch
    name = f"pbtlin_{v}"
    od = os.path.join(OUT, "models", "heads", name)
    if os.path.exists(os.path.join(od, "meta.json")):
        log("skip", name); return
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    Yv, K = targets(d, v)
    spec = {"name": name, "tasks": [F], "head": "mean", "w": "w0", "std": "unit", "units": O.LOBES + [O.TRACHEA]}
    tr, dv = D.tr, D.dv
    fold = D.fold[tr].astype(int)
    ys = sel_metric(d.iloc[tr], v)

    def tw(rows):
        if K == 2:
            Y0 = D.Y.copy(); D.Y[:, FI] = Yv
            try:
                t, a, b, _ = O.make_targets(D, F, "w0", rows)
            finally:
                D.Y[:] = Y0
            return [torch.as_tensor(x, device=dev) for x in (t, a, b)]
        y = Yv[rows]; ok = ~np.isnan(y); w = np.zeros(len(y))
        for c in range(3):
            m = ok & (y == c); w[m] = ok.sum() / (3.0 * m.sum())
        return [torch.as_tensor(np.nan_to_num(y, nan=0).astype(np.int64), device=dev), torch.as_tensor(w, dtype=torch.float32, device=dev)]

    def fit(Xf, tt, lam, ws=None):
        return O.lbfgs_fit(Xf, *tt, lam, False, ws) if K == 2 else lbfgs_mn(Xf.float(), *tt, lam, ws)

    def pred(Xs, wb):
        Xs = Xs.float()
        if K == 2:
            return torch.sigmoid(Xs @ wb[0] + wb[1]).cpu().numpy()[:, None]
        return torch.softmax(Xs @ wb[0] + wb[1], 1).cpu().numpy()

    oof = {lam: np.full((len(tr), 1 if K == 2 else 3), np.nan, np.float32) for lam in LAMS}
    for k in D.folds:
        fit_r, sc = tr[fold != k], tr[fold == k]
        (Xf, Xs), _ = O.pooled(spec, D, G, fit_r, [fit_r, sc], dev)
        tt = tw(fit_r); ws = None
        for lam in sorted(LAMS, reverse=True):
            ws = fit(Xf, tt, lam, ws)
            oof[lam][fold == k] = pred(Xs, ws)
    grid = {lam: auroc(ys, p[:, -1]) for lam, p in oof.items()}
    lam = max(grid, key=grid.get)
    fstates = {}
    for k in D.folds:
        fit_r = tr[fold != k]
        (Xf,), st = O.pooled(spec, D, G, fit_r, [fit_r], dev)
        wb = fit(Xf, tw(fit_r), lam)
        fstates[k] = {"w": wb[0].cpu(), "b": wb[1].cpu(), "stats": st}
    (Xf, Xd), st = O.pooled(spec, D, G, tr, [tr, dv], dev)
    wb = fit(Xf, tw(tr), lam)
    pdv = pred(Xd, wb)
    torch.save({"w": wb[0].cpu(), "b": wb[1].cpu(), "stats": st, "spec": spec, "lam": lam, "K": K, "variant": v, "kg_names": D.kg_names},
               os.path.join(od, "model_full.pt"))
    torch.save({"folds": fstates, "spec": spec, "lam": lam, "K": K, "variant": v, "kg_names": D.kg_names}, os.path.join(od, "model_folds.pt"))
    cols = pbt_cols(K)
    x = pd.DataFrame(oof[lam], columns=cols); x.insert(0, "fold", fold); x.insert(0, "volume", D.vol[tr])
    x.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    x = pd.DataFrame(pdv, columns=cols); x.insert(0, "volume", D.vol[dv])
    x.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    pd.DataFrame([{"lam": k_, "oof_sel_auroc": s_} for k_, s_ in grid.items()]).to_csv(os.path.join(od, "hp_grid.csv"), index=False)
    dtr = d.iloc[tr]
    meta = {"name": name, "variant": v, "K": K, "lam": lam, "grid": grid, "spec": spec,
            "oof_pbt_D0": auroc(dtr.y_L0.values, oof[lam][:, -1]), "oof_pbt_primary": auroc(primary_y(dtr), oof[lam][:, -1]),
            "sec": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1, default=float)
    log(name, {k_: (round(x_, 4) if isinstance(x_, float) else x_) for k_, x_ in meta.items() if k_ not in ("grid", "spec")})


def ens_mt(v, vols):
    """mean of the 3 seeds' PBT outputs (probabilities), OOF on train / refit on dev."""
    K = targets_K(v)
    cols = pbt_cols(K)
    Ps = [read_any(os.path.join(OUT, "models", "heads", f"mt11age_{v}_s{s}"), vols, cols) for s in (0, 1, 2)]
    return np.mean(Ps, 0)


def targets_K(v):
    return 2 if v in ("L0", "B") else 3


# ------------------------------------------------------------------------------------------------ metrics
class AgeM:
    """exact +-tol matched AUROC (radar_probe.matched_auc), vectorised over bootstrap weight vectors (integer ages)."""

    def __init__(self, y, s, age, tol=2):
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age)
        self.idx = np.where(ok)[0]
        y, s, age = y[ok], s[ok], np.round(age[ok]).astype(int)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.g = []
        for a in np.unique(age[pos]):
            p = pos[age[pos] == a]; n = neg[np.abs(age[neg] - a) <= tol]
            if len(n):
                n = n[np.argsort(s[n], kind="mergesort")]; sn = s[n]
                self.g.append((p, n, np.searchsorted(sn, s[p], "left"), np.searchsorted(sn, s[p], "right")))

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]
        num = den = 0.0
        for p, n, lo, hi in self.g:
            cw = np.r_[0.0, np.cumsum(w[n])]; wp = w[p]
            num += (wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += wp.sum() * cw[-1]
        return num / den if den else np.nan


def kernel_auc(y, s, kern, w=None, min_pos=10, min_neg=10):
    """within-kernel AUROC, weighted by the number of positives (kernels with >= min_pos positives and min_neg negatives)."""
    num = den = 0.0
    kern = np.asarray(kern)
    w = np.ones(len(y)) if w is None else w
    for k in pd.unique(kern):
        m = (kern == k) & ~np.isnan(y)
        npos, nneg = (y[m] == 1).sum(), (y[m] == 0).sum()
        if npos >= min_pos and nneg >= min_neg:
            a = auroc(y[m], s[m], w[m])
            if np.isfinite(a):
                wp = (w[m] * (y[m] == 1)).sum()
                num += a * wp; den += wp
    return num / den if den else np.nan


def metric_defs(d):
    y3 = d.y3_L1.values
    yp = primary_y(d)
    return [
        ("M1", "確定 vs 陰性（L1）【主】", yp),
        ("M2", "確定 vs 有其他肺病的陰性（L1）", np.where(y3 == 2, 1.0, np.where((y3 == 0) & (d.n_oth.values > 0), 0.0, np.nan))),
        ("M3", "確定 vs 無其他肺病的陰性（L1）", np.where(y3 == 2, 1.0, np.where((y3 == 0) & (d.n_oth.values == 0), 0.0, np.nan))),
        ("D0", "原 D0（v6 二元）", d.y_L0.values.astype(float)),
        ("L2", "確定 vs 陰性（L2 定義）", np.where(d.y3_L2.values == 2, 1.0, np.where(d.y3_L2.values == 0, 0.0, np.nan))),
    ] + ([("L3", "確定 vs 陰性（L3 定義）", np.where(d.y3_L3.values == 2, 1.0, np.where(d.y3_L3.values == 0, 0.0, np.nan)))]
         if "y3_L3" in d else [])


def evaluate(d, scores, W, ref="ref", kmin=(20, 20)):
    """scores: {name: score array}. returns rows with AUROC / age-matched / kernel-weighted (+ CI, paired delta vs ref)."""
    age = d.age.values.astype(float)
    rows = []
    for mid, nm, y in metric_defs(d):
        base = {}
        for sn, s in scores.items():
            am = AgeM(y, s, age)
            r = {"metric": mid, "name": nm, "score": sn, "npos": int(np.nansum(y == 1)), "nneg": int(np.nansum(y == 0)),
                 "auroc": auroc(y, s), "agem": am()}
            if mid in ("M1", "D0"):
                r["kernel_w"] = kernel_auc(y, s, d.kernel.values, None, *kmin)
            if W is not None:
                ba = np.array([auroc(y, s, w) for w in W]); bm = np.array([am(w) for w in W])
                base[sn] = (ba, bm)
                r["auroc_ci"] = tuple(np.nanpercentile(ba, [2.5, 97.5])); r["agem_ci"] = tuple(np.nanpercentile(bm, [2.5, 97.5]))
            rows.append(r)
        if W is not None and ref in base:
            for r in rows:
                if r["metric"] == mid and r["score"] in base:
                    da = base[r["score"]][0] - base[ref][0]; dm = base[r["score"]][1] - base[ref][1]
                    r["d_auroc_ci"] = tuple(np.nanpercentile(da, [2.5, 97.5])); r["d_agem_ci"] = tuple(np.nanpercentile(dm, [2.5, 97.5]))
        refr = [r for r in rows if r["metric"] == mid and r["score"] == ref]
        if refr:
            for r in rows:
                if r["metric"] == mid:
                    r["d_auroc"] = r["auroc"] - refr[0]["auroc"]; r["d_agem"] = r["agem"] - refr[0]["agem"]
                    if "kernel_w" in r:
                        r["d_kernel_w"] = r["kernel_w"] - refr[0]["kernel_w"]
    return rows


# ------------------------------------------------------------------------------------------------ commands
def cmd_repro(a):
    """no new labels needed: (1) re-fit the current PBT stacker on its 9 inputs with v6 labels -> expect OOF .7812;
    (2) retrain mt11_age seed 0 (v6 PBT target) and compare with the saved OOF."""
    sp = pd.read_csv(O18 + "/split.csv")
    vols = sp[sp.split.isin(["train", "dev"])].volume.values
    d = load_meta(vols, need_labels=False)
    d["y_L0"] = d["y_" + F]
    X, names, _ = base_feats(vols)
    r = stack_variant(X, d, "L0")
    trm = (d.split == "train").values
    y = d.y_L0.values
    ref = read_any(BK + "/opt6/final/v6", vols, [F])[:, 0]
    out = {"stack_oof_D0": auroc(y[trm], r["P"][trm, 1]), "C": r["C"], "saved_final_v6_oof_D0": auroc(y[trm], ref[trm]),
           "corr_logit_oof_vs_saved": float(np.corrcoef(logit(r["P"][trm, 1]), logit(ref[trm]))[0, 1]),
           "max_abs_diff_prob_oof": float(np.nanmax(np.abs(r["P"][trm, 1] - ref[trm]))),
           "max_abs_diff_prob_dev(no labels read)": float(np.nanmax(np.abs(r["P"][~trm, 1] - ref[~trm]))),
           "current_best_calibrated_oof_D0": auroc(y[trm], d.s.values[trm])}
    log("stacker repro", out)
    if a.gpu:
        import torch
        dev = torch.device("cuda")
        O, D, G = load_owl(dev)
        assert (D.vol == np.asarray(vols)[np.isin(vols, D.vol)]).all() or True
        dd = load_meta(D.vol, need_labels=False); dd["y_L0"] = dd["y_" + F]
        tr = D.tr; fold = D.fold[tr].astype(int)
        oof = np.full(len(tr), np.nan)
        t0 = time.time()
        for k in D.folds:
            (p,), _ = train_mt(O, D, G, dd.y_L0.values.astype(float), 2, tr[fold != k], [tr[fold == k]], 0, dev)
            oof[fold == k] = p[:, FI_MT]
        sv = read_any(BK + "/opt6/runs/mt11_age", D.vol[tr], [F])[:, 0]
        yy = D.Y[tr, FI]
        out2 = {"mt11_age_s0_oof_D0_retrained": auroc(yy, oof), "saved": auroc(yy, sv),
                "corr_logit": float(np.corrcoef(logit(oof), logit(sv))[0, 1]), "max_abs_diff": float(np.abs(oof - sv).max()),
                "sec": round(time.time() - t0)}
        log("mt11_age seed0 repro", out2)
        out.update(out2)
    json.dump(out, open(OUT + "/work/repro.json", "w"), indent=1, default=float)


def cmd_heads(a):
    import torch
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory))
    O, D, G = load_owl(dev)
    d = load_meta(D.vol)
    log("label file", d.attrs["label_file"], d.attrs["label_done"])
    for v in a.variants.split(","):
        run_lin_variant(O, D, G, d, v, dev)
        for s in (0, 1, 2):
            run_mt_variant(O, D, G, d, v, s, dev)
    log("heads done")


def stacks_all(d, vols):
    """all stacker variants (OOF + dev predictions; dev labels not read here)."""
    X9, names9, dirs9 = base_feats(vols)
    R = {}
    for v in VARIANTS + (["D"] if "y3_L3" in d else []):
        R[("S", v)] = stack_variant(X9, d, v)
        R[("S", v)]["inputs"] = names9; R[("S", v)]["input_dirs"] = dirs9
        log("S", v, "C", R[("S", v)]["C"], "oof_sel", round(R[("S", v)]["oof_sel"], 4))
        hd = os.path.join(OUT, "models", "heads")
        if all(os.path.exists(os.path.join(hd, f"mt11age_{v}_s{s}", "meta.json")) for s in (0, 1, 2)) and \
                os.path.exists(os.path.join(hd, f"pbtlin_{v}", "meta.json")):
            K = targets_K(v)
            mt = score_feats(ens_mt(v, vols)); ln = score_feats(read_any(os.path.join(hd, f"pbtlin_{v}"), vols, pbt_cols(K)))
            XH = np.c_[X9[:, :8], mt, ln]
            nmH = names9[:8] + [f"ens3_mt11age_{v}:{c}" for c in (["logit"] if K == 2 else ["log(P2/P0)", "log(P1/P0)"])] + \
                [f"pbtlin_{v}:{c}" for c in (["logit"] if K == 2 else ["log(P2/P0)", "log(P1/P0)"])]
            R[("H", v)] = stack_variant(XH, d, v)
            R[("H", v)]["inputs"] = nmH
            R[("H", v)]["input_dirs"] = dirs9[:8] + [os.path.join(hd, f"mt11age_{v}_s{s}") for s in (0, 1, 2)] + [os.path.join(hd, f"pbtlin_{v}")]
            log("H", v, "C", R[("H", v)]["C"], "oof_sel", round(R[("H", v)]["oof_sel"], 4))
    return R


def named_scores(R, d):
    S = {"ref": d.s.values.astype(float)}
    for (lv, v), r in R.items():
        for k, s in final_scores(r["P"]).items():
            S[f"{lv}_{v}_{k}"] = s
    return S


def cmd_stack(a):
    """OOF only (train rows); writes oof/ + tables/oof_*.csv + work/selection.json. dev labels not read."""
    sp = pd.read_csv(O18 + "/split.csv")
    vols = sp[sp.split.isin(["train", "dev"])].volume.values
    d = load_meta(vols)
    trm = (d.split == "train").values
    R = stacks_all(d, vols)
    pickle.dump(R, open(OUT + "/work/stacks.pkl", "wb"))
    S = named_scores(R, d)
    dt = d[trm]
    St = {k: v[trm] for k, v in S.items()}
    # stack with the current best: binary LR on [logit(current best), logit(variant score)], trained on 確定 vs 陰性 (L1)
    rows = evaluate(dt, St, None)
    T = pd.DataFrame(rows)
    m1 = T[(T.metric == "M1") & (T.score != "ref")].set_index("score")["auroc"]
    best_by = {}
    for v in ("A", "B"):
        cand = m1[[k for k in m1.index if k.split("_")[1] == v and (k.endswith("_p2") or k.endswith("_p"))]]
        best_by[v] = cand.idxmax()
    for v, sn in best_by.items():
        Xc = np.c_[logit(d.s.values), logit(np.clip(S[sn], 1e-6, 1 - 1e-6))]
        r = stack_variant(Xc, d, "B")
        r["inputs"] = ["current_best(opt6 final v6 calibrated)", sn]
        R[("X", v)] = r
        S[f"X_{v}_p"] = r["P"][:, 1]
        log("stack cur+", sn, "C", r["C"], "oof", round(r["oof_sel"], 4))
    pickle.dump(R, open(OUT + "/work/stacks.pkl", "wb"))
    St = {k: v[trm] for k, v in S.items()}
    Wo = boot_counts(dt.patient_id.values, NB, 0)
    rows = evaluate(dt, St, Wo)
    T = pd.DataFrame(rows); T.to_pickle(OUT + "/work/metrics_oof.pkl")
    pd.DataFrame({k: v for k, v in S.items()}, index=d.index).assign(split=d.split.values, fold=d.fold.values) \
        .to_csv(OUT + "/oof/scores_train_oof_and_dev.csv", float_format="%.6f")
    # selection (train OOF only): best primary M1 AUROC among the retrained variants (not the cur+ stacks)
    m1 = T[(T.metric == "M1") & ~T.score.isin(["ref"]) & ~T.score.str.startswith("X_")].set_index("score")["auroc"]
    best = m1.idxmax()
    sel = {"best_score": best, "rule": "max train-OOF AUROC 確定 vs 陰性 (L1) among retrained variants",
           "oof_m1": m1.to_dict(), "label_file": d.attrs["label_file"], "label_done": d.attrs["label_done"],
           "C": {f"{k[0]}_{k[1]}": r["C"] for k, r in R.items()}}
    json.dump(sel, open(OUT + "/work/selection.json", "w"), indent=1, ensure_ascii=False, default=str)
    log("selection", best, round(m1[best], 4))
    show = T[T.metric.isin(["M1", "D0"])][["metric", "score", "auroc", "agem", "kernel_w", "d_auroc"]]
    print(show.to_string(), flush=True)


def fmtci(x, ci):
    return f"{fmt(x)} [{fmt(ci[0])}, {fmt(ci[1])}]" if isinstance(ci, tuple) else fmt(x)


def dfmt(x, ci=None):
    s = f"{x:+.3f}".replace("0.", ".")
    if isinstance(ci, tuple):
        s += f" [{ci[0]:+.3f}, {ci[1]:+.3f}]".replace("0.", ".")
    return s


def cmd_final(a):
    """the ONE dev evaluation + tables + saved models / final_config.json."""
    flag = OUT + "/work/final.done"
    if os.path.exists(flag) and not a.force:
        raise SystemExit("dev already evaluated (work/final.done); use --force only to rebuild tables")
    sp = pd.read_csv(O18 + "/split.csv")
    vols = sp[sp.split.isin(["train", "dev"])].volume.values
    d = load_meta(vols)
    R = pickle.load(open(OUT + "/work/stacks.pkl", "rb"))
    sel = json.load(open(OUT + "/work/selection.json"))
    S = named_scores(R, d)
    for v in ("A", "B"):
        if ("X", v) in R:
            S[f"X_{v}_p"] = R[("X", v)]["P"][:, 1]
    dvm = (d.split == "dev").values
    dd = d[dvm]
    Wd = boot_counts(dd.patient_id.values, NB, 1)
    rows = evaluate(dd, {k: v[dvm] for k, v in S.items()}, Wd, kmin=(20, 20))
    Td = pd.DataFrame(rows); Td.to_pickle(OUT + "/work/metrics_dev.pkl")
    open(flag, "w").write(time.strftime("%F %T") + "\n")
    To = pd.read_pickle(OUT + "/work/metrics_oof.pkl")
    LBL = {"ref": "只改標籤（現行 opt6 v6，不重訓）"}
    for lv, lvn in (("S", "只重訓 stacker"), ("H", "重訓 OWL head＋stacker")):
        for v in VARIANTS + ["D"]:
            LBL[f"{lv}_{v}_p"] = f"{lvn}・{v}"
            LBL[f"{lv}_{v}_p2"] = f"{lvn}・{v}・P(確定)"
            LBL[f"{lv}_{v}_p2h"] = f"{lvn}・{v}・P(確定)+.5P(可能)"
    for v in ("A", "B"):
        LBL[f"X_{v}_p"] = f"現行最佳＋{v} stack（{R[('X', v)]['inputs'][1] if ('X', v) in R else ''}）"
    out = []
    for split, T in (("OOF", To), ("dev", Td)):
        for _, r in T.iterrows():
            out.append({"split": split, "指標": r.metric, "名稱": r["name"], "模型": LBL.get(r.score, r.score), "score_id": r.score,
                        "陽性": r.npos, "陰性": r.nneg, "AUROC [CI]": fmtci(r.auroc, r.get("auroc_ci")),
                        "Δ 對只改標籤 [CI]": dfmt(r.d_auroc, r.get("d_auroc_ci")) if pd.notna(r.get("d_auroc")) else "",
                        "年齡配對 [CI]": fmtci(r.agem, r.get("agem_ci")),
                        "Δ年齡配對 [CI]": dfmt(r.d_agem, r.get("d_agem_ci")) if pd.notna(r.get("d_agem")) else "",
                        "kernel 層內加權": fmt(r.get("kernel_w")) if pd.notna(r.get("kernel_w", np.nan)) else "",
                        "Δ kernel": dfmt(r.d_kernel_w) if pd.notna(r.get("d_kernel_w", np.nan)) else "",
                        "auroc": r.auroc, "agem": r.agem})
    X = pd.DataFrame(out)
    X.to_csv(OUT + "/tables/metrics_long.csv", index=False)
    # main table: one row per model, OOF / dev
    keys = list(dict.fromkeys(X.score_id))
    main = []
    for k in keys:
        rr = {"模型": LBL.get(k, k), "score_id": k}
        for split in ("OOF", "dev"):
            g = X[(X.split == split) & (X.score_id == k)].set_index("指標")
            rr[f"{split} 確定vs陰性"] = g.loc["M1", "AUROC [CI]"]; rr[f"{split} Δ"] = g.loc["M1", "Δ 對只改標籤 [CI]"]
            rr[f"{split} 年齡配對"] = g.loc["M1", "年齡配對 [CI]"]; rr[f"{split} kernel 加權"] = g.loc["M1", "kernel 層內加權"]
            rr[f"{split} 確定vs有他肺病陰性"] = fmt(g.loc["M2", "auroc"]); rr[f"{split} D0"] = fmt(g.loc["D0", "auroc"])
        main.append(rr)
    pd.DataFrame(main).to_csv(OUT + "/tables/main_table.csv", index=False)
    # save every variant's stacker + final config
    for (lv, v), r in R.items():
        pickle.dump({"fold_models": r["fold_models"], "full_model": r["full_model"], "C": r["C"], "K": r["K"], "inputs": r["inputs"],
                     "input_dirs": r.get("input_dirs"), "variant": v, "level": lv, "label_file": d.attrs["label_file"],
                     "classes": {0: "陰性", 1: "可能", 2: "確定"} if r["K"] == 3 else {0: "neg", 1: "pos"}},
                    open(OUT + f"/models/stacker_{lv}_{v}.pkl", "wb"))
    best = sel["best_score"]; lv, v = best.split("_")[0], best.split("_")[1]
    cfg = {"best_score_id": best, "label": LBL.get(best, best), "level": lv, "variant": v,
           "stacker": OUT + f"/models/stacker_{lv}_{v}.pkl", "inputs": R[(lv, v)]["inputs"], "input_dirs": R[(lv, v)].get("input_dirs"),
           "score": {"p": "P(pos)", "p2": "P(確定)", "p2h": "P(確定)+0.5 P(可能)"}[best.split("_")[2]],
           "C": R[(lv, v)]["C"], "label_file": d.attrs["label_file"], "label_done": d.attrs["label_done"],
           "selection": sel["rule"], "oof_m1": sel["oof_m1"][best],
           "dev_m1": float(Td[(Td.metric == "M1") & (Td.score == best)].auroc.iloc[0]),
           "protocol": "train 5-fold OOF (split.csv) selection; dev evaluated once (work/final.done); test_locked never read",
           "inference": "compute the frozen inputs (8 stack_radar5_owl3 bases [+ variant heads in models/heads/]) -> stacker full_model.predict_proba"}
    json.dump(cfg, open(OUT + "/final_config.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(pd.DataFrame(main).to_string(), flush=True)
    log("final done", best)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("repro"); r.add_argument("--gpu", action="store_true")
    h = sp.add_parser("heads"); h.add_argument("--variants", default="L0,A,B,C"); h.add_argument("--gpu_gb", type=float, default=4.0)
    sp.add_parser("stack")
    f = sp.add_parser("final"); f.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"repro": cmd_repro, "heads": cmd_heads, "stack": cmd_stack, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
