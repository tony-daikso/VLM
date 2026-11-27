#!/usr/bin/env python3
"""G_r4 heads_b (食道裂孔疝氣, 5 mm only): lung-nodule R4 heads transplanted to hiatal_hernia.

Features (= R4 nod_rflat2_* / lin_r_*): RADAR 5 mm radar5.h5 (all5mm/features/radar5.h5) whole_emb 256 + organs present in
>= 50 % of train rows (256 + presence each), z-scored on the fitting rows (opt6 RadarFeat, std=unit), via U5 opt6_u5.pooled.
(b) weighted binary heads = opt6 run_head_lbfgs: full-batch weighted LR (LBFGS), class-balanced pos/neg masses, L2 lam
    grid 0.03,0.1,0.3,1,3 (R4 queue_radar.txt), lam chosen on train 5-fold OOF AUROC (original v6 labels); fold models
    refit at the chosen lam; dev = full-train refit. Weights change the TRAINING loss only.
      small_up_x{2,3}  small/mild positives x2 / x3 (choice of the two by OOF AUROC; the other kept in _alt/)
      slide_up         sliding positives x2
      large_dw         large or mixed/paraesophageal positives (tier T1) x0.5
      weak             negatives whose report never mentions the esophagus x0.3 (nodmass_weak factor)
      _ref/w0          unweighted reference (same code; heads_a owns the official w0 head)
(c) 3-class heads = u6_n3_emb run_lin (lin_r_cum / lin_r_soft): cls 0 陰性 / 1 小型・輕度・probable / 2 其餘陽性,
    class-balanced weights, LBFGS, lam grid 1e-3..1; cum: A any-vs-陰性, B cls2-vs-rest (lam per head); soft: multinomial,
    lam by OvR macro AUROC; outputs A, B, ge1 = p1+p2, ge2 = p2 (as the R4 stacker reads them).
Rows/folds: A_baseline/baseline_scores.csv. Only train + dev rows of the h5 are read. test_locked never opened.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g_b_common as GC  # noqa: E402

sys.path.insert(0, GC.U5SRC)
import opt6_u5 as O6  # noqa: E402
from radar_probe import auroc, matched_auc  # noqa: E402

LAMS_W = [0.03, 0.1, 0.3, 1.0, 3.0]
LAMS_C = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
SPEC = {"head": "rflat", "std": "unit", "units": [0, 1, 2, 3, 4]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_radar(D):
    import h5py
    with h5py.File(GC.RADAR5, "r") as h:
        vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
        pos = pd.Series(np.arange(len(vn)), index=vn).loc[D.vol].values
        o = np.argsort(pos); sp = pos[o]
        W = np.empty((len(pos), h["whole_emb"].shape[1]), np.float32); W[o] = h["whole_emb"][sp]
        Pm = np.empty((len(pos), h["organ_present"].shape[1]), bool); Pm[o] = h["organ_present"][sp]
        keep = np.where(Pm[D.tr].mean(0) >= 0.5)[0]
        Eo = np.empty((len(pos), len(keep), h["organ_emb"].shape[2]), np.float32)
        for i in range(0, len(sp), 2048):
            Eo[o[i:i + 2048]] = h["organ_emb"][sp[i:i + 2048]][:, keep]
        organs = [str(x) for x in h.attrs["organs"]]
    G = {"RW": torch.from_numpy(W.astype(np.float16)), "RE": torch.from_numpy(Eo.astype(np.float16)),
         "RP": torch.from_numpy(Pm[:, keep].astype(np.float32)), "kg": torch.zeros(len(D.vol), dtype=torch.long)}
    return G, keep.tolist(), [organs[k] for k in keep]


def build_cache(D, G, dev):
    tr, fold = D.tr, D.fold[D.tr]
    C = {}
    for k in D.folds:
        fit, sc = tr[fold != k], tr[fold == k]
        (Xf, Xs), st = O6.pooled(SPEC, D, G, fit, [fit, sc], dev)
        C[k] = (Xf, Xs, st)
        log("cache fold", k, tuple(Xf.shape))
    (Xf, Xd), st = O6.pooled(SPEC, D, G, tr, [tr, D.dv], dev)
    C["full"] = (Xf, Xd, st)
    return C


# ------------------------------------------------------------------------------------------- (b) weighted binary
def mult_of(D, rows, w):
    y = D.y[rows]; pos = y == 1
    m = np.ones(len(rows))
    kind, r = w
    if kind == "small_up":
        m[pos & (D.sizeg[rows] == "small")] *= r
    elif kind == "slide_up":
        m[pos & (D.typeg[rows] == "sliding")] *= r
    elif kind == "large_dw":
        m[pos & (D.tier[rows] == "T1_大型或混合／食道旁")] *= r
    elif kind == "weak":
        m[(~pos) & (~D.eso[rows])] *= r
    elif kind != "w0":
        raise ValueError(kind)
    return m


def targets_w(D, rows, w):
    """= opt6 make_targets (class balance on the effective masses), weights from mult_of."""
    t = D.y[rows].astype(np.float64)
    m = mult_of(D, rows, w)
    pw, nw = m * t, m * (1 - t)
    n = len(t)
    A = (pw / np.where(t > 0, t, 1.0)) * n / (2 * pw.sum())
    B = (nw / np.where(t < 1, 1 - t, 1.0)) * n / (2 * nw.sum())
    A[t == 0] = 0; B[t == 1] = 0
    return [torch.as_tensor(x.astype(np.float32)) for x in (t, A, B)]


def run_weighted(name, w, D, C, od_models):
    t0 = time.time()
    tr, fold = D.tr, D.fold[D.tr]
    oof = {lam: np.full(len(tr), np.nan, np.float32) for lam in LAMS_W}
    for k in D.folds:
        Xf, Xs, _ = C[k]
        t, A_, B_ = targets_w(D, tr[fold != k], w)
        ws = None
        for lam in sorted(LAMS_W, reverse=True):
            ws = O6.lbfgs_fit(Xf, t, A_, B_, lam, False, ws)
            oof[lam][fold == k] = torch.sigmoid(Xs.float() @ ws[0] + ws[1]).numpy()
    grid = {lam: auroc(D.y[tr], p) for lam, p in oof.items()}
    lam = max(grid, key=grid.get)
    log(name, {k: round(v, 4) for k, v in grid.items()}, f"{time.time() - t0:.0f}s")
    folds = {}
    for k in D.folds:
        Xf, _, st = C[k]
        wb = O6.lbfgs_fit(Xf, *targets_w(D, tr[fold != k], w), lam, False)
        folds[k] = {"w": wb[0], "b": wb[1], "stats": st}
    Xf, Xd, st = C["full"]
    wf, bf = O6.lbfgs_fit(Xf, *targets_w(D, tr, w), lam, False)
    p_dev = torch.sigmoid(Xd.float() @ wf + bf).numpy()
    torch.save({"w": wf, "b": bf, "stats": st, "spec": SPEC, "weights": w, "lam": lam, "radar_keep": D.radar_keep,
                "organs": D.radar_organs, "features": "radar5.h5 whole_emb + kept organ_emb + organ_present (opt6 rflat)"},
               os.path.join(od_models, f"{name}_full.pt"))
    torch.save({"folds": folds, "spec": SPEC, "weights": w, "lam": lam}, os.path.join(od_models, f"{name}_folds.pt"))
    return oof[lam], p_dev, {"lam": lam, "grid": grid, "sec": round(time.time() - t0)}


# ------------------------------------------------------------------------------------------- (c) 3-class (u6_n3_emb copy)
def targets_c(D, rows, kind):
    c = D.cls[rows]
    ok = ~np.isnan(c)
    if kind == "cum":
        Y = np.stack([D.y_any[rows], D.y_def[rows]], 1)
        Wt = np.zeros_like(Y)
        for j in range(2):
            y = Y[:, j]; n = ok.sum(); npos = np.nansum(y[ok]); nneg = n - npos
            Wt[:, j] = np.where(~ok, 0, np.where(y == 1, n / (2 * npos), n / (2 * nneg)))
        return torch.as_tensor(np.nan_to_num(Y).astype(np.float32)), torch.as_tensor(Wt.astype(np.float32))
    n = ok.sum()
    w = np.zeros(len(c))
    for k in range(3):
        w[c == k] = n / (3 * (c == k).sum())
    return torch.as_tensor(np.nan_to_num(c, nan=0).astype(np.int64)), torch.as_tensor(w.astype(np.float32))


def lbfgs_c(X, y, w, lam, kind, w0=None):
    X = X.float()
    d = X.shape[1]
    K = 2 if kind == "cum" else 3
    W = torch.zeros(d, K) if w0 is None else w0[0].clone()
    b = torch.zeros(K) if w0 is None else w0[1].clone()
    W.requires_grad_(True); b.requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=200, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-6)
    den = (w > 0).float().sum().clamp(min=1) if kind == "soft" else (w > 0).float().sum(0).clamp(min=1)

    def closure():
        opt.zero_grad()
        z = X @ W + b
        if kind == "cum":
            loss = ((F.binary_cross_entropy_with_logits(z, y, reduction="none") * w).sum(0) / den).sum()
        else:
            loss = (F.cross_entropy(z, y, reduction="none") * w).sum() / den
        loss = loss + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def prob_c(X, Wb, kind):
    z = X.float() @ Wb[0] + Wb[1]
    return (torch.sigmoid(z) if kind == "cum" else torch.softmax(z, -1)).numpy()


def score_c(D, rows, P, kind):
    if kind == "cum":
        return auroc(D.y_any[rows], P[:, 0]), auroc(D.y_def[rows], P[:, 1])
    c = D.cls[rows]
    return (float(np.mean([auroc((c == k).astype(float), P[:, k]) for k in range(3)])),)


def run_cls(kind, D, C, od_models):
    t0 = time.time()
    tr, fold = D.tr, D.fold[D.tr]
    K = 2 if kind == "cum" else 3
    oof = {lam: np.full((len(tr), K), np.nan, np.float32) for lam in LAMS_C}
    for k in D.folds:
        Xf, Xs, _ = C[k]
        y, w = targets_c(D, tr[fold != k], kind)
        ws = None
        for lam in sorted(LAMS_C, reverse=True):
            ws = lbfgs_c(Xf, y, w, lam, kind, ws)
            oof[lam][fold == k] = prob_c(Xs, ws, kind)
    grid = {lam: score_c(D, tr, p, kind) for lam, p in oof.items()}
    if kind == "cum":
        lamA = max(LAMS_C, key=lambda l: grid[l][0]); lamB = max(LAMS_C, key=lambda l: grid[l][1])
        p_oof = np.column_stack([oof[lamA][:, 0], oof[lamB][:, 1]]); lams = [lamA, lamB]
    else:
        lam = max(LAMS_C, key=lambda l: grid[l][0]); p_oof = oof[lam]; lams = [lam]
    log("lin_r_" + kind, "lams", lams, {k: [round(x, 4) for x in v] for k, v in grid.items()}, f"{time.time() - t0:.0f}s")
    folds = {}
    for k in D.folds:
        Xf, _, st = C[k]
        y, w = targets_c(D, tr[fold != k], kind)
        folds[k] = {"stats": st, "W": [lbfgs_c(Xf, y, w, l, kind) for l in lams]}
    Xf, Xd, st = C["full"]
    y, w = targets_c(D, tr, kind)
    Wf = [lbfgs_c(Xf, y, w, l, kind) for l in lams]
    if kind == "cum":
        p_dev = np.column_stack([prob_c(Xd, Wf[0], kind)[:, 0], prob_c(Xd, Wf[1], kind)[:, 1]])
    else:
        p_dev = prob_c(Xd, Wf[0], kind)
    torch.save({"stats": st, "W": Wf, "spec": SPEC, "lams": lams, "kind": kind, "radar_keep": D.radar_keep,
                "organs": D.radar_organs, "cls": "0 陰性 / 1 小型・輕度・probable / 2 其餘陽性"},
               os.path.join(od_models, f"lin_r_{kind}_full.pt"))
    torch.save({"folds": folds, "spec": SPEC, "lams": lams, "kind": kind}, os.path.join(od_models, f"lin_r_{kind}_folds.pt"))
    return p_oof, p_dev, {"lams": lams, "grid": {str(k): v for k, v in grid.items()}, "sec": round(time.time() - t0)}


# ------------------------------------------------------------------------------------------- output / eval
def write_head(path, D, p_oof, p_dev):
    s = np.full(len(D.vol), np.nan)
    s[D.tr] = p_oof; s[D.dv] = p_dev
    fold = pd.Series(D.fold, dtype="Int64").where(D.S == "train")
    d = pd.DataFrame({"case_id": D.vol, "split": D.S, "fold": fold, "score": s})
    d.to_csv(path, index=False, float_format="%.6f")


def evals(D, p_oof, p_dev, y_tr=None, y_dv=None):
    tr, dv = D.tr, D.dv
    y_tr = D.y[tr] if y_tr is None else y_tr
    y_dv = D.y[dv] if y_dv is None else y_dv
    neg = D.y[tr] == 0
    r = {"oof": auroc(y_tr, p_oof), "oof_age": matched_auc(y_tr, p_oof, D.age[tr]),
         "dev": auroc(y_dv, p_dev), "dev_age": matched_auc(y_dv, p_dev, D.age[dv])}
    for nm, c in (("small_x_slide", (D.sizeg[tr] == "small") & (D.typeg[tr] == "sliding")),
                  ("small", D.sizeg[tr] == "small"), ("T1", D.tier[tr] == "T1_大型或混合／食道旁")):
        m = neg | c
        r["oof_" + nm] = auroc(D.y[tr][m], p_oof[m])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    out = GC.OUT
    om = os.path.join(out, "models")
    for p in (om, os.path.join(out, "_alt"), os.path.join(out, "_ref")):
        os.makedirs(p, exist_ok=True)
    D = GC.load_rows()
    D.kg = np.zeros(len(D.vol), int); D.kg_names = ["all"]
    G, D.radar_keep, D.radar_organs = load_radar(D)
    log("radar", {k: tuple(v.shape) for k, v in G.items()}, "organs kept", len(D.radar_keep))
    C = build_cache(D, G, dev)
    res = {}
    W_HEADS = [("_ref/w0", ("w0", 1.0)), ("small_up_x2", ("small_up", 2.0)), ("small_up_x3", ("small_up", 3.0)),
               ("slide_up", ("slide_up", 2.0)), ("large_dw", ("large_dw", 0.5)), ("weak", ("weak", 0.3))]
    P = {}
    for name, w in W_HEADS:
        mname = name.replace("/", "_").lstrip("_")
        p_oof, p_dev, info = run_weighted(mname, w, D, C, om)
        P[name] = (p_oof, p_dev)
        res[name] = {**info, "weights": list(w), **evals(D, p_oof, p_dev)}
        log(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items() if k != "grid"})
        json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1, ensure_ascii=False, default=float)
    # small_up: keep the better multiplier by OOF AUROC only
    best = max(("small_up_x2", "small_up_x3"), key=lambda n: res[n]["oof"])
    other = "small_up_x3" if best == "small_up_x2" else "small_up_x2"
    res["small_up_choice"] = {"chosen": best, "by": "train OOF AUROC", "oof": {n: res[n]["oof"] for n in ("small_up_x2", "small_up_x3")}}
    write_head(os.path.join(out, "small_up.csv"), D, *P[best])
    write_head(os.path.join(out, "_alt", f"{other}.csv"), D, *P[other])
    write_head(os.path.join(out, "_ref", "w0.csv"), D, *P["_ref/w0"])
    for n in ("slide_up", "large_dw", "weak"):
        write_head(os.path.join(out, f"{n}.csv"), D, *P[n])
    # (c) 3-class heads
    for kind in ("cum", "soft"):
        p_oof, p_dev, info = run_cls(kind, D, C, om)
        if kind == "cum":
            outs = {"lin_r_cum_A": (p_oof[:, 0], p_dev[:, 0], None), "lin_r_cum_B": (p_oof[:, 1], p_dev[:, 1], "def")}
        else:
            outs = {"lin_r_soft_ge1": (p_oof[:, 1] + p_oof[:, 2], p_dev[:, 1] + p_dev[:, 2], None),
                    "lin_r_soft_ge2": (p_oof[:, 2], p_dev[:, 2], "def")}
            info["oof_ovr_macro"] = score_c(D, D.tr, p_oof, "soft")[0]
        for n, (po, pdv, tgt) in outs.items():
            write_head(os.path.join(out, f"{n}.csv"), D, po, pdv)
            r = {**info, **evals(D, po, pdv)}
            if tgt == "def":
                r["oof_own_target_def"] = auroc(D.y_def[D.tr], po)
                r["dev_own_target_def"] = auroc(D.y_def[D.dv], pdv)
            r["oof_small_vs_def_pos"] = auroc((D.cls[D.tr][D.cls[D.tr] >= 1] == 2).astype(float), po[D.cls[D.tr] >= 1])
            res[n] = r
            log(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "grid"})
        json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1, ensure_ascii=False, default=float)
    log("ALL DONE")


if __name__ == "__main__":
    main()
