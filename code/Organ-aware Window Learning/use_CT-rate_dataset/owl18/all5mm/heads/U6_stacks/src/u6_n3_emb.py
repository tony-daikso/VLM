#!/usr/bin/env python3
"""肺結節三類 — embedding-layer probes (OWL 16 units x 4 windows cache + RADAR h5), train 5-fold OOF (split.csv folds).

Preprocessing = opt6.py / owl_probe.py unchanged (classes imported from the A6000 backup copy of opt6.py):
  OWL: emb_matrix.npz [N,16,4,448] fp16, 5 lobe units (opt6 LOBES), per-(unit, window, dim) z-score (std=unit) on the
       fitting rows' present units, absent unit = 0; windows concatenated -> [N,5,1792].
  RADAR: whole_emb 256 + organs kept if present in >= 50 % of train rows (as radar_probe), z-scored on fitting rows.
  Only the train/dev rows of the h5 are read (sorted index read); test_locked rows are never loaded.
Heads (all class-balanced; uncertain rows masked):
  lin_<feat>_cum   two weighted logistic regressions (LBFGS, L2 lam grid): A any-vs-陰性, B 確定-vs-rest
  lin_<feat>_soft  multinomial (softmax) logistic regression on cls3 (LBFGS, L2 lam grid, OvR macro AUROC)
     feat: mr = OWL lobe mean-pool + RADAR flat (opt6 mean_r) | r = RADAR flat (opt6 rflat) | m = OWL lobe mean (opt6 mean)
  mt_cum / mt_soft  opt6 `mt` head (shared GELU layer 128 on each lobe, mean+max pool, dropout .2), Adam, wd x epoch grid
Selection: train OOF only (A/B: AUROC of each head; soft: OvR macro AUROC). Fold models + full-train refit saved; dev
scored by the full-train refit (dev metrics are reported only in n3_eval.py, once).

U6 copy (all5mm/heads/U6_stacks/src): logic unchanged; only paths are configurable (u6_cfg presets):
  --radar-h5  RADAR h5 (orig: A6000-backup data/ctrate_radar.h5; 5mm: all5mm/features/radar5/ctrate_radar5.h5)
  --emb-runs  output runs root (orig preset default -> U6_stacks/out_repro/nodule3_emb/runs unless given)
  the OWL emb_matrix is loaded only when an OWL head (lin_mr / lin_m / mt) is requested (R4 needs lin_r only).
  --device cpu|cuda, --threads (torch CPU threads).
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

import n3_common as C3
import u6_cfg as UC
from n3_common import B, O3, auroc

os.environ["OPT6_ROOT"] = B
os.environ["OWL_ROOT"] = B
sys.path.insert(0, os.path.join(B, "opt6"))
import opt6 as O6  # noqa: E402

LAMS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
LOBES = [0, 1, 2, 3, 4]


def load_feats(D, need_radar, radar_h5, need_owl=True, owl_matrix=None):
    out = {}
    if need_owl:
        z = np.load(owl_matrix or os.path.join(B, "owl_probe", "full", "cache", "emb_matrix.npz"))
        assert (z["vol"].astype(str) == D.vol.astype(str)).all()
        E = z["E"][:, LOBES]; P = z["P"][:, LOBES].astype(np.float32)
        out = {"E": E, "P": P}
    if need_radar:
        import h5py
        with h5py.File(radar_h5, "r") as h:
            vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
            pos = pd.Series(np.arange(len(vn)), index=vn).loc[D.vol].values
            o = np.argsort(pos); sp = pos[o]
            W = np.empty((len(pos), 256), np.float32); W[o] = h["whole_emb"][sp]
            Pm = np.empty((len(pos), h["organ_present"].shape[1]), bool); Pm[o] = h["organ_present"][sp]
            keep = np.where(Pm[D.tr].mean(0) >= 0.5)[0]
            Eo_all = h["organ_emb"]
            Eo = np.empty((len(pos), len(keep), Eo_all.shape[2]), np.float32)
            for i in range(0, len(sp), 2048):
                Eo[o[i:i + 2048]] = Eo_all[sp[i:i + 2048]][:, keep]
        out.update(RW=W.astype(np.float16), RE=Eo.astype(np.float16), RP=Pm[:, keep].astype(np.float32), radar_keep=keep.tolist())
    return out


def targets(D, rows, kind):
    """cum: (y [n,2] {A,B}, weight [n,2]) class-balanced per head; soft: (cls [n], weight [n]) balanced per class."""
    c = D.cls[rows]
    ok = ~np.isnan(c)
    if kind == "cum":
        Y = np.stack([D.y_any[rows], D.y_def[rows]], 1)
        Wt = np.zeros_like(Y)
        for j in range(2):
            y = Y[:, j]; n = ok.sum(); npos = np.nansum(y[ok]); nneg = n - npos
            Wt[:, j] = np.where(~ok, 0, np.where(y == 1, n / (2 * npos), n / (2 * nneg)))
        return np.nan_to_num(Y).astype(np.float32), Wt.astype(np.float32)
    n = ok.sum()
    w = np.zeros(len(c))
    for k in range(3):
        w[c == k] = n / (3 * (c == k).sum())
    return np.nan_to_num(c, nan=0).astype(np.int64), w.astype(np.float32)


def lbfgs(X, y, w, lam, kind, w0=None):
    X = X.float()
    d = X.shape[1]
    K = 2 if kind == "cum" else 3
    W = torch.zeros(d, K, device=X.device) if w0 is None else w0[0].clone()
    b = torch.zeros(K, device=X.device) if w0 is None else w0[1].clone()
    W.requires_grad_(True); b.requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=200, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-6)
    den = (w > 0).float().sum().clamp(min=1) if kind == "soft" else (w > 0).float().sum(0).clamp(min=1)

    def closure():
        opt.zero_grad()
        z = X @ W + b
        if kind == "cum":
            l = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * w).sum(0) / den
            loss = l.sum()
        else:
            loss = (F.cross_entropy(z, y, reduction="none") * w).sum() / den
        loss = loss + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def prob(X, Wb, kind):
    z = X.float() @ Wb[0] + Wb[1]
    return (torch.sigmoid(z) if kind == "cum" else torch.softmax(z, -1)).cpu().numpy()


def score(D, rows, P, kind):
    if kind == "cum":
        return auroc(D.y_any[rows], P[:, 0]), auroc(D.y_def[rows], P[:, 1])
    c = D.cls[rows]; ok = ~np.isnan(c)
    return (float(np.mean([auroc((c[ok] == k).astype(float), P[ok, k]) for k in range(3)])),)


def spec_of(feat):
    head = {"mr": "mean_r", "r": "rflat", "m": "mean"}[feat]
    return {"head": head, "std": "unit", "units": LOBES}


def save(od, D, p_oof, p_dev, kind, meta, full, folds):
    cols = ["A", "B"] if kind == "cum" else ["p0", "p1", "p2"]
    d = pd.DataFrame(p_oof, columns=cols); d.insert(0, "fold", D.fold[D.tr]); d.insert(0, "volume", D.vol[D.tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(p_dev, columns=cols); d.insert(0, "volume", D.vol[D.dv])
    d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    torch.save(full, os.path.join(od, "model_full.pt")); torch.save(folds, os.path.join(od, "model_folds.pt"))
    C3.json_dump(meta, os.path.join(od, "meta.json"))


def run_lin(name, feat, D, G, dev, runs_root):
    t0 = time.time()
    spec = spec_of(feat)
    tr, fold = D.tr, D.fold[D.tr]
    Xcache = {}
    for k in D.folds:
        fit, sc = tr[fold != k], tr[fold == k]
        (Xf, Xs), st = O6.pooled(spec, D, G, fit, [fit, sc], dev)
        Xcache[k] = (Xf, Xs, st)
    for kind in ("cum", "soft"):
        od = os.path.join(runs_root, f"{name}_{kind}")
        if os.path.exists(os.path.join(od, "meta.json")):
            print("skip", od); continue
        os.makedirs(od, exist_ok=True)
        K = 2 if kind == "cum" else 3
        oof = {lam: np.full((len(tr), K), np.nan, np.float32) for lam in LAMS}
        for k in D.folds:
            Xf, Xs, _ = Xcache[k]
            y, w = targets(D, tr[fold != k], kind)
            y, w = torch.as_tensor(y, device=dev), torch.as_tensor(w, device=dev)
            ws = None
            for lam in sorted(LAMS, reverse=True):
                ws = lbfgs(Xf, y, w, lam, kind, ws)
                oof[lam][fold == k] = prob(Xs, ws, kind)
        grid = {lam: score(D, tr, p, kind) for lam, p in oof.items()}
        if kind == "cum":      # lam chosen per head
            lamA = max(LAMS, key=lambda l: grid[l][0]); lamB = max(LAMS, key=lambda l: grid[l][1])
            p_oof = np.column_stack([oof[lamA][:, 0], oof[lamB][:, 1]]); lams = [lamA, lamB]
        else:
            lam = max(LAMS, key=lambda l: grid[l][0]); p_oof = oof[lam]; lams = [lam]
        folds = {}
        for k in D.folds:
            Xf, _, st = Xcache[k]
            y, w = targets(D, tr[fold != k], kind)
            y, w = torch.as_tensor(y, device=dev), torch.as_tensor(w, device=dev)
            folds[k] = {"stats": st, "W": [tuple(t.cpu() for t in lbfgs(Xf, y, w, l, kind)) for l in lams]}
        (Xf, Xd), st = O6.pooled(spec, D, G, tr, [tr, D.dv], dev)
        y, w = targets(D, tr, kind)
        y, w = torch.as_tensor(y, device=dev), torch.as_tensor(w, device=dev)
        Wf = [lbfgs(Xf, y, w, l, kind) for l in lams]
        if kind == "cum":
            p_dev = np.column_stack([prob(Xd, Wf[0], kind)[:, 0], prob(Xd, Wf[1], kind)[:, 1]])
        else:
            p_dev = prob(Xd, Wf[0], kind)
        sc = score(D, tr, p_oof, kind)
        meta = {"name": f"{name}_{kind}", "feat": feat, "spec": spec, "kind": kind, "lams": lams,
                "grid": {str(l): v for l, v in grid.items()}, "oof": sc, "sec": round(time.time() - t0),
                "note": "cum: column A/B use the lam chosen for that head (rows of W list = [A-lam, B-lam])"}
        save(od, D, p_oof, p_dev, kind, meta, {"stats": st, "W": [tuple(t.cpu() for t in x) for x in Wf], "spec": spec, "lams": lams},
             {"folds": folds, "spec": spec, "lams": lams})
        print(name, kind, "lams", lams, "OOF", [round(x, 4) for x in sc], f"{time.time() - t0:.0f}s", flush=True)


def run_mt(name, D, G, dev, runs_root, wds=(1e-3, 1e-2), ckpts=(2, 4, 6, 8, 12, 16, 20), lr=1e-3, bs=256, seed=0):
    t0 = time.time()
    spec = {"head": "mt", "std": "unit", "units": LOBES}
    tr, fold = D.tr, D.fold[D.tr]

    def train(fit_rows, score_rows, epochs, wd, kind, ck):
        torch.manual_seed(seed); np.random.seed(seed)
        of = O6.OwlFeat(G["E"], G["P"], G["kg"], "unit", LOBES).fit(torch.as_tensor(fit_rows, device=dev))
        K = 2 if kind == "cum" else 3
        model = O6.Head("mt", len(LOBES), G["E"].shape[2] * G["E"].shape[3], K, hid=128).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        y, w = targets(D, fit_rows, kind)
        y, w = torch.as_tensor(y, device=dev), torch.as_tensor(w, device=dev)
        fr = torch.as_tensor(fit_rows, device=dev)
        g = torch.Generator(device=dev).manual_seed(seed)
        out = {}
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(fr), device=dev, generator=g)
            for i in range(0, len(fr), bs):
                j = perm[i:i + bs]
                z = model(*of(fr[j]))
                if kind == "cum":
                    l = (F.binary_cross_entropy_with_logits(z, y[j], reduction="none") * w[j]).sum() / (w[j] > 0).float().sum().clamp(min=1)
                else:
                    l = (F.cross_entropy(z, y[j], reduction="none") * w[j]).sum() / (w[j] > 0).float().sum().clamp(min=1)
                opt.zero_grad(); l.backward(); opt.step()
            if ep in ck and score_rows is not None:
                out[ep] = pred(model, of, score_rows, kind)
        return out, model, of

    @torch.no_grad()
    def pred(model, of, rows, kind):
        model.eval()
        r = torch.as_tensor(rows, device=dev)
        z = torch.cat([model(*of(r[i:i + 2048])) for i in range(0, len(r), 2048)])
        model.train()
        return (torch.sigmoid(z) if kind == "cum" else torch.softmax(z, -1)).cpu().numpy()

    for kind in ("cum", "soft"):
        od = os.path.join(runs_root, f"{name}_{kind}")
        if os.path.exists(os.path.join(od, "meta.json")):
            print("skip", od); continue
        os.makedirs(od, exist_ok=True)
        K = 2 if kind == "cum" else 3
        oof = {(wd, ep): np.full((len(tr), K), np.nan, np.float32) for wd in wds for ep in ckpts}
        for wd in wds:
            for k in D.folds:
                out, _, _ = train(tr[fold != k], tr[fold == k], max(ckpts), wd, kind, ckpts)
                for ep, p in out.items():
                    oof[(wd, ep)][fold == k] = p
            print(name, kind, "wd", wd, {ep: [round(x, 4) for x in score(D, tr, oof[(wd, ep)], kind)] for ep in ckpts}, f"{time.time() - t0:.0f}s", flush=True)
        grid = {key: score(D, tr, p, kind) for key, p in oof.items()}
        if kind == "cum":
            sA = max(grid, key=lambda x: grid[x][0]); sB = max(grid, key=lambda x: grid[x][1])
            p_oof = np.column_stack([oof[sA][:, 0], oof[sB][:, 1]]); sel = [sA, sB]
        else:
            s_ = max(grid, key=lambda x: grid[x][0]); p_oof = oof[s_]; sel = [s_]
        folds, fulls, pdevs = {}, [], []
        for (wd, ep) in sel:
            for k in D.folds:
                _, m, of = train(tr[fold != k], None, ep, wd, kind, ())
                folds.setdefault(k, []).append({"state": {n: t.cpu() for n, t in m.state_dict().items()}, "stats": of.stats(), "wd": wd, "epochs": ep})
            _, m, of = train(tr, None, ep, wd, kind, ())
            fulls.append({"state": {n: t.cpu() for n, t in m.state_dict().items()}, "stats": of.stats(), "wd": wd, "epochs": ep})
            pdevs.append(pred(m, of, D.dv, kind))
        p_dev = np.column_stack([pdevs[0][:, 0], pdevs[1][:, 1]]) if kind == "cum" else pdevs[0]
        sc = score(D, tr, p_oof, kind)
        meta = {"name": f"{name}_{kind}", "spec": spec, "kind": kind, "selected": [list(x) for x in sel], "lr": lr,
                "grid": {f"{k[0]}|{k[1]}": v for k, v in grid.items()}, "oof": sc, "sec": round(time.time() - t0)}
        save(od, D, p_oof, p_dev, kind, meta, {"models": fulls, "spec": spec}, {"folds": folds, "spec": spec})
        print(name, kind, "sel", sel, "OOF", [round(x, 4) for x in sc], f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="lin_r", help="R4 needs lin_r only (original run: lin_mr,lin_r,lin_m,mt)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--owl-matrix", default=None, help="emb_matrix.npz for the OWL heads (default: original cache)")
    UC.add_args(ap)
    a = ap.parse_args()
    if a.emb_runs is None and a.preset == "orig":
        a.emb_runs = os.path.join(UC.U6, "out_repro", "nodule3_emb", "runs")     # never overwrite nodule3/emb/runs
    UC.resolve(a)
    assert os.path.realpath(a.emb_runs) != os.path.realpath(os.path.join(UC.O, "nodule3", "emb", "runs")), "refusing to write into nodule3/"
    assert os.path.realpath(a.emb_runs).startswith(os.path.realpath(UC.U6)), "U6 writes only under U6_stacks/"
    os.makedirs(a.emb_runs, exist_ok=True)
    torch.set_num_threads(a.threads)
    print("cfg", UC.describe(a), flush=True)
    C3.json_dump({**UC.describe(a), "runs": a.runs, "device": a.device}, os.path.join(a.emb_runs, "..", "u6_emb_cfg.json"))
    dev = torch.device(a.device)
    D = C3.load_rows()
    runs = a.runs.split(",")
    X = load_feats(D, any(r in ("lin_mr", "lin_r") for r in runs), a.radar_h5, any(r in ("lin_mr", "lin_m", "mt") for r in runs), a.owl_matrix)
    D.kg = np.zeros(len(D.vol), int); D.kg_names = ["all"]
    G = {"kg": torch.zeros(len(D.vol), dtype=torch.long, device=dev)}
    if "E" in X:
        G.update(E=torch.from_numpy(X["E"]).to(dev), P=torch.from_numpy(X["P"]).to(dev))
    if "RW" in X:
        G.update(RW=torch.from_numpy(X["RW"]).to(dev), RE=torch.from_numpy(X["RE"]).to(dev), RP=torch.from_numpy(X["RP"]).to(dev))
    print("loaded", {k: tuple(v.shape) for k, v in G.items()}, flush=True)
    for r in runs:
        if r.startswith("lin_"):
            run_lin(r, r.split("_")[1], D, G, dev, a.emb_runs)
        elif r == "mt":
            run_mt("mt", D, G, dev, a.emb_runs)
    print("EMB DONE", flush=True)


if __name__ == "__main__":
    main()
