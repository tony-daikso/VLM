#!/usr/bin/env python3
"""ref_radar_probe: raw RADAR-encoder probes on CT-RATE simulated 5 mm (train only -> dev), 18 classes v6_1.

Input  : owl18/all5mm/features/radar5.h5 (frozen RADAR+ Merlin ckpt on a5_prep 5 mm vol5 + TS-fast masks on vol5; see
         logs/lineage.json), labels owl18/labels_disease18_v6_1.csv (NaN = uncertain -> masked), owl18/split.csv
         (train 21,484 / dev 2,384; patient-level folds 0-4 on train).  test_locked / exclude / official valid are never read
         (radar5.h5 does not contain them; asserted).
Features (--feat)
  whole : whole_emb (256)                                         = the encoder's whole-volume pooled vector
  full  : whole_emb + organ_emb of all 36 RADAR organs (zeros when absent) + 36 presence bits  (9,508)
Models (--model)
  lr  : L2 logistic regression, one independent model per class (per-class masked mean log-loss + lam/2 ||w||^2, i.e.
        sklearn C = 1/(lam * n_class); bias unpenalised).  All 18 are optimised in one L-BFGS call, but the loss is a sum of
        per-class terms over disjoint parameters, so this is exactly 18 separate fits.  Standardisation fit on the
        fitting rows only.  lam chosen PER CLASS by 5-fold patient-level CV on train (pooled OOF AUROC); refit on all train.
  mlp : d -> h -> 18 (ReLU, dropout 0.5, input dropout 0.2), masked BCE, AdamW lr 1e-3, bs 256, seed 0.  Config
        (h, weight decay) and epoch count chosen by 5-fold CV OOF macro AUROC on train; refit on all train.
CPU only (OMP/torch threads 2, run under nice 10).
Outputs out/<model>_<feat>/: dev_scores.csv (volume + 18 probabilities; holoct_eval --ref format), oof_scores.csv,
hp_grid.csv, model_full.pt (+ model_folds.pt for lr), meta.json.
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

torch.set_num_threads(2)
O = "/media/daikso/Tony/CT-rate/owl18"
H5 = f"{O}/all5mm/features/radar5.h5"
LABELS = f"{O}/labels_disease18_v6_1.csv"
SPLIT = f"{O}/split.csv"
F = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
     "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis", "lung_nodule",
     "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
     "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
LAMS = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]          # strong -> weak (warm-started path)
MLP_GRID = [dict(h=256, wd=0.01), dict(h=256, wd=0.1), dict(h=1024, wd=0.01), dict(h=1024, wd=0.1)]
MLP_EPOCHS = 30


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load(feat):
    with h5py.File(H5, "r") as f:
        vol = f["volume_name"].asstr()[:]
        X = f["whole_emb"][:].astype(np.float32)
        if feat == "full":
            n = len(vol)
            X = np.concatenate([X, f["organ_emb"][:].astype(np.float32).reshape(n, -1),
                                f["organ_present"][:].astype(np.float32)], 1)
    sp = pd.read_csv(SPLIT).set_index("volume").loc[vol]
    assert sp.split.isin(["train", "dev"]).all(), "non train/dev volume in radar5.h5"
    Y = pd.read_csv(LABELS).set_index("volume").loc[vol, F].to_numpy(np.float32)
    return vol, X, Y, sp.split.to_numpy(), sp.fold.to_numpy()


def stdz(Xfit, *others):
    mu = Xfit.mean(0)
    sd = Xfit.std(0)
    sd[sd < 1e-6] = 1.0
    return [(x - mu) / sd for x in (Xfit,) + others], mu, sd


def auc_cols(Y, S):
    out = []
    for k in range(Y.shape[1]):
        m = ~np.isnan(Y[:, k])
        y = Y[m, k]
        out.append(roc_auc_score(y, S[m, k]) if 0 < y.sum() < len(y) else np.nan)
    return np.array(out)


# ------------------------------------------------------------------ L2 logistic regression
def fit_lr(X, Y, lam, W=None, b=None, max_iter=300):
    """X (n,d) torch f32 standardised; Y (n,K) with NaN; lam (K,) -> W (d,K), b (K,), info."""
    M = torch.from_numpy((~np.isnan(Y)).astype(np.float32))
    T = torch.from_numpy(np.nan_to_num(Y, nan=0.0))
    nk = M.sum(0)
    lam = torch.as_tensor(lam, dtype=torch.float32)
    if W is None:
        W = torch.zeros(X.shape[1], Y.shape[1])
        p = ((T * M).sum(0) / nk).clamp(1e-4, 1 - 1e-4)
        b = torch.log(p / (1 - p))
    W = W.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=20, tolerance_grad=1e-6,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ W + b
        loss = ((Fn.binary_cross_entropy_with_logits(z, T, reduction="none") * M).sum(0) / nk).sum() \
            + 0.5 * (lam * (W * W).sum(0)).sum()
        loss.backward()
        return loss

    opt.step(closure)
    st = opt.state[opt._params[0]]
    with torch.no_grad():
        g = torch.cat([W.grad.abs().max(0).values, b.grad.abs()]).max().item() if W.grad is not None else np.nan
    return W.detach(), b.detach(), {"n_iter": int(st.get("n_iter", -1)), "max_abs_grad": g}


def run_lr(X, Y, tr, dv, fold, out):
    Xtr, Ytr = X[tr], Y[tr]
    ftr = fold[tr]
    oof = np.full((len(LAMS),) + Ytr.shape, np.nan, np.float32)
    folds_w = {}
    grid = []
    for k in range(5):
        fi, vi = ftr != k, ftr == k
        (A, B), _, _ = stdz(Xtr[fi], Xtr[vi])
        A, B = torch.from_numpy(A), torch.from_numpy(B)
        W = b = None
        for j, lam in enumerate(LAMS):
            t = time.time()
            W, b, info = fit_lr(A, Ytr[fi], np.full(len(F), lam), W, b)
            oof[j][vi] = torch.sigmoid(B @ W + b).numpy()
            folds_w[(k, j)] = (W.half(), b)
            say(f"lr fold {k} lam {lam:g} iter {info['n_iter']} grad {info['max_abs_grad']:.1e} {time.time() - t:.0f}s")
            grid.append({"fold": k, "lam": lam, **info, "sec": round(time.time() - t, 1)})
    A_oof = np.stack([auc_cols(Ytr, oof[j]) for j in range(len(LAMS))])        # (nlam, K)
    best = np.nanargmax(A_oof, 0)
    lam_k = np.array([LAMS[j] for j in best])
    hp = pd.DataFrame(A_oof, columns=F)
    hp.insert(0, "lam", LAMS)
    hp["macro"] = np.nanmean(A_oof, 1)
    hp.to_csv(f"{out}/hp_grid.csv", index=False)
    pd.DataFrame(grid).to_csv(f"{out}/fit_log.csv", index=False)
    oof_sel = np.stack([oof[best[c], :, c] for c in range(len(F))], 1)
    # refit on all train with per-class lam
    (A, D), mu, sd = stdz(Xtr, X[dv])
    t = time.time()
    W, b, info = fit_lr(torch.from_numpy(A), Ytr, lam_k, max_iter=1000)
    say(f"lr refit iter {info['n_iter']} grad {info['max_abs_grad']:.1e} {time.time() - t:.0f}s")
    dev = torch.sigmoid(torch.from_numpy(D) @ W + b).numpy()
    torch.save({"W": W, "b": b, "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd), "lam": torch.from_numpy(lam_k),
                "findings": F, "C_sklearn": {f: float(1.0 / (lam_k[c] * np.sum(~np.isnan(Ytr[:, c])))) for c, f in enumerate(F)}},
               f"{out}/model_full.pt")
    torch.save({"lams": LAMS, "fold_W_b_fp16W": {f"{k}_{j}": v for (k, j), v in folds_w.items()},
                "note": "fold models: standardisation stats = fold-train mean/std (recomputable from h5 + split.csv fold)"},
               f"{out}/model_folds.pt")
    chosen = {f: LAMS[best[c]] for c, f in enumerate(F)}
    return oof_sel, dev, {"chosen_lam": chosen, "refit": info, "lam_grid": LAMS,
                          "oof_auroc_chosen": dict(zip(F, A_oof[best, range(len(F))].round(5).tolist()))}


# ------------------------------------------------------------------ MLP
class MLP(torch.nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(0.5),
                                       torch.nn.Linear(h, k))

    def forward(self, x):
        return self.net(x)


def train_mlp(A, Ya, cfg, epochs, evalX=None, seed=0):
    """yields (epoch, model) after each epoch; eval predictions on evalX if given."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = MLP(A.shape[1], cfg["h"], Ya.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    M = torch.from_numpy((~np.isnan(Ya)).astype(np.float32))
    T = torch.from_numpy(np.nan_to_num(Ya, nan=0.0))
    n = A.shape[0]
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            l = Fn.binary_cross_entropy_with_logits(m(A[idx]), T[idx], reduction="none") * M[idx]
            loss = l.sum() / M[idx].sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            pe = torch.sigmoid(m(evalX)).numpy() if evalX is not None else None
        yield ep, m, pe


def run_mlp(X, Y, tr, dv, fold, out):
    Xtr, Ytr = X[tr], Y[tr]
    ftr = fold[tr]
    oof = np.full((len(MLP_GRID), MLP_EPOCHS) + Ytr.shape, np.nan, np.float32)
    for k in range(5):
        fi, vi = ftr != k, ftr == k
        (A, B), _, _ = stdz(Xtr[fi], Xtr[vi])
        A, B = torch.from_numpy(A), torch.from_numpy(B)
        for ci, cfg in enumerate(MLP_GRID):
            t = time.time()
            for ep, _, pe in train_mlp(A, Ytr[fi], cfg, MLP_EPOCHS, B):
                oof[ci, ep - 1][vi] = pe
            say(f"mlp fold {k} cfg {cfg} {time.time() - t:.0f}s")
    rows = []
    for ci, cfg in enumerate(MLP_GRID):
        for e in range(MLP_EPOCHS):
            a = auc_cols(Ytr, oof[ci, e])
            rows.append({**cfg, "epochs": e + 1, "macro": float(np.nanmean(a)), **dict(zip(F, a))})
    hp = pd.DataFrame(rows)
    hp.to_csv(f"{out}/hp_grid.csv", index=False)
    bi = int(hp.macro.idxmax())
    cfg = {"h": int(hp.h[bi]), "wd": float(hp.wd[bi])}
    ep_best = int(hp.epochs[bi])
    ci = MLP_GRID.index(cfg)
    oof_sel = oof[ci, ep_best - 1]
    (A, D), mu, sd = stdz(Xtr, X[dv])
    for ep, m, _ in train_mlp(torch.from_numpy(A), Ytr, cfg, ep_best):
        pass
    with torch.no_grad():
        dev = torch.sigmoid(m(torch.from_numpy(D))).numpy()
    torch.save({"state_dict": m.state_dict(), "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd), "cfg": cfg,
                "epochs": ep_best, "findings": F, "arch": "Dropout(0.2)-Linear(d,h)-ReLU-Dropout(0.5)-Linear(h,18)"},
               f"{out}/model_full.pt")
    return oof_sel, dev, {"chosen": {**cfg, "epochs": ep_best}, "oof_macro_chosen": float(hp.macro[bi]), "grid": MLP_GRID,
                          "max_epochs": MLP_EPOCHS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lr", "mlp"], required=True)
    ap.add_argument("--feat", choices=["whole", "full"], required=True)
    ap.add_argument("--root", default=f"{O}/holoct_eval/ref_radar_probe/out")
    a = ap.parse_args()
    out = f"{a.root}/{a.model}_{a.feat}"
    os.makedirs(out, exist_ok=True)
    T0 = time.time()
    vol, X, Y, split, fold = load(a.feat)
    tr, dv = split == "train", split == "dev"
    say(f"{a.model}_{a.feat}: X {X.shape} train {tr.sum()} dev {dv.sum()}")
    fn = run_lr if a.model == "lr" else run_mlp
    oof, dev, info = fn(X, Y, tr, dv, fold, out)
    o = pd.DataFrame(oof, columns=F)
    o.insert(0, "fold", fold[tr].astype(int))
    o.insert(0, "volume", vol[tr])
    o.to_csv(f"{out}/oof_scores.csv", index=False, float_format="%.6f")
    d = pd.DataFrame(dev, columns=F)
    d.insert(0, "volume", vol[dv])
    d.to_csv(f"{out}/dev_scores.csv", index=False, float_format="%.6f")
    a_oof, a_dev = auc_cols(Y[tr], oof), auc_cols(Y[dv], dev)
    meta = {"model": a.model, "feat": a.feat, "d": int(X.shape[1]), "n_train": int(tr.sum()), "n_dev": int(dv.sum()),
            "h5": H5, "labels": LABELS + " (v6_1 binary, NaN masked)", "split": SPLIT,
            "selection": "train-only 5-fold patient-level CV (split.csv fold), pooled OOF AUROC", **info,
            "oof_macro": float(np.nanmean(a_oof)), "dev_macro": float(np.nanmean(a_dev)),
            "dev_auroc": dict(zip(F, np.round(a_dev, 5).tolist())), "sec": round(time.time() - T0),
            "threads": torch.get_num_threads(), "device": "cpu"}
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    say(f"DONE {a.model}_{a.feat} OOF {meta['oof_macro']:.4f} dev {meta['dev_macro']:.4f} {meta['sec']}s")


if __name__ == "__main__":
    main()
