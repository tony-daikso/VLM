#!/usr/bin/env python3
"""E_R4 step 2: emb_radar block for mosaic = n3_emb `lin_r` (u6_n3_emb.run_lin) on radar5, head A only.

Recipe (unchanged from nodule3/src/n3_emb.py -> all5mm U6 u6_n3_emb.py):
  features : opt6 `rflat` pooled RADAR features (whole_emb 256 + organs present in >= 50 % of train rows, z-scored on the
             fitting rows, std=unit; opt6_u5.pooled / RadarFeat, the U5 copy of opt6.py)
  model    : LBFGS logistic regression (max_iter 200, history 20, strong Wolfe), class-balanced weights n/(2 n_pos|neg),
             uncertain rows (label NaN) weight 0, L2 lam grid 1e-3..1 with warm start from the strongest penalty,
             lam chosen on train 5-fold OOF AUROC, fold models + full-train refit saved, dev = full-train refit.
Mosaic adaptation (documented in the report): nodule had 3 classes (陰性/可能/確定) -> heads A (any) and B (確定) and a
softmax head.  Mosaic v6 has present 1,995 / probable 2 / uncertain 60, so B == A up to 2 cases and the 3-class softmax has a
2-case class: only head A (= v6 label) is fitted.  The `cum` loss is column-separable, so head A alone is exactly
column A of lin_r_cum.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e_common as C  # noqa: E402

C.guard()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
spec_ = importlib.util.spec_from_file_location("opt6_u5", C.U5 + "/src/opt6_u5.py")
O6 = importlib.util.module_from_spec(spec_)
sys.path.insert(0, C.U5 + "/src")
spec_.loader.exec_module(O6)
O6.PATHS.update({"radar_h5": C.U5D + "/radar_traindev.h5", "split": C.U5D + "/split_used.csv",
                 "labels": C.U5D + "/labels_traindev.csv", "aux": C.U5D + "/opt6_aux_traindev.csv", "emb_matrix": "", "out_dir": ""})
LAMS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def targets(y):
    ok = ~np.isnan(y); n = ok.sum(); npos = np.nansum(y[ok]); nneg = n - npos
    w = np.where(~ok, 0, np.where(y == 1, n / (2 * npos), n / (2 * nneg)))
    return torch.as_tensor(np.nan_to_num(y)[:, None], dtype=torch.float32), torch.as_tensor(w[:, None], dtype=torch.float32)


def lbfgs(X, y, w, lam, w0=None):
    X = X.float()
    W = torch.zeros(X.shape[1], 1) if w0 is None else w0[0].clone()
    b = torch.zeros(1) if w0 is None else w0[1].clone()
    W.requires_grad_(True); b.requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=200, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-6)
    den = (w > 0).float().sum(0).clamp(min=1)

    def closure():
        opt.zero_grad()
        z = X @ W + b
        loss = ((Fn.binary_cross_entropy_with_logits(z, y, reduction="none") * w).sum(0) / den).sum() + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def prob(X, Wb):
    return torch.sigmoid(X.float() @ Wb[0] + Wb[1]).numpy()[:, 0]


def main():
    t0 = time.time()
    od = os.path.join(C.E, "emb_radar", "lin_r_A"); os.makedirs(od, exist_ok=True)
    D = O6.load_all(need_owl=False, need_radar=True)
    Rr = C.rows().set_index("volume_name").loc[D.vol]
    assert (Rr.split.values == D.S).all() and (Rr.fold.values[D.tr] == D.fold[D.tr]).all()
    y_all = D.Y[:, O6.FI[C.F]].astype(float)
    assert np.array_equal(np.nan_to_num(y_all, nan=-1), np.nan_to_num(Rr.label.values, nan=-1))
    G = {"kg": torch.from_numpy(D.kg), "RW": torch.from_numpy(D.RW), "RE": torch.from_numpy(D.RE), "RP": torch.from_numpy(D.RP)}
    spec = {"head": "rflat", "std": "unit", "units": [0, 1, 2, 3, 4]}
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    dev = torch.device("cpu")
    oof = {lam: np.full(len(tr), np.nan, np.float32) for lam in LAMS}
    for k in D.folds:
        fit, sc = tr[fold != k], tr[fold == k]
        (Xf, Xs), _ = O6.pooled(spec, D, G, fit, [fit, sc], dev)
        y, w = targets(y_all[fit])
        ws = None
        for lam in sorted(LAMS, reverse=True):
            ws = lbfgs(Xf, y, w, lam, ws)
            oof[lam][fold == k] = prob(Xs, ws)
        print("fold", k, f"{time.time() - t0:.0f}s", flush=True)
    grid = {lam: O6.auroc(y_all[tr], p) for lam, p in oof.items()}
    lam = max(LAMS, key=lambda l: grid[l])
    print("grid", {k: round(v, 4) for k, v in grid.items()}, "lam", lam, flush=True)
    folds = {}
    for k in D.folds:
        fit = tr[fold != k]
        (Xf,), st = O6.pooled(spec, D, G, fit, [fit], dev)
        y, w = targets(y_all[fit])
        folds[k] = {"stats": st, "W": lbfgs(Xf, y, w, lam)}
    (Xf, Xd), st = O6.pooled(spec, D, G, tr, [tr, D.dv], dev)
    y, w = targets(y_all[tr])
    Wf = lbfgs(Xf, y, w, lam)
    p_dev = prob(Xd, Wf)
    d = pd.DataFrame({"volume": D.vol[tr], "fold": fold, "A": oof[lam]}); d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    pd.DataFrame({"volume": D.vol[D.dv], "A": p_dev}).to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    torch.save({"stats": st, "W": Wf, "spec": spec, "lam": lam, "radar_keep": list(map(int, D.radar_keep))}, os.path.join(od, "model_full.pt"))
    torch.save({"folds": folds, "spec": spec, "lam": lam}, os.path.join(od, "model_folds.pt"))
    meta = {"name": "lin_r_A", "recipe": "n3_emb lin_r (cum head A) on radar5, mosaic v6", "lams": LAMS, "lam": lam,
            "grid": {str(k): v for k, v in grid.items()}, "oof_auroc": grid[lam], "sec": round(time.time() - t0),
            "n_feat": int(Xf.shape[1]), "radar_keep": list(map(int, D.radar_keep))}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    json.dump(C.opened_summary(), open(os.path.join(od, "opened_files.json"), "w"), indent=0)
    print("DONE lin_r_A", round(grid[lam], 4), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
