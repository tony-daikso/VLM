"""CT-FM chest pilot probe (A6000, CPU). Same 3000 train / 500 dev pilot ids as fine_lung_pilot.

Rules: hyper-parameters / feature set chosen on train-pilot 5-fold OOF only (split.csv patient-grouped fold);
dev-pilot scored once by models refit on all 3000. Uncertain labels (NaN) dropped per class. test_locked never read.
Probes (identical recipe for every feature type): z-score with fitting-row stats (absent units -> 0) +
L2 logistic regression with balanced class weights (sklearn objective, solved jointly for the 18 classes by full-batch
L-BFGS on GPU), C chosen per feature set by OOF macro AUROC.
  CT-FM feature sets  : several poolings (FSETS) -> best by OOF macro = "CT-FM"
  OWL (same 3000)     : 16 units x 4 windows x 448 (current OWL embeddings)
  RADAR (same 3000)   : whole 256 + 36 organs x 256 (current RADAR embeddings)
Stacks (LR on logits, kind 'same', C=0.1 fixed = the setting chosen for the official stack; nested by fold):
  S0  = 8 existing full-model bases (stack_radar5_owl3 inputs; 21k-trained OOF / dev scores)
  S1  = S0 + CT-FM pilot probe
  Q0  = OWL3k + RADAR3k (equal-size probes)          Q1 = Q0 + CT-FM3k
CI: patient bootstrap 1000 (radar_models.boot_weights, seeds 0 OOF / 1 dev); delta = paired.
usage: python probe_ctfm.py [--quick] [--n-jobs 10]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / "Desktop/Tony/VLM/ctrate_owl18"
B = ROOT / "ctfm"
sys.path.insert(0, str(ROOT / "src"))
from make_labels_split import FINDINGS, ZH  # noqa: E402
import radar_models as RM  # noqa: E402

NF = len(FINDINGS)
CS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
LUNG = ["lung_nodule", "pulmonary_fibrotic_sequela", "atelectasis", "bronchiectasis", "peribronchial_thickening", "emphysema"]
UN = ["lung", "lung_R", "lung_L", "lobe_LU", "lobe_LL", "lobe_RU", "lobe_RM", "lobe_RL", "heart", "aorta", "trachea", "esophagus", "pulm_vein"]
BASES = ["radar_models/lin_gate", "radar_models/mlp_gate", "radar_models/shared_mlp", "radar_models/organ_attn", "radar_models/xgb",
         "owl_probe/full/runs/E2__sel__stdunit", "owl_probe/full/runs/E3_late__sel__stdunit", "owl_probe/full/runs/E0__sel__stdunit"]
STACK_REF = "owl_probe/full/runs/stack_radar5_owl3"


def ctfm_sets(z):
    """z: dict of npz arrays for one case -> dict set_name -> 1-D feature vector (NaN = absent unit)."""
    um5 = z["u_mean_s5"].astype(np.float32).copy(); um5[z["u_w_s5"] <= 0] = np.nan
    um4 = z["u_mean_s4"].astype(np.float32).copy(); um4[z["u_w_s4"] <= 0] = np.nan
    g = lambda k: z[k].astype(np.float32)
    ui = lambda names: [UN.index(n) for n in names]
    glob = np.concatenate([g("g_mean_s3"), g("g_mean_s4"), g("g_mean_s5"), g("g_max_s5")])
    lung = np.concatenate([um5[ui(["lung_R", "lung_L"])].ravel(), g("lung_max_s5"), g("lung_std_s5")])
    org = um5[ui(["heart", "aorta", "trachea", "esophagus"])].ravel()
    return {
        "g5": g("g_mean_s5"),                                       # official usage: global avg-pool of the last stage
        "glob": glob,                                               # 1408
        "lung": lung,                                               # 2048
        "glob_lung": np.concatenate([glob, lung]),                  # 3456
        "glob_lung_org": np.concatenate([glob, lung, org]),         # 5504
        "lobes_s5": np.concatenate([g("g_mean_s5"), um5[ui(["lobe_LU", "lobe_LL", "lobe_RU", "lobe_RM", "lobe_RL"])].ravel(),
                                    g("lung_max_s5"), g("lung_std_s5")]),   # 4096
        "units_s4": np.concatenate([g("g_mean_s4"), um4.ravel(), g("lung_max_s4")]),  # 3840
        "units_s5": np.concatenate([g("g_mean_s5"), um5.ravel(), g("lung_max_s5"), g("lung_std_s5")]),  # 8192
        "units_s45": np.concatenate([g("g_mean_s4"), um4.ravel(), g("lung_max_s4"),
                                     g("g_mean_s5"), um5.ravel(), g("lung_max_s5"), g("lung_std_s5")]),  # 12032
    }


def load_ctfm(vols, feat_dir):
    per = [ctfm_sets(dict(np.load(feat_dir / f"{v}.npz"))) for v in vols]
    return {k: np.stack([p[k] for p in per]) for k in per[0]}


def load_owl(vols):
    z = np.load(ROOT / "owl_probe/full/cache/emb_matrix.npz")
    pos = pd.Series(np.arange(len(z["vol"])), index=z["vol"]).loc[vols].values
    E = z["E"][pos].astype(np.float32)          # N,16,4,448
    E[~z["P"][pos]] = np.nan
    return E.reshape(len(vols), -1)


def load_radar(vols):
    import h5py
    with h5py.File(ROOT / "data/ctrate_radar.h5", "r") as h:
        vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
        pos = pd.Series(np.arange(len(vn)), index=vn).loc[vols].values
        o = np.argsort(pos); pos_s = pos[o]
        W = h["whole_emb"][pos_s].astype(np.float32); E = h["organ_emb"][pos_s].astype(np.float32); P = h["organ_present"][pos_s]
        inv = np.argsort(o); W, E, P = W[inv], E[inv], P[inv]
    E[~P] = np.nan
    return np.concatenate([W, E.reshape(len(vols), -1)], 1)


def zfit(X):
    m = np.nanmean(X, 0); s = np.nanstd(X, 0)
    m = np.where(np.isfinite(m), m, 0); s = np.where(np.isfinite(s) & (s > 1e-6), s, 1)
    return m.astype(np.float32), s.astype(np.float32)


def zapply(X, ms):
    return np.nan_to_num((X - ms[0]) / ms[1], nan=0.0).astype(np.float32)


def fit_lr_torch(X, Y, C, dev, W0=None):
    """Same objective as sklearn LogisticRegression(C, class_weight='balanced', L2, unpenalised intercept), all NF classes
    jointly (separable), NaN labels masked: sum_c [ C * sum_i w_ic * logloss_ic + 0.5 ||W_c||^2 ], scaled by 1/n.
    Full-batch L-BFGS (strong Wolfe) on GPU. X: torch [n,d] float32, Y: torch [n,NF] with NaN."""
    import torch
    n, d = X.shape
    M = ~torch.isnan(Y); Yz = torch.nan_to_num(Y, 0.0)
    npos = (Yz * M).sum(0); nneg = M.sum(0) - npos; nv = M.sum(0)
    Wt = torch.where(Yz > 0.5, nv / (2 * npos.clamp(min=1)), nv / (2 * nneg.clamp(min=1))) * M
    W = torch.zeros(d, Y.shape[1], device=dev) if W0 is None else W0[0].clone()
    b = torch.zeros(Y.shape[1], device=dev) if W0 is None else W0[1].clone()
    W.requires_grad_(True); b.requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=500, tolerance_grad=1e-6, tolerance_change=1e-9, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ W + b
        ll = torch.nn.functional.binary_cross_entropy_with_logits(z, Yz, weight=Wt, reduction="sum")
        loss = (C * ll + 0.5 * (W * W).sum()) / n
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def probe(X, Y, fold, dv_X, cs, n_jobs, tag, dev="cuda"):
    """z-score (fitting rows) + L2 LR per class; C by OOF macro; dev = refit on all rows with the chosen C."""
    import torch
    folds = sorted(set(fold))
    t = time.time()
    Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    oof = {c: np.full(Y.shape, np.nan) for c in sorted(cs)}
    for k in folds:
        ms = zfit(X[fold != k])
        Xa = torch.from_numpy(zapply(X[fold != k], ms)).to(dev); Xb = torch.from_numpy(zapply(X[fold == k], ms)).to(dev)
        W0 = None
        for c in sorted(cs):            # warm start along increasing C
            W0 = fit_lr_torch(Xa, Yt[torch.from_numpy(fold != k).to(dev)], c, dev, W0)
            oof[c][fold == k] = torch.sigmoid(Xb @ W0[0] + W0[1]).cpu().numpy()
        del Xa, Xb
    grid = {c: macro(Y, oof[c]) for c in sorted(cs)}
    cb = max(grid, key=grid.get)
    ms = zfit(X)
    Xa = torch.from_numpy(zapply(X, ms)).to(dev); Xd = torch.from_numpy(zapply(dv_X, ms)).to(dev)
    Wf, bf = fit_lr_torch(Xa, Yt, cb, dev)
    pdv = torch.sigmoid(Xd @ Wf + bf).cpu().numpy()
    del Xa, Xd
    torch.cuda.empty_cache()
    print(f"  {tag}: grid {({c: round(v, 4) for c, v in grid.items()})} -> C={cb} ({time.time() - t:.0f}s)", flush=True)
    return dict(grid=grid, C=cb, oof=oof[cb], dev=pdv, models={"W": Wf.cpu().numpy(), "b": bf.cpu().numpy()}, zstats=ms)


def auroc(y, p):
    from radar_probe import auroc as a
    return a(y, p)


def macro(Y, P):
    return float(np.nanmean([auroc(Y[:, f], P[:, f]) for f in range(Y.shape[1])]))


def stack(Zo, Zd, Y, fold, C=0.1):
    """Zo/Zd: [N, M, NF] base logits. kind 'same'. Nested OOF + dev from stacker on all OOF rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fit = lambda X, y: make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[~np.isnan(y)], y[~np.isnan(y)])
    Po, Pd, models = np.full(Y.shape, np.nan), np.zeros((len(Zd), NF)), {}
    for f in range(NF):
        for k in sorted(set(fold)):
            m = fit(Zo[fold != k, :, f], Y[fold != k, f]); Po[fold == k, f] = m.predict_proba(Zo[fold == k, :, f])[:, 1]
        m = fit(Zo[:, :, f], Y[:, f]); Pd[:, f] = m.predict_proba(Zd[:, :, f])[:, 1]; models[FINDINGS[f]] = m
    return Po, Pd, models


def read_scores(d, kind, vols):
    p = ROOT / d / f"{kind}_scores.csv"
    return pd.read_csv(p).set_index("volume").loc[vols, FINDINGS].values.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--feat-dir", default=str(B / "feats"))
    ap.add_argument("--out", default=str(B / "pilot" / "results"))
    a = ap.parse_args()
    import torch
    t0 = time.time()
    od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(B / "pilot/labels_pilot.csv").set_index("volume")
    sp = pd.read_csv(ROOT / "data/split.csv", usecols=["volume", "split", "fold", "patient_id"]).set_index("volume")
    assert set(sp.loc[lab.index, "split"]) <= {"train", "dev"}
    assert (sp.loc[lab.index, "split"].values == lab["split"].values).all()
    tr = lab[lab.split == "train"]; dv = lab[lab.split == "dev"]
    if a.quick:
        have = lambda v: (Path(a.feat_dir) / f"{v}.npz").exists()
        tr = tr[[have(v) for v in tr.index]]; dv = tr[tr.fold == 4]; tr = tr[tr.fold != 4]   # smoke: fold 4 plays dev
    vt, vd = list(tr.index), list(dv.index)
    Yt, Yd = tr[FINDINGS].values.astype(float), dv[FINDINGS].values.astype(float)
    fold = tr["fold"].values.astype(int)
    print(f"train {len(vt)} dev {len(vd)} folds {sorted(set(fold))}", flush=True)
    cs = [1e-3, 1e-2] if a.quick else CS
    R = {}
    # ---- CT-FM feature sets
    Ft, Fd = load_ctfm(vt, Path(a.feat_dir)), load_ctfm(vd, Path(a.feat_dir))
    for k in Ft:
        R[f"ctfm:{k}"] = probe(Ft[k], Yt, fold, Fd[k], cs, a.n_jobs, f"ctfm:{k} {Ft[k].shape[1]}")
    best = max([k for k in R if k.startswith("ctfm:")], key=lambda k: max(R[k]["grid"].values()))
    print("best CT-FM set by OOF:", best, flush=True)
    # ---- OWL / RADAR on the same 3000
    R["owl3k"] = probe(load_owl(vt), Yt, fold, load_owl(vd), cs, a.n_jobs, "owl3k 28672")
    R["radar3k"] = probe(load_radar(vt), Yt, fold, load_radar(vd), cs, a.n_jobs, "radar3k 9472")
    # ---- existing full-model references (21k-trained), same pilot rows
    for d in BASES + [STACK_REF]:
        if not a.quick:
            R[f"full:{d.split('/')[-1]}"] = dict(oof=read_scores(d, "oof", vt), dev=read_scores(d, "dev", vd), grid={}, C=None)
    lg = RM.logit
    if not a.quick:
        Zo = np.stack([lg(R[f"full:{d.split('/')[-1]}"]["oof"]) for d in BASES], 1)
        Zd = np.stack([lg(R[f"full:{d.split('/')[-1]}"]["dev"]) for d in BASES], 1)
        Po, Pd, m0 = stack(Zo, Zd, Yt, fold); R["S0"] = dict(oof=Po, dev=Pd, models=m0)
        Po, Pd, m1 = stack(np.concatenate([Zo, lg(R[best]["oof"])[:, None]], 1), np.concatenate([Zd, lg(R[best]["dev"])[:, None]], 1), Yt, fold)
        R["S1"] = dict(oof=Po, dev=Pd, models=m1)
    Qo = np.stack([lg(R["owl3k"]["oof"]), lg(R["radar3k"]["oof"])], 1); Qd = np.stack([lg(R["owl3k"]["dev"]), lg(R["radar3k"]["dev"])], 1)
    Po, Pd, q0 = stack(Qo, Qd, Yt, fold); R["Q0"] = dict(oof=Po, dev=Pd, models=q0)
    Po, Pd, q1 = stack(np.concatenate([Qo, lg(R[best]["oof"])[:, None]], 1), np.concatenate([Qd, lg(R[best]["dev"])[:, None]], 1), Yt, fold)
    R["Q1"] = dict(oof=Po, dev=Pd, models=q1)
    # ---- bootstrap
    dev_ = "cpu"
    Wo = RM.boot_weights(sp.loc[vt, "patient_id"].values, 1000, 0, dev_); Wd = RM.boot_weights(sp.loc[vd, "patient_id"].values, 1000, 1, dev_)
    BO = {k: RM.boot_all(Yt, R[k]["oof"], Wo) for k in R}; BD = {k: RM.boot_all(Yd, R[k]["dev"], Wd) for k in R}
    li = [FINDINGS.index(f) for f in LUNG]
    rows = []
    for k in R:
        r = {"model": k, "C": R[k].get("C"), "oof_macro": macro(Yt, R[k]["oof"]), "dev_macro": macro(Yd, R[k]["dev"]),
             "oof_lung6": float(np.mean([auroc(Yt[:, i], R[k]["oof"][:, i]) for i in li])),
             "dev_lung6": float(np.mean([auroc(Yd[:, i], R[k]["dev"][:, i]) for i in li]))}
        for nm, BB in (("oof", BO), ("dev", BD)):
            mb = np.nanmean(BB[k], 1); r[f"{nm}_macro_lo"], r[f"{nm}_macro_hi"] = np.percentile(mb, [2.5, 97.5])
            lb = BB[k][:, li].mean(1); r[f"{nm}_lung6_lo"], r[f"{nm}_lung6_hi"] = np.percentile(lb, [2.5, 97.5])
        for f in range(NF):
            r[f"oof_{FINDINGS[f]}"] = auroc(Yt[:, f], R[k]["oof"][:, f]); r[f"dev_{FINDINGS[f]}"] = auroc(Yd[:, f], R[k]["dev"][:, f])
            r[f"oofci_{FINDINGS[f]}"] = np.percentile(BO[k][:, f], [2.5, 97.5]).tolist()
            r[f"devci_{FINDINGS[f]}"] = np.percentile(BD[k][:, f], [2.5, 97.5]).tolist()
        rows.append(r)
    pairs = [("S1", "S0"), ("Q1", "Q0"), (best, "owl3k"), (best, "radar3k"), ("Q0", "owl3k")]
    deltas = []
    for x, y in pairs:
        if x not in R or y not in R:
            continue
        for nm, BB, YY in (("oof", BO, Yt), ("dev", BD, Yd)):
            d = BB[x] - BB[y]
            row = {"pair": f"{x} - {y}", "set": nm,
                   "macro": macro(YY, R[x][nm]) - macro(YY, R[y][nm]), "macro_ci": np.percentile(np.nanmean(d, 1), [2.5, 97.5]).tolist(),
                   "lung6": float(np.mean([auroc(YY[:, i], R[x][nm][:, i]) - auroc(YY[:, i], R[y][nm][:, i]) for i in li])),
                   "lung6_ci": np.percentile(d[:, li].mean(1), [2.5, 97.5]).tolist()}
            for f in range(NF):
                row[FINDINGS[f]] = auroc(YY[:, f], R[x][nm][:, f]) - auroc(YY[:, f], R[y][nm][:, f])
                row[f"ci_{FINDINGS[f]}"] = np.percentile(d[:, f], [2.5, 97.5]).tolist()
            deltas.append(row)
    pd.DataFrame(rows).to_csv(od / "results.csv", index=False)
    pd.DataFrame(deltas).to_csv(od / "deltas.csv", index=False)
    json.dump({"best_ctfm_set": best, "n_train": len(vt), "n_dev": len(vd), "sec": round(time.time() - t0), "quick": a.quick,
               "grids": {k: {str(c): v for c, v in R[k]["grid"].items()} for k in R if R[k].get("grid")}},
              open(od / "meta.json", "w"), indent=1)
    # scores + weights (every experiment saves its models)
    for k in R:
        nm = k.replace(":", "_").replace("/", "_")
        pd.DataFrame(R[k]["oof"], index=vt, columns=FINDINGS).rename_axis("volume").assign(fold=fold).to_csv(od / f"oof_{nm}.csv")
        pd.DataFrame(R[k]["dev"], index=vd, columns=FINDINGS).rename_axis("volume").to_csv(od / f"dev_{nm}.csv")
        if "models" in R[k]:
            pickle.dump({"models": R[k]["models"], "zstats": R[k].get("zstats"), "C": R[k].get("C")}, open(od / f"model_{nm}.pkl", "wb"))
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
