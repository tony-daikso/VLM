#!/usr/bin/env python3
"""[all5mm U3 copy, 2026-11-19] paths via CLI/env (see load_data); test_locked is never loaded; `lingate` retrains
the radar_probe organ_gate baseline; `report` / `baseline` removed. Model / fold / HP / seed logic unchanged.

Step 2: stronger 18-class classifiers on the existing RADAR embeddings of CT-RATE (vs the organ_gate linear baseline).

Same protocol as radar_probe.py (baseline 0):
  - rows are filtered by split.csv BEFORE labels are read; labels are only ever read for split in {train, dev}
    (the labels CSV is read with the other rows skipped). test_locked rows get model inference only
    (test_locked_scores.csv, never evaluated); exclude rows are never loaded.
  - kept organs = the baseline's (RADAR organs present in >= 50% of train scans, 26 organs);
    feature z-scoring fitted on the fitting rows only (organ features: present rows only; absent organ -> 0 / masked).
  - class-balanced BCE, NaN (uncertain) labels masked out of the loss.
  - every setting x checkpoint is scored by the train 5-fold OOF macro AUROC (v6 labels); the best is chosen on OOF only.
    The 5 fold models are then retrained at the chosen setting (saved; their predictions = the saved OOF), the full-train
    refit model is saved and scores dev once (and test_locked, inference only).

Sub-commands:
  baseline   test_locked inference of the baseline organ_gate model (its OOF / dev are copied as they are)
  nn         --exp mlp_gate | shared_mlp | organ_attn      (torch, GPU)
  xgb        per-finding XGBoost (CPU) on PCA(whole) ++ per-organ PCA (absent organ = missing) ++ presence flags
  stack      per-finding logistic-regression stacking of the base models' OOF logits (nested: fold-k stacker is fitted
             on the OOF rows of the other 4 folds only; the full stacker is fitted on all train OOF -> dev / test_locked)
  report     per-experiment tables, paired patient bootstrap vs the baseline, age-shortcut check, summary.md,
             Platt calibration (fitted on train OOF only) of the best experiment -> calibrated/scores_*_prob.csv
"""
import argparse
import json
import os
import pickle
import shutil
import time
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from make_labels_split import FINDINGS, ZH
from radar_probe import Feat, Gate, auroc, matched_auc

ROOT = os.path.expanduser("~/Desktop/Tony/VLM/ctrate_owl18")
SEED, N_BOOT, NF = 0, 1000, len(FINDINGS)

GRIDS = {
    # per-organ MLP head (+ linear skip) per finding, softmax gate over present organs (baseline organ_gate + non-linearity)
    "mlp_gate": [dict(H=h, drop=d, lr=1e-3, wd=1e-4, bs=512) for h in (32, 128) for d in (0.2, 0.5)],
    # one shared MLP trunk on whole ++ organ_flat ++ presence
    "shared_mlp": [dict(H=h, drop=d, in_drop=0.1, lr=1e-3, wd=1e-2, bs=512) for h in (256, 1024) for d in (0.3, 0.6)],
    # transformer over organ tokens (+ whole token), absent organs key-padded, one learned query per finding
    "organ_attn": [dict(L=l, d=128, heads=4, drop=dr, lr=3e-4, wd=5e-2, bs=256) for l in (1, 2) for dr in (0.1, 0.3)],
}
CKPTS = {"mlp_gate": list(range(5, 41, 5)), "shared_mlp": list(range(5, 41, 5)), "organ_attn": list(range(5, 61, 5))}
XGB_GRID = [dict(max_depth=d) for d in (3, 5)]
XGB_BASE = dict(objective="binary:logistic", eta=0.1, subsample=0.8, colsample_bytree=0.5, min_child_weight=1.0,
                max_bin=64, tree_method="hist", reg_lambda=1.0, seed=SEED, nthread=8, verbosity=0)
XGB_ROUNDS = list(range(50, 501, 50))
STACK_BASES = ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"]
STACK_GRID = [dict(kind=k, C=c) for k in ("same", "all") for c in (0.01, 0.1, 1.0)]
EXPS = ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb", "stack"]
NAME = {"lin_gate": "線性 organ_gate（0 號基準）", "mlp_gate": "每器官 MLP＋gate", "shared_mlp": "共享 trunk MLP（whole＋organ）",
        "organ_attn": "器官間注意力（transformer＋每類 query）", "xgb": "XGBoost（每類一個，PCA 特徵）", "stack": "堆疊 LR（巢狀 OOF）"}


# ----------------------------------------------------------------------------------------------------------- data
# all5mm U3 copy: paths come from CLI flags / env vars instead of ROOT/data, outputs go to --out/<exp>.
#   --h5      (env U3_H5)      RADAR feature h5 (volume_name, whole_emb, organ_present, organ_emb, attrs['organs'])
#   --split   (env U3_SPLIT)   split csv (volume, split, fold, patient_id, age); only train/dev rows are used here
#   --labels  (env U3_LABELS)  labels_disease18.csv (v6); rows outside train/dev are skipped, never parsed
#   --ref-organs (env U3_REF_ORGANS) baseline organ_gate model_full.pt whose meta holds the 26 kept organs
#   --organs  rule (default, = original: organs present in >= 50% of train scans) | ref (force the baseline's 26 organs)
#   --out     (env U3_OUT)     output root; per-experiment folders <out>/<exp>/
# test_locked: no test_locked rows are loaded and no test_locked_scores.csv is written (all5mm rule).
def load_data(a, with_feats=True):
    spl = pd.read_csv(a.split)
    td = spl[spl["split"].isin(["train", "dev"])].reset_index(drop=True)          # same order as the baseline
    te = spl.iloc[:0]                                                               # all5mm: test_locked never loaded
    lp = a.labels
    keepv = set(td["volume"])
    vcol = pd.read_csv(lp, usecols=["volume"])["volume"]
    lab = pd.read_csv(lp, skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keepv])
    assert len(lab) == len(td) and set(lab["volume"]) == keepv
    lab = lab.set_index("volume").loc[td["volume"]]
    assert set(lab["official_split"]) == {"train"}
    rows = pd.concat([td, te], ignore_index=True)
    ntd = len(td)
    D = SimpleNamespace(vol=rows["volume"].values, S=rows["split"].values, fold=rows["fold"].values,
                        age=rows["age"].values.astype(float), pid=rows["patient_id"].values,
                        Y=lab[FINDINGS].values.astype(np.float32), Yoff=lab[["off_" + f for f in FINDINGS]].values.astype(np.float32),
                        ntd=ntd)
    D.tr = np.where(D.S[:ntd] == "train")[0]
    D.dv = np.where(D.S[:ntd] == "dev")[0]
    D.te = np.arange(ntd, len(rows))
    if with_feats:
        with h5py.File(a.h5, "r") as h:
            vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
            pos = pd.Series(np.arange(len(vn)), index=vn).loc[rows["volume"]].values
            organs = [str(o.decode() if isinstance(o, bytes) else o) for o in h.attrs["organs"]]
            Pall = h["organ_present"][:]
            D.W = h["whole_emb"][:][pos].astype(np.float32)
            Pm = Pall[pos]
            keep = np.where(Pm[D.tr].mean(0) >= 0.5)[0]
            ref = None
            if a.ref_organs and os.path.exists(a.ref_organs):
                base = torch.load(a.ref_organs, weights_only=False, map_location="cpu")
                ref = base["meta"]["organ_index_in_h5"]
            if ref is not None and keep.tolist() != ref:
                print(f"WARNING kept organs (>=50% rule) differ from the baseline: rule {[organs[k] for k in keep]} "
                      f"vs baseline {[organs[k] for k in ref]}; --organs={a.organs}", flush=True)
                if a.organs == "ref":
                    keep = np.array(ref)
            elif ref is not None:
                print(f"kept organs == baseline ({len(keep)})", flush=True)
            D.organ_rule_matches_baseline = None if ref is None else bool(np.array_equal(np.where(Pm[D.tr].mean(0) >= 0.5)[0], ref))
            D.E = h["organ_emb"][:][pos][:, keep].astype(np.float32)
        D.Pm = Pm[:, keep].astype(np.float32)
        D.keep, D.kept = keep, [organs[k] for k in keep]
    return D


class Feat3(Feat):
    """(whole, organ, presence), z-scored with the fitting rows' statistics; absent organs are zeros."""

    def __call__(self, idx):
        w = (self.W[idx] - self.wm) / self.ws
        e = (self.E[idx] - self.em) / self.es * self.Pm[idx][..., None]
        return w, e, self.Pm[idx]


def gate_combine(lo, g, p):
    a = torch.softmax(g[None].expand(len(lo), -1, -1).masked_fill(p[..., None] == 0, -1e4), 1) * p[..., None]
    return (a * lo).sum(1)


# ----------------------------------------------------------------------------------------------------------- models
class MLPGate(nn.Module):
    def __init__(self, O, D, Fn, H, drop, **_):
        super().__init__()
        self.lin = nn.Parameter(torch.zeros(O, D, Fn)); self.lb = nn.Parameter(torch.zeros(O, Fn))
        self.w1 = nn.Parameter(torch.randn(O, D, H) * D ** -0.5); self.b1 = nn.Parameter(torch.zeros(O, H))
        self.w2 = nn.Parameter(torch.randn(O, H, Fn) * 0.01); self.b2 = nn.Parameter(torch.zeros(O, Fn))
        self.g = nn.Parameter(torch.zeros(O, Fn)); self.b0 = nn.Parameter(torch.zeros(Fn))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        w, e, p = x
        h = self.drop(F.gelu(torch.einsum("nod,odh->noh", e, self.w1) + self.b1))
        lo = torch.einsum("nod,odf->nof", e, self.lin) + self.lb + torch.einsum("noh,ohf->nof", h, self.w2) + self.b2
        return gate_combine(lo, self.g, p) + self.b0


class SharedMLP(nn.Module):
    def __init__(self, O, D, Fn, H, drop, in_drop, **_):
        super().__init__()
        din = D + O * D + O
        self.net = nn.Sequential(nn.Dropout(in_drop), nn.Linear(din, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(H, H), nn.GELU(), nn.Dropout(drop), nn.Linear(H, Fn))

    def forward(self, x):
        w, e, p = x
        return self.net(torch.cat([w, e.flatten(1), p], 1))


class OrganAttn(nn.Module):
    def __init__(self, O, D, Fn, L, d, heads, drop, **_):
        super().__init__()
        self.inp = nn.Linear(D, d)
        self.pos = nn.Parameter(torch.randn(O + 1, d) * 0.02)       # token 0 = whole, 1..O = organs
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.q = nn.Parameter(torch.randn(Fn, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.hw = nn.Parameter(torch.zeros(Fn, d)); self.hb = nn.Parameter(torch.zeros(Fn))

    def forward(self, x):
        w, e, p = x
        n = len(w)
        tok = self.inp(torch.cat([w[:, None], e], 1)) + self.pos
        pad = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=p.device), p == 0], 1)
        h = self.enc(tok, src_key_padding_mask=pad)
        z, _ = self.pool(self.q[None].expand(n, -1, -1), h, h, key_padding_mask=pad, need_weights=False)
        return (self.norm(z) * self.hw).sum(-1) + self.hb


MODELS = {"mlp_gate": MLPGate, "shared_mlp": SharedMLP, "organ_attn": OrganAttn}


def balanced_w(Yt):
    valid = ~torch.isnan(Yt)
    npos = (Yt.nan_to_num(0) * valid).sum(0); nneg = valid.sum(0) - npos
    return valid, valid.sum(0) / (2 * npos.clamp(min=1)), valid.sum(0) / (2 * nneg.clamp(min=1))


def train_nn(exp, cfg, feat, Y, tr_idx, epochs, dev, score_idx=None, ckpts=()):
    torch.manual_seed(SEED)
    feat.fit(tr_idx)
    model = MODELS[exp](feat.E.shape[1], feat.E.shape[2], NF, **cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    Yt = Y[tr_idx]
    valid, wpos, wneg = balanced_w(Yt)
    out, n, bs = {}, len(tr_idx), cfg["bs"]
    g = torch.Generator(device=dev).manual_seed(SEED)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, bs):
            j = perm[i:i + bs]
            y, m = Yt[j], valid[j]
            logit = model(feat(tr_idx[j]))
            wt = torch.where(y == 1, wpos, wneg) * m
            loss = (F.binary_cross_entropy_with_logits(logit, y.nan_to_num(0), reduction="none") * wt).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep in ckpts and score_idx is not None:
            out[ep] = predict(model, feat, score_idx)
    return model, out


@torch.no_grad()
def predict(model, feat, idx):
    model.eval()
    return torch.cat([torch.sigmoid(model(feat(idx[i:i + 2048]))) for i in range(0, len(idx), 2048)]).cpu().numpy()


def macro(Y, P):
    return float(np.mean([auroc(Y[:, f], P[:, f]) for f in range(NF)]))


def save_scores(od, D, p_oof, p_dev, p_te):
    d = pd.DataFrame(p_oof, columns=FINDINGS); d.insert(0, "fold", D.fold[D.tr].astype(int)); d.insert(0, "volume", D.vol[D.tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(p_dev, columns=FINDINGS); d.insert(0, "volume", D.vol[D.dv])
    d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    if len(D.te):                                                                              # all5mm: never (no test rows)
        d = pd.DataFrame(p_te, columns=FINDINGS); d.insert(0, "volume", D.vol[D.te])
        d.to_csv(os.path.join(od, "test_locked_scores.csv"), index=False, float_format="%.6f")


# ----------------------------------------------------------------------------------------------------------- runners
def run_lingate(a):
    """lin_gate = radar_probe.py variant organ_gate, retrained (the original radar_models `baseline` only copied it).
    Training / selection / outputs identical to radar_probe.main for organ_gate (WDS x CKPT grid on train 5-fold OOF,
    OOF = grid predictions at the chosen setting, fold models refit + saved, full-train refit -> dev; scores %.5f)."""
    import radar_probe as RP
    t0 = time.time()
    dev = a.device
    D = load_data(a)
    od = os.path.join(a.out, "lin_gate"); os.makedirs(od, exist_ok=True)
    Wt, Et, Pt, Yt = (torch.from_numpy(x).to(dev) for x in (D.W, D.E, D.Pm, D.Y))
    T = lambda x: torch.from_numpy(x).to(dev)
    tr, dv, fold = D.tr, D.dv, D.fold[:D.ntd].astype(int)
    feat = RP.Feat("organ_gate", Wt, Et, Pt)
    oof = {(wd, ep): np.full((len(tr), NF), np.nan, np.float32) for wd in RP.WDS for ep in RP.CKPT}
    for wd in RP.WDS:
        for k in range(5):
            itr, iho = tr[fold[tr] != k], tr[fold[tr] == k]
            _, out = RP.fit("organ_gate", feat, Yt, T(itr), wd, max(RP.CKPT), dev, T(iho), RP.CKPT)
            for ep, p in out.items():
                oof[(wd, ep)][fold[tr] == k] = p
        print(f"lin_gate wd={wd} done {time.time() - t0:.0f}s", flush=True)
    grid = pd.DataFrame([{"wd": wd, "epochs": ep, "oof_macro_auroc": macro(D.Y[tr], p)} for (wd, ep), p in oof.items()])
    grid.to_csv(os.path.join(od, "hp_grid.csv"), index=False)
    best = grid.sort_values("oof_macro_auroc", ascending=False).iloc[0]
    wd, ep = float(best["wd"]), int(best["epochs"])
    p_oof = oof[(wd, ep)]
    fold_models = {}
    for k in range(5):
        m, _ = RP.fit("organ_gate", feat, Yt, T(tr[fold[tr] != k]), wd, ep, dev)
        fold_models[k] = {"state": {n: t.cpu() for n, t in m.state_dict().items()}, "stats": feat.stats()}
    model, _ = RP.fit("organ_gate", feat, Yt, T(tr), wd, ep, dev)
    p_dev = RP.predict(model, feat, T(dv))
    meta = {"variant": "organ_gate", "wd": wd, "epochs": ep, "lr": RP.LR, "bs": RP.BS, "seed": RP.SEED, "findings": FINDINGS,
            "organs_kept": D.kept, "organ_index_in_h5": D.keep.tolist(), "n_train": int(len(tr)),
            "labels": "v6 binary (NaN masked)", "selection": "train 5-fold OOF macro AUROC"}
    torch.save({"state": {n: t.cpu() for n, t in model.state_dict().items()}, "stats": feat.stats(), "meta": meta},
               os.path.join(od, "model_full.pt"))
    torch.save({"folds": fold_models, "meta": meta}, os.path.join(od, "model_folds.pt"))
    d = pd.DataFrame(p_oof, columns=FINDINGS); d.insert(0, "fold", fold[tr]); d.insert(0, "volume", D.vol[tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.5f")
    d = pd.DataFrame(p_dev, columns=FINDINGS); d.insert(0, "volume", D.vol[dv])
    d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.5f")
    json.dump({"exp": "lin_gate", "chosen": {"wd": wd, "epochs": ep}, **meta, "h5": a.h5,
               "grid_oof_best": float(best["oof_macro_auroc"]), "dev_macro_auroc": macro(D.Y[dv], p_dev),
               "organ_rule_matches_baseline": D.organ_rule_matches_baseline, "sec": round(time.time() - t0),
               "note": "radar_probe.py organ_gate retrained by U3 (all5mm)"}, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print(f"lin_gate DONE wd={wd} ep={ep} OOF {best['oof_macro_auroc']:.4f} dev {macro(D.Y[dv], p_dev):.4f} {time.time() - t0:.0f}s", flush=True)


def run_nn(a):
    exp, dev = a.exp, a.device
    t0 = time.time()
    D = load_data(a)
    od = os.path.join(a.out, exp); os.makedirs(od, exist_ok=True)
    Wt, Et, Pt, Yt = (torch.from_numpy(x).to(dev) for x in (D.W, D.E, D.Pm, D.Y))
    T = lambda x: torch.from_numpy(x).to(dev)
    feat = Feat3("x", Wt, Et, Pt)
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    grid, ck = GRIDS[exp], CKPTS[exp]
    oof = {(si, ep): np.full((len(tr), NF), np.nan, np.float32) for si in range(len(grid)) for ep in ck}
    for si, cfg in enumerate(grid):
        for k in range(5):
            _, out = train_nn(exp, cfg, feat, Yt, T(tr[fold != k]), max(ck), dev, T(tr[fold == k]), ck)
            for ep, p in out.items():
                oof[(si, ep)][fold == k] = p
        print(f"{exp} setting {si} {cfg} done {time.time() - t0:.0f}s", flush=True)
    G = pd.DataFrame([{"setting": si, **grid[si], "epochs": ep, "oof_macro_auroc": macro(D.Y[tr], p)} for (si, ep), p in oof.items()])
    G.to_csv(os.path.join(od, "hp_grid.csv"), index=False)
    best = G.sort_values("oof_macro_auroc", ascending=False).iloc[0]
    si, ep = int(best["setting"]), int(best["epochs"]); cfg = grid[si]
    print(f"{exp} chosen {cfg} epochs={ep} grid OOF {best['oof_macro_auroc']:.4f}", flush=True)
    p_oof = np.full((len(tr), NF), np.nan, np.float32); folds = {}
    for k in range(5):
        m, _ = train_nn(exp, cfg, feat, Yt, T(tr[fold != k]), ep, dev)
        p_oof[fold == k] = predict(m, feat, T(tr[fold == k]))
        folds[k] = {"state": {n: t.cpu() for n, t in m.state_dict().items()}, "stats": feat.stats()}
    model, _ = train_nn(exp, cfg, feat, Yt, T(tr), ep, dev)
    p_dev = predict(model, feat, T(D.dv))
    p_te = predict(model, feat, T(D.te)) if len(D.te) else np.zeros((0, NF), np.float32)
    meta = {"exp": exp, "model_class": MODELS[exp].__name__, "cfg": cfg, "epochs": ep, "seed": SEED, "findings": FINDINGS,
            "organs_kept": D.kept, "organ_index_in_h5": D.keep.tolist(), "optimizer": "AdamW", "n_train": int(len(tr)),
            "selection": "train 5-fold OOF macro AUROC over settings x epochs", "input": "Feat3 (whole, organ z-scored, presence)"}
    torch.save({"state": {n: t.cpu() for n, t in model.state_dict().items()}, "stats": feat.stats(), "meta": meta},
               os.path.join(od, "model_full.pt"))
    torch.save({"folds": folds, "meta": meta}, os.path.join(od, "model_folds.pt"))
    save_scores(od, D, p_oof, p_dev, p_te)
    meta.update(grid_oof_best=float(best["oof_macro_auroc"]), refit_oof=macro(D.Y[tr], p_oof), sec=round(time.time() - t0))
    json.dump({**meta, "chosen": {**cfg, "epochs": ep}}, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print(f"{exp} DONE refit-fold OOF {meta['refit_oof']:.4f} {meta['sec']}s", flush=True)


XGB_PCA = dict(whole=32, organ=8)


class PCAFeat:
    """whole -> PCA(32), each kept organ -> PCA(8) (fitted on the fitting rows where the organ is present), + presence;
    absent organ -> NaN (XGBoost missing). Fitted inside each fold (no hold-out rows)."""

    def fit(self, W, E, Pm, idx):
        def pca(X, k):
            mu = X.mean(0); _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
            return mu.astype(np.float32), vt[:k].T.astype(np.float32)
        self.w = pca(W[idx], XGB_PCA["whole"])
        self.o = [pca(E[idx][Pm[idx, o] > 0, o], XGB_PCA["organ"]) for o in range(E.shape[1])]
        return self

    def __call__(self, W, E, Pm, idx):
        cols = [(W[idx] - self.w[0]) @ self.w[1]]
        for o, (mu, V) in enumerate(self.o):
            z = (E[idx, o] - mu) @ V
            z[Pm[idx, o] == 0] = np.nan
            cols.append(z)
        cols.append(Pm[idx])
        return np.concatenate(cols, 1).astype(np.float32)


def run_xgb(a):
    import xgboost as xgb
    t0 = time.time()
    D = load_data(a)
    od = os.path.join(a.out, "xgb"); os.makedirs(od, exist_ok=True)
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    Ytr = D.Y[tr]

    def dmat(X, idx, f=None):
        dm = xgb.DMatrix(X, missing=np.nan)
        if f is not None:
            y = D.Y[idx, f]; ok = ~np.isnan(y); npos = (y[ok] == 1).sum(); nneg = ok.sum() - npos
            w = np.where(~ok, 0.0, np.where(y == 1, ok.sum() / (2 * npos), ok.sum() / (2 * nneg)))
            dm.set_label(np.nan_to_num(y)); dm.set_weight(w.astype(np.float32))
        return dm

    oof = {(si, r): np.full((len(tr), NF), np.nan, np.float32) for si in range(len(XGB_GRID)) for r in XGB_ROUNDS}
    boosters, pcas = {}, {}
    for k in range(5):
        itr, iho = tr[fold != k], tr[fold == k]
        pf = PCAFeat().fit(D.W, D.E, D.Pm, itr); pcas[k] = pf
        Xtr, dho = pf(D.W, D.E, D.Pm, itr), dmat(pf(D.W, D.E, D.Pm, iho), iho)
        for f in range(NF):
            dtr = dmat(Xtr, itr, f)
            for si, cfg in enumerate(XGB_GRID):
                b = xgb.train({**XGB_BASE, **cfg}, dtr, max(XGB_ROUNDS))
                boosters[(si, k, f)] = b
                for r in XGB_ROUNDS:
                    oof[(si, r)][fold == k, f] = b.predict(dho, iteration_range=(0, r))
            print(f"xgb fold {k} finding {f} {time.time() - t0:.0f}s", flush=True)
    G = pd.DataFrame([{"setting": si, **XGB_GRID[si], "rounds": r, "oof_macro_auroc": macro(Ytr, p)} for (si, r), p in oof.items()])
    G.to_csv(os.path.join(od, "hp_grid.csv"), index=False)
    best = G.sort_values("oof_macro_auroc", ascending=False).iloc[0]
    si, r = int(best["setting"]), int(best["rounds"]); cfg = {**XGB_BASE, **XGB_GRID[si]}
    p_oof = oof[(si, r)]          # = predictions of the saved fold models (same boosters, first r rounds)
    folds = {k: {"pca": pcas[k].__dict__, "boosters_ubj": {FINDINGS[f]: bytes(boosters[(si, k, f)].save_raw("ubj")) for f in range(NF)}}
             for k in range(5)}
    pf = PCAFeat().fit(D.W, D.E, D.Pm, tr)
    Xtr = pf(D.W, D.E, D.Pm, tr)
    ddv = dmat(pf(D.W, D.E, D.Pm, D.dv), D.dv)
    dte = dmat(pf(D.W, D.E, D.Pm, D.te), D.te) if len(D.te) else None
    full, p_dev, p_te = {}, np.zeros((len(D.dv), NF), np.float32), np.zeros((len(D.te), NF), np.float32)
    for f in range(NF):
        b = xgb.train(cfg, dmat(Xtr, tr, f), r)
        full[FINDINGS[f]] = bytes(b.save_raw("ubj"))
        p_dev[:, f] = b.predict(ddv)
        if dte is not None:
            p_te[:, f] = b.predict(dte)
    meta = {"exp": "xgb", "params": cfg, "rounds": r, "findings": FINDINGS, "organs_kept": D.kept,
            "organ_index_in_h5": D.keep.tolist(), "xgboost": xgb.__version__ + " (CPU; aarch64 wheel has no CUDA)",
            "features": f"PCA(whole)->{XGB_PCA['whole']} ++ per-organ PCA->{XGB_PCA['organ']} (absent organ = NaN) ++ presence[26]; PCA fitted inside each fold",
            "class_balance": "per-row weights n/(2 n_pos), n/(2 n_neg); NaN label -> weight 0",
            "fold_models_note": "fold boosters hold %d rounds; use iteration_range=(0, rounds)" % max(XGB_ROUNDS)}
    pickle.dump({"pca": pf.__dict__, "boosters_ubj": full, "meta": meta}, open(os.path.join(od, "model_full.pkl"), "wb"))
    pickle.dump({"folds": folds, "meta": meta}, open(os.path.join(od, "model_folds.pkl"), "wb"))
    save_scores(od, D, p_oof, p_dev, p_te)
    meta.update(chosen={**XGB_GRID[si], "rounds": r}, refit_oof=macro(Ytr, p_oof), sec=round(time.time() - t0))
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print(f"xgb DONE OOF {meta['refit_oof']:.4f} {meta['sec']}s", flush=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def read_scores(od, kind, vols):
    return pd.read_csv(os.path.join(od, f"{kind}_scores.csv")).set_index("volume").loc[vols, FINDINGS].values.astype(np.float64)


def run_stack(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    t0 = time.time()
    D = load_data(a, with_feats=False)
    md = a.out
    bases = [b for b in STACK_BASES if os.path.exists(os.path.join(md, b, "dev_scores.csv"))]
    vo, vd, vt = D.vol[D.tr], D.vol[D.dv], D.vol[D.te]
    Zo = np.stack([logit(read_scores(os.path.join(md, b), "oof", vo)) for b in bases], 1)   # [N, M, F]
    Zd = np.stack([logit(read_scores(os.path.join(md, b), "dev", vd)) for b in bases], 1)
    Zt = np.zeros((0, len(bases), NF))                                                     # all5mm: no test_locked
    Ytr, fold = D.Y[D.tr], D.fold[D.tr].astype(int)
    feats = lambda Z, f, kind: Z[:, :, f] if kind == "same" else Z.reshape(len(Z), -1)

    def fit_lr(X, y, C):
        ok = ~np.isnan(y)
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[ok], y[ok])

    rows, nested = [], {}
    for si, cfg in enumerate(STACK_GRID):
        P = np.full(Ytr.shape, np.nan); models = {}
        for k in range(5):
            for f in range(NF):
                X = feats(Zo, f, cfg["kind"])
                m = fit_lr(X[fold != k], Ytr[fold != k, f], cfg["C"])
                P[fold == k, f] = m.predict_proba(X[fold == k])[:, 1]
                models[(k, f)] = m
        nested[si] = (P, models)
        rows.append({"setting": si, **cfg, "nested_oof_macro_auroc": macro(Ytr, P)})
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    G = pd.DataFrame(rows)
    od = os.path.join(md, "stack"); os.makedirs(od, exist_ok=True)
    G.to_csv(os.path.join(od, "hp_grid.csv"), index=False)
    si = int(G.sort_values("nested_oof_macro_auroc", ascending=False).iloc[0]["setting"]); cfg = STACK_GRID[si]
    p_oof, fm = nested[si]
    full = {}; p_dev = np.zeros((len(vd), NF)); p_te = np.zeros((len(vt), NF))
    for f in range(NF):
        m = fit_lr(feats(Zo, f, cfg["kind"]), Ytr[:, f], cfg["C"]); full[FINDINGS[f]] = m
        p_dev[:, f] = m.predict_proba(feats(Zd, f, cfg["kind"]))[:, 1]
        p_te[:, f] = m.predict_proba(feats(Zt, f, cfg["kind"]))[:, 1] if len(Zt) else p_te[:, f]
    meta = {"exp": "stack", "bases": bases, "cfg": cfg, "chosen": cfg, "findings": FINDINGS,
            "input": "logit of each base model's scores; 'same' = the M base scores of that finding, 'all' = all M x 18 scores",
            "nested": "fold-k stacker fitted on the OOF rows of the other 4 folds; dev/test_locked use the stacker fitted on all train OOF",
            "caveat": "base-model settings were chosen on the full-train OOF (mild optimism of the nested OOF)"}
    pickle.dump({"models": full, "meta": meta}, open(os.path.join(od, "model_full.pkl"), "wb"))
    pickle.dump({"folds": {k: {FINDINGS[f]: fm[(k, f)] for f in range(NF)} for k in range(5)}, "meta": meta},
                open(os.path.join(od, "model_folds.pkl"), "wb"))
    save_scores(od, D, p_oof, p_dev, p_te)
    meta.update(refit_oof=macro(Ytr, p_oof), sec=round(time.time() - t0))
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print("stack DONE", cfg, f"{meta['refit_oof']:.4f}", flush=True)


def main():
    E = os.environ.get
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lingate", "nn", "xgb", "stack"])
    ap.add_argument("--exp", choices=list(GRIDS))
    ap.add_argument("--h5", default=E("U3_H5", os.path.join(ROOT, "data", "ctrate_radar.h5")))
    ap.add_argument("--split", default=E("U3_SPLIT"), required=E("U3_SPLIT") is None)
    ap.add_argument("--labels", default=E("U3_LABELS"), required=E("U3_LABELS") is None)
    ap.add_argument("--ref-organs", default=E("U3_REF_ORGANS"))
    ap.add_argument("--organs", choices=["rule", "ref"], default=E("U3_ORGANS", "rule"))
    ap.add_argument("--out", default=E("U3_OUT"), required=E("U3_OUT") is None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    print("args", vars(a), "torch", torch.__version__, flush=True)
    {"lingate": run_lingate, "nn": run_nn, "xgb": run_xgb, "stack": run_stack}[a.cmd](a)


if __name__ == "__main__":
    main()
