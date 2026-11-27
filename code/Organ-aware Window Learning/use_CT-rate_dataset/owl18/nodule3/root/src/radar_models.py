#!/usr/bin/env python3
"""Step 2: stronger 18-class classifiers on the existing RADAR embeddings of CT-RATE (vs the organ_gate linear baseline).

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

ROOT = os.environ.get("N3_ROOT") or os.path.expanduser("~/Desktop/Tony/VLM/ctrate_owl18")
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
def load_data(root, with_feats=True):
    d = os.path.join(root, "data")
    spl = pd.read_csv(os.path.join(d, "split.csv"))
    td = spl[spl["split"].isin(["train", "dev"])].reset_index(drop=True)          # same order as the baseline
    te = spl.iloc[:0].copy()   # nodule3: test_locked rows are NOT loaded at all (no features, no inference)
    lp = os.path.join(d, "labels_disease18.csv")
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
        with h5py.File(os.path.join(d, "ctrate_radar.h5"), "r") as h:
            vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
            pos = pd.Series(np.arange(len(vn)), index=vn).loc[rows["volume"]].values
            organs = [str(o) for o in h.attrs["organs"]]
            o = np.argsort(pos); sp = pos[o]          # nodule3: read only these rows (sorted), never the others
            D.W = np.empty((len(pos), h["whole_emb"].shape[1]), np.float32); D.W[o] = h["whole_emb"][sp]
            Pm = np.empty((len(pos), h["organ_present"].shape[1]), bool); Pm[o] = h["organ_present"][sp]
            keep = np.where(Pm[D.tr].mean(0) >= 0.5)[0]
            D.E = np.empty((len(pos), len(keep), h["organ_emb"].shape[2]), np.float32)
            for i in range(0, len(sp), 2048):
                D.E[o[i:i + 2048]] = h["organ_emb"][sp[i:i + 2048]][:, keep]
        base = torch.load(os.path.join(d, "baseline_organ_gate", "model_full.pt"), weights_only=False, map_location="cpu")
        assert keep.tolist() == base["meta"]["organ_index_in_h5"], "kept organs differ from the baseline"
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
    if len(idx) == 0:          # nodule3: no test_locked rows
        return np.zeros((0, NF), np.float32)
    return torch.cat([torch.sigmoid(model(feat(idx[i:i + 2048]))) for i in range(0, len(idx), 2048)]).cpu().numpy()


def macro(Y, P):
    return float(np.mean([auroc(Y[:, f], P[:, f]) for f in range(NF)]))


def save_scores(od, D, p_oof, p_dev, p_te):
    d = pd.DataFrame(p_oof, columns=FINDINGS); d.insert(0, "fold", D.fold[D.tr].astype(int)); d.insert(0, "volume", D.vol[D.tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(p_dev, columns=FINDINGS); d.insert(0, "volume", D.vol[D.dv])
    d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(p_te, columns=FINDINGS); d.insert(0, "volume", D.vol[D.te])
    d.to_csv(os.path.join(od, "test_locked_scores.csv"), index=False, float_format="%.6f")   # inference only, NOT evaluated


# ----------------------------------------------------------------------------------------------------------- runners
def run_baseline(a):
    D = load_data(a.root)
    od = os.path.join(a.root, "radar_models", "lin_gate"); os.makedirs(od, exist_ok=True)
    src = os.path.join(a.root, "data", "baseline_organ_gate")
    for f in ("oof_scores.csv", "dev_scores.csv", "hp_grid.csv", "model_full.pt", "model_folds.pt", "report.md"):
        shutil.copy(os.path.join(src, f), od)
    m = torch.load(os.path.join(src, "model_full.pt"), weights_only=False, map_location="cpu")
    dev = a.device
    feat = Feat("organ_gate", *(torch.from_numpy(x).to(dev) for x in (D.W, D.E, D.Pm)))
    for k, v in m["stats"].items():
        setattr(feat, k, v.to(dev))
    model = Gate(D.E.shape[1], D.E.shape[2], NF).to(dev); model.load_state_dict(m["state"])
    model.eval()
    with torch.no_grad():
        idx = torch.from_numpy(D.te).to(dev)
        p_te = torch.cat([torch.sigmoid(model(feat(idx[i:i + 4096]))) for i in range(0, len(idx), 4096)]).cpu().numpy()
        # sanity: re-scoring dev with the loaded model must reproduce the baseline's dev_scores.csv
        idx = torch.from_numpy(D.dv).to(dev)
        p_dv = torch.cat([torch.sigmoid(model(feat(idx[i:i + 4096]))) for i in range(0, len(idx), 4096)]).cpu().numpy()
    ref = pd.read_csv(os.path.join(src, "dev_scores.csv")).set_index("volume").loc[D.vol[D.dv], FINDINGS].values
    print("baseline dev re-score max abs diff", np.abs(p_dv - ref).max(), flush=True)
    d = pd.DataFrame(p_te, columns=FINDINGS); d.insert(0, "volume", D.vol[D.te])
    d.to_csv(os.path.join(od, "test_locked_scores.csv"), index=False, float_format="%.6f")
    json.dump({"exp": "lin_gate", "chosen": {"wd": m["meta"]["wd"], "epochs": m["meta"]["epochs"]},
               "note": "baseline 0 (radar_probe.py organ_gate); OOF / dev copied, test_locked = inference of model_full.pt"},
              open(os.path.join(od, "meta.json"), "w"), indent=1)


def run_nn(a):
    exp, dev = a.exp, a.device
    t0 = time.time()
    D = load_data(a.root)
    od = os.path.join(a.root, "radar_models", exp); os.makedirs(od, exist_ok=True)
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
    p_dev, p_te = predict(model, feat, T(D.dv)), predict(model, feat, T(D.te))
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
    D = load_data(a.root)
    od = os.path.join(a.root, "radar_models", "xgb"); os.makedirs(od, exist_ok=True)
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
    ddv = dmat(pf(D.W, D.E, D.Pm, D.dv), D.dv)   # nodule3: no test_locked rows
    full, p_dev, p_te = {}, np.zeros((len(D.dv), NF), np.float32), np.zeros((len(D.te), NF), np.float32)
    for f in range(NF):
        b = xgb.train(cfg, dmat(Xtr, tr, f), r)
        full[FINDINGS[f]] = bytes(b.save_raw("ubj"))
        p_dev[:, f] = b.predict(ddv)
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
    D = load_data(a.root, with_feats=False)
    md = os.path.join(a.root, "radar_models")
    bases = [b for b in STACK_BASES if os.path.exists(os.path.join(md, b, "test_locked_scores.csv"))]
    vo, vd, vt = D.vol[D.tr], D.vol[D.dv], D.vol[D.te]
    Zo = np.stack([logit(read_scores(os.path.join(md, b), "oof", vo)) for b in bases], 1)   # [N, M, F]
    Zd = np.stack([logit(read_scores(os.path.join(md, b), "dev", vd)) for b in bases], 1)
    Zt = np.stack([logit(read_scores(os.path.join(md, b), "test_locked", vt)) for b in bases], 1)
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
        p_te[:, f] = m.predict_proba(feats(Zt, f, cfg["kind"]))[:, 1]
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


# ----------------------------------------------------------------------------------------------------------- report
def boot_weights(pid, n_boot, seed, dev):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(pid, return_inverse=True)
    ng = inv.max() + 1
    cnt = np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng) for _ in range(n_boot)])
    return torch.from_numpy(cnt[:, inv].astype(np.float32)).to(dev)


def wauc_boot(y, p, Wb):
    """AUROC under each bootstrap's row weights (= patient resampling counts); ties count 1/2. returns [B]."""
    dev = Wb.device
    o = np.argsort(p, kind="mergesort")
    ps = torch.from_numpy(p[o].astype(np.float64)).to(dev); ys = torch.from_numpy(y[o].astype(np.float64)).to(dev)
    W = Wb[:, torch.from_numpy(o).to(dev)].double()
    _, inv = torch.unique_consecutive(ps, return_inverse=True)
    negw, posw = W * (1 - ys), W * ys
    gneg = torch.zeros(W.shape[0], int(inv.max()) + 1, device=dev, dtype=torch.float64).index_add_(1, inv, negw)
    below = (gneg.cumsum(1) - gneg)[:, inv] + 0.5 * gneg[:, inv]
    return ((posw * below).sum(1) / (posw.sum(1) * negw.sum(1))).cpu().numpy()


def boot_all(Y, P, Wb):
    out = np.full((Wb.shape[0], NF), np.nan)
    for f in range(NF):
        ok = ~np.isnan(Y[:, f])
        out[:, f] = wauc_boot(Y[ok, f], P[ok, f], Wb[:, torch.from_numpy(np.where(ok)[0]).to(Wb.device)])
    return out


def ece(y, p, nb=10):
    ok = ~np.isnan(y); y, p = y[ok], p[ok]
    b = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any()))


def fm(x, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s.replace("0.", ".", 1)


def run_report(a):
    from sklearn.linear_model import LogisticRegression
    dev = a.device
    D = load_data(a.root, with_feats=False)
    md = os.path.join(a.root, "radar_models")
    exps = [e for e in EXPS if os.path.exists(os.path.join(md, e, "dev_scores.csv"))]
    Yo, Yd = D.Y[D.tr], D.Y[D.dv]
    Yoo, Yod = D.Yoff[D.tr], D.Yoff[D.dv]
    ao, ad = D.age[D.tr], D.age[D.dv]
    P = {e: (read_scores(os.path.join(md, e), "oof", D.vol[D.tr]), read_scores(os.path.join(md, e), "dev", D.vol[D.dv])) for e in exps}
    meta = {e: json.load(open(os.path.join(md, e, "meta.json"))) for e in exps}
    Wo, Wd = boot_weights(D.pid[D.tr], N_BOOT, 0, dev), boot_weights(D.pid[D.dv], N_BOOT, 1, dev)
    B = {e: (boot_all(Yo, P[e][0], Wo), boot_all(Yd, P[e][1], Wd)) for e in exps}
    del Wo, Wd
    pt = {e: (np.array([auroc(Yo[:, f], P[e][0][:, f]) for f in range(NF)]),
              np.array([auroc(Yd[:, f], P[e][1][:, f]) for f in range(NF)])) for e in exps}
    pct = lambda x: np.nanpercentile(x, [2.5, 97.5], axis=0)
    res = {}
    for e in exps:
        R = []
        for f, name in enumerate(FINDINGS):
            r = {"finding": name, "zh": ZH[name], "n_pos_train": int(np.nansum(Yo[:, f])), "n_pos_dev": int(np.nansum(Yd[:, f]))}
            for s, (Y, p, age, Yoff) in {"oof": (Yo, P[e][0], ao, Yoo), "dev": (Yd, P[e][1], ad, Yod)}.items():
                bi = B[e][0 if s == "oof" else 1]; bb = B["lin_gate"][0 if s == "oof" else 1]
                lo, hi = pct(bi[:, f]); dlo, dhi = pct(bi[:, f] - bb[:, f])
                neg = (Y[:, f] == 0) & ~np.isnan(age)
                r.update({f"{s}_auroc": pt[e][0 if s == "oof" else 1][f], f"{s}_lo": lo, f"{s}_hi": hi,
                          f"{s}_delta": pt[e][0 if s == "oof" else 1][f] - pt["lin_gate"][0 if s == "oof" else 1][f],
                          f"{s}_delta_lo": dlo, f"{s}_delta_hi": dhi, f"{s}_sig": bool(dlo > 0 or dhi < 0),
                          f"{s}_age_matched": matched_auc(Y[:, f], p[:, f], age),
                          f"{s}_spearman_age_neg": spearmanr(p[neg, f], age[neg])[0],
                          f"{s}_auroc_official": auroc(Yoff[:, f], p[:, f])})
            R.append(r)
        R = pd.DataFrame(R)
        mac = {}
        for s, i in (("oof", 0), ("dev", 1)):
            mb, mbb = B[e][i].mean(1), B["lin_gate"][i].mean(1)
            mac[s] = dict(auroc=R[f"{s}_auroc"].mean(), ci=pct(mb), delta=R[f"{s}_auroc"].mean() - pt["lin_gate"][i].mean(),
                          dci=pct(mb - mbb), age_matched=R[f"{s}_age_matched"].mean(), official=R[f"{s}_auroc_official"].mean())
        res[e] = (R, mac)
        R.to_csv(os.path.join(md, e, "results.csv"), index=False)

    def sig(r, s):
        return "＊" if r[f"{s}_sig"] else ""

    # ---- per-experiment report
    for e in exps:
        R, mac = res[e]
        L = [f"# {NAME[e]}（`{e}`）— CT-RATE 18 類，RADAR embedding\n",
             f"選定設定（只依 train 5-fold OOF macro AUROC）：`{json.dumps(meta[e].get('chosen'), ensure_ascii=False)}`。"
             f"dev 由全 train 重訓模型評一次；test_locked 只做推論、未評估。CI＝依病人 bootstrap {N_BOOT} 次；"
             "Δ＝相對線性 organ_gate 基準，配對 bootstrap 95% CI，＊＝CI 不含 0。\n",
             "| 疾病 | train 陽性 | dev 陽性 | OOF AUROC [95% CI] | OOF Δ [95% CI] | dev AUROC [95% CI] | dev Δ [95% CI] | OOF 年齡配對 | dev 年齡配對 | dev（官方標籤） |",
             "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in R.iterrows():
            L.append(f"| {r.zh} | {r.n_pos_train} | {r.n_pos_dev} | {fm(r.oof_auroc)} [{fm(r.oof_lo)}, {fm(r.oof_hi)}] | "
                     f"{fm(r.oof_delta, 1)} [{fm(r.oof_delta_lo, 1)}, {fm(r.oof_delta_hi, 1)}]{sig(r, 'oof')} | "
                     f"{fm(r.dev_auroc)} [{fm(r.dev_lo)}, {fm(r.dev_hi)}] | {fm(r.dev_delta, 1)} [{fm(r.dev_delta_lo, 1)}, {fm(r.dev_delta_hi, 1)}]{sig(r, 'dev')} | "
                     f"{fm(r.oof_age_matched)} | {fm(r.dev_age_matched)} | {fm(r.dev_auroc_official)} |")
        o, d = mac["oof"], mac["dev"]
        L.append(f"| **macro** | | | **{fm(o['auroc'])}** [{fm(o['ci'][0])}, {fm(o['ci'][1])}] | {fm(o['delta'], 1)} [{fm(o['dci'][0], 1)}, {fm(o['dci'][1], 1)}] | "
                 f"**{fm(d['auroc'])}** [{fm(d['ci'][0])}, {fm(d['ci'][1])}] | {fm(d['delta'], 1)} [{fm(d['dci'][0], 1)}, {fm(d['dci'][1], 1)}] | "
                 f"{fm(o['age_matched'])} | {fm(d['age_matched'])} | {fm(d['official'])} |")
        g = pd.read_csv(os.path.join(md, e, "hp_grid.csv"))
        L += ["\n## 試過的全部設定（OOF macro AUROC）\n", g.to_markdown(index=False, floatfmt=".4f")]
        open(os.path.join(md, e, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    # ---- best + Platt calibration (fitted on train OOF only)
    best = max([e for e in exps if e != "lin_gate"], key=lambda e: res[e][1]["oof"]["auroc"])
    cd = os.path.join(md, "calibrated"); os.makedirs(cd, exist_ok=True)
    po = read_scores(os.path.join(md, best), "oof", D.vol[D.tr]); pdv = read_scores(os.path.join(md, best), "dev", D.vol[D.dv])
    pte = read_scores(os.path.join(md, best), "test_locked", D.vol[D.te])
    co, cdv, cte, platt, cal = np.zeros_like(po), np.zeros_like(pdv), np.zeros_like(pte), {}, []
    for f, name in enumerate(FINDINGS):
        ok = ~np.isnan(Yo[:, f])
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(po[ok, f])[:, None], Yo[ok, f])
        platt[name] = {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
        for src, dst in ((po, co), (pdv, cdv), (pte, cte)):
            dst[:, f] = lr.predict_proba(logit(src[:, f])[:, None])[:, 1]
        okd = ~np.isnan(Yd[:, f])
        cal.append({"zh": ZH[name], "prev_train": float(np.nanmean(Yo[:, f])), "prev_dev": float(np.nanmean(Yd[:, f])),
                    "mean_prob_dev": float(cdv[okd, f].mean()),
                    "brier_raw": float(((pdv[okd, f] - Yd[okd, f]) ** 2).mean()), "brier_platt": float(((cdv[okd, f] - Yd[okd, f]) ** 2).mean()),
                    "ece_raw": ece(Yd[:, f], pdv[:, f]), "ece_platt": ece(Yd[:, f], cdv[:, f])})
    for arr, vols, fn, extra in ((co, D.vol[D.tr], "scores_train_oof_prob.csv", D.fold[D.tr].astype(int)),
                                 (cdv, D.vol[D.dv], "scores_dev_prob.csv", None), (cte, D.vol[D.te], "scores_test_locked_prob.csv", None)):
        d = pd.DataFrame(arr, columns=FINDINGS)
        if extra is not None:
            d.insert(0, "fold", extra)
        d.insert(0, "volume", vols)
        d.to_csv(os.path.join(cd, fn), index=False, float_format="%.5f")
    json.dump({"model": best, "model_dir": os.path.join(md, best), "platt": platt,
               "fit": "per finding, p = sigmoid(a * logit(raw) + b), fitted on train OOF scores vs v6 labels (NaN masked) only",
               "scores_train_oof_prob": "OOF raw scores calibrated with the in-sample Platt fit (2 parameters per finding)",
               "scores_dev_prob": "full-train model on dev, calibrated",
               "scores_test_locked_prob": "full-train model on test_locked, calibrated; INFERENCE ONLY - labels never read, NOT EVALUATED"},
              open(os.path.join(cd, "calibration_meta.json"), "w"), indent=1)
    C = pd.DataFrame(cal)

    # ---- summary
    L = ["# RADAR embedding 上更強的分類器（CT-RATE 18 類）\n",
         "協定同 0 號基準：只依 train 5-fold OOF 選模型與超參數；dev 由全 train 重訓模型評一次；test_locked 只推論未評估。"
         f"CI＝依病人 bootstrap {N_BOOT} 次；Δ＝相對線性 organ_gate 基準的配對 bootstrap 差值，＊＝95% CI 不含 0（未做多重比較校正）。"
         "堆疊的 OOF 為巢狀（fold-k 堆疊器只用其他 4 fold 的 OOF 擬合）。\n",
         "## 各實驗 macro AUROC\n",
         "| 實驗 | 選定設定 | OOF macro [95% CI] | OOF Δ [95% CI] | dev macro [95% CI] | dev Δ [95% CI] | OOF 年齡配對 | dev 年齡配對 | dev（官方標籤） | 秒 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for e in exps:
        o, d = res[e][1]["oof"], res[e][1]["dev"]
        so = "＊" if e != "lin_gate" and (o["dci"][0] > 0 or o["dci"][1] < 0) else ""
        sd = "＊" if e != "lin_gate" and (d["dci"][0] > 0 or d["dci"][1] < 0) else ""
        L.append(f"| {NAME[e]} | `{json.dumps(meta[e].get('chosen'), ensure_ascii=False)}` | {fm(o['auroc'])} [{fm(o['ci'][0])}, {fm(o['ci'][1])}] | "
                 f"{fm(o['delta'], 1)} [{fm(o['dci'][0], 1)}, {fm(o['dci'][1], 1)}]{so} | {fm(d['auroc'])} [{fm(d['ci'][0])}, {fm(d['ci'][1])}] | "
                 f"{fm(d['delta'], 1)} [{fm(d['dci'][0], 1)}, {fm(d['dci'][1], 1)}]{sd} | {fm(o['age_matched'])} | {fm(d['age_matched'])} | "
                 f"{fm(d['official'])} | {meta[e].get('sec', '–')} |")
    for s, title in (("oof", "train 5-fold OOF"), ("dev", "dev")):
        L += [f"\n## 逐類 AUROC：{title}（括號內為相對基準的 Δ，＊＝配對 bootstrap 顯著）\n",
              "| 疾病 | " + " | ".join(NAME[e] for e in exps) + " |", "|---" * (len(exps) + 1) + "|"]
        for f in range(NF):
            cells = []
            for e in exps:
                r = res[e][0].iloc[f]
                cells.append(fm(r[f"{s}_auroc"]) if e == "lin_gate" else f"{fm(r[f'{s}_auroc'])} ({fm(r[f'{s}_delta'], 1)}{sig(r, s)})")
            L.append(f"| {ZH[FINDINGS[f]]} | " + " | ".join(cells) + " |")
        n_up = {e: int(((res[e][0][f"{s}_delta_lo"] > 0)).sum()) for e in exps if e != "lin_gate"}
        n_dn = {e: int(((res[e][0][f"{s}_delta_hi"] < 0)).sum()) for e in exps if e != "lin_gate"}
        L.append("| 顯著變好／變差類數 | – | " + " | ".join(f"{n_up[e]}／{n_dn[e]}" for e in exps if e != "lin_gate") + " |")

    # ---- age shortcut
    L += ["\n## 年齡捷徑檢查（比照 Merlin age_shortcut.py）\n",
          f"只用年齡＝把年齡當分數的 AUROC（>.5＝陽性偏老）；年齡配對＝每個陽性只和 ±2 歲內的陰性比；Spearman＝陰性例中分數與年齡的相關。最佳實驗＝`{best}`。\n",
          "| 疾病 | 只用年齡 OOF | 只用年齡 dev | 基準 dev | 基準 dev 年齡配對 | 最佳 dev | 最佳 dev 年齡配對 | 最佳 OOF 年齡配對 | 基準 Spearman(陰性, dev) | 最佳 Spearman(陰性, dev) | 最佳 Spearman(陰性, OOF) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    Rb, Rx = res["lin_gate"][0], res[best][0]
    age_rows = []
    for f in range(NF):
        aoo = auroc(np.where(np.isnan(ao), np.nan, Yo[:, f]), np.nan_to_num(ao))
        aod = auroc(np.where(np.isnan(ad), np.nan, Yd[:, f]), np.nan_to_num(ad))
        b, x = Rb.iloc[f], Rx.iloc[f]
        age_rows.append({"finding": FINDINGS[f], "zh": ZH[FINDINGS[f]], "age_only_oof": aoo, "age_only_dev": aod,
                         "base_dev": b.dev_auroc, "base_dev_matched": b.dev_age_matched, "best_dev": x.dev_auroc,
                         "best_dev_matched": x.dev_age_matched, "best_oof_matched": x.oof_age_matched,
                         "base_rho_dev": b.dev_spearman_age_neg, "best_rho_dev": x.dev_spearman_age_neg, "best_rho_oof": x.oof_spearman_age_neg})
        L.append(f"| {ZH[FINDINGS[f]]} | {fm(aoo)} | {fm(aod)} | {fm(b.dev_auroc)} | {fm(b.dev_age_matched)} | {fm(x.dev_auroc)} | "
                 f"{fm(x.dev_age_matched)} | {fm(x.oof_age_matched)} | {fm(b.dev_spearman_age_neg, 1)} | {fm(x.dev_spearman_age_neg, 1)} | {fm(x.oof_spearman_age_neg, 1)} |")
    pd.DataFrame(age_rows).to_csv(os.path.join(md, "age_shortcut.csv"), index=False)

    # ---- calibration
    L += [f"\n## Platt 校正（`{best}`；只在 train OOF 上擬合；以下為 dev）\n",
          "| 疾病 | train 盛行率 | dev 盛行率 | dev 平均校正機率 | Brier 原始 | Brier 校正後 | ECE 原始 | ECE 校正後 |", "|---|---|---|---|---|---|---|---|"]
    for _, c in C.iterrows():
        L.append(f"| {c.zh} | {fm(c.prev_train)} | {fm(c.prev_dev)} | {fm(c.mean_prob_dev)} | {fm(c.brier_raw)} | {fm(c.brier_platt)} | {fm(c.ece_raw)} | {fm(c.ece_platt)} |")
    L.append(f"| **平均** | | | | {fm(C.brier_raw.mean())} | {fm(C.brier_platt.mean())} | {fm(C.ece_raw.mean())} | {fm(C.ece_platt.mean())} |")
    L.append(f"\n校正分數：`{cd}/scores_train_oof_prob.csv`、`scores_dev_prob.csv`、`scores_test_locked_prob.csv`（test_locked 只推論，**未評估**）；參數 `calibration_meta.json`。")

    # ---- all settings
    L.append("\n## 試過的全部設定\n")
    for e in exps:
        g = pd.read_csv(os.path.join(md, e, "hp_grid.csv"))
        L += [f"\n### {NAME[e]}（{len(g)} 列）\n", g.to_markdown(index=False, floatfmt=".4f")]
    open(os.path.join(md, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:60]), flush=True)
    print("best", best, "REPORT DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baseline", "nn", "xgb", "stack", "report"])
    ap.add_argument("--exp", choices=list(GRIDS))
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"baseline": run_baseline, "nn": run_nn, "xgb": run_xgb, "stack": run_stack, "report": run_report}[a.cmd](a)


if __name__ == "__main__":
    main()
