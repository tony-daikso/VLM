#!/usr/bin/env python3
"""F level: age-bypass debiasing of the OWL E2 probe (concat of 4 windows, unit z-score; lr 1e-4, wd 1e-3 = the v6-OOF
choice of E2__mean/max__stdunit). One run = (method config, agg). For every fold (5) and the full-train refit the model
is trained to 60 epochs; at each checkpoint the fold model scores its held-out fold (OOF) and the full model scores dev.
dev scores are written to dev_sealed.npz and are NOT read by any selection code (only by ad_final.py after selection).
Weights of every fold / full model at every checkpoint are saved (states.pt).

methods: base | add (f + g, g joint or frozen) | rubi (f * sigmoid(g) + BCE(g)) | grl (adversary on f logits) | resid
usage: ad_feat.py --method add --g mlp --frozen 0 --agg mean
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ad_common as C

OPm, RM = C.OPm, C.RM
LR, WD, BS = 1e-4, 1e-3, 256
CK = [8, 12, 20, 30, 40, 50, 60]
SMOKE = bool(os.environ.get("AD_SMOKE"))
if SMOKE:
    CK = [1, 2]
SEED = 0


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class GNet(nn.Module):
    def __init__(self, kind, din):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 32), nn.Tanh(), nn.Linear(32, C.NF)) if kind == "mlp" else nn.Linear(din, C.NF)
        last = self.net[-1] if kind == "mlp" else self.net
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)

    def forward(self, a):
        return self.net(a)


class Adv(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * C.NF, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, logit, y, m):
        return self.net(torch.cat([logit, y, m], 1)).squeeze(1)


class LowMemFeat(OPm.Feat):
    """OPm.Feat (unit z-score) with the statistics accumulated in chunks of 256 rows instead of 2048 (same maths, lower
    GPU peak: the A6000 budget for this job is 8 GB over all processes)."""

    @torch.no_grad()
    def fit(self, idx):
        U, W, Dd = self.E.shape[1:]
        s = torch.zeros((U, W, Dd), dtype=torch.float64, device=self.E.device); ss = torch.zeros_like(s)
        n = torch.zeros(U, dtype=torch.float64, device=self.E.device)
        for i in range(0, len(idx), 256):
            c = idx[i:i + 256]
            e, p = self.E[c].double(), self.P[c].double()
            s += (e * p[..., None, None]).sum(0); ss += (e ** 2 * p[..., None, None]).sum(0); n += p.sum(0)
        nn_ = n.clamp(min=1).view(-1, 1, 1)
        mu = s / nn_
        var = (ss / nn_ - mu ** 2) * (nn_ / (nn_ - 1).clamp(min=1))
        self.mu, self.sd = mu.float(), var.clamp(min=0).sqrt().float().clamp(min=1e-6)
        torch.cuda.empty_cache()
        return self


class ResidFeat(OPm.Feat):
    """unit z-score of the residual of every feature dim after least squares on the age spline basis (per unit, present
    rows of the fitting set only)."""

    def __init__(self, E, P, B):
        super().__init__(E, P, "unit")
        self.B = B                                   # [N, k] float (device), refreshed per fold

    @torch.no_grad()
    def fit(self, idx):
        N, U, W, Dd = self.E.shape
        k = self.B.shape[1]
        XtX = torch.zeros(U, k, k, dtype=torch.float64, device=self.E.device)
        XtE = torch.zeros(U, k, W * Dd, dtype=torch.float64, device=self.E.device)
        for i in range(0, len(idx), 256):
            c = idx[i:i + 256]
            e = self.E[c].double().reshape(len(c), U, W * Dd); p = self.P[c].double(); b = self.B[c].double()
            XtX += torch.einsum("nu,nk,nl->ukl", p, b, b)
            XtE += torch.einsum("nu,nk,nud->ukd", p, b, e)
        self.beta = torch.linalg.solve(XtX + 1e-6 * torch.eye(k, dtype=torch.float64, device=self.E.device), XtE).float()
        s = torch.zeros(U, W * Dd, dtype=torch.float64, device=self.E.device); ss = torch.zeros_like(s)
        n = torch.zeros(U, dtype=torch.float64, device=self.E.device)
        for i in range(0, len(idx), 256):
            c = idx[i:i + 256]
            e = self.resid(c).double(); p = self.P[c].double()
            s += (e * p[..., None]).sum(0); ss += (e ** 2 * p[..., None]).sum(0); n += p.sum(0)
        nn_ = n.clamp(min=1)[:, None]
        mu = s / nn_
        var = (ss / nn_ - mu ** 2) * (nn_ / (nn_ - 1).clamp(min=1))
        self.mu = mu.float().reshape(U, W, Dd); self.sd = var.clamp(min=0).sqrt().float().clamp(min=1e-6).reshape(U, W, Dd)
        torch.cuda.empty_cache()
        return self

    def resid(self, idx):
        N, U, W, Dd = self.E.shape
        e = self.E[idx].float().reshape(len(idx), U, W * Dd)
        return e - torch.einsum("nk,ukd->nud", self.B[idx], self.beta)

    def stats(self):
        return {"mu": self.mu.cpu(), "sd": self.sd.cpu(), "beta": self.beta.cpu(), "std": "unit_resid"}

    def __call__(self, idx):
        N, U, W, Dd = self.E.shape
        p = self.P[idx]
        e = (self.resid(idx).reshape(len(idx), U, W, Dd) - self.mu) / self.sd * (p[..., None, None] > 0)
        return e, p


def wbce(logit, y, m, wpos, wneg):
    w = torch.where(y == 1, wpos, wneg) * m
    return (F.binary_cross_entropy_with_logits(logit, y.nan_to_num(0), reduction="none") * w).sum() / m.sum().clamp(min=1)


def pretrain_g(g, A, Y, idx, dev, steps=600):
    valid, wpos, wneg = RM.balanced_w(Y[idx])
    opt = torch.optim.Adam(g.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = wbce(g(A[idx]), Y[idx], valid.float(), wpos, wneg)
        opt.zero_grad(); loss.backward(); opt.step()
    for p in g.parameters():
        p.requires_grad_(False)
    return float(loss)


def train(a, spec, fs, feat, Yg, A, agez, fit_idx, dev, score_sets):
    """returns {ep: {set: {'f': probs, 'fg': probs}}}, {ep: state dicts}."""
    torch.manual_seed(SEED); np.random.seed(SEED)
    feat.fit(fit_idx)
    U, W, Dd = feat.E.shape[1:]
    f = OPm.Probe(spec["mode"], U, W, Dd, fs[0], spec.get("win_idx"), spec.get("preset_idx"), seed=SEED, finding_sites=fs[1]).to(dev)
    groups = [{"params": list(f.parameters()), "lr": LR, "weight_decay": WD}]
    g = adv = None
    if a.method in ("add", "rubi"):
        g = GNet(a.g, A.shape[1]).to(dev)
        if a.frozen:
            pretrain_g(g, A, Yg, fit_idx, dev)
        else:
            groups.append({"params": list(g.parameters()), "lr": 1e-3, "weight_decay": 0.0})
    if a.method == "grl":
        adv = Adv().to(dev)
        groups.append({"params": list(adv.parameters()), "lr": 1e-3, "weight_decay": 0.0})
    opt = torch.optim.Adam(groups)
    Yt = Yg[fit_idx]
    valid, wpos, wneg = RM.balanced_w(Yt)
    validf = valid.float()
    n = len(fit_idx)
    gen = torch.Generator(device=dev).manual_seed(SEED)
    out, states = {}, {}
    for ep in range(1, max(CK) + 1):
        f.train()
        perm = torch.randperm(n, device=dev, generator=gen)
        for i in range(0, n, BS):
            j = perm[i:i + BS]
            rows = fit_idx[j]
            y, m = Yt[j], validf[j]
            lo = f(*feat(rows))
            if a.method == "add":
                loss = wbce(lo + g(A[rows]), y, m, wpos, wneg)
            elif a.method == "rubi":
                gl = g(A[rows])
                loss = wbce(lo * torch.sigmoid(gl), y, m, wpos, wneg) + wbce(gl, y, m, wpos, wneg)
            elif a.method == "grl":
                pa = adv(GRL.apply(lo, a.lam), y.nan_to_num(0), m)
                loss = wbce(lo, y, m, wpos, wneg) + F.mse_loss(pa, agez[rows])
            else:
                loss = wbce(lo, y, m, wpos, wneg)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep in CK:
            f.eval()
            res = {}
            with torch.no_grad():
                for sname, sidx in score_sets.items():
                    lf, lg = [], []
                    for i in range(0, len(sidx), 512):
                        r = sidx[i:i + 512]
                        x = f(*feat(r)); lf.append(x)
                        if g is not None:
                            lg.append(g(A[r]))
                    lf = torch.cat(lf)
                    d = {"f": torch.sigmoid(lf).cpu().numpy()}
                    if g is not None and a.method == "add":
                        d["fg"] = torch.sigmoid(lf + torch.cat(lg)).cpu().numpy()
                    res[sname] = d
            out[ep] = res
            st = {"f": {k: v.detach().cpu().clone() for k, v in f.state_dict().items()}}
            if g is not None:
                st["g"] = {k: v.detach().cpu().clone() for k, v in g.state_dict().items()}
            if adv is not None:
                st["adv"] = {k: v.detach().cpu().clone() for k, v in adv.state_dict().items()}
            states[ep] = st
            f.train()
    return out, states, feat.stats()


def run_name(a):
    if a.method == "add":
        s = f"add_{'frozen' if a.frozen else 'joint'}_{a.g}"
    elif a.method == "rubi":
        s = f"rubi_{a.g}"
    elif a.method == "grl":
        s = f"grl_lam{a.lam:g}"
    else:
        s = a.method
    return f"F_{s}__{a.agg}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["base", "add", "rubi", "grl", "resid"])
    ap.add_argument("--g", default="mlp", choices=["mlp", "spline"])
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--agg", default="mean", choices=["mean", "max"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--folds", default="")
    a = ap.parse_args()
    name = run_name(a)
    od = os.path.join(C.AD, "feat_runs_smoke" if SMOKE else "feat_runs", name); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "meta.json")):
        print("skip (done)", name); return
    t0 = time.time()
    dev = torch.device(a.device)
    D = C.load_rows()
    E, P, units = C.load_owl(D)
    cfg = D.cfg
    spec = OPm.experiments(cfg, units)["E2"]
    fs = OPm.finding_struct(cfg, units, a.agg)
    Et = torch.from_numpy(E).to(dev); Pt = torch.from_numpy(P.astype(np.float32)).to(dev)
    del E
    Yg = torch.from_numpy(D.Y).to(dev)
    enc = C.AgeEnc(D.age, D.sexM, D.sexF)
    T = lambda x: torch.from_numpy(np.asarray(x)).to(dev)
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    folds = D.folds if not a.folds else [int(x) for x in a.folds.split(",")]
    oof = {ep: {"f": np.full((len(tr), C.NF), np.nan, np.float32), "fg": np.full((len(tr), C.NF), np.nan, np.float32)} for ep in CK}
    dev_s = {}
    all_states = {}
    for k in (list(folds) if not SMOKE else [0]) + ["full"]:
        t1 = time.time()
        fit = tr[fold != k] if k != "full" else tr
        enc.fit(fit)
        A = T(enc.g_input(a.g)); agez = T(enc.z())
        feat = ResidFeat(Et, Pt, T(enc.basis())) if a.method == "resid" else LowMemFeat(Et, Pt, "unit")
        sets = {"oof": T(tr[fold == k])} if k != "full" else {"dev": T(D.dv)}
        out, states, st = train(a, spec, fs, feat, Yg, A, agez, T(fit), dev, sets)
        for ep, res in out.items():
            if k != "full":
                for key in res["oof"]:
                    oof[ep][key][fold == k] = res["oof"][key]
            else:
                dev_s[ep] = res["dev"]
        all_states[k] = {"states": states, "feat_stats": st,
                         "age_enc": {"med": enc.med, "mu": enc.mu, "sd": enc.sd, "spline_knots": enc.spl.bsplines_[0].t.tolist()}}
        mf = OPm.macro(D.Y[tr][fold == k], out[max(CK)]["oof"]["f"]) if k != "full" else float("nan")
        print(f"{name} fold {k} done {time.time() - t1:.0f}s (fold OOF macro @ep{max(CK)} {mf:.4f})", flush=True)
    torch.save(all_states, os.path.join(od, "states.pt"))
    np.savez_compressed(os.path.join(od, "oof.npz"), vol=D.vol[tr], fold=fold, ckpts=np.array(CK),
                        f=np.stack([oof[ep]["f"] for ep in CK]),
                        fg=np.stack([oof[ep]["fg"] for ep in CK]) if a.method == "add" else np.zeros(0))
    np.savez_compressed(os.path.join(od, "dev_sealed.npz"), vol=D.vol[D.dv], ckpts=np.array(CK),
                        f=np.stack([dev_s[ep]["f"] for ep in CK]),
                        fg=np.stack([dev_s[ep]["fg"] for ep in CK]) if a.method == "add" else np.zeros(0))
    meta = {"name": name, "method": a.method, "g": a.g, "frozen": a.frozen, "lam": a.lam, "agg": a.agg, "lr": LR, "wd": WD,
            "bs": BS, "ckpts": CK, "seed": SEED, "exp": "E2 concat, unit z-score", "folds": [str(x) for x in folds],
            "mil_findings": [C.FINDINGS[i] for i, s in enumerate(fs[1]) if s is not None],
            "oof_macro_f_last": OPm.macro(D.Y[tr], oof[max(CK)]["f"]), "sec": round(time.time() - t0),
            "note": "dev_sealed.npz: full-train model on dev, not read before selection"}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print(name, "DONE", f"{meta['sec']}s", flush=True)


if __name__ == "__main__":
    main()
