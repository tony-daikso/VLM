#!/usr/bin/env python3
"""S level (and F->S): age-bypass debiasing on the stacking layer of stack_radar5_owl3.
Input per finding = the 8 base models' logits of that finding (kind='same', as the baseline), z-scored on the fitting
rows. Nested exactly like owl_probe.run_stack: the fold-k stacker is fitted on the OOF rows of the other folds; the
full stacker on all train OOF rows scores dev (dev_sealed.npz, not read before selection).

configs: base (sklearn LR, = baseline code) | resid (sklearn LR on age-residualised base logits) |
         add_{joint,frozen}_{spline,mlp} (f + g, torch) | rubi_{spline,mlp} | grl_lam{λ}   x  C in {0.01, 0.1, 1}
usage: ad_stack.py --level S | --level FS --swap <npz from ad_select.py feat>   (CPU only)
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ad_common as C
from ad_feat import GRL, Adv, GNet

RM = C.RM
CS = [0.01, 0.1, 1.0]
LAMS = [0.1, 0.3, 1.0, 3.0]
CG = 1.0                      # L2 of g (1 / (2 CG) ||theta_g||^2)


def configs():
    out = [dict(method="base", C=c) for c in CS] + [dict(method="resid", C=c) for c in CS]
    for c in CS:
        for gk in ("spline", "mlp"):
            out += [dict(method="add", frozen=0, g=gk, C=c), dict(method="add", frozen=1, g=gk, C=c), dict(method="rubi", g=gk, C=c)]
        out += [dict(method="grl", lam=l, C=c) for l in LAMS]
    return out


def cname(c):
    m = c["method"]
    s = {"add": lambda: f"add_{'frozen' if c['frozen'] else 'joint'}_{c['g']}", "rubi": lambda: f"rubi_{c['g']}",
         "grl": lambda: f"grl_lam{c['lam']:g}"}.get(m, lambda: m)()
    return f"{s}__C{c['C']:g}"


# ----------------------------------------------------------------------------------------------------------- sklearn
def fit_lr(X, y, Cv):
    ok = ~np.isnan(y)
    return make_pipeline(StandardScaler(), LogisticRegression(C=Cv, class_weight="balanced", max_iter=3000)).fit(X[ok], y[ok])


def resid_fit(Z, B, idx):
    """least squares of every (base, finding) logit on the age spline basis B (fitting rows idx) -> beta [k, M*F]."""
    X = B[idx].astype(np.float64); Y = Z[idx].reshape(len(idx), -1)
    return np.linalg.solve(X.T @ X + 1e-8 * np.eye(X.shape[1]), X.T @ Y)


def sk_run(Zo, Zd, Y, fold, folds, Cv, enc=None):
    """returns oof [N,F], dev [Nd,F], models."""
    oof = np.full(Y.shape, np.nan); models = {}
    Zo_k = {}
    for k in list(folds) + ["full"]:
        fit = np.where(fold != k)[0] if k != "full" else np.arange(len(Y))
        if enc is not None:
            enc.fit_rows(fit)
            beta = resid_fit(Zo, enc.Bo, fit)
            Zo_k[k] = (Zo - (enc.Bo @ beta).reshape(Zo.shape), Zd - (enc.Bd @ beta).reshape(Zd.shape), beta)
        else:
            Zo_k[k] = (Zo, Zd, None)
    jobs = [(k, f) for k in list(folds) + ["full"] for f in range(C.NF)]

    def one(k, f):
        Z = Zo_k[k][0]
        fit = np.where(fold != k)[0] if k != "full" else np.arange(len(Y))
        return fit_lr(Z[fit][:, :, f], Y[fit, f], Cv)
    fitted = Parallel(n_jobs=6)(delayed(one)(k, f) for k, f in jobs)
    dev = np.zeros((len(Zd), C.NF))
    for (k, f), m in zip(jobs, fitted):
        models[(k, f)] = m
        if k == "full":
            dev[:, f] = m.predict_proba(Zo_k[k][1][:, :, f])[:, 1]
        else:
            oof[fold == k, f] = m.predict_proba(Zo_k[k][0][fold == k][:, :, f])[:, 1]
    betas = {k: v[2] for k, v in Zo_k.items()}
    return oof, dev, {"models": models, "resid_beta": betas}


# ----------------------------------------------------------------------------------------------------------- torch
class StackNet(nn.Module):
    def __init__(self, M, cfg, gdin):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(C.NF, M))
        self.b = nn.Parameter(torch.zeros(C.NF))
        self.g = GNet(cfg["g"], gdin) if cfg["method"] in ("add", "rubi") else None
        self.adv = Adv() if cfg["method"] == "grl" else None

    def f(self, Z):
        return torch.einsum("nmf,fm->nf", Z, self.W) + self.b


DEV = "cpu"
DT = torch.float32


def torch_run(Zo, Zd, Y, fold, folds, cfg, enc):
    torch.set_num_threads(2)
    tt = lambda x: torch.as_tensor(np.asarray(x), dtype=DT, device=DEV)
    Zo_t = tt(Zo); Zd_t = tt(Zd)
    Yt = tt(Y)
    oof = {"f": np.full(Y.shape, np.nan), "fg": np.full(Y.shape, np.nan)}
    dev, states = {}, {}
    for k in list(folds) + ["full"]:
        torch.manual_seed(0)
        fit = np.where(fold != k)[0] if k != "full" else np.arange(len(Y))
        enc.fit_rows(fit)
        mu = Zo_t[torch.from_numpy(fit).to(DEV)].mean(0); sd = Zo_t[torch.from_numpy(fit).to(DEV)].std(0, unbiased=False).clamp(min=1e-8)
        fit_t = torch.from_numpy(fit).to(DEV)
        Zf = (Zo_t[fit_t] - mu) / sd
        A = tt(enc.g_input_o(cfg.get("g", "mlp"))); Ad = tt(enc.g_input_d(cfg.get("g", "mlp")))
        agez = tt(enc.zo)
        y = Yt[fit_t]
        valid, wpos, wneg = RM.balanced_w(y)
        wt = torch.where(y == 1, wpos, wneg) * valid
        yz = y.nan_to_num(0)
        n = len(fit)
        net = StackNet(Zo.shape[1], cfg, A.shape[1]).to(device=DEV, dtype=DT)
        Af, agef = A[fit_t], agez[fit_t]

        def bce(lo):
            return (F.binary_cross_entropy_with_logits(lo, yz, reduction="none") * wt).sum() / n

        pen_f = lambda: (net.W ** 2).sum() / (2 * cfg["C"] * n)
        pen_g = lambda: sum((p ** 2).sum() for nm, p in net.g.named_parameters() if "weight" in nm) / (2 * CG * n)
        m = cfg["method"]
        if m in ("add", "rubi") and cfg.get("frozen"):
            opt = torch.optim.LBFGS(net.g.parameters(), max_iter=300, line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)

            def cl():
                opt.zero_grad(); l = bce(net.g(Af)) + pen_g(); l.backward(); return l
            opt.step(cl)
            for p in net.g.parameters():
                p.requires_grad_(False)
        if m == "grl":
            opt = torch.optim.Adam([{"params": [net.W, net.b], "lr": 0.02}, {"params": net.adv.parameters(), "lr": 0.01}])
            for _ in range(1500):
                lo = net.f(Zf)
                pa = net.adv(GRL.apply(lo, cfg["lam"]), yz, valid.to(DT))
                l = bce(lo) + pen_f() + F.mse_loss(pa, agef)
                opt.zero_grad(); l.backward(); opt.step()
        else:
            params = [p for p in net.parameters() if p.requires_grad]
            opt = torch.optim.LBFGS(params, max_iter=300, line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)

            def cl():
                opt.zero_grad()
                lo = net.f(Zf)
                if m == "add":
                    l = bce(lo + net.g(Af)) + pen_f() + (0 if cfg.get("frozen") else pen_g())
                elif m == "rubi":
                    gl = net.g(Af)
                    l = bce(lo * torch.sigmoid(gl)) + bce(gl) + pen_f() + pen_g()
                else:
                    l = bce(lo) + pen_f()
                l.backward(); return l
            for _ in range(2):
                opt.step(cl)
        with torch.no_grad():
            if k != "full":
                ho = torch.from_numpy(np.where(fold == k)[0]).to(DEV); hon = np.where(fold == k)[0]
                lo = net.f((Zo_t[ho] - mu) / sd)
                oof["f"][hon] = torch.sigmoid(lo).cpu().numpy()
                if m == "add":
                    oof["fg"][hon] = torch.sigmoid(lo + net.g(A[ho])).cpu().numpy()
            else:
                lo = net.f((Zd_t - mu) / sd)
                dev["f"] = torch.sigmoid(lo).cpu().numpy()
                if m == "add":
                    dev["fg"] = torch.sigmoid(lo + net.g(Ad)).cpu().numpy()
        states[k] = {"state": {a: b.detach().cpu().clone() for a, b in net.state_dict().items()}, "mu": mu.cpu(), "sd": sd.cpu()}
    return oof, dev, states


class StackEnc:
    """age / sex inputs of the train (o) and dev (d) rows; encoder fitted on the fitting rows of the train OOF."""

    def __init__(self, D):
        self.D = D
        self.enc = C.AgeEnc(np.concatenate([D.age[D.tr], D.age[D.dv]]), np.concatenate([D.sexM[D.tr], D.sexM[D.dv]]),
                            np.concatenate([D.sexF[D.tr], D.sexF[D.dv]]))
        self.no = len(D.tr)

    def fit_rows(self, fit):
        self.enc.fit(fit)                      # fit rows index the train part (first no rows)
        B = self.enc.basis(); self.Bo, self.Bd = B[:self.no], B[self.no:]
        z = self.enc.z(); self.zo, self.zd = z[:self.no], z[self.no:]
        self._gi = {k: self.enc.g_input(k) for k in ("mlp", "spline")}

    def g_input_o(self, k):
        return self._gi[k][:self.no]

    def g_input_d(self, k):
        return self._gi[k][self.no:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="S", choices=["S", "FS"])
    ap.add_argument("--swap", default="", help="FS: npz with oof/dev sel scores of the selected debiased E2 (replaces E2__sel__stdunit)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    global DEV
    DEV = a.device
    t0 = time.time()
    D = C.load_rows()
    vo, vd = D.vol[D.tr], D.vol[D.dv]
    Zo = np.stack([RM.logit(C.read_scores(C.base_dir(b), vo)) for b in C.STACK_BASES], 1)
    Zd = np.stack([RM.logit(C.read_scores(C.base_dir(b), vd)) for b in C.STACK_BASES], 1)
    bases = list(C.STACK_BASES)
    lvl = a.level + (f"_{a.tag}" if a.tag else "")
    if a.level == "FS":
        z = np.load(a.swap, allow_pickle=True)
        assert (z["vol_oof"] == vo).all() and (z["vol_dev"] == vd).all()
        i = bases.index("owl:E2__sel__stdunit")
        Zo[:, i] = RM.logit(z["oof"]); Zd[:, i] = RM.logit(z["dev"])
        bases[i] = "debiased:" + str(z["name"])
    Y, fold = D.Y[D.tr], D.fold[D.tr].astype(int)
    od0 = os.path.join(C.AD, "stack_runs", lvl); os.makedirs(od0, exist_ok=True)
    enc = StackEnc(D)
    cf = configs()
    if a.only:
        cf = [c for c in cf if cname(c) in a.only.split(",")]

    def run(c):
        nm = cname(c)
        od = os.path.join(od0, nm)
        if os.path.exists(os.path.join(od, "meta.json")):
            return nm, "skip"
        os.makedirs(od, exist_ok=True)
        t1 = time.time()
        e = StackEnc(D)
        if c["method"] in ("base", "resid"):
            oof, dev, mods = sk_run(Zo, Zd, Y, fold, D.folds, c["C"], e if c["method"] == "resid" else None)
            oof = {"f": oof}; dev = {"f": dev}
            pickle.dump(mods, open(os.path.join(od, "models.pkl"), "wb"))
        else:
            oof, dev, states = torch_run(Zo, Zd, Y, fold, D.folds, c, e)
            torch.save(states, os.path.join(od, "states.pt"))
        np.savez_compressed(os.path.join(od, "oof.npz"), vol=vo, f=oof["f"], fg=oof.get("fg", np.zeros(0)))
        np.savez_compressed(os.path.join(od, "dev_sealed.npz"), vol=vd, f=dev["f"], fg=dev.get("fg", np.zeros(0)))
        meta = {"name": nm, "cfg": c, "level": lvl, "bases": bases, "kind": "same", "sec": round(time.time() - t1),
                "oof_macro_f": C.macro(Y, oof["f"])}
        json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
        return nm, f"OOF f {meta['oof_macro_f']:.4f} {meta['sec']}s"

    # sklearn configs already parallelise internally; torch configs run in parallel processes
    sk = [c for c in cf if c["method"] in ("base", "resid")]
    tc = [c for c in cf if c["method"] not in ("base", "resid")]
    pi, pn = (int(x) for x in a.part.split("/"))
    tc = tc[pi::pn]
    sk = sk if pi == 0 else []
    for c in sk:
        print(lvl, *run(c), flush=True)
    if DEV != "cpu" or a.n_jobs == 1:
        for c in tc:
            print(lvl, *run(c), flush=True)
    else:
        for r in Parallel(n_jobs=a.n_jobs)(delayed(run)(c) for c in tc):
            print(lvl, *r, flush=True)
    print(lvl, "ALL DONE", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
