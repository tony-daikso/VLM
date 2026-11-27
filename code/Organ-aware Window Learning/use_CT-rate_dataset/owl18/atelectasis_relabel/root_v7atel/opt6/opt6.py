#!/usr/bin/env python3
"""opt6: per-finding optimisation of the 6 weakest CT-RATE findings on the EXISTING features (OWL 16x4x448 cache +
RADAR h5), on top of the stack_radar5_owl3 (5 RADAR + 3 OWL bases, per-finding logistic stacker).

Directions (training-side only; every evaluation uses the ORIGINAL v6 labels):
  A  age balancing:   w=age (per 5-y bin pos/neg balance) | agematch (negatives importance-weighted to the positives'
                      age distribution) | agematch+focal (age-matched hard-negative emphasis). Age is never an input.
  B  label / weight rules: unm<r> (unmentioned negatives x r) | atelpe_mask / atelpe_weak (atelectasis unmentioned
                      while pleural effusion moderate/large -> masked / soft label .5) | nodsmall_dw / nodsmall_mask
                      (nodule positives <= 4 mm or millimetric-without-size -> x.3 / masked) | nodmass_weak (negatives
                      that only deny a "mass" -> x.3)
  C  heads on the OWL lobe units (concat of 4 windows, unit z-score): mean | max | lse | milasym (lobe MIL max +
                      left/right max/min + mean branch) | mt (shared hidden layer, multi-task) | rflat (RADAR flat linear)
                      | mean_r (OWL mean + RADAR flat)
  D  std=kgroup: z-score per (scanner kernel group, unit, window, dim) on the fitting rows (fallback: global).

Protocol: rows / folds = split.csv (train 5-fold by patient, dev); every choice on train 5-fold OOF AUROC (original
labels). A new base is evaluated by re-stacking: per-finding LR on [8 original base logits + new logits], nested by fold
exactly like owl_probe.run_stack (fold-k stacker fitted on the other folds' OOF rows). dev only in `final`.
test_locked: never loaded (OWL/RADAR rows are restricted to train/dev, labels likewise).

Sub-commands: head | stackeval | final
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.expanduser(os.environ.get("OPT6_ROOT", "~/Desktop/Tony/VLM/ctrate_owl18"))   # v6.1: ctrate_owl18_v61
OP = os.path.join(ROOT, "owl_probe")
OUT = os.path.join(ROOT, "opt6")
assert os.path.realpath(os.path.expanduser(os.environ.get("OWL_ROOT", "~/Desktop/Tony/VLM/ctrate_owl18"))) == os.path.realpath(ROOT), \
    "OWL_ROOT and OPT6_ROOT must point to the same label root"
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, OP)
from make_labels_split import FINDINGS, ZH  # noqa: E402
from radar_probe import auroc, matched_auc  # noqa: E402
import radar_models as RM  # noqa: E402

T6 = ["lung_nodule", "pulmonary_fibrotic_sequela", "atelectasis", "bronchiectasis", "peribronchial_thickening", "emphysema"]
FI = {f: i for i, f in enumerate(FINDINGS)}
STACK_REF = os.path.join(OP, "full", "runs", "stack_radar5_owl3")
UNITS_KEEP = [0, 1, 2, 3, 4, 9]          # 5 lobes + trachea (cache order = organ_map_chest.yaml)
LOBES = [0, 1, 2, 3, 4]; LEFT = [0, 1]; RIGHT = [2, 3, 4]; TRACHEA = 5
SEED, BS = 0, 256
CKPTS = [2, 4, 6, 8, 12, 16, 20, 30]
WDS = [1e-3, 1e-2]
LR = 1e-3


# ------------------------------------------------------------------------------------------------------------ data
def load_all(need_owl=True, need_radar=False):
    import owl_probe as OPm
    cfg = OPm.load_cfg()
    D = OPm.load_rows(os.path.join(OP, "emb"), cfg.wkeys, False)      # train + dev rows only, labels train/dev only
    aux = pd.read_csv(os.path.join(OUT, "data", "opt6_aux_traindev.csv")).set_index("volume").loc[D.vol]
    D.aux = aux
    g = aux["kgroup"].fillna("unknown").values
    D.kg_names = sorted(set(g)); D.kg = np.array([D.kg_names.index(x) for x in g])
    if need_owl:
        z = np.load(os.path.join(OP, "full", "cache", "emb_matrix.npz"))
        assert (z["vol"] == np.asarray(D.vol, dtype=str)).all()
        D.E = z["E"][:, UNITS_KEEP]                                     # [N,6,4,448] fp16
        D.P = z["P"][:, UNITS_KEEP].astype(np.float32)
    if need_radar:
        import h5py
        with h5py.File(os.path.join(ROOT, "data", "ctrate_radar.h5"), "r") as h:
            vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
            pos = pd.Series(np.arange(len(vn)), index=vn).loc[D.vol].values
            Pm_all = h["organ_present"][:]
            W = h["whole_emb"][:][pos]
            Pm = Pm_all[pos]
            keep = np.where(Pm[D.tr].mean(0) >= 0.5)[0]
            Eo = h["organ_emb"][:][pos][:, keep]
        D.RW, D.RE, D.RP = W.astype(np.float16), Eo.astype(np.float16), Pm[:, keep].astype(np.float32)
    return D


def base_logits(D):
    """[N_tr, 8, 18] / [N_dev, 8, 18] logits of the 8 stack bases (OOF on train, full refit on dev)."""
    import owl_probe as OPm
    meta = json.load(open(os.path.join(STACK_REF, "meta.json")))
    Zo = np.stack([RM.logit(OPm.read_any(p, D.vol[D.tr])) for p in meta["base_dirs"]], 1)
    Zd = np.stack([RM.logit(OPm.read_any(p, D.vol[D.dv])) for p in meta["base_dirs"]], 1)
    ref_o = OPm.read_any(STACK_REF, D.vol[D.tr]); ref_d = OPm.read_any(STACK_REF, D.vol[D.dv])
    return Zo, Zd, ref_o, ref_d, meta["bases"]


# ------------------------------------------------------------------------------------------------------------ weights
def age_bins(age):
    b = np.where(np.isnan(age), -1, np.floor(np.clip(age, 18, 92) / 5)).astype(int)
    return b


def make_targets(D, f, scheme, rows):
    """returns t (soft target), A (pos-term coef), B (neg-term coef), focal flag; NaN labels -> A=B=0.
    Only fitting rows' labels / statuses are used."""
    fi = FI[f]
    y = D.Y[rows, fi].astype(np.float64)
    ok = ~np.isnan(y)
    t = np.nan_to_num(y, nan=0.0)
    m = ok.astype(np.float64)
    ax = D.aux.iloc[rows]
    st = ax["st_" + f].values
    toks = [x for x in scheme.split("+") if x and x != "w0"]
    focal = False
    for tok in toks:
        if tok.startswith("unm"):
            r = float(tok[3:]); m[(t == 0) & (st == "unmentioned")] *= r
        elif tok.startswith(("atelpe", "nod")) and not ((tok.startswith("atelpe") and f == "atelectasis") or (tok.startswith("nod") and f == "lung_nodule")):
            continue                       # class-specific rule: only applies to its own finding (multi-task heads)
        elif tok in ("atelpe_mask", "atelpe_weak"):
            c = (st == "unmentioned") & (ax["pe_status"].values == "present") & np.isin(ax["pe_amount"].values, ["moderate", "large"])
            if tok == "atelpe_mask":
                m[c] = 0
            else:
                t[c] = 0.5
        elif tok in ("nodsmall_dw", "nodsmall_mask"):
            mm = ax["nod_mm"].values.astype(float)
            c = (t == 1) & ((mm <= 4) | (np.isnan(mm) & (ax["nod_millimetric"].values == 1)))
            m[c] *= 0.0 if tok == "nodsmall_mask" else 0.3
        elif tok == "nodmass_weak":
            m[(t == 0) & (ax["nod_mass_only"].values == 1)] *= 0.3
        elif tok == "focal":
            focal = True
        elif tok in ("age", "agematch"):
            pass
        else:
            raise ValueError(tok)
    pw, nw = m * t, m * (1 - t)
    if "age" in toks or "agematch" in toks:
        b = age_bins(D.age[rows])
        P_ = {k: pw[b == k].sum() for k in set(b)}; N_ = {k: nw[b == k].sum() for k in set(b)}
        sp, sn = sum(P_.values()), sum(N_.values())
        if "agematch" in toks:          # negatives' age distribution -> positives'
            r = {k: np.clip((P_[k] / sp + 1e-4) / (N_[k] / sn + 1e-4), 0.2, 5.0) if k >= 0 else 1.0 for k in P_}
            nw = nw * np.array([r[k] for k in b])
        else:                           # per-bin balance (each bin: pos mass = neg mass)
            rp = {k: (P_[k] + N_[k]) / (2 * (P_[k] + 1.0)) for k in P_}
            rn = {k: (P_[k] + N_[k]) / (2 * (N_[k] + 1.0)) for k in P_}
            gp, gn = (sp + sn) / (2 * sp), (sp + sn) / (2 * sn)
            pw = pw * np.array([np.clip(rp[k] / gp, 0.2, 5.0) for k in b])
            nw = nw * np.array([np.clip(rn[k] / gn, 0.2, 5.0) for k in b])
    n = ok.sum()
    # class balance on the effective masses (pos mass = neg mass = n/2)
    A = (pw / np.where(t > 0, t, 1.0)) * n / (2 * pw.sum())      # coefficient of t * softplus(-z)
    B = (nw / np.where(t < 1, 1 - t, 1.0)) * n / (2 * nw.sum())  # coefficient of (1-t) * softplus(z)
    A[t == 0] = 0; B[t == 1] = 0
    return t.astype(np.float32), A.astype(np.float32), B.astype(np.float32), focal


# ------------------------------------------------------------------------------------------------------------ features
class OwlFeat:
    """z-score per (unit, window, dim) [std=unit] or per (kernel group, unit, window, dim) [std=kgroup]; fitting rows'
    present units only; groups with < 200 fitting rows use the global statistics. Output [n, U, W*D]."""

    def __init__(self, E, P, kg, std, units):
        self.E, self.P, self.kg, self.std, self.units = E, P, kg, std, units

    @torch.no_grad()
    def _stats(self, idx):
        U, W, Dd = self.E.shape[1:]
        s = torch.zeros((U, W, Dd), dtype=torch.float64, device=self.E.device); ss = torch.zeros_like(s)
        n = torch.zeros(U, dtype=torch.float64, device=self.E.device)
        for i in range(0, len(idx), 2048):
            c = idx[i:i + 2048]
            e, p = self.E[c].double(), self.P[c].double()
            s += (e * p[..., None, None]).sum(0); ss += (e ** 2 * p[..., None, None]).sum(0); n += p.sum(0)
        nn_ = n.clamp(min=2).view(-1, 1, 1)
        mu = s / nn_; var = (ss / nn_ - mu ** 2) * nn_ / (nn_ - 1)
        return mu.float(), var.clamp(min=0).sqrt().float().clamp(min=1e-6), n

    def fit(self, idx):
        mu, sd, _ = self._stats(idx)
        if self.std == "kgroup":
            G = int(self.kg.max()) + 1
            self.mu = mu[None].repeat(G, 1, 1, 1); self.sd = sd[None].repeat(G, 1, 1, 1)
            kgi = self.kg[idx]
            for g in range(G):
                sel = idx[kgi == g]
                if len(sel) >= 200:
                    m2, s2, n2 = self._stats(sel)
                    ok = (n2 >= 100)
                    self.mu[g, ok] = m2[ok]; self.sd[g, ok] = s2[ok]
        else:
            self.mu, self.sd = mu, sd
        return self

    def stats(self):
        return {"mu": self.mu.cpu(), "sd": self.sd.cpu(), "std": self.std}

    def __call__(self, idx):
        e = self.E[idx][:, self.units].float()
        p = self.P[idx][:, self.units]
        if self.std == "kgroup":
            g = self.kg[idx]
            e = (e - self.mu[g][:, self.units]) / self.sd[g][:, self.units]
        else:
            e = (e - self.mu[self.units]) / self.sd[self.units]
        e = e * (p[..., None, None] > 0)
        return e.flatten(2), p


class RadarFeat:
    """RADAR whole + kept organs, z-scored on the fitting rows (radar_probe.Feat); std=kgroup per kernel group."""

    def __init__(self, W, E, P, kg, std):
        self.W, self.E, self.P, self.kg, self.std = W, E, P, kg, std

    @torch.no_grad()
    def _stats(self, idx):
        dv = self.W.device
        sw = torch.zeros(self.W.shape[1], dtype=torch.float64, device=dv); ssw = torch.zeros_like(sw)
        se = torch.zeros(self.E.shape[1:], dtype=torch.float64, device=dv); sse = torch.zeros_like(se)
        n = torch.zeros(self.E.shape[1], dtype=torch.float64, device=dv)
        for i in range(0, len(idx), 1024):
            c = idx[i:i + 1024]
            W, E, Pm = self.W[c].double(), self.E[c].double(), self.P[c].double()
            sw += W.sum(0); ssw += (W ** 2).sum(0)
            se += (E * Pm[..., None]).sum(0); sse += (E ** 2 * Pm[..., None]).sum(0); n += Pm.sum(0)
        N = float(len(idx))
        wm = sw / N; ws = ((ssw / N - wm ** 2) * N / max(N - 1, 1)).clamp(min=0).sqrt().clamp(min=1e-6)
        nn_ = n.clamp(min=1)[:, None]
        em = se / nn_; es = (sse / nn_ - em ** 2).clamp(min=0).sqrt().clamp(min=1e-6)
        return wm.float(), ws.float(), em.float(), es.float()

    def fit(self, idx):
        st = self._stats(idx)
        if self.std == "kgroup":
            G = int(self.kg.max()) + 1
            st = [x[None].repeat(G, *([1] * x.dim())) for x in st]
            kgi = self.kg[idx]
            for g in range(G):
                sel = idx[kgi == g]
                if len(sel) >= 200:
                    for k, v in enumerate(self._stats(sel)):
                        st[k][g] = v
        self.wm, self.ws, self.em, self.es = st
        return self

    def stats(self):
        return {k: getattr(self, k).cpu() for k in ("wm", "ws", "em", "es")}

    def __call__(self, idx):
        if self.std == "kgroup":
            g = self.kg[idx]
            w = (self.W[idx].float() - self.wm[g]) / self.ws[g]
            e = (self.E[idx].float() - self.em[g]) / self.es[g]
        else:
            w = (self.W[idx].float() - self.wm) / self.ws
            e = (self.E[idx].float() - self.em) / self.es
        p = self.P[idx]
        e = e * p[..., None]
        return torch.cat([w, e.flatten(1), p], 1)


# ------------------------------------------------------------------------------------------------------------ heads
def mmax(s, p):
    """masked max over the last dim (units); s [n,T,U], p [n,U] -> [n,T] (no present unit -> 0)"""
    v = s.masked_fill(p[:, None, :] == 0, -1e4).max(-1).values
    return torch.where((p.sum(-1) > 0)[:, None], v, torch.zeros_like(v))


class Head(nn.Module):
    def __init__(self, kind, U, Din, T, left=None, right=None, hid=128, rdim=0):
        super().__init__()
        self.kind, self.left, self.right = kind, left, right
        if kind in ("mean", "mean_r"):
            self.lin = nn.Linear(Din + 1 + rdim, T)
        elif kind in ("max", "lse"):
            self.w = nn.Linear(Din, T); self.ub = nn.Parameter(torch.zeros(T, U))
        elif kind == "milasym":
            self.w = nn.Linear(Din, T); self.ub = nn.Parameter(torch.zeros(T, U))
            self.mean = nn.Linear(Din + 1, T)
            self.ab = nn.Parameter(torch.tensor([[1.0, 0.0]] * T))
        elif kind == "mt":
            self.proj = nn.Linear(Din, hid); self.drop = nn.Dropout(0.2)
            self.out = nn.Linear(2 * hid, T)
        elif kind == "rflat":
            self.lin = nn.Linear(rdim, T)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01); nn.init.zeros_(m.bias)

    @staticmethod
    def mean_pool(z, p):
        cnt = p.sum(-1, keepdim=True)
        h = (z * p[..., None]).sum(1) / cnt.clamp(min=1)
        return torch.cat([h, cnt / p.shape[1]], -1)

    def forward(self, z=None, p=None, r=None):
        k = self.kind
        if k == "rflat":
            return self.lin(r)
        if k == "mean":
            return self.lin(self.mean_pool(z, p))
        if k == "mean_r":
            return self.lin(torch.cat([self.mean_pool(z, p), r], -1))
        if k in ("max", "lse", "milasym"):
            s = self.w(z).transpose(1, 2) + self.ub[None]             # [n,T,U]
            if k == "max":
                return mmax(s, p)
            if k == "lse":
                v = torch.logsumexp(s.masked_fill(p[:, None, :] == 0, -1e4), -1) - torch.log(p.sum(-1).clamp(min=1))[:, None]
                return torch.where((p.sum(-1) > 0)[:, None], v, torch.zeros_like(v))
            sL, sR = mmax(s[..., self.left], p[:, self.left]), mmax(s[..., self.right], p[:, self.right])
            hi, lo = torch.maximum(sL, sR), torch.minimum(sL, sR)
            return self.ab[None, :, 0] * hi + self.ab[None, :, 1] * lo + self.mean(self.mean_pool(z, p))
        if k == "mt":
            h = self.drop(F.gelu(self.proj(z)))                       # [n,U,hid]
            mean = (h * p[..., None]).sum(1) / p.sum(-1, keepdim=True).clamp(min=1)
            mx = h.masked_fill(p[..., None] == 0, -1e4).max(1).values
            mx = torch.where((p.sum(-1) > 0)[:, None], mx, torch.zeros_like(mx))
            return self.out(torch.cat([mean, mx], -1))
        raise ValueError(k)


# ------------------------------------------------------------------------------------------------------------ train
def train_head(spec, D, G, fit_rows, score_rows, epochs, wd, ckpts, dev, lr=None):
    """G: dict of device tensors. returns {epoch: probs [len(score_rows), T]}, final state, feature stats."""
    torch.manual_seed(SEED); np.random.seed(SEED)
    tasks = spec["tasks"]; T = len(tasks)
    of = rf = None
    if spec["head"] != "rflat":
        of = OwlFeat(G["E"], G["P"], G["kg"], spec["std"], spec["units"]).fit(torch.as_tensor(fit_rows, device=dev))
    if spec["head"] in ("rflat", "mean_r"):
        rf = RadarFeat(G["RW"], G["RE"], G["RP"], G["kg"], spec["std"]).fit(torch.as_tensor(fit_rows, device=dev))
    rdim = 0 if rf is None else (G["RW"].shape[1] + G["RE"].shape[1] * (G["RE"].shape[2] + 1))
    U = len(spec["units"]); Din = G["E"].shape[2] * G["E"].shape[3]
    li = [spec["units"].index(u) for u in LEFT if u in spec["units"]]
    ri = [spec["units"].index(u) for u in RIGHT if u in spec["units"]]
    model = Head(spec["head"], U, Din, T, li, ri, hid=spec.get("hid", 128), rdim=rdim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr or LR, weight_decay=wd)
    tg, A, B, foc = [], [], [], []
    for f in tasks:
        t, a, b, fc = make_targets(D, f, spec["w"], fit_rows)
        tg.append(t); A.append(a); B.append(b); foc.append(fc)
    tg = torch.as_tensor(np.stack(tg, 1), device=dev); A = torch.as_tensor(np.stack(A, 1), device=dev)
    B = torch.as_tensor(np.stack(B, 1), device=dev); focal = any(foc)
    fr = torch.as_tensor(fit_rows, device=dev); sr = torch.as_tensor(score_rows, device=dev) if score_rows is not None else None

    def inputs(idx):
        z, p = of(idx) if of is not None else (None, None)
        r = rf(idx) if rf is not None else None
        return z, p, r

    out = {}
    g = torch.Generator(device=dev).manual_seed(SEED)
    n = len(fit_rows)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, BS):
            j = perm[i:i + BS]
            z = model(*inputs(fr[j]))
            t, a, b = tg[j], A[j], B[j]
            lp, ln = F.softplus(-z), F.softplus(z)
            if focal:
                pr = torch.sigmoid(z).detach()
                lp = lp * (1 - pr) ** 2; ln = ln * pr ** 2
            loss = (a * t * lp + b * (1 - t) * ln).sum() / ((a + b) > 0).float().sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep in ckpts and sr is not None:
            out[ep] = predict(model, inputs, sr)
    stats = {"owl": of.stats() if of is not None else None, "radar": rf.stats() if rf is not None else None}
    return out, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, stats, model, inputs


@torch.no_grad()
def predict(model, inputs, idx):
    model.eval()
    r = torch.cat([torch.sigmoid(model(*inputs(idx[i:i + 2048]))) for i in range(0, len(idx), 2048)]).cpu().numpy()
    model.train()
    return r


LAMS = [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]


@torch.no_grad()
def pooled(spec, D, G, fit_rows, rows_list, dev):
    """linear heads (mean | rflat | mean_r): features fitted on fit_rows, returned for each row set."""
    of = rf = None
    fr = torch.as_tensor(fit_rows, device=dev)
    if spec["head"] != "rflat":
        of = OwlFeat(G["E"], G["P"], G["kg"], spec["std"], spec["units"]).fit(fr)
    if spec["head"] in ("rflat", "mean_r"):
        rf = RadarFeat(G["RW"], G["RE"], G["RP"], G["kg"], spec["std"]).fit(fr)
    outs = []
    for rows in rows_list:
        r_ = torch.as_tensor(rows, device=dev); X = []
        for i in range(0, len(r_), 2048):
            c = r_[i:i + 2048]; parts = []
            if of is not None:
                parts.append(Head.mean_pool(*of(c)))
            if rf is not None:
                parts.append(rf(c))
            X.append(torch.cat(parts, -1))
        outs.append(torch.cat(X))
    st = {"owl": of.stats() if of is not None else None, "radar": rf.stats() if rf is not None else None}
    return outs, st


def lbfgs_fit(X, t, A, B, lam, focal=False, w0=None):
    """weighted logistic regression (pos coef A*t, neg coef B*(1-t)), L2 lam * |w|^2 / 2 on the weights (not the bias)."""
    X = X.float()
    w = torch.zeros(X.shape[1], device=X.device, requires_grad=True) if w0 is None else w0[0].clone().requires_grad_(True)
    b = torch.zeros(1, device=X.device, requires_grad=True) if w0 is None else w0[1].clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=150, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-6)
    den = ((A + B) > 0).float().sum().clamp(min=1)

    def closure():
        opt.zero_grad()
        z = X @ w + b
        lp, ln = F.softplus(-z), F.softplus(z)
        if focal:
            pr = torch.sigmoid(z).detach(); lp = lp * (1 - pr) ** 2; ln = ln * pr ** 2
        loss = (A * t * lp + B * (1 - t) * ln).sum() / den + 0.5 * lam * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def run_head_lbfgs(a, spec, D, G, od, t0, dev):
    tasks = spec["tasks"]; assert len(tasks) == 1
    f = tasks[0]
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    y = D.Y[tr, FI[f]]
    oof = {lam: np.full(len(tr), np.nan, np.float32) for lam in LAMS}
    for k in D.folds:
        fit, sc = tr[fold != k], tr[fold == k]
        (Xf, Xs), _ = pooled(spec, D, G, fit, [fit, sc], dev)
        t, A_, B_, foc = make_targets(D, f, spec["w"], fit)
        t, A_, B_ = (torch.as_tensor(x, device=dev) for x in (t, A_, B_))
        ws = None
        for lam in sorted(LAMS, reverse=True):          # warm start from the stronger penalty
            ws = lbfgs_fit(Xf, t, A_, B_, lam, foc, ws)
            oof[lam][fold == k] = torch.sigmoid(Xs.float() @ ws[0] + ws[1]).cpu().numpy()
    grid = {lam: auroc(y, p) for lam, p in oof.items()}
    lam = max(grid, key=grid.get)
    print(a.name, {k: round(v, 4) for k, v in grid.items()}, f"{time.time() - t0:.0f}s", flush=True)
    fold_states = {}
    for k in D.folds:
        fit = tr[fold != k]
        (Xf,), st = pooled(spec, D, G, fit, [fit], dev)
        t, A_, B_, foc = make_targets(D, f, spec["w"], fit)
        w, b = lbfgs_fit(Xf, *(torch.as_tensor(x, device=dev) for x in (t, A_, B_)), lam, foc)
        fold_states[k] = {"w": w.cpu(), "b": b.cpu(), "stats": st}
    (Xf, Xd), st = pooled(spec, D, G, tr, [tr, D.dv], dev)
    t, A_, B_, foc = make_targets(D, f, spec["w"], tr)
    w, b = lbfgs_fit(Xf, *(torch.as_tensor(x, device=dev) for x in (t, A_, B_)), lam, foc)
    p_dev = torch.sigmoid(Xd.float() @ w + b).cpu().numpy()[:, None]
    p_oof = oof[lam][:, None]
    torch.save({"w": w.cpu(), "b": b.cpu(), "stats": st, "spec": spec, "lam": lam, "kg_names": D.kg_names}, os.path.join(od, "model_full.pt"))
    torch.save({"folds": fold_states, "spec": spec, "lam": lam, "kg_names": D.kg_names}, os.path.join(od, "model_folds.pt"))
    d = pd.DataFrame(p_oof, columns=tasks); d.insert(0, "fold", fold); d.insert(0, "volume", D.vol[tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(p_dev, columns=tasks); d.insert(0, "volume", D.vol[D.dv])
    d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    pd.DataFrame([{"lam": k, "oof_auroc": v} for k, v in grid.items()]).to_csv(os.path.join(od, "hp_grid.csv"), index=False)
    meta = {**spec, "solver": "lbfgs (full-batch weighted logistic regression)", "lam": lam,
            "selection": "train 5-fold OOF AUROC (original labels) over L2 lam",
            "oof_auroc": {f: auroc(y, p_oof[:, 0])}, "oof_age_matched": {f: matched_auc(y, p_oof[:, 0], D.age[tr])},
            "note": "weights / label rules change the TRAINING loss only; OOF AUROC uses the original v6 labels; dev not evaluated here",
            "sec": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print(a.name, "DONE", f"lam={lam}", {f: round(meta["oof_auroc"][f], 4)}, f"{meta['sec']}s", flush=True)


def run_head(a):
    t0 = time.time()
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory))
    tasks = a.tasks.split(",")
    units = LOBES + ([TRACHEA] if (a.trachea or (tasks == ["peribronchial_thickening"] and a.head == "mean")) else [])
    spec = {"name": a.name, "tasks": tasks, "head": a.head, "w": a.w, "std": a.std, "units": units, "hid": a.hid}
    od = os.path.join(OUT, "runs", a.name)
    if os.path.exists(os.path.join(od, "meta.json")) and not a.force:
        print("skip (done)", a.name); return
    os.makedirs(od, exist_ok=True)
    D = load_all(need_owl=True, need_radar=a.head in ("rflat", "mean_r"))
    G = {"E": torch.from_numpy(D.E).to(dev), "P": torch.from_numpy(D.P).to(dev), "kg": torch.from_numpy(D.kg).to(dev)}
    if hasattr(D, "RW"):
        G.update(RW=torch.from_numpy(D.RW).to(dev), RE=torch.from_numpy(D.RE).to(dev), RP=torch.from_numpy(D.RP).to(dev))
    if a.solver == "lbfgs":
        global LAMS
        if a.lams:
            LAMS = [float(x) for x in a.lams.split(",")]
        return run_head_lbfgs(a, spec, D, G, od, t0, dev)
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    ti = [FI[f] for f in tasks]
    Ytr = D.Y[tr][:, ti]
    global LR, WDS, CKPTS, SEED
    SEED = a.seed; LR = a.lr; WDS = [float(x) for x in a.wds.split(",")]; CKPTS = [int(x) for x in a.ckpts.split(",")]
    oof = {(wd, ep): np.full((len(tr), len(tasks)), np.nan, np.float32) for wd in WDS for ep in CKPTS}
    states = {}
    for wd in WDS:
        for k in D.folds:
            out, _, st, model, _ = train_head(spec, D, G, tr[fold != k], tr[fold == k], max(CKPTS), wd, CKPTS, dev)
            for ep, p in out.items():
                oof[(wd, ep)][fold == k] = p
            states[(wd, k)] = st
        print(a.name, f"wd={wd}", {ep: round(float(np.mean([auroc(Ytr[:, j], oof[(wd, ep)][:, j]) for j in range(len(tasks))])), 4)
                                   for ep in CKPTS}, f"{time.time() - t0:.0f}s", flush=True)
    grid = {(wd, ep): float(np.mean([auroc(Ytr[:, j], p[:, j]) for j in range(len(tasks))])) for (wd, ep), p in oof.items()}
    wd, ep = max(grid, key=grid.get)
    p_oof = oof[(wd, ep)]
    # fold models at the chosen checkpoint (retrained to ep for a saved state) + full-train refit
    fold_states = {}
    for k in D.folds:
        _, s, st, _, _ = train_head(spec, D, G, tr[fold != k], None, ep, wd, (), dev)
        fold_states[k] = {"state": s, "stats": st}
    _, s_full, st_full, model, inputs = train_head(spec, D, G, tr, None, ep, wd, (), dev)
    p_dev = predict(model, inputs, torch.as_tensor(D.dv, device=dev))
    torch.save({"state": s_full, "stats": st_full, "spec": spec, "wd": wd, "epochs": ep, "kg_names": D.kg_names}, os.path.join(od, "model_full.pt"))
    torch.save({"folds": fold_states, "spec": spec, "wd": wd, "epochs": ep, "kg_names": D.kg_names}, os.path.join(od, "model_folds.pt"))
    d = pd.DataFrame(p_oof, columns=tasks); d.insert(0, "fold", fold); d.insert(0, "volume", D.vol[tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(p_dev, columns=tasks); d.insert(0, "volume", D.vol[D.dv])
    d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    pd.DataFrame([{"wd": k[0], "epochs": k[1], "oof_mean_auroc": v} for k, v in grid.items()]).to_csv(os.path.join(od, "hp_grid.csv"), index=False)
    meta = {**spec, "wd": wd, "epochs": ep, "lr": LR, "selection": "train 5-fold OOF AUROC (original labels), mean over tasks",
            "oof_auroc": {f: auroc(Ytr[:, j], p_oof[:, j]) for j, f in enumerate(tasks)},
            "oof_age_matched": {f: matched_auc(Ytr[:, j], p_oof[:, j], D.age[tr]) for j, f in enumerate(tasks)},
            "note": "weights / label rules change the TRAINING loss only; OOF AUROC uses the original v6 labels; dev not evaluated here",
            "sec": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print(a.name, "DONE", f"wd={wd} ep={ep}", {f: round(v, 4) for f, v in meta["oof_auroc"].items()}, f"{meta['sec']}s", flush=True)


# ------------------------------------------------------------------------------------------------------------ stacking
def fit_lr(X, y, C, sw=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ok = ~np.isnan(y)
    kw = {} if sw is None else {"logisticregression__sample_weight": sw[ok]}
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=None if sw is not None else "balanced",
                                                               max_iter=3000)).fit(X[ok], y[ok], **kw)


def stack_one(Xo, Xd, y, fold, folds, Cs=(0.01, 0.1, 1.0), sw=None, n_jobs=8):
    """nested-by-fold LR stacker on the given inputs; C chosen on the nested OOF AUROC. sw: optional training weights
    (already class-balanced) for the stacker."""
    from joblib import Parallel, delayed
    best = None
    for C in Cs:
        ms = Parallel(n_jobs=n_jobs)(delayed(fit_lr)(Xo[fold != k], y[fold != k], C, None if sw is None else sw[fold != k]) for k in folds)
        P = np.full(len(y), np.nan)
        for k, m in zip(folds, ms):
            P[fold == k] = m.predict_proba(Xo[fold == k])[:, 1]
        sc = auroc(y, P)
        if best is None or sc > best[0]:
            best = (sc, C, P, ms)
    sc, C, P, ms = best
    full = fit_lr(Xo, y, C, sw)
    return {"oof_auroc": sc, "C": C, "p_oof": P, "p_dev": full.predict_proba(Xd)[:, 1] if Xd is not None else None,
            "fold_models": dict(zip(folds, ms)), "full_model": full}


def read_run(name, D, tasks=None):
    od = os.path.join(OUT, "runs", name)
    o = pd.read_csv(os.path.join(od, "oof_scores.csv")).set_index("volume").loc[D.vol[D.tr]]
    d = pd.read_csv(os.path.join(od, "dev_scores.csv")).set_index("volume").loc[D.vol[D.dv]]
    return o, d


def stack_weights(D, f, scheme, rows):
    """class-balanced stacker sample weights from make_targets (hard targets only)."""
    t, A, B, _ = make_targets(D, f, scheme, rows)
    w = np.where(t >= 0.5, A, B)
    w[np.isnan(D.Y[rows, FI[f]])] = 0
    return w


def run_stackeval(a):
    """evaluates, per target finding, the re-stack with each candidate new base (and the base alone) on the nested
    train OOF; writes stack_eval/<f>.csv. Never touches dev labels."""
    D = load_all(need_owl=False)
    Zo, Zd, ref_o, _, bases = base_logits(D)
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    rd = os.path.join(OUT, "runs")
    runs = sorted(n for n in os.listdir(rd) if os.path.exists(os.path.join(rd, n, "meta.json")))
    os.makedirs(os.path.join(OUT, "stack_eval"), exist_ok=True)
    for f in (a.findings.split(",") if a.findings else T6):
        fi = FI[f]; y = D.Y[tr, fi]
        prev = os.path.join(OUT, "stack_eval", f"{f}.csv")
        done = pd.read_csv(prev) if os.path.exists(prev) and not a.force else pd.DataFrame(columns=["cand"])
        rows = done.to_dict("records")
        have = set(done["cand"])
        X0 = Zo[:, :, fi]
        if "ref_stack" not in have:
            r0 = stack_one(X0, None, y, fold, D.folds)
            rows.append({"cand": "ref_stack", "base_oof": np.nan, "stack_oof": r0["oof_auroc"], "C": r0["C"],
                         "stack_age_matched": matched_auc(y, r0["p_oof"], D.age[tr]),
                         "ref_file_oof": auroc(y, ref_o[:, fi]), "ref_file_age_matched": matched_auc(y, ref_o[:, fi], D.age[tr])})
        cands = []
        for n in runs:
            m = json.load(open(os.path.join(rd, n, "meta.json")))
            if f in m["tasks"]:
                cands.append(n)
        for n in cands:
            if n in have:
                continue
            o, _ = read_run(n, D)
            z = RM.logit(o[f].values.astype(np.float64))[:, None]
            r = stack_one(np.concatenate([X0, z], 1), None, y, fold, D.folds)
            rows.append({"cand": n, "base_oof": auroc(y, z[:, 0]), "base_age_matched": matched_auc(y, z[:, 0], D.age[tr]),
                         "stack_oof": r["oof_auroc"], "C": r["C"], "stack_age_matched": matched_auc(y, r["p_oof"], D.age[tr])})
            print(f, n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        out = pd.DataFrame(rows)
        ref = out.loc[out.cand == "ref_stack", "stack_oof"].values[0]
        out["delta_vs_ref_stack"] = out["stack_oof"] - ref
        out.sort_values("stack_oof", ascending=False).to_csv(prev, index=False)
        print("==", f, "ref", round(ref, 4)); print(out.sort_values("stack_oof", ascending=False).head(8).to_string())


SW_VARIANTS = {"all": ["w0", "age", "agematch", "unm0.5", "unm0.3", "agematch+unm0.5"],
               "atelectasis": ["atelpe_mask", "atelpe_mask+unm0.5"],
               "lung_nodule": ["nodsmall_dw", "nodsmall_mask", "nodmass_weak", "nodsmall_dw+nodmass_weak"]}


def run_stackx(a):
    """stacker-only variants (no new base): training weights of the stacker (A/B rules) and cross-finding inputs
    (mean base logit of the other 17 findings). nested train OOF only."""
    D = load_all(need_owl=False)
    Zo, Zd, ref_o, _, bases = base_logits(D)
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    os.makedirs(os.path.join(OUT, "stack_eval"), exist_ok=True)
    cross = Zo.mean(1)                                                    # [N_tr, 18]
    for f in (a.findings.split(",") if a.findings else T6):
        fi = FI[f]; y = D.Y[tr, fi]; X0 = Zo[:, :, fi]
        rows = []
        for sw in SW_VARIANTS["all"] + SW_VARIANTS.get(f, []):
            w = None if sw == "w0" else stack_weights(D, f, sw, tr)
            r = stack_one(X0, None, y, fold, D.folds, sw=w)
            rows.append({"variant": "stackw:" + sw, "stack_oof": r["oof_auroc"], "C": r["C"], "age_matched": matched_auc(y, r["p_oof"], D.age[tr])})
            print(f, rows[-1], flush=True)
        Xc = np.concatenate([X0, np.delete(cross, fi, 1)], 1)
        r = stack_one(Xc, None, y, fold, D.folds, Cs=(0.003, 0.01, 0.1))
        rows.append({"variant": "cross17", "stack_oof": r["oof_auroc"], "C": r["C"], "age_matched": matched_auc(y, r["p_oof"], D.age[tr])})
        print(f, rows[-1], flush=True)
        out = pd.DataFrame(rows); out["delta_vs_w0"] = out["stack_oof"] - out["stack_oof"].iloc[0]
        out.to_csv(os.path.join(OUT, "stack_eval", f"{f}__stackx.csv"), index=False)
        print(out.to_string(), flush=True)


def run_greedy(a):
    """per target finding: forward selection of new bases into the stacker on the nested train OOF AUROC (original
    labels), with / without the cross17 inputs; max a.max_extra extras, each must add >= a.min_gain. Writes choice json."""
    D = load_all(need_owl=False)
    Zo, _, _, _, _ = base_logits(D)
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    rd = os.path.join(OUT, "runs")
    import re
    runs = sorted(n for n in os.listdir(rd) if os.path.exists(os.path.join(rd, n, "meta.json")) and not (a.exclude and re.search(a.exclude, n)))
    print("candidate runs:", len(runs), flush=True)
    cross = Zo.mean(1)
    choice, log = {}, {}
    for f in (a.findings.split(",") if a.findings else T6):
        fi = FI[f]; y = D.Y[tr, fi]
        cand = {}
        for n in runs:
            if f in json.load(open(os.path.join(rd, n, "meta.json")))["tasks"]:
                o, _ = read_run(n, D); cand[n] = RM.logit(o[f].values.astype(np.float64))[:, None]
        best_cfg = None
        for use_cross in (False, True):
            X = [Zo[:, :, fi]] + ([np.delete(cross, fi, 1)] if use_cross else [])
            Cs = (0.003, 0.01, 0.1, 1.0) if use_cross else (0.01, 0.1, 1.0)
            cur = stack_one(np.concatenate(X, 1), None, y, fold, D.folds, Cs=Cs, n_jobs=5)["oof_auroc"]
            path = [("start", cur)]; chosen = []
            while len(chosen) < a.max_extra:
                sc = {}
                for n, z in cand.items():
                    if n in chosen:
                        continue
                    sc[n] = stack_one(np.concatenate(X + [cand[c] for c in chosen] + [z], 1), None, y, fold, D.folds, Cs=Cs, n_jobs=5)["oof_auroc"]
                if not sc:
                    break
                nb = max(sc, key=sc.get)
                if sc[nb] - cur < a.min_gain:
                    break
                chosen.append(nb); cur = sc[nb]; path.append((nb, cur))
                print(f, "cross" if use_cross else "plain", path[-1], flush=True)
            cfg = {"extras": chosen, "cross": use_cross, "oof": cur, "path": path}
            log.setdefault(f, []).append(cfg)
            if best_cfg is None or cur > best_cfg["oof"] + (a.min_gain if use_cross else 0):
                best_cfg = cfg
        choice[f] = {"extras": best_cfg["extras"], "cross": best_cfg["cross"]}
        print("==", f, best_cfg, flush=True)
    os.makedirs(os.path.join(OUT, "stack_eval"), exist_ok=True)
    json.dump(choice, open(os.path.join(OUT, "stack_eval", f"choice_{a.tag}.json"), "w"), indent=1)
    json.dump(log, open(os.path.join(OUT, "stack_eval", f"greedy_{a.tag}.json"), "w"), indent=1, default=float)


def run_avg(a):
    """seed / config ensemble: mean of the member runs' probabilities (OOF and dev), common tasks only."""
    D = load_all(need_owl=False)
    names = a.runs.split(",")
    metas = [json.load(open(os.path.join(OUT, "runs", n, "meta.json"))) for n in names]
    tasks = [t for t in metas[0]["tasks"] if all(t in m["tasks"] for m in metas)]
    O = [read_run(n, D) for n in names]
    od = os.path.join(OUT, "runs", a.name); os.makedirs(od, exist_ok=True)
    tr = D.tr
    po = np.mean([o[tasks].values for o, _ in O], 0); pd_ = np.mean([d[tasks].values for _, d in O], 0)
    d = pd.DataFrame(po, columns=tasks); d.insert(0, "fold", D.fold[tr].astype(int)); d.insert(0, "volume", D.vol[tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(pd_, columns=tasks); d.insert(0, "volume", D.vol[D.dv]); d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    meta = {"name": a.name, "tasks": tasks, "ensemble_of": names, "models": "see member runs' model_folds.pt / model_full.pt",
            "oof_auroc": {t: auroc(D.Y[tr, FI[t]], po[:, j]) for j, t in enumerate(tasks)}}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print(a.name, {k: round(v, 4) for k, v in meta["oof_auroc"].items()})


def run_final(a):
    """final 18-class model: the 6 target findings re-stacked with the OOF-chosen extras (choice json), the other 12
    columns = stack_radar5_owl3 unchanged. Reports OOF + dev (ONE dev evaluation) with patient bootstrap CI, paired
    delta vs stack_radar5_owl3, age-matched AUROC, nodule >= 5 mm subset; Platt calibration fitted on train OOF only."""
    from sklearn.linear_model import LogisticRegression
    import owl_probe as OPm
    choice = json.load(open(a.choice))
    D = load_all(need_owl=False)
    Zo, Zd, ref_o, ref_d, bases = base_logits(D)
    tr, dv, fold = D.tr, D.dv, D.fold[D.tr].astype(int)
    Yo, Yd = D.Y[tr], D.Y[dv]
    new_o, new_d = ref_o.copy(), ref_d.copy()
    stackers, info = {}, {}
    cross_o, cross_d = Zo.mean(1), Zd.mean(1)
    for f, c in choice.items():
        fi = FI[f]
        Xo, Xd = [Zo[:, :, fi]], [Zd[:, :, fi]]
        for n in c.get("extras", []):
            o, d = read_run(n, D)
            Xo.append(RM.logit(o[f].values.astype(np.float64))[:, None]); Xd.append(RM.logit(d[f].values.astype(np.float64))[:, None])
        if c.get("cross"):
            Xo.append(np.delete(cross_o, fi, 1)); Xd.append(np.delete(cross_d, fi, 1))
        Xo, Xd = np.concatenate(Xo, 1), np.concatenate(Xd, 1)
        r = stack_one(Xo, Xd, Yo[:, fi], fold, D.folds, Cs=(0.003, 0.01, 0.1, 1.0) if c.get("cross") else (0.01, 0.1, 1.0))
        new_o[:, fi], new_d[:, fi] = r["p_oof"], r["p_dev"]
        stackers[f] = {"fold_models": r["fold_models"], "full_model": r["full_model"], "C": r["C"],
                       "inputs": bases + c.get("extras", []) + (["cross17 (mean base logit of the other 17 findings)"] if c.get("cross") else [])}
        info[f] = {"C": r["C"], "extras": c.get("extras", []), "cross": bool(c.get("cross")), "oof": r["oof_auroc"]}
        print(f, info[f], flush=True)
    od = os.path.join(OUT, "final", a.tag); os.makedirs(os.path.join(od, "calibrated"), exist_ok=True)
    pickle.dump({"stackers": stackers, "unchanged_from": STACK_REF, "findings": FINDINGS}, open(os.path.join(od, "stackers_6.pkl"), "wb"))
    for nm, P, rows in (("oof_scores.csv", new_o, tr), ("dev_scores.csv", new_d, dv)):
        d = pd.DataFrame(P, columns=FINDINGS); d.insert(0, "volume", D.vol[rows])
        if nm.startswith("oof"):
            d.insert(1, "fold", fold)
        d.to_csv(os.path.join(od, nm), index=False, float_format="%.6f")
    # Platt on train OOF only
    platt, co, cd = {}, new_o.copy(), new_d.copy()
    for fi, f in enumerate(FINDINGS):
        ok = ~np.isnan(Yo[:, fi])
        m = LogisticRegression(C=1e6, max_iter=2000).fit(RM.logit(new_o[ok, fi])[:, None], Yo[ok, fi])
        platt[f] = {"a": float(m.coef_[0, 0]), "b": float(m.intercept_[0])}
        co[:, fi] = m.predict_proba(RM.logit(new_o[:, fi])[:, None])[:, 1]; cd[:, fi] = m.predict_proba(RM.logit(new_d[:, fi])[:, None])[:, 1]
    for nm, P, rows in (("scores_train_oof_prob.csv", co, tr), ("scores_dev_prob.csv", cd, dv)):
        d = pd.DataFrame(P, columns=FINDINGS); d.insert(0, "volume", D.vol[rows]); d.to_csv(os.path.join(od, "calibrated", nm), index=False, float_format="%.6f")
    # metrics
    Wd = RM.boot_weights(D.pid[dv], 1000, 1, "cpu")
    Bn, Br = RM.boot_all(Yd, new_d, Wd), RM.boot_all(Yd, ref_d, Wd)
    Wo = RM.boot_weights(D.pid[tr], 1000, 0, "cpu")
    Bno, Bro = RM.boot_all(Yo, new_o, Wo), RM.boot_all(Yo, ref_o, Wo)
    pct = lambda x: np.nanpercentile(x, [2.5, 97.5], axis=0)
    ax = D.aux
    rows = []
    for fi, f in enumerate(FINDINGS):
        r = {"finding": f, "zh": ZH[f], "changed": f in choice}
        for s_, Y, Pn, Pr, B1, B0, idx in (("oof", Yo, new_o, ref_o, Bno, Bro, tr), ("dev", Yd, new_d, ref_d, Bn, Br, dv)):
            r[f"{s_}_ref"] = auroc(Y[:, fi], Pr[:, fi]); r[f"{s_}_new"] = auroc(Y[:, fi], Pn[:, fi])
            lo, hi = pct(B1[:, fi]); r[f"{s_}_new_ci"] = (lo, hi)
            dl = B1[:, fi] - B0[:, fi]; r[f"{s_}_delta"] = r[f"{s_}_new"] - r[f"{s_}_ref"]; r[f"{s_}_delta_ci"] = tuple(pct(dl))
            r[f"{s_}_agem_ref"] = matched_auc(Y[:, fi], Pr[:, fi], D.age[idx]); r[f"{s_}_agem_new"] = matched_auc(Y[:, fi], Pn[:, fi], D.age[idx])
            ok = ~np.isnan(Y[:, fi])
            r[f"{s_}_ece_cal"] = RM.ece(Y[:, fi], (co if s_ == "oof" else cd)[:, fi])
            if f == "lung_nodule":
                mm = ax["nod_mm"].values[idx].astype(float)
                ysub = Y[:, fi].copy(); ysub[(ysub == 1) & ~(mm >= 5)] = np.nan
                r[f"{s_}_ge5_ref"] = auroc(ysub, Pr[:, fi]); r[f"{s_}_ge5_new"] = auroc(ysub, Pn[:, fi])
                r[f"{s_}_ge5_npos"] = int(np.nansum(ysub))
        rows.append(r)
    R = pd.DataFrame(rows)
    mac = {}
    for s_, B1, B0, Y, Pn, Pr in (("oof", Bno, Bro, Yo, new_o, ref_o), ("dev", Bn, Br, Yd, new_d, ref_d)):
        mac[s_] = {"ref": float(np.nanmean(R[f"{s_}_ref"])), "new": float(np.nanmean(R[f"{s_}_new"])),
                   "new_ci": [float(x) for x in pct(np.nanmean(B1, 1))], "delta_ci": [float(x) for x in pct(np.nanmean(B1, 1) - np.nanmean(B0, 1))],
                   "agem_ref": float(np.nanmean(R[f"{s_}_agem_ref"])), "agem_new": float(np.nanmean(R[f"{s_}_agem_new"])),
                   "t6_ref": float(R.loc[R.changed, f"{s_}_ref"].mean()), "t6_new": float(R.loc[R.changed, f"{s_}_new"].mean())}
    R.to_csv(os.path.join(od, "per_finding.csv"), index=False)
    meta = {"tag": a.tag, "choice": choice, "info": info, "macro": mac, "platt": platt, "ref": STACK_REF,
            "protocol": "choices on train 5-fold OOF (original v6 labels); dev evaluated once here; test_locked never read",
            "bootstrap": "patient bootstrap 1000 (RM.boot_weights seed 0 OOF / 1 dev); delta = paired"}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1, ensure_ascii=False, default=float)
    fm = RM.fm
    L = [f"# opt6 final ({a.tag})", "", "| 疾病 | 改動 | OOF 原 | OOF 新 | OOF Δ [95% CI] | dev 原 | dev 新 [95% CI] | dev Δ [95% CI] | dev 年齡配對 原→新 |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in R.iterrows():
        L.append(f"| {r.zh} | {'是' if r.changed else ''} | {fm(r.oof_ref)} | {fm(r.oof_new)} | {fm(r.oof_delta, True)} [{fm(r.oof_delta_ci[0], True)}, {fm(r.oof_delta_ci[1], True)}] | "
                 f"{fm(r.dev_ref)} | {fm(r.dev_new)} [{fm(r.dev_new_ci[0])}, {fm(r.dev_new_ci[1])}] | {fm(r.dev_delta, True)} [{fm(r.dev_delta_ci[0], True)}, {fm(r.dev_delta_ci[1], True)}] | {fm(r.dev_agem_ref)}→{fm(r.dev_agem_new)} |")
    for s_ in ("oof", "dev"):
        m = mac[s_]
        L.append(f"\n{s_} macro: 原 {fm(m['ref'])} → 新 {fm(m['new'])} [{fm(m['new_ci'][0])}, {fm(m['new_ci'][1])}]，Δ [{fm(m['delta_ci'][0], True)}, {fm(m['delta_ci'][1], True)}]；"
                 f"6 類平均 {fm(m['t6_ref'])} → {fm(m['t6_new'])}；年齡配對 macro {fm(m['agem_ref'])} → {fm(m['agem_new'])}")
    if "oof_ge5_new" in R:
        r = R[R.finding == "lung_nodule"].iloc[0]
        L.append(f"\n肺結節 ≥5mm 子集（陽性只留 ≥5 mm）：OOF {fm(r.oof_ge5_ref)}→{fm(r.oof_ge5_new)}（{r.oof_ge5_npos} 陽性）；dev {fm(r.dev_ge5_ref)}→{fm(r.dev_ge5_new)}（{r.dev_ge5_npos} 陽性）")
    open(os.path.join(od, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def run_xeval(a):
    """cross evaluation: score files of several models against ONE label file (train OOF + dev rows only), patient
    bootstrap CI on dev and paired delta vs the first model. Used for (c) v6.1-trained / v6-evaluated."""
    import owl_probe as OPm
    D = load_all(need_owl=False)
    lp = a.labels
    keepv = set(D.vol)
    vcol = pd.read_csv(lp, usecols=["volume"])["volume"]
    lab = pd.read_csv(lp, skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keepv]).set_index("volume").loc[D.vol]
    Y = lab[FINDINGS].values.astype(np.float64)
    tr, dv = D.tr, D.dv
    names = a.models.split(",")
    P = {n: (OPm.read_any(n, D.vol[tr]), OPm.read_any(n, D.vol[dv])) for n in names}
    Wd = RM.boot_weights(D.pid[dv], 1000, 1, "cpu")
    B = {n: RM.boot_all(Y[dv], P[n][1], Wd) for n in names}
    pct = lambda x: np.nanpercentile(x, [2.5, 97.5])
    rows = []
    for n in names:
        po, pdv = P[n]
        r = {"model": n, "oof_macro": float(np.nanmean([auroc(Y[tr, f], po[:, f]) for f in range(len(FINDINGS))])),
             "dev_macro": float(np.nanmean([auroc(Y[dv, f], pdv[:, f]) for f in range(len(FINDINGS))])),
             "dev_ci": [float(x) for x in pct(np.nanmean(B[n], 1))],
             "dev_delta_vs_first_ci": [float(x) for x in pct(np.nanmean(B[n], 1) - np.nanmean(B[names[0]], 1))],
             "dev_agem_macro": float(np.nanmean([matched_auc(Y[dv, f], pdv[:, f], D.age[dv]) for f in range(len(FINDINGS))])),
             "per_finding": {f: {"oof": auroc(Y[tr, i], po[:, i]), "dev": auroc(Y[dv, i], pdv[:, i]),
                                 "dev_delta_ci": [float(x) for x in pct(B[n][:, i] - B[names[0]][:, i])]} for i, f in enumerate(FINDINGS)}}
        rows.append(r)
        print(n, round(r["oof_macro"], 4), round(r["dev_macro"], 4), np.round(r["dev_ci"], 4), np.round(r["dev_delta_vs_first_ci"], 4), flush=True)
    json.dump({"labels": lp, "models": rows}, open(a.out, "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("head")
    h.add_argument("--name", required=True); h.add_argument("--tasks", required=True)
    h.add_argument("--head", default="mean"); h.add_argument("--w", default="w0"); h.add_argument("--std", default="unit")
    h.add_argument("--trachea", action="store_true"); h.add_argument("--device", default="cuda")
    h.add_argument("--gpu_gb", type=float, default=2.5); h.add_argument("--force", action="store_true")
    h.add_argument("--lr", type=float, default=1e-3); h.add_argument("--wds", default="1e-3,1e-2")
    h.add_argument("--ckpts", default="2,4,6,8,12,16,20,30"); h.add_argument("--solver", default="sgd")
    h.add_argument("--hid", type=int, default=128); h.add_argument("--seed", type=int, default=0)
    h.add_argument("--lams", default="")
    av = sp.add_parser("avg"); av.add_argument("--name", required=True); av.add_argument("--runs", required=True)
    s = sp.add_parser("stackeval"); s.add_argument("--findings", default=""); s.add_argument("--force", action="store_true")
    x = sp.add_parser("stackx"); x.add_argument("--findings", default="")
    gr = sp.add_parser("greedy"); gr.add_argument("--findings", default=""); gr.add_argument("--tag", default="v1")
    gr.add_argument("--max_extra", type=int, default=3); gr.add_argument("--exclude", default=""); gr.add_argument("--min_gain", type=float, default=0.0005)
    xe = sp.add_parser("xeval"); xe.add_argument("--labels", required=True); xe.add_argument("--models", required=True); xe.add_argument("--out", required=True)
    fn = sp.add_parser("final"); fn.add_argument("--choice", required=True); fn.add_argument("--tag", default="v1")
    a = ap.parse_args()
    {"head": run_head, "stackeval": run_stackeval, "stackx": run_stackx, "final": run_final, "greedy": run_greedy, "avg": run_avg, "xeval": run_xeval}[a.cmd](a)


if __name__ == "__main__":
    main()
