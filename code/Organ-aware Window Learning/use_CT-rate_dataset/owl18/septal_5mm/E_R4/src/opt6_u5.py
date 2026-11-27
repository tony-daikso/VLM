#!/usr/bin/env python3
"""U5 (CT-RATE all5mm): copy of A6000-backup ctrate_owl18/opt6/opt6.py, `head` + `avg` sub-commands only.

Changes vs the original (logic, folds, hyper-parameters, seeds, OOF / refit-on-train-predict-dev and output format are
UNCHANGED; only I/O is patched):
  * feature / label / output paths come from CLI flags (or env) instead of the fixed A6000 ROOT:
      --emb_matrix  OWL cache npz (E [N,16,4,448] fp16, P [N,16], vol, units)  (rows must equal --split order)
      --owl_emb_dir per-window emb dir (emb/<window_key>/<volume>.npz); used to build --emb_matrix if it does not exist
                    (only the listed train/dev files are opened; the directory is never listed)
      --radar_h5    RADAR h5 (volume_name, whole_emb, organ_emb, organ_present); only the train/dev rows are read
      --split       split_traindev.csv (volume, split, fold, patient_id, age), train + dev rows only
      --labels      labels_traindev.csv (volume + 18 v6 findings), train + dev rows only
      --aux         opt6_aux_traindev.csv
      --out_dir     runs are written to <out_dir>/<name>/
  * new sub-command `matrix`: builds the OWL cache from --owl_emb_dir (owl_probe.load_matrix logic).
  * load_rows (owl_probe) replaced by the split/labels files above (same rows, same order: asserted against the cache);
    the original listed the emb directories and read the full split / label files.
  * RADAR h5: rows read by sorted index (train/dev only) instead of reading every row; values identical.
  * stack / greedy / final / xeval sub-commands removed (not part of the head re-extraction).
test_locked / official validation: never opened.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
from make_labels_split import FINDINGS, ZH  # noqa: E402,F401
from radar_probe import auroc, matched_auc  # noqa: E402

PATHS = {}                                     # filled by main() from the CLI

T6 = ["lung_nodule", "pulmonary_fibrotic_sequela", "atelectasis", "bronchiectasis", "peribronchial_thickening", "emphysema"]
FI = {f: i for i, f in enumerate(FINDINGS)}
UNITS_KEEP = [0, 1, 2, 3, 4, 9]          # 5 lobes + trachea (cache order = organ_map_chest.yaml)
LOBES = [0, 1, 2, 3, 4]; LEFT = [0, 1]; RIGHT = [2, 3, 4]; TRACHEA = 5
SEED, BS = 0, 256
CKPTS = [2, 4, 6, 8, 12, 16, 20, 30]
WDS = [1e-3, 1e-2]
LR = 1e-3

# ------------------------------------------------------------------------------------------------------------ data
def load_rows():
    """same rows / order / fields as owl_probe.load_rows (train + dev of split.csv in RADAR order, all windows present)."""
    from types import SimpleNamespace
    td = pd.read_csv(PATHS["split"])
    assert set(td["split"]) <= {"train", "dev"}, "split file must hold train/dev rows only"
    lab = pd.read_csv(PATHS["labels"]).set_index("volume")
    assert set(td["volume"]) <= set(lab.index)                         # split may be the OWL-available subset (matrix cmd)
    lab = lab.loc[td["volume"]]
    D = SimpleNamespace(vol=td["volume"].values, S=td["split"].values.copy(), fold=td["fold"].values.copy(),
                        age=td["age"].values.astype(float), pid=td["patient_id"].values,
                        Y=lab[FINDINGS].values.astype(np.float32))
    D.tr = np.where(D.S == "train")[0]
    D.dv = np.where(D.S == "dev")[0]
    D.folds = sorted(set(D.fold[D.tr].astype(int)))
    return D


WKEYS = ["baseline", "lung_L-600_W1500", "mediastinal_L40_W400", "bone_L400_W1800"]   # owl_probe.load_cfg().wkeys


def build_emb_matrix(emb_dir, vols, cache):
    """owl_probe.load_matrix (unchanged logic): E [N,U,W,D] fp16, P [N,U] bool from emb/<wkey>/<vol>.npz."""
    from concurrent.futures import ThreadPoolExecutor
    z0 = np.load(os.path.join(emb_dir, WKEYS[0], vols[0] + ".npz"))
    units, (U, Dd) = [str(u) for u in z0["organ_names"]], z0["emb"].shape
    E = np.zeros((len(vols), U, len(WKEYS), Dd), np.float16)
    P = np.zeros((len(vols), U), bool)
    miss = []

    def one(i):
        for w, k in enumerate(WKEYS):
            p = os.path.join(emb_dir, k, vols[i] + ".npz")
            if not os.path.exists(p):
                miss.append((vols[i], k)); return
            z = np.load(p)
            assert [str(u) for u in z["organ_names"]] == units
            E[i, :, w] = z["emb"]
            if w == 0:
                P[i] = z["organ_present"]
    t = time.time()
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, range(len(vols))))
    assert not miss, f"{len(miss)} missing OWL files, e.g. {miss[:3]}"
    print(f"assembled {E.shape} in {time.time() - t:.0f}s", flush=True)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, E=E, P=P, vol=np.array(vols, dtype=str), units=np.array(units, dtype=str))


def run_matrix(a):
    """U5: assemble the OWL cache from --owl_emb_dir for the --split rows (owl_probe.load_rows / load_matrix semantics:
    rows without every window file are dropped). Writes --emb_matrix and, if rows were dropped, <split>_owl.csv (use it
    as --split for every head so OWL and RADAR heads share the same rows, as in the original)."""
    td = pd.read_csv(PATHS["split"])
    assert set(td["split"]) <= {"train", "dev"}
    ok = np.array([all(os.path.exists(os.path.join(PATHS["owl_emb_dir"], k, v + ".npz")) for k in WKEYS) for v in td["volume"]])
    print(f"OWL files complete for {ok.sum()}/{len(ok)} train/dev rows", flush=True)
    if not ok.all():
        td = td[ok].reset_index(drop=True)
        p = PATHS["split"][:-4] + "_owl.csv"; td.to_csv(p, index=False)
        print("missing:", int((~ok).sum()), "-> use --split", p, flush=True)
    build_emb_matrix(PATHS["owl_emb_dir"], list(td["volume"]), PATHS["emb_matrix"])


def load_all(need_owl=True, need_radar=False):
    D = load_rows()
    aux = pd.read_csv(PATHS["aux"]).set_index("volume").loc[D.vol]
    D.aux = aux
    g = aux["kgroup"].fillna("unknown").values
    D.kg_names = sorted(set(g)); D.kg = np.array([D.kg_names.index(x) for x in g])
    if need_owl:
        if not os.path.exists(PATHS["emb_matrix"]):
            assert PATHS.get("owl_emb_dir"), "no --emb_matrix cache and no --owl_emb_dir"
            build_emb_matrix(PATHS["owl_emb_dir"], list(D.vol), PATHS["emb_matrix"])
        z = np.load(PATHS["emb_matrix"])
        assert (z["vol"] == np.asarray(D.vol, dtype=str)).all()
        D.E = z["E"][:, UNITS_KEEP]                                     # [N,6,4,448] fp16
        D.P = z["P"][:, UNITS_KEEP].astype(np.float32)
    if need_radar:
        import h5py
        with h5py.File(PATHS["radar_h5"], "r") as h:
            vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
            pos = pd.Series(np.arange(len(vn)), index=vn).loc[D.vol].values
            o = np.argsort(pos); sp = pos[o]                               # U5: read only these rows (sorted index)
            W = np.empty((len(pos), h["whole_emb"].shape[1]), h["whole_emb"].dtype); W[o] = h["whole_emb"][sp]
            Pm = np.empty((len(pos), h["organ_present"].shape[1]), h["organ_present"].dtype); Pm[o] = h["organ_present"][sp]
            keep = np.where(Pm[D.tr].mean(0) >= 0.5)[0]
            Eo = np.empty((len(pos), len(keep), h["organ_emb"].shape[2]), h["organ_emb"].dtype)
            for i in range(0, len(sp), 2048):
                Eo[o[i:i + 2048]] = h["organ_emb"][sp[i:i + 2048]][:, keep]
        D.RW, D.RE, D.RP = W.astype(np.float16), Eo.astype(np.float16), Pm[:, keep].astype(np.float32)
        D.radar_keep = keep
    return D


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
    od = os.path.join(PATHS["out_dir"], a.name)
    if os.path.exists(os.path.join(od, "meta.json")) and not a.force:
        print("skip (done)", a.name); return
    os.makedirs(od, exist_ok=True)
    # U5: an rflat head never uses the OWL features (only G["E"].shape for Din, ignored by Head("rflat")); without
    # --emb_matrix a zero placeholder is used so the RADAR heads do not wait for the OWL extraction.
    owl_ok = bool(PATHS["emb_matrix"]) and (os.path.exists(PATHS["emb_matrix"]) or bool(PATHS.get("owl_emb_dir")))
    D = load_all(need_owl=(a.head != "rflat") or owl_ok, need_radar=a.head in ("rflat", "mean_r"))
    if not hasattr(D, "E"):
        D.E = np.zeros((len(D.vol), 1, 4, 448), np.float16); D.P = np.zeros((len(D.vol), 1), np.float32)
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


def read_run(name, D, tasks=None):
    od = os.path.join(PATHS["out_dir"], name)
    o = pd.read_csv(os.path.join(od, "oof_scores.csv")).set_index("volume").loc[D.vol[D.tr]]
    d = pd.read_csv(os.path.join(od, "dev_scores.csv")).set_index("volume").loc[D.vol[D.dv]]
    return o, d


def run_avg(a):
    """seed / config ensemble: mean of the member runs' probabilities (OOF and dev), common tasks only."""
    D = load_all(need_owl=False)
    names = a.runs.split(",")
    metas = [json.load(open(os.path.join(PATHS["out_dir"], n, "meta.json"))) for n in names]
    tasks = [t for t in metas[0]["tasks"] if all(t in m["tasks"] for m in metas)]
    O = [read_run(n, D) for n in names]
    od = os.path.join(PATHS["out_dir"], a.name); os.makedirs(od, exist_ok=True)
    tr = D.tr
    po = np.mean([o[tasks].values for o, _ in O], 0); pd_ = np.mean([d[tasks].values for _, d in O], 0)
    d = pd.DataFrame(po, columns=tasks); d.insert(0, "fold", D.fold[tr].astype(int)); d.insert(0, "volume", D.vol[tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(pd_, columns=tasks); d.insert(0, "volume", D.vol[D.dv]); d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    meta = {"name": a.name, "tasks": tasks, "ensemble_of": names, "models": "see member runs' model_folds.pt / model_full.pt",
            "oof_auroc": {t: auroc(D.Y[tr, FI[t]], po[:, j]) for j, t in enumerate(tasks)}}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print(a.name, {k: round(v, 4) for k, v in meta["oof_auroc"].items()})


def main():
    ap = argparse.ArgumentParser()
    for k in ("emb_matrix", "owl_emb_dir", "radar_h5", "split", "labels", "aux", "out_dir"):
        ap.add_argument("--" + k, default=os.environ.get("U5_" + k.upper(), ""))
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
    sp.add_parser("matrix")
    a = ap.parse_args()
    for k in (("split", "emb_matrix", "owl_emb_dir") if a.cmd == "matrix" else ("split", "labels", "aux", "out_dir")):
        assert getattr(a, k), f"--{k} is required"
    PATHS.update({k: getattr(a, k) for k in ("emb_matrix", "owl_emb_dir", "radar_h5", "split", "labels", "aux", "out_dir")})
    if a.cmd == "head":
        need_r = a.head in ("rflat", "mean_r")
        assert PATHS["emb_matrix"] or a.head == "rflat", "--emb_matrix is required for OWL heads"
        assert PATHS["radar_h5"] or not need_r, "--radar_h5 is required for rflat / mean_r"
    if a.cmd == "matrix":
        return run_matrix(a)
    os.makedirs(PATHS["out_dir"], exist_ok=True)
    {"head": run_head, "avg": run_avg}[a.cmd](a)


if __name__ == "__main__":
    main()
