#!/usr/bin/env python3
"""OWL multi-window organ probes (Merlin mw_exp/src/probe.py E0-E4 + E3_late) ported to the CT-RATE 18 chest findings.

Features: frozen TS-encoder organ embeddings emb/<window_key>/<volume>.npz (owl18/src/extract.py format:
emb [U=16, D=448] fp16 per window, organ_present [U]); 4 windows baseline / lung / mediastinal / bone.
Model: the Merlin Probe class, copied unchanged (one linear head per finding, findings trained jointly,
class-balanced BCE, NaN labels masked; finding -> units from finding_organ_map_chest.yaml, mean over present units
+ fraction present, or `agg: max` = MIL max over units). Experiments as in Merlin:
  E0 baseline window | E1_<w> single window | E2 concat of all windows | E3 per-unit softmax window gate (shared by the
  findings of a unit) | E3_late one head per window, logits mixed by the per-unit gate | E4 fixed radiologist preset.
Standardisation (Merlin --standardize): z-score per (window, dim) over the present units of the FITTING rows only
(refitted inside every fold); absent units stay 0.

Protocol = RADAR radar_models.py (same split.csv folds, same labels, same report code):
  - rows filtered by split.csv BEFORE labels are read; only train / dev labels are read. test_locked is never loaded
    (and has no OWL features).
  - every (lr, wd) x epoch checkpoint scored by the train 5-fold OOF macro AUROC (v6 labels); the best is chosen on
    OOF only. Fold models at the chosen checkpoint are kept (their predictions = the saved OOF). The full-train refit
    scores dev once.
  - --agg yaml | mean | max: unit aggregation (yaml = as in finding_organ_map_chest.yaml; mean = all mean;
    max = MIL max for every finding with >= 2 units). `select-agg` picks per finding the variant with the best OOF.
Debug mode (--debug): only train rows; fold 4 is relabelled as a pseudo-dev split (4-fold OOF on folds 0-3).
The real dev split is not read in debug mode.

Sub-commands: cache | probe | select-agg | stack | report

U4 copy (all5mm/heads/U4_owl_probe/src, 2026-11-19): logic unchanged; only paths made configurable:
  --root (label root: data/split.csv + data/labels_disease18.csv, radar_models/ for stack/report),
  --split / --labels (override), --emb-dir (emb/<window_key>/<vol>.npz), --matrix (prebuilt emb_matrix.npz instead of
  reading emb/), --out-dir (replaces <root>/owl_probe/<tag>), --config-dir (default: config/ next to this file),
  --fixed-hp-from <runs dir> (v6.1 mode of opt6/v6/retrain_v61.py: lr/wd/epochs fixed to <runs dir>/<name>/meta.json).
  helper modules (make_labels_split, radar_probe, radar_models) are the copies next to this file.
"""
import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("OWL_ROOT") or "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18"   # v6 label root
OP = os.path.join(ROOT, "owl_probe")
CFG_DIR = os.path.join(HERE, "config")
SPLIT = os.path.join(ROOT, "data", "split.csv")
LABELS = os.path.join(ROOT, "data", "labels_disease18.csv")
OUT_DIR = None          # --out-dir
MATRIX = None           # --matrix
sys.path.insert(0, HERE)
from make_labels_split import FINDINGS, ZH  # noqa: E402
from radar_probe import auroc, matched_auc  # noqa: E402
import radar_models as RM  # noqa: E402  (boot_weights, boot_all, ece, fm, logit, STACK_GRID, balanced_w)

SEED, NF, BS, N_BOOT = 0, len(FINDINGS), 256, 1000
LRS = [1e-4, 1e-3, 1e-2]
WDS = [0.0, 1e-4, 1e-3]
WDS_WIDE = [1e-4, 1e-3, 1e-2]          # Merlin: concat / late use the wider wd grid
CKPTS = [2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60]
QUICK = dict(lrs=[1e-3], wds=[1e-4], ckpts=[2, 5, 10])
FOCUS = ["lung_nodule", "pulmonary_fibrotic_sequela", "atelectasis", "bronchiectasis", "peribronchial_thickening", "emphysema"]
RADAR_REF = {"lin_gate": "RADAR 線性 organ_gate", "stack": "RADAR 堆疊"}
EXP_ZH = {"E0": "E0 單窗（baseline）", "E1_lung": "E1 單窗（肺窗）", "E1_mediastinal": "E1 單窗（縱膈窗）", "E1_bone": "E1 單窗（骨窗）",
          "E2": "E2 多窗 concat", "E3": "E3 器官窗 gate", "E3_late": "E3_late 每窗頭＋gate", "E4": "E4 固定 preset"}
AGG_ZH = {"yaml": "設定檔（混合）", "mean": "全平均", "max": "全 MIL max", "sel": "逐類平均／max 依 OOF 選"}


# ----------------------------------------------------------------------------------------------------------- config
def window_key(name, win):
    """same as owl18/src/extract.py"""
    if win.get("type") == "baseline":
        return "baseline"
    return f"{name}_L{win['level']:g}_W{win['width']:g}"


def load_cfg():
    c = CFG_DIR
    w = yaml.safe_load(open(os.path.join(c, "windows_chest.yaml")))
    cfg = SimpleNamespace(windows=w["windows"], presets=w.get("presets", {}),
                          organ_map=yaml.safe_load(open(os.path.join(c, "organ_map_chest.yaml"))),
                          finding_map=yaml.safe_load(open(os.path.join(c, "finding_organ_map_chest.yaml"))))
    cfg.wins = list(cfg.windows)
    cfg.wkeys = [window_key(n, x) for n, x in cfg.windows.items()]
    assert set(cfg.finding_map) == set(FINDINGS)
    return cfg


def out_root(a):
    return OUT_DIR or os.path.join(OP, a.tag)


# ----------------------------------------------------------------------------------------------------------- data
def load_rows(emb_dir, wkeys, debug=False):
    """train + dev rows of split.csv (RADAR order) that have every window file. Labels: train / dev rows only
    (the labels CSV is read with every other row skipped). debug: train rows only, fold 4 -> pseudo 'dev'."""
    spl = pd.read_csv(SPLIT)
    td = spl[spl["split"].isin(["train"] if debug else ["train", "dev"])].reset_index(drop=True)
    have = None
    if MATRIX:                           # U4: volumes of the prebuilt matrix (= the volumes that had every window file)
        have = set(np.load(MATRIX, allow_pickle=False)["vol"].tolist())
    for k in ([] if MATRIX else wkeys):
        s = {f[:-4] for f in os.listdir(os.path.join(emb_dir, k)) if f.endswith(".npz") and not f.endswith(".tmp.npz")}
        have = s if have is None else have & s
    missing = sorted(set(td["volume"]) - have)
    td = td[td["volume"].isin(have)].reset_index(drop=True)
    lp = LABELS
    keepv = set(td["volume"])
    vcol = pd.read_csv(lp, usecols=["volume"])["volume"]
    lab = pd.read_csv(lp, skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keepv])
    assert len(lab) == len(td) and set(lab["volume"]) == keepv
    lab = lab.set_index("volume").loc[td["volume"]]
    S, fold = td["split"].values.copy(), td["fold"].values.copy()
    if debug:
        f = fold.astype(int)
        S[f == 4] = "dev"
    D = SimpleNamespace(vol=td["volume"].values, S=S, fold=fold, age=td["age"].values.astype(float), pid=td["patient_id"].values,
                        Y=lab[FINDINGS].values.astype(np.float32), Yoff=lab[["off_" + f for f in FINDINGS]].values.astype(np.float32),
                        missing=missing, debug=debug)
    D.tr = np.where(D.S == "train")[0]
    D.dv = np.where(D.S == "dev")[0]
    D.folds = sorted(set(D.fold[D.tr].astype(int)))
    return D


def load_matrix(emb_dir, wkeys, vols, cache):
    """E [N, U, W, D] fp16, P [N, U] bool; cached as npz keyed by the volume list."""
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if len(z["vol"]) == len(vols) and (z["vol"] == np.asarray(vols, dtype=str)).all():
            return z["E"], z["P"], list(z["units"])
        if MATRIX:                       # U4: prebuilt matrix with other row order / superset -> reindex
            ix = pd.Series(np.arange(len(z["vol"])), index=z["vol"]).loc[list(vols)].values
            return z["E"][ix], z["P"][ix], list(z["units"])
    z0 = np.load(os.path.join(emb_dir, wkeys[0], vols[0] + ".npz"))
    units, (U, Dd) = [str(u) for u in z0["organ_names"]], z0["emb"].shape
    E = np.zeros((len(vols), U, len(wkeys), Dd), np.float16)
    P = np.zeros((len(vols), U), bool)

    def one(i):
        for w, k in enumerate(wkeys):
            z = np.load(os.path.join(emb_dir, k, vols[i] + ".npz"))
            assert [str(u) for u in z["organ_names"]] == units
            E[i, :, w] = z["emb"]
            if w == 0:
                P[i] = z["organ_present"]
    t = time.time()
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, range(len(vols))))
    print(f"assembled {E.shape} in {time.time() - t:.0f}s", flush=True)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, E=E, P=P, vol=np.array(vols, dtype=str), units=np.array(units, dtype=str))
    return E, P, units


def get_data(a, cfg):
    D = load_rows(a.emb_dir, cfg.wkeys, a.debug)
    E, P, units = load_matrix(a.emb_dir, cfg.wkeys, D.vol, MATRIX or os.path.join(out_root(a), "cache", "emb_matrix.npz"))
    assert list(cfg.organ_map) == units, "unit order differs from organ_map_chest.yaml"
    return D, E, P, units


class Feat:
    """standardised OWL input; statistics fitted on the fitting rows only.
    std='pooled' (Merlin): per (window, dim) over the present units; std='unit': per (unit, window, dim)."""

    def __init__(self, E, P, std="pooled"):
        self.E, self.P, self.std = E, P, std          # E fp16 [N,U,W,D], P float [N,U] (device)

    @torch.no_grad()
    def fit(self, idx):
        U, W, Dd = self.E.shape[1:]
        sh = (U, W, Dd) if self.std == "unit" else (W, Dd)
        s = torch.zeros(sh, dtype=torch.float64, device=self.E.device); ss = torch.zeros_like(s)
        n = torch.zeros(U if self.std == "unit" else 1, dtype=torch.float64, device=self.E.device)
        for i in range(0, len(idx), 2048):
            c = idx[i:i + 2048]
            e, p = self.E[c].double(), self.P[c].double()
            if self.std == "unit":
                s += (e * p[..., None, None]).sum(0); ss += (e ** 2 * p[..., None, None]).sum(0); n += p.sum(0)
            else:
                s += (e * p[..., None, None]).sum((0, 1)); ss += (e ** 2 * p[..., None, None]).sum((0, 1)); n += p.sum()
        nn_ = n.clamp(min=1).view(-1, 1, 1) if self.std == "unit" else n.clamp(min=1)
        mu = s / nn_
        var = (ss / nn_ - mu ** 2) * (nn_ / (nn_ - 1).clamp(min=1))
        self.mu, self.sd = mu.float(), var.clamp(min=0).sqrt().float().clamp(min=1e-6)
        return self

    def stats(self):
        return {"mu": self.mu.cpu(), "sd": self.sd.cpu(), "std": self.std}

    def set_stats(self, st):
        self.mu, self.sd = st["mu"].to(self.E.device), st["sd"].to(self.E.device)

    def __call__(self, idx):
        p = self.P[idx]
        e = (self.E[idx].float() - self.mu) / self.sd * (p[..., None, None] > 0)
        return e, p


# ----------------------------------------------------------------------------------------------------------- model
class Probe(nn.Module):
    """copied unchanged from Merlin mw_exp/src/probe.py.
    modes: single | concat | gate (E3: weighted sum of window embeddings) | preset |
    late (E3_late: one linear head per window, logits mixed by the per-organ window gate) |
    randfeat (E0_rf capacity control: baseline + fixed random ReLU features, same width as concat)."""

    def __init__(self, mode, U, W, D, finding_units, win_idx=None, preset_idx=None, n_rf=0, seed=0, finding_sites=None):
        """finding_sites: per finding None (mean over units) or a list of unit-index lists (sites) -> MIL max."""
        super().__init__()
        fs = finding_sites or [None] * len(finding_units)
        self.fm = [f for f, x in enumerate(fs) if x is not None]          # MIL findings
        if self.fm:
            S = max(len(fs[f]) for f in self.fm)
            site_of = torch.full((len(self.fm), U), -1, dtype=torch.long)
            for i, f in enumerate(self.fm):
                for k, us in enumerate(fs[f]):
                    site_of[i, us] = k
            self.register_buffer("site_of", site_of)                       # [Fm,U], -1 = not a unit of f
            self.register_buffer("site_ok", torch.tensor([[k < len(fs[f]) for k in range(S)] for f in self.fm]))
            dsh = (W, D + 1) if mode == "late" else ({"concat": W * D, "randfeat": D + n_rf}.get(mode, D) + 1,)
            self.ws = nn.Parameter(torch.randn(len(self.fm), S, *dsh) * 0.01)   # one shared head per site
            self.ub = nn.Parameter(torch.zeros(len(self.fm), U))                # per-unit bias
            self.sn = nn.Parameter(torch.zeros(len(self.fm), S))                # site with no present unit
            self.bm = nn.Parameter(torch.zeros(len(self.fm)))
        self.mode, self.win_idx = mode, win_idx
        self.register_buffer("preset_idx", torch.tensor(preset_idx if preset_idx is not None else [0] * U))
        self.fu = finding_units
        Fn = len(finding_units)
        din = {"concat": W * D, "randfeat": D + n_rf}.get(mode, D)
        self.gate = nn.Parameter(torch.zeros(U, W)) if mode in ("gate", "late") else None
        if mode == "late":
            self.w = nn.Parameter(torch.randn(Fn, W, D + 1) * 0.01)
            self.b = nn.Parameter(torch.zeros(Fn, W))
        else:
            self.w = nn.Parameter(torch.randn(Fn, din + 1) * 0.01)
            self.b = nn.Parameter(torch.zeros(Fn))
        if mode == "randfeat":
            g = torch.Generator().manual_seed(1234 + seed)
            self.register_buffer("R", torch.randn(D, n_rf, generator=g) / D ** 0.5)
        Mu = torch.zeros(Fn, U)
        for f, us in enumerate(finding_units):
            Mu[f, us] = 1.0
        self.register_buffer("Mu", Mu)  # finding -> units incidence

    def unit_repr(self, E):
        N, U, W, D = E.shape
        if self.mode == "single":
            return E[:, :, self.win_idx]
        if self.mode == "concat":
            return E.reshape(N, U, W * D)
        if self.mode == "gate":
            return torch.einsum("nuwd,uw->nud", E, torch.softmax(self.gate, -1))
        if self.mode == "preset":
            return E[:, torch.arange(U, device=E.device), self.preset_idx]
        if self.mode == "randfeat":
            x = E[:, :, self.win_idx]
            return torch.cat([x, torch.relu(x @ self.R)], -1)
        if self.mode == "late":
            return E  # [N,U,W,D]
        raise ValueError(self.mode)

    def forward(self, E, P):
        out = self.forward_mean(E, P)
        if not self.fm:
            return out
        out = out.clone()
        out[:, self.fm] = self.forward_max(E, P)
        return out

    def forward_max(self, E, P):
        """MIL findings: each unit is scored by its site's shared head (+ per-unit bias); site logit = max over its
        present units; finding logit = logsumexp over sites (a single site = plain max)."""
        Z = self.unit_repr(E)
        M = self.Mu[self.fm]                                     # [Fm,U]
        A = P[:, None, :] * M[None]                              # [N,Fm,U]
        frac = A.sum(-1) / M.sum(-1)[None]                       # [N,Fm]
        Wu = self.ws[torch.arange(len(self.fm))[:, None], self.site_of.clamp(min=0)]   # [Fm,U,...]
        if self.mode == "late":                                  # Z [N,U,W,D], Wu [Fm,U,W,D+1]
            L = torch.einsum("nuwd,fuwd->nfuw", Z, Wu[..., :-1]) + frac[:, :, None, None] * Wu[None, ..., -1]
            G = (M @ torch.softmax(self.gate, -1)) / M.sum(-1, keepdim=True)            # [Fm,W]
            L = (L * G[None, :, None]).sum(-1)
        else:
            L = torch.einsum("nud,fud->nfu", Z, Wu[..., :-1]) + frac[..., None] * Wu[None, ..., -1]
        L = L + self.ub[None]
        S = self.site_ok.shape[1]
        site = []
        for k in range(S):
            mk = (A > 0) & (self.site_of == k)[None]
            v = L.masked_fill(~mk, -1e4).max(-1).values
            site.append(torch.where(mk.any(-1), v, self.sn[None, :, k].expand_as(v)))
        St = torch.stack(site, -1).masked_fill(~self.site_ok[None], -1e4)     # [N,Fm,S]
        return torch.logsumexp(St, -1) + self.bm

    def forward_mean(self, E, P):
        Z = self.unit_repr(E)
        A = P[:, None, :] * self.Mu[None]                      # [N,F,U] present units of each finding
        cnt = A.sum(-1, keepdim=True)
        frac = cnt / self.Mu.sum(-1)[None, :, None]
        if self.mode == "late":
            H = torch.einsum("nfu,nuwd->nfwd", A, Z) / cnt[..., None].clamp(min=1)
            H = torch.cat([H, frac[..., None].expand(-1, -1, H.shape[2], 1)], -1)
            logit_w = (H * self.w[None]).sum(-1) + self.b      # [N,F,W]
            G = (self.Mu @ torch.softmax(self.gate, -1)) / self.Mu.sum(-1, keepdim=True)  # [F,W]
            return (logit_w * G[None]).sum(-1)
        H = torch.einsum("nfu,nud->nfd", A, Z) / cnt.clamp(min=1)
        H = torch.cat([H, frac], -1)
        return (H * self.w[None]).sum(-1) + self.b


def experiments(cfg, units):
    wins = cfg.wins
    b = wins.index("baseline")
    ex = {"E0": {"mode": "single", "win_idx": b}}
    for i, w in enumerate(wins):
        if w != "baseline":
            ex[f"E1_{w}"] = {"mode": "single", "win_idx": i}
    ex["E2"] = {"mode": "concat"}
    ex["E3"] = {"mode": "gate"}
    ex["E3_late"] = {"mode": "late"}
    pre = cfg.presets
    ex["E4"] = {"mode": "preset", "preset_idx": [wins.index(pre.get(u, pre["default"])) for u in units]}
    return ex


def finding_struct(cfg, units, agg):
    fu = [[units.index(u) for u in cfg.finding_map[f]["organs"]] for f in FINDINGS]
    sites = []
    for f in FINDINGS:
        m = cfg.finding_map[f]
        a = m.get("agg", "mean") if agg == "yaml" else agg
        if a == "max" and (agg == "yaml" or len(m["organs"]) >= 2):
            sites.append([[units.index(u) for u in us] for us in (m.get("sites") or {"all": m["organs"]}).values()])
        else:
            sites.append(None)
    return fu, sites


def train_probe(spec, fs, feat, Y, fit_idx, lr, wd, epochs, dev, score_idx=None, ckpts=(), seed=SEED):
    """Merlin train_one without early stopping; returns (model, stats, {epoch: (probs on score_idx, state)})."""
    torch.manual_seed(seed); np.random.seed(seed)
    feat.fit(fit_idx)
    U, W, Dd = feat.E.shape[1:]
    model = Probe(spec["mode"], U, W, Dd, fs[0], spec.get("win_idx"), spec.get("preset_idx"), seed=seed, finding_sites=fs[1]).to(dev)
    gate_params = [model.gate] if model.gate is not None else []
    head_params = [p for n, p in model.named_parameters() if n != "gate"]
    groups = [{"params": head_params, "lr": lr}]
    if gate_params:
        groups.append({"params": gate_params, "lr": lr * spec.get("gate_lr_mult", 1.0)})
    opt = torch.optim.Adam(groups, lr=lr, weight_decay=wd)
    Yt = Y[fit_idx]
    valid, wpos, wneg = RM.balanced_w(Yt)
    out, n = {}, len(fit_idx)
    g = torch.Generator(device=dev).manual_seed(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, BS):
            j = perm[i:i + BS]
            y, m = Yt[j], valid[j]
            logit = model(*feat(fit_idx[j]))
            w = torch.where(y == 1, wpos, wneg) * m
            loss = (F.binary_cross_entropy_with_logits(logit, y.nan_to_num(0), reduction="none") * w).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep in ckpts and score_idx is not None:
            out[ep] = (predict(model, feat, score_idx), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    return model, feat.stats(), out


@torch.no_grad()
def predict(model, feat, idx):
    model.eval()
    r = torch.cat([torch.sigmoid(model(*feat(idx[i:i + 2048]))) for i in range(0, len(idx), 2048)]).cpu().numpy()
    model.train()
    return r


def macro(Y, P):
    return float(np.nanmean([auroc(Y[:, f], P[:, f]) for f in range(NF)]))


def save_scores(od, D, p_oof, p_dev):
    d = pd.DataFrame(p_oof, columns=FINDINGS); d.insert(0, "fold", D.fold[D.tr].astype(int)); d.insert(0, "volume", D.vol[D.tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(p_dev, columns=FINDINGS); d.insert(0, "volume", D.vol[D.dv])
    d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")


def run_name(exp, agg, std):
    return exp + ("" if agg == "yaml" else f"__{agg}") + ("" if std == "pooled" else f"__std{std}")


def run_probe(a):
    t0 = time.time()
    dev = torch.device(a.device)
    cfg = load_cfg()
    D, E, P, units = get_data(a, cfg)
    if a.cache_only:
        print(f"cache only: N={len(D.vol)} train={len(D.tr)} dev={len(D.dv)} missing={len(D.missing)}", flush=True)
        return
    exps = experiments(cfg, units)
    feat = Feat(torch.from_numpy(E).to(dev), torch.from_numpy(P.astype(np.float32)).to(dev), a.std)
    Yg = torch.from_numpy(D.Y).to(dev)
    T = lambda x: torch.from_numpy(np.asarray(x)).to(dev)
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    lrs = QUICK["lrs"] if a.quick else LRS
    ck = QUICK["ckpts"] if a.quick else CKPTS
    for exp in a.exp:
        spec = exps[exp]
        fs = finding_struct(cfg, units, a.agg)
        name = run_name(exp, a.agg, a.std)
        od = os.path.join(out_root(a), "runs", name); os.makedirs(od, exist_ok=True)
        if os.path.exists(os.path.join(od, "meta.json")) and not a.force:
            print("skip (done)", name, flush=True); continue
        t1 = time.time()
        wds = QUICK["wds"] if a.quick else (WDS_WIDE if spec["mode"] in ("concat", "late") else WDS)
        lrs_, ck_ = lrs, ck
        if a.fixed_hp_from:              # U4: v6.1 mode (opt6/v6/retrain_v61.py): lr / wd / epochs fixed, no new search
            c = json.load(open(os.path.join(a.fixed_hp_from, name, "meta.json")))["chosen"]
            lrs_, wds, ck_ = [c["lr"]], [c["wd"]], [c["epochs"]]
            print(name, "fixed", c, flush=True)
        grid = list(itertools.product(lrs_, wds))
        ck = ck_
        oof = {(si, ep): np.full((len(tr), NF), np.nan, np.float32) for si in range(len(grid)) for ep in ck}
        states, stats = {}, {}
        for si, (lr, wd) in enumerate(grid):
            for k in D.folds:
                _, st, out = train_probe(spec, fs, feat, Yg, T(tr[fold != k]), lr, wd, max(ck), dev, T(tr[fold == k]), ck)
                stats[k] = st
                for ep, (p, s) in out.items():
                    oof[(si, ep)][fold == k] = p
                    states[(si, ep, k)] = s
            best_ep = max(ck, key=lambda e: macro(D.Y[tr], oof[(si, e)]))
            print(f"{name} lr={lr} wd={wd} best ep {best_ep} OOF {macro(D.Y[tr], oof[(si, best_ep)]):.4f} {time.time() - t1:.0f}s", flush=True)
        G = pd.DataFrame([{"lr": grid[si][0], "wd": grid[si][1], "epochs": ep, "oof_macro_auroc": macro(D.Y[tr], p)}
                          for (si, ep), p in oof.items()])
        G.to_csv(os.path.join(od, "hp_grid.csv"), index=False)
        bi = int(G["oof_macro_auroc"].values.argmax())
        si, ep = bi // len(ck), ck[bi % len(ck)]
        lr, wd = grid[si]
        assert abs(G.iloc[bi]["lr"] - lr) < 1e-12 and G.iloc[bi]["epochs"] == ep
        p_oof = oof[(si, ep)]
        folds = {k: {"state": states[(si, ep, k)], "stats": stats[k]} for k in D.folds}
        model, st, _ = train_probe(spec, fs, feat, Yg, T(tr), lr, wd, ep, dev)
        p_dev = predict(model, feat, T(D.dv))
        gate = torch.softmax(model.gate, -1).detach().cpu().numpy().tolist() if model.gate is not None else None
        meta = {"exp": exp, "agg": a.agg, "std": a.std, "name": name, "spec": spec, "lr": lr, "wd": wd, "epochs": ep, "seed": SEED,
                "chosen": {"lr": lr, "wd": wd, "epochs": ep}, "findings": FINDINGS, "units": units, "windows": cfg.wins,
                "window_keys": cfg.wkeys, "finding_units": fs[0], "finding_sites": fs[1],
                "mil_findings": [FINDINGS[f] for f, s in enumerate(fs[1]) if s is not None],
                "model_class": "Probe (Merlin mw_exp/src/probe.py, unchanged)", "optimizer": "Adam (coupled L2 wd), bs 256",
                "selection": "train %d-fold OOF macro AUROC over lr x wd x epochs" % len(D.folds), "n_train": int(len(tr)),
                "n_dev": int(len(D.dv)), "debug": bool(a.debug), "quick": bool(a.quick), "gate_full_softmax": gate,
                "input": f"OWL emb [U,W,448] fp16 -> z-score ({a.std}) on fitting rows' present units; absent unit = 0",
                "u4": {"emb_dir": a.emb_dir, "matrix": MATRIX, "labels": LABELS, "split": SPLIT, "fixed_hp_from": a.fixed_hp_from,
                       "torch": torch.__version__, "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"}}
        torch.save({"state": {n_: t_.cpu() for n_, t_ in model.state_dict().items()}, "stats": st, "meta": meta},
                   os.path.join(od, "model_full.pt"))
        torch.save({"folds": folds, "meta": meta}, os.path.join(od, "model_folds.pt"))
        save_scores(od, D, p_oof, p_dev)
        meta.update(oof_macro=macro(D.Y[tr], p_oof), dev_macro=macro(D.Y[D.dv], p_dev),
                    oof_per_finding={f: auroc(D.Y[tr][:, i], p_oof[:, i]) for i, f in enumerate(FINDINGS)},
                    sec=round(time.time() - t1))
        json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
        print(f"{name} DONE chosen lr={lr} wd={wd} ep={ep} OOF {meta['oof_macro']:.4f} dev {meta['dev_macro']:.4f} {meta['sec']}s", flush=True)
    print(f"probe total {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------- agg select
def read_any(od, vols):
    """scores of a run at the given volumes: OOF rows from oof_scores.csv, dev rows from dev_scores.csv."""
    d = pd.concat([pd.read_csv(os.path.join(od, "oof_scores.csv")).drop(columns=["fold"]),
                   pd.read_csv(os.path.join(od, "dev_scores.csv"))]).drop_duplicates("volume").set_index("volume")
    return d.loc[vols, FINDINGS].values.astype(np.float64)


def run_select_agg(a):
    cfg = load_cfg()
    D = load_rows(a.emb_dir, cfg.wkeys, a.debug)
    rd = os.path.join(out_root(a), "runs")
    for exp in a.exp:
        cands = [n for n in (run_name(exp, g, a.std) for g in ("mean", "max")) if os.path.exists(os.path.join(rd, n, "meta.json"))]
        if len(cands) < 2:
            print("select-agg: not enough variants for", exp, cands); continue
        po = {n: read_any(os.path.join(rd, n), D.vol[D.tr]) for n in cands}
        pdv = {n: read_any(os.path.join(rd, n), D.vol[D.dv]) for n in cands}
        choice, oo, dd = {}, np.zeros((len(D.tr), NF)), np.zeros((len(D.dv), NF))
        for f, name in enumerate(FINDINGS):
            sc = {n: auroc(D.Y[D.tr][:, f], po[n][:, f]) for n in cands}
            # mean vs MIL max only matters for findings with >= 2 units; single-unit findings take the mean run
            c = max(cands, key=lambda n: sc[n]) if len(cfg.finding_map[name]["organs"]) >= 2 else cands[0]
            choice[name] = {"run": c, "oof": sc}
            oo[:, f], dd[:, f] = po[c][:, f], pdv[c][:, f]
        nm = run_name(exp, "sel", a.std)
        od = os.path.join(rd, nm); os.makedirs(od, exist_ok=True)
        save_scores(od, D, oo, dd)
        metas = {n: json.load(open(os.path.join(rd, n, "meta.json"))) for n in cands}
        meta = {"exp": exp, "agg": "sel", "std": a.std, "name": nm, "candidates": cands, "choice": choice,
                "chosen": {name: choice[name]["run"].split("__")[1] for name in FINDINGS},
                "models": "per finding: model_full.pt / model_folds.pt of the chosen run (column of that finding)",
                "caveat": "per-finding choice mean vs MIL max (findings with >= 2 units) on the same OOF (mild optimism)",
                "oof_macro": macro(D.Y[D.tr], oo), "dev_macro": macro(D.Y[D.dv], dd),
                "sec": sum(m.get("sec", 0) for m in metas.values())}
        json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1, ensure_ascii=False)
        print(f"{nm}: OOF {meta['oof_macro']:.4f} dev {meta['dev_macro']:.4f}", meta["chosen"], flush=True)


# ----------------------------------------------------------------------------------------------------------- stack
def resolve_bases(a, D, spec):
    """spec items: radar:<exp> | owl:<run> | owl:best (best OWL run by OOF macro, excluding stacks)."""
    rd = os.path.join(out_root(a), "runs")
    out = []
    for s in spec:
        src, nm = s.split(":", 1)
        if src == "radar":
            out.append((s, os.path.join(ROOT, "radar_models", nm)))
        elif nm == "best":
            b = best_owl(a, D)
            out.append((f"owl:{b}", os.path.join(rd, b)))
        else:
            out.append((s, os.path.join(rd, nm)))
    return out


def best_owl(a, D, exclude_sel=False):
    rd = os.path.join(out_root(a), "runs")
    runs = [n for n in sorted(os.listdir(rd)) if os.path.exists(os.path.join(rd, n, "meta.json"))
            and not json.load(open(os.path.join(rd, n, "meta.json"))).get("stack")]
    if exclude_sel:
        runs = [n for n in runs if "__sel" not in n]
    return max(runs, key=lambda n: macro(D.Y[D.tr], read_any(os.path.join(rd, n), D.vol[D.tr])))


def run_stack(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    t0 = time.time()
    cfg = load_cfg()
    D = load_rows(a.emb_dir, cfg.wkeys, a.debug)
    bases = resolve_bases(a, D, a.bases)
    vo, vd = D.vol[D.tr], D.vol[D.dv]
    Zo = np.stack([RM.logit(read_any(p, vo)) for _, p in bases], 1)
    Zd = np.stack([RM.logit(read_any(p, vd)) for _, p in bases], 1)
    Ytr, fold = D.Y[D.tr], D.fold[D.tr].astype(int)
    feats = lambda Z, f, kind: Z[:, :, f] if kind == "same" else Z.reshape(len(Z), -1)

    def fit_lr(X, y, C):
        ok = ~np.isnan(y)
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[ok], y[ok])

    from joblib import Parallel, delayed
    rows, nested = [], {}
    for si, c in enumerate(RM.STACK_GRID):
        Pn = np.full(Ytr.shape, np.nan); models = {}
        jobs = [(k, f) for k in D.folds for f in range(NF)]
        fitted = Parallel(n_jobs=a.n_jobs)(delayed(fit_lr)(feats(Zo, f, c["kind"])[fold != k], Ytr[fold != k, f], c["C"]) for k, f in jobs)
        for (k, f), m in zip(jobs, fitted):
            Pn[fold == k, f] = m.predict_proba(feats(Zo, f, c["kind"])[fold == k])[:, 1]
            models[(k, f)] = m
        nested[si] = (Pn, models)
        rows.append({"setting": si, **c, "nested_oof_macro_auroc": macro(Ytr, Pn)})
        print(a.name, rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    G = pd.DataFrame(rows)
    od = os.path.join(out_root(a), "runs", a.name); os.makedirs(od, exist_ok=True)
    G.to_csv(os.path.join(od, "hp_grid.csv"), index=False)
    si = int(G.sort_values("nested_oof_macro_auroc", ascending=False).iloc[0]["setting"]); c = RM.STACK_GRID[si]
    p_oof, fmods = nested[si]
    full, p_dev = {}, np.zeros((len(vd), NF))
    fitted = Parallel(n_jobs=a.n_jobs)(delayed(fit_lr)(feats(Zo, f, c["kind"]), Ytr[:, f], c["C"]) for f in range(NF))
    for f, m in enumerate(fitted):
        full[FINDINGS[f]] = m
        p_dev[:, f] = m.predict_proba(feats(Zd, f, c["kind"]))[:, 1]
    import pickle
    meta = {"exp": a.name, "stack": True, "bases": [b for b, _ in bases], "base_dirs": [p for _, p in bases], "cfg": c, "chosen": c,
            "findings": FINDINGS,
            "input": "logit of each base model's scores; 'same' = the M base scores of that finding, 'all' = all M x 18 scores",
            "nested": "fold-k stacker fitted on the OOF rows of the other folds; dev uses the stacker fitted on all train OOF",
            "caveat": "base-model settings were chosen on the full-train OOF (mild optimism of the nested OOF)"}
    pickle.dump({"models": full, "meta": meta}, open(os.path.join(od, "model_full.pkl"), "wb"))
    pickle.dump({"folds": {k: {FINDINGS[f]: fmods[(k, f)] for f in range(NF)} for k in D.folds}, "meta": meta},
                open(os.path.join(od, "model_folds.pkl"), "wb"))
    save_scores(od, D, p_oof, p_dev)
    meta.update(oof_macro=macro(Ytr, p_oof), dev_macro=macro(D.Y[D.dv], p_dev), sec=round(time.time() - t0))
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    print(a.name, "DONE", c, f"OOF {meta['oof_macro']:.4f} dev {meta['dev_macro']:.4f}", flush=True)


# ----------------------------------------------------------------------------------------------------------- report
def run_report(a):
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    fm = RM.fm
    dev = a.device
    cfg = load_cfg()
    D = load_rows(a.emb_dir, cfg.wkeys, a.debug)
    rd = os.path.join(out_root(a), "runs")
    runs = [n for n in sorted(os.listdir(rd)) if os.path.exists(os.path.join(rd, n, "meta.json"))]
    meta = {n: json.load(open(os.path.join(rd, n, "meta.json"))) for n in runs}
    dirs = {n: os.path.join(rd, n) for n in runs}
    for r in RADAR_REF:
        dirs["RADAR:" + r] = os.path.join(ROOT, "radar_models", r)
        meta["RADAR:" + r] = json.load(open(os.path.join(ROOT, "radar_models", r, "meta.json")))
    allx = list(dirs)
    Yo, Yd, Yoo, Yod, ao, ad = D.Y[D.tr], D.Y[D.dv], D.Yoff[D.tr], D.Yoff[D.dv], D.age[D.tr], D.age[D.dv]
    P = {e: (read_any(dirs[e], D.vol[D.tr]), read_any(dirs[e], D.vol[D.dv])) for e in allx}
    Wo, Wd = RM.boot_weights(D.pid[D.tr], N_BOOT, 0, dev), RM.boot_weights(D.pid[D.dv], N_BOOT, 1, dev)
    B = {e: (RM.boot_all(Yo, P[e][0], Wo), RM.boot_all(Yd, P[e][1], Wd)) for e in allx}
    del Wo, Wd
    pt = {e: (np.array([auroc(Yo[:, f], P[e][0][:, f]) for f in range(NF)]),
              np.array([auroc(Yd[:, f], P[e][1][:, f]) for f in range(NF)])) for e in allx}
    pct = lambda x: np.nanpercentile(x, [2.5, 97.5], axis=0)
    refs = ["RADAR:lin_gate", "RADAR:stack"]
    res = {}
    for e in allx:
        R = []
        for f, name in enumerate(FINDINGS):
            r = {"finding": name, "zh": ZH[name], "n_pos_train": int(np.nansum(Yo[:, f])), "n_pos_dev": int(np.nansum(Yd[:, f]))}
            for s, i, Y, p, age, Yoff in (("oof", 0, Yo, P[e][0], ao, Yoo), ("dev", 1, Yd, P[e][1], ad, Yod)):
                lo, hi = pct(B[e][i][:, f])
                neg = (Y[:, f] == 0) & ~np.isnan(age)
                r.update({f"{s}_auroc": pt[e][i][f], f"{s}_lo": lo, f"{s}_hi": hi,
                          f"{s}_age_matched": matched_auc(Y[:, f], p[:, f], age),
                          f"{s}_spearman_age_neg": spearmanr(p[neg, f], age[neg])[0],
                          f"{s}_auroc_official": auroc(Yoff[:, f], p[:, f])})
                for rf in refs:
                    t = rf.split(":")[1]
                    dlo, dhi = pct(B[e][i][:, f] - B[rf][i][:, f])
                    r.update({f"{s}_d_{t}": pt[e][i][f] - pt[rf][i][f], f"{s}_d_{t}_lo": dlo, f"{s}_d_{t}_hi": dhi,
                              f"{s}_d_{t}_sig": bool(dlo > 0 or dhi < 0)})
            R.append(r)
        R = pd.DataFrame(R)
        mac = {}
        for s, i in (("oof", 0), ("dev", 1)):
            mb = B[e][i].mean(1)
            mac[s] = dict(auroc=R[f"{s}_auroc"].mean(), ci=pct(mb), age_matched=R[f"{s}_age_matched"].mean(),
                          official=R[f"{s}_auroc_official"].mean())
            for rf in refs:
                t = rf.split(":")[1]
                mac[s][f"d_{t}"] = R[f"{s}_auroc"].mean() - pt[rf][i].mean()
                mac[s][f"dci_{t}"] = pct(mb - B[rf][i].mean(1))
        res[e] = (R, mac)
        if not e.startswith("RADAR:"):
            R.to_csv(os.path.join(dirs[e], "results.csv"), index=False)

    owl = [e for e in runs]
    probes = [e for e in owl if not meta[e].get("stack")]
    stacks = [e for e in owl if meta[e].get("stack")]
    best = max(probes, key=lambda e: res[e][1]["oof"]["auroc"])
    best_all = max(owl, key=lambda e: res[e][1]["oof"]["auroc"])
    sigm = lambda lo, hi: "＊" if (lo > 0 or hi < 0) else ""

    def label(e):
        if e.startswith("RADAR:"):
            return RADAR_REF[e.split(":")[1]]
        if meta[e].get("stack"):
            return f"堆疊 {e}"
        x = e.split("__")
        std = "｜unit 標準化" if "stdunit" in x else ""
        x = [y for y in x if y != "stdunit"]
        return f"{EXP_ZH.get(x[0], x[0])}｜{AGG_ZH.get(x[1], x[1]) if len(x) > 1 else AGG_ZH['yaml']}" + std

    def chosen(e):
        c = meta[e].get("chosen")
        if meta[e].get("agg") == "sel":
            x = "、".join(ZH[f] for f, v in c.items() if v == "max")
            return "MIL max：" + x if x else "全平均"
        return json.dumps(c, ensure_ascii=False)

    def mrow(e):
        o, d = res[e][1]["oof"], res[e][1]["dev"]
        c = [label(e), f"`{chosen(e)}`" if e in meta and not e.startswith("RADAR:") else f"`{json.dumps(meta[e].get('chosen'), ensure_ascii=False)}`",
             f"{fm(o['auroc'])} [{fm(o['ci'][0])}, {fm(o['ci'][1])}]"]
        for t in ("lin_gate", "stack"):
            c.append(f"{fm(o['d_' + t], 1)} [{fm(o['dci_' + t][0], 1)}, {fm(o['dci_' + t][1], 1)}]{sigm(*o['dci_' + t])}")
        c.append(f"{fm(d['auroc'])} [{fm(d['ci'][0])}, {fm(d['ci'][1])}]")
        for t in ("lin_gate", "stack"):
            c.append(f"{fm(d['d_' + t], 1)} [{fm(d['dci_' + t][0], 1)}, {fm(d['dci_' + t][1], 1)}]{sigm(*d['dci_' + t])}")
        c += [fm(o["age_matched"]), fm(d["age_matched"]), fm(d["official"]), str(meta[e].get("sec", "–"))]
        return "| " + " | ".join(c) + " |"

    split_note = ("**除錯模式**：只用部分特徵的 train 列；fold 4 當假 dev、folds 0–3 做 4-fold OOF。數字不可當結論。"
                  if a.debug else "dev 由全 train 重訓模型評一次；test_locked 沒有 OWL 特徵、未讀標籤、未評估。")
    L = [f"# OWL 多窗位器官分類器 × CT-RATE 18 類（{a.tag}）\n",
         f"列數：train {len(D.tr)}、dev {len(D.dv)}（OWL 缺特徵 {len(D.missing)} 例，RADAR 對照在同一組列上重算）。"
         "只依 train OOF macro AUROC 選超參數（lr × wd × epoch）。" + split_note +
         f" CI＝依病人 bootstrap {N_BOOT} 次（同 RADAR 的 boot_weights／種子）；Δ＝配對 bootstrap 差值，＊＝95% CI 不含 0（未做多重比較校正）。"
         "年齡配對＝每個陽性只和 ±2 歲內陰性比；官方＝對 CT-RATE 官方標籤（off_*）的 AUROC。\n",
         "## 各實驗 macro AUROC\n",
         "| 實驗 | 選定設定 | OOF macro [95% CI] | OOF Δ vs RADAR 線性 | OOF Δ vs RADAR 堆疊 | dev macro [95% CI] | dev Δ vs RADAR 線性 | dev Δ vs RADAR 堆疊 | OOF 年齡配對 | dev 年齡配對 | dev（官方標籤） | 秒 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = refs + sorted(probes, key=lambda e: (e.split("__")[0], len(e))) + stacks
    for e in order:
        L.append(mrow(e))

    # agg comparison
    exps_ = sorted({e.split("__")[0] for e in probes})
    L += ["\n## 單元合併方式（平均 vs MIL max）× 標準化方式：OOF macro／dev macro\n",
          "pooled＝Merlin --standardize（每窗每維、所有單元共用統計）；unit＝每單元各自 z-score（同 RADAR）。統計量都只用 fitting 列。\n",
          "| 實驗 | 標準化 | " + " | ".join(AGG_ZH[g] for g in ("yaml", "mean", "max", "sel")) + " |", "|---|---|---|---|---|---|"]
    for x in exps_:
        for sd in ("pooled", "unit"):
            cells = [f"{fm(res[n][1]['oof']['auroc'])}／{fm(res[n][1]['dev']['auroc'])}" if (n := run_name(x, g, sd)) in res else "–"
                     for g in ("yaml", "mean", "max", "sel")]
            if any(c != "–" for c in cells):
                L.append(f"| {EXP_ZH.get(x, x)} | {sd} | " + " | ".join(cells) + " |")
    sel_runs = [e for e in probes if "__sel" in e]
    if sel_runs:
        L += ["\n逐類選擇（依 OOF）：\n", "| 疾病 | " + " | ".join(EXP_ZH.get(e.split("__")[0]) for e in sel_runs) + " |",
              "|---" * (len(sel_runs) + 1) + "|"]
        for f in FINDINGS:
            L.append(f"| {ZH[f]} | " + " | ".join({"mean": "平均", "max": "MIL max"}[meta[e]['chosen'][f]]
                                                    if len(cfg.finding_map[f]["organs"]) >= 2 else "（單一單元）" for e in sel_runs) + " |")

    # per-class table: best agg variant per experiment + refs
    bestv = {x: max([e for e in probes if e.split("__")[0] == x], key=lambda e: res[e][1]["oof"]["auroc"]) for x in exps_}
    cols = refs + [bestv[x] for x in exps_] + stacks
    for s, title in (("oof", "train 5-fold OOF"), ("dev", "dev")):
        L += [f"\n## 逐類 AUROC：{title}（每個實驗取 OOF 最佳的合併方式；括號＝相對 RADAR 線性的 Δ，＊＝配對 bootstrap 顯著）\n",
              "| 疾病 | " + " | ".join(label(e) for e in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for f in range(NF):
            cells = []
            for e in cols:
                r = res[e][0].iloc[f]
                cells.append(fm(r[f"{s}_auroc"]) if e == "RADAR:lin_gate" else
                             f"{fm(r[f'{s}_auroc'])} ({fm(r[f'{s}_d_lin_gate'], 1)}{'＊' if r[f'{s}_d_lin_gate_sig'] else ''})")
            nm = ZH[FINDINGS[f]]
            L.append(f"| {'**' + nm + '**' if FINDINGS[f] in FOCUS else nm} | " + " | ".join(cells) + " |")
        L.append("| 顯著變好／變差類數 | – | " + " | ".join(
            f"{int((res[e][0][f'{s}_d_lin_gate_lo'] > 0).sum())}／{int((res[e][0][f'{s}_d_lin_gate_hi'] < 0).sum())}" for e in cols[1:]) + " |")

    # best OWL and best overall vs both RADAR references
    for e in dict.fromkeys([best, best_all] + stacks):
        R = res[e][0]
        L += [f"\n## {label(e)}：逐類對 RADAR 線性與 RADAR 堆疊（粗體＝重點 6 類）\n",
              "| 疾病 | train 陽性 | dev 陽性 | OOF | OOF Δ 線性 [95% CI] | OOF Δ 堆疊 [95% CI] | dev | dev Δ 線性 [95% CI] | dev Δ 堆疊 [95% CI] | OOF 年齡配對 | dev 年齡配對 | dev 官方 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in R.iterrows():
            c = []
            for s in ("oof", "dev"):
                c.append(fm(r[f"{s}_auroc"]))
                for t in ("lin_gate", "stack"):
                    c.append(f"{fm(r[f'{s}_d_{t}'], 1)} [{fm(r[f'{s}_d_{t}_lo'], 1)}, {fm(r[f'{s}_d_{t}_hi'], 1)}]{'＊' if r[f'{s}_d_{t}_sig'] else ''}")
            nm = f"**{r.zh}**" if r.finding in FOCUS else r.zh
            L.append(f"| {nm} | {r.n_pos_train} | {r.n_pos_dev} | " + " | ".join(c) +
                     f" | {fm(r.oof_age_matched)} | {fm(r.dev_age_matched)} | {fm(r.dev_auroc_official)} |")

    # age shortcut
    Rb, Rx = res["RADAR:lin_gate"][0], res[best][0]
    L += ["\n## 年齡捷徑檢查\n",
          f"只用年齡＝把年齡當分數的 AUROC；Spearman＝陰性例中分數與年齡的相關。最佳 OWL＝`{best}`。\n",
          "| 疾病 | 只用年齡 OOF | 只用年齡 dev | RADAR 線性 dev | 年齡配對 | 最佳 OWL dev | 年齡配對 | 最佳 OWL OOF 年齡配對 | RADAR Spearman(陰性, dev) | OWL Spearman(陰性, dev) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for f in range(NF):
        aoo = auroc(np.where(np.isnan(ao), np.nan, Yo[:, f]), np.nan_to_num(ao))
        aod = auroc(np.where(np.isnan(ad), np.nan, Yd[:, f]), np.nan_to_num(ad))
        b, x = Rb.iloc[f], Rx.iloc[f]
        L.append(f"| {ZH[FINDINGS[f]]} | {fm(aoo)} | {fm(aod)} | {fm(b.dev_auroc)} | {fm(b.dev_age_matched)} | {fm(x.dev_auroc)} | "
                 f"{fm(x.dev_age_matched)} | {fm(x.oof_age_matched)} | {fm(b.dev_spearman_age_neg, 1)} | {fm(x.dev_spearman_age_neg, 1)} |")
    L.append(f"| **macro** | | | {fm(Rb.dev_auroc.mean())} | {fm(Rb.dev_age_matched.mean())} | {fm(Rx.dev_auroc.mean())} | {fm(Rx.dev_age_matched.mean())} | "
             f"{fm(Rx.oof_age_matched.mean())} | {fm(Rb.dev_spearman_age_neg.mean(), 1)} | {fm(Rx.dev_spearman_age_neg.mean(), 1)} |")

    # gates
    for e in [e for e in probes if meta[e].get("gate_full_softmax") and "__" not in e] + \
             [e for e in [bestv.get("E3"), bestv.get("E3_late")] if e and "__" in e and meta[e].get("gate_full_softmax")]:
        g = np.array(meta[e]["gate_full_softmax"])
        L += [f"\n## 窗位 gate（{label(e)}，全 train 模型）\n", "| 單元 | " + " | ".join(meta[e]["windows"]) + " |",
              "|---" * (len(meta[e]["windows"]) + 1) + "|"]
        for u, row in zip(meta[e]["units"], g):
            L.append(f"| {u} | " + " | ".join(f"{v:.2f}" for v in row) + " |")

    # Platt calibration of the best overall (and best OWL-only probe if different)
    cal_rows = {}
    for tgt, sub in ((best_all, ""), (best, "owl_only")):
        if sub and tgt == best_all:
            continue
        cd = os.path.join(out_root(a), "calibrated", sub); os.makedirs(cd, exist_ok=True)
        po, pdv = P[tgt]
        co, cdv, platt, cal = np.zeros_like(po), np.zeros_like(pdv), {}, []
        for f, name in enumerate(FINDINGS):
            ok = ~np.isnan(Yo[:, f])
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(RM.logit(po[ok, f])[:, None], Yo[ok, f])
            platt[name] = {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
            co[:, f] = lr.predict_proba(RM.logit(po[:, f])[:, None])[:, 1]
            cdv[:, f] = lr.predict_proba(RM.logit(pdv[:, f])[:, None])[:, 1]
            okd = ~np.isnan(Yd[:, f])
            cal.append({"zh": ZH[name], "prev_train": float(np.nanmean(Yo[:, f])), "prev_dev": float(np.nanmean(Yd[:, f])),
                        "mean_prob_dev": float(cdv[okd, f].mean()),
                        "brier_raw": float(((pdv[okd, f] - Yd[okd, f]) ** 2).mean()), "brier_platt": float(((cdv[okd, f] - Yd[okd, f]) ** 2).mean()),
                        "ece_raw": RM.ece(Yd[:, f], pdv[:, f]), "ece_platt": RM.ece(Yd[:, f], cdv[:, f])})
        d = pd.DataFrame(co, columns=FINDINGS); d.insert(0, "fold", D.fold[D.tr].astype(int)); d.insert(0, "volume", D.vol[D.tr])
        d.to_csv(os.path.join(cd, "scores_train_oof_prob.csv"), index=False, float_format="%.5f")
        d = pd.DataFrame(cdv, columns=FINDINGS); d.insert(0, "volume", D.vol[D.dv])
        d.to_csv(os.path.join(cd, "scores_dev_prob.csv"), index=False, float_format="%.5f")
        json.dump({"model": tgt, "model_dir": dirs[tgt], "platt": platt,
                   "fit": "per finding, p = sigmoid(a * logit(raw) + b), fitted on train OOF scores vs v6 labels (NaN masked) only",
                   "scores_train_oof_prob": "OOF raw scores calibrated with the in-sample Platt fit (2 parameters per finding)",
                   "scores_dev_prob": "full-train model on dev, calibrated",
                   "scores_test_locked_prob": "not produced: OWL features of test_locked not extracted yet (labels never read)"},
                  open(os.path.join(cd, "calibration_meta.json"), "w"), indent=1)
        cal_rows[tgt] = (pd.DataFrame(cal), cd)
    for tgt, (C, cd) in cal_rows.items():
        L += [f"\n## Platt 校正（`{tgt}`；只在 train OOF 上擬合；以下為 dev）\n",
              "| 疾病 | train 盛行率 | dev 盛行率 | dev 平均校正機率 | Brier 原始 | Brier 校正後 | ECE 原始 | ECE 校正後 |", "|---|---|---|---|---|---|---|---|"]
        for _, c in C.iterrows():
            L.append(f"| {c.zh} | {fm(c.prev_train)} | {fm(c.prev_dev)} | {fm(c.mean_prob_dev)} | {fm(c.brier_raw)} | {fm(c.brier_platt)} | {fm(c.ece_raw)} | {fm(c.ece_platt)} |")
        L.append(f"| **平均** | | | | {fm(C.brier_raw.mean())} | {fm(C.brier_platt.mean())} | {fm(C.ece_raw.mean())} | {fm(C.ece_platt.mean())} |")
        L.append(f"\n校正分數：`{cd}/scores_train_oof_prob.csv`、`scores_dev_prob.csv`（test_locked 尚無 OWL 特徵）；參數 `calibration_meta.json`。")

    # all settings
    S = ["# 試過的全部設定（每個 run 的 lr × wd：最佳 epoch 與 OOF macro）\n"]
    for e in owl:
        gp = os.path.join(dirs[e], "hp_grid.csv")
        if not os.path.exists(gp):
            continue
        g = pd.read_csv(gp)
        if "lr" in g:
            g = g.loc[g.groupby(["lr", "wd"])["oof_macro_auroc"].idxmax()].sort_values("oof_macro_auroc", ascending=False)
        S += [f"\n## {e}（{label(e)}；完整格點 {len(pd.read_csv(gp))} 列在 `{gp}`）\n", g.to_markdown(index=False, floatfmt=".4f")]
    open(os.path.join(out_root(a), "all_settings.md"), "w", encoding="utf-8").write("\n".join(S) + "\n")
    L.append(f"\n試過的全部設定：`{os.path.join(out_root(a), 'all_settings.md')}`。最佳 OWL 單一模型＝`{best}`；整體最佳＝`{best_all}`。")
    open(os.path.join(out_root(a), "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:40]), flush=True)
    print("best", best, "best_all", best_all, "REPORT DONE", flush=True)


def load_saved(path, dev):
    """rebuild a saved probe: returns {'full': (model, Feat-stats)} or {'folds': {k: (model, stats)}} + meta."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    U, W = len(m["units"]), len(m["windows"])
    Dd = 448

    def build(state):
        model = Probe(m["spec"]["mode"], U, W, Dd, m["finding_units"], m["spec"].get("win_idx"), m["spec"].get("preset_idx"),
                      finding_sites=m["finding_sites"]).to(dev)
        model.load_state_dict(state); model.eval()
        return model
    if "folds" in ck:
        return {k: (build(v["state"]), v["stats"]) for k, v in ck["folds"].items()}, m
    return build(ck["state"]), ck["stats"], m


def run_verify(a):
    """reload saved models and re-score: full model vs dev_scores.csv, fold models vs oof_scores.csv."""
    dev = torch.device(a.device)
    cfg = load_cfg()
    D, E, P, units = get_data(a, cfg)
    feat = Feat(torch.from_numpy(E).to(dev), torch.from_numpy(P.astype(np.float32)).to(dev))
    rd = os.path.join(out_root(a), "runs")
    T = lambda x: torch.from_numpy(np.asarray(x)).to(dev)
    for name in a.exp:
        od = os.path.join(rd, name)
        model, st, m = load_saved(os.path.join(od, "model_full.pt"), dev)
        feat.std = st["std"]; feat.set_stats(st)
        pdv = predict(model, feat, T(D.dv))
        ref = read_any(od, D.vol[D.dv])
        folds, _ = load_saved(os.path.join(od, "model_folds.pt"), dev)
        fold = D.fold[D.tr].astype(int)
        po = np.zeros((len(D.tr), NF))
        for k, (mk, sk) in folds.items():
            feat.set_stats(sk)
            po[fold == k] = predict(mk, feat, T(D.tr[fold == k]))
        refo = read_any(od, D.vol[D.tr])
        print(f"verify {name}: dev max|diff| {np.abs(pdv - ref).max():.2e}, OOF max|diff| {np.abs(po - refo).max():.2e}", flush=True)


def main():
    global ROOT, OP, SPLIT, LABELS, OUT_DIR, MATRIX, CFG_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "select-agg", "stack", "report", "verify"])
    ap.add_argument("--exp", nargs="*", default=["E0", "E1_lung", "E1_mediastinal", "E1_bone", "E2", "E3", "E3_late", "E4"])
    ap.add_argument("--agg", default="yaml", choices=["yaml", "mean", "max"])
    ap.add_argument("--std", default="pooled", choices=["pooled", "unit"])
    ap.add_argument("--tag", default="full")
    ap.add_argument("--emb-dir", default=os.path.join(OP, "emb"))
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--bases", nargs="*", default=["radar:lin_gate", "radar:mlp_gate", "radar:shared_mlp", "radar:organ_attn", "radar:xgb", "owl:best"])
    ap.add_argument("--name", default="stack_radar5_owlbest")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--root", default=None, help="label root (data/split.csv, data/labels_disease18.csv, radar_models/)")
    ap.add_argument("--split", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--matrix", default=None, help="prebuilt emb_matrix.npz (E,P,vol,units); replaces reading --emb-dir")
    ap.add_argument("--out-dir", default=None, help="output dir (replaces <root>/owl_probe/<tag>)")
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--fixed-hp-from", default=None, help="runs dir whose <name>/meta.json 'chosen' fixes lr/wd/epochs (v6.1 mode)")
    a = ap.parse_args()
    if a.root:
        ROOT = a.root; OP = os.path.join(ROOT, "owl_probe")
        SPLIT, LABELS = os.path.join(ROOT, "data", "split.csv"), os.path.join(ROOT, "data", "labels_disease18.csv")
    SPLIT, LABELS = a.split or SPLIT, a.labels or LABELS
    OUT_DIR, MATRIX, CFG_DIR = a.out_dir, a.matrix, a.config_dir or CFG_DIR
    assert OUT_DIR, "--out-dir is required (never write into the original owl_probe tree)"
    os.makedirs(OUT_DIR, exist_ok=True)
    if a.emb_dir == os.path.join(OP, "emb") and not MATRIX:
        a.emb_dir = os.path.join(ROOT, "owl_probe", "emb")
    print("U4 paths:", dict(root=ROOT, split=SPLIT, labels=LABELS, emb_dir=a.emb_dir, matrix=MATRIX, out=OUT_DIR, cfg=CFG_DIR), flush=True)
    {"probe": run_probe, "select-agg": run_select_agg, "stack": run_stack, "report": run_report, "verify": run_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
