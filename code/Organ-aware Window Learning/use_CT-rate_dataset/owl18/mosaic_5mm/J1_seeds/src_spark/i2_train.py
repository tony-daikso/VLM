#!/usr/bin/env python3
"""I2_MILv2 step 2 (GPU, Spark GB10): mosaic-attenuation gated attention-MIL v2 = F_MIL f_train.py (v1) + switchable fixes
aimed at the false positives found by H1/H2/H3.  Everything not listed here is IDENTICAL to v1 (ResNet18 ImageNet init, gated
attention 512->128, dropout .25, AdamW 1e-4/1e-3, wd 1e-4, OneCycle cos, 12 epochs, bf16, aug, 64 train inst / bag, confounder-
balanced sampling with propensity e(age, lung volume, sex), inner-val confounder-balanced loss for epoch selection, E* = median).
  A  --alpha a     HARD-NEGATIVE weighting: negative draw weight r*(1+a*hard), hard = number of v6-positive look-alike / dependent-
                   density findings among {emphysema, lung_opacity, interlobular_septal_thickening, cardiomegaly, pleural_effusion,
                   atelectasis} (labels_disease18.csv v6; NEVER a model score).  Confounder balance kept: within each decile of the
                   propensity e among training negatives, (1+a*hard) is renormalised to mean 1, so the negatives' total weight per
                   propensity decile (hence the age x lung-volume x sex balance) is unchanged.
  B1 --patches pw  non-linear gravity removal: per-slab piecewise median profile over AP quantile bins (i2_extract.py), same positions.
  B2 --excl dorsal instances whose centre is < 15 mm from the posterior lung boundary (dorsal subpleural) are never sampled / attended.
  C  --excl dense  instances whose central 12 mm box has in-mask median raw HU > -300 (effusion / heart / liver dome / dense
                   consolidation leaking into the 5 mm lung mask) are never sampled / attended.   --excl both = B2 + C.
  D  --aux l       multi-task: 2 auxiliary sigmoid heads on the attention-pooled bag vector predict v6 emphysema and lung_opacity;
                   loss = BCE(mosaic) + l * mean BCE(aux) (NaN aux labels masked).  Epoch selection still on mosaic val loss only.
Excluded instances: train draws n_train from the allowed set (with replacement if fewer allowed); predict = all allowed of the 128
(attention logits of the others set to -inf).  A case with < 8 allowed instances keeps all 128 (counted in the log).
modes: cv | final.  test_locked / official valid are in no index (cohort = train/dev rows of split.csv, asserted)."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C  # noqa: E402

C.guard()
p = argparse.ArgumentParser()
p.add_argument("--mode", default="cv")
p.add_argument("--cfg", default="pilot")
p.add_argument("--hosts", default="spark")
p.add_argument("--folds", default="0,1,2,3,4")
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--draws", type=int, default=6000)
p.add_argument("--n_train", type=int, default=64)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--lr_head", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--drop", type=float, default=0.25)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--io_threads", type=int, default=8)
p.add_argument("--patches", default="v1", choices=["v1", "pw"])
p.add_argument("--excl", default="none", choices=["none", "dorsal", "dense", "both"])
p.add_argument("--post_mm", type=float, default=15.0)
p.add_argument("--dense_hu", type=float, default=-300.0)
p.add_argument("--alpha", type=float, default=0.0)
p.add_argument("--aux", type=float, default=0.0)
A = p.parse_args()
R = C.ROOT
CASES = f"{C.FROOT}/work/patches" if A.patches == "v1" else f"{R}/work/patches_pw"
OUT = f"{R}/runs/{A.cfg}"
os.makedirs(OUT, exist_ok=True)
NI, PS = 128, 64
HARD = ["emphysema", "lung_opacity", "interlobular_septal_thickening", "cardiomegaly", "pleural_effusion", "atelectasis"]
AUXL = ["emphysema", "lung_opacity"]
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
T0 = time.time()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
WPATH = f"{C.FROOT}/weights/resnet18-f37072fd.pth"
WSHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
AVAIL = {}


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(f"{OUT}/log_{A.mode}.txt", "a").write(s + "\n")


class MIL(nn.Module):
    def __init__(self, drop=0.25, n_aux=0):
        super().__init__()
        m = torchvision.models.resnet18()
        m.load_state_dict(torch.load(WPATH, map_location="cpu"))
        m.fc = nn.Identity()
        self.enc = m
        self.V = nn.Linear(512, 128); self.U = nn.Linear(512, 128); self.w = nn.Linear(128, 1)
        self.drop = nn.Dropout(drop); self.cls = nn.Linear(512, 1)
        self.aux = nn.Linear(512, n_aux) if n_aux else None

    def forward(self, x, nb, mask=None):
        h = self.enc(x).float().view(nb, -1, 512)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        if mask is not None:
            a = a.masked_fill(~mask, float("-inf"))
        a = torch.softmax(a, 1)
        z = (a.unsqueeze(-1) * h).sum(1)
        zd = self.drop(z)
        ax = self.aux(zd) if self.aux is not None else None
        return self.cls(zd).squeeze(-1), a, ax


def prep(xu8, train):
    nb, n = xu8.shape[:2]
    x = xu8.reshape(nb * n, 3, PS, PS).float()
    if train:
        k = int(torch.randint(4, (1,)))
        x = torch.rot90(x, k, (2, 3))
        if torch.rand(1) < 0.5:
            x = x.flip(3)
        g = 1 + 0.1 * (torch.rand(nb * n, 1, 1, 1, device=x.device) - 0.5)
        b = 8 * (torch.rand(nb * n, 1, 1, 1, device=x.device) - 0.5)
        x = (x * g + b).clamp(0, 255)
    x = (x - MEAN) / STD
    return x.contiguous(memory_format=torch.channels_last)


def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    if y.min() == y.max():
        return float("nan")
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


POOL = ThreadPoolExecutor(max(A.io_threads, 1))


def allowed(v):
    m = AVAIL.get(v)
    return np.ones(NI, bool) if m is None else m


def load_bag(v, inst):
    x = np.load(f"{CASES}/{v}.npy", mmap_mode="r")
    return np.ascontiguousarray(x if inst is None else x[np.sort(inst)])


def fetch(vols, inst):
    xs = [load_bag(v, None if inst is None else inst[i]) for i, v in enumerate(vols)]
    return torch.from_numpy(np.stack(xs)).pin_memory()


def batches(groups, insts=None, ahead=6):
    futs = []
    for i in range(len(groups)):
        futs.append(POOL.submit(fetch, groups[i], None if insts is None else insts[i]))
        if len(futs) > ahead:
            yield futs.pop(0).result().to(dev, non_blocking=True)
    for f in futs:
        yield f.result().to(dev, non_blocking=True)


@torch.no_grad()
def predict(model, vols, nb=16):
    model.eval()
    P, ATT, AX = [], [], []
    groups = [list(vols[i:i + nb]) for i in range(0, len(vols), nb)]
    for j, xb in zip(groups, batches(groups)):
        mk = None
        if A.excl != "none":
            mk = torch.from_numpy(np.stack([allowed(v) for v in j])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, a, ax = model(prep(xb, False), len(j), mk)
        P.append(lo.float().cpu().numpy()); ATT.append(a.float().cpu().numpy())
        if ax is not None:
            AX.append(ax.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(ATT), (np.concatenate(AX) if AX else None)


def conf_X(d):
    sx = d.sex.fillna("U").values
    return np.c_[d.age.fillna(d.age.median()).values, d.lung_ml_5mm.values, (sx == "M"), (sx == "F")].astype(float)


def balance_weights(d_tr, y_tr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    X = conf_X(d_tr)
    ct = ColumnTransformer([("sp", SplineTransformer(n_knots=6, degree=3), [0, 1]), ("sx", "passthrough", [2, 3])])
    m = make_pipeline(ct, StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    m.fit(X, y_tr)
    e = m.predict_proba(X)[:, 1]
    r = e / (1 - e)
    r = np.minimum(r, np.percentile(r[y_tr == 0], 99))
    return m, r, e


def sample_probs(y, r, e, hard):
    pr = np.where(y == 1, 0.5 / max((y == 1).sum(), 1), 0.0)
    hw = np.ones(len(y))
    if A.alpha > 0:
        neg = y == 0
        hw0 = 1.0 + A.alpha * hard
        dec = np.full(len(y), -1)
        dec[neg] = np.minimum((pd.Series(e[neg]).rank(pct=True).values * 10).astype(int), 9)
        for b in range(10):
            s = dec == b
            if s.any():
                hw[s] = hw0[s] / hw0[s].mean()
    rn = np.where(y == 0, r * hw, 0.0)
    pr = pr + 0.5 * rn / rn.sum()
    return pr / pr.sum(), hw


def train_one(d, tr, va, epochs, tag):
    torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
    model = MIL(A.drop, len(AUXL) if A.aux > 0 else 0).to(dev).to(memory_format=torch.channels_last)
    enc_p = list(model.enc.parameters()); head_p = [q for n_, q in model.named_parameters() if not n_.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": A.lr}, {"params": head_p, "lr": A.lr_head}], weight_decay=A.wd)
    ytr = d.label.values[tr].astype(int)
    pm, r_tr, e_tr = balance_weights(d.iloc[tr], ytr)
    pr, hw = sample_probs(ytr, r_tr, e_tr, d.hard.values[tr])
    neg = ytr == 0
    # balance diagnostics of the effective negative draw distribution (should match positives on age / lung volume)
    wneg = pr[neg] / pr[neg].sum()
    diag = dict(pos_age=float(d.age.values[tr][~neg].mean()), neg_age_w=float(np.nansum(wneg * d.age.values[tr][neg])),
                pos_lung=float(d.lung_ml_5mm.values[tr][~neg].mean()), neg_lung_w=float((wneg * d.lung_ml_5mm.values[tr][neg]).sum()),
                neg_hard_w=float((wneg * d.hard.values[tr][neg]).sum()), neg_hard_raw=float(d.hard.values[tr][neg].mean()),
                pos_hard=float(d.hard.values[tr][~neg].mean()))
    log(tag, "draw diag", json.dumps({k: round(v, 3) for k, v in diag.items()}))
    spe = A.draws // A.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[A.lr, A.lr_head], total_steps=max(spe * epochs, 1), pct_start=0.08,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    yva = d.label.values[va].astype(int)
    if len(va):
        e = pm.predict_proba(conf_X(d.iloc[va]))[:, 1]
        rv = np.minimum(e / (1 - e), np.percentile(r_tr[ytr == 0], 99))
        wv = np.where(yva == 1, 1.0 / max(yva.sum(), 1), rv / rv[yva == 0].sum())
    vols = d.volume.values
    AUXY = d[[f"aux_{k}" for k in AUXL]].values.astype(np.float32)
    hist, best, best_state = [], (1e9, -1), None
    for ep in range(epochs):
        model.train(); te = time.time(); tl = 0.0; ta = 0.0; nl = 0; nimg = 0
        draw = rng.choice(tr, size=spe * A.bs, replace=True, p=pr)
        groups = [list(vols[draw[b * A.bs:(b + 1) * A.bs]]) for b in range(spe)]
        ys = [torch.tensor(d.label.values[draw[b * A.bs:(b + 1) * A.bs]], dtype=torch.float32) for b in range(spe)]
        yax = [torch.from_numpy(AUXY[draw[b * A.bs:(b + 1) * A.bs]]) for b in range(spe)]
        insts = []
        for g in groups:
            ii = []
            for v in g:
                al = np.nonzero(allowed(v))[0]
                ii.append(rng.choice(al, A.n_train, replace=len(al) < A.n_train))
            insts.append(ii)
        for b, xb in enumerate(batches(groups, insts)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, _, ax = model(prep(xb, True), len(groups[b]))
            loss = Fn.binary_cross_entropy_with_logits(lo.float(), ys[b].to(dev))
            if ax is not None:
                ya = yax[b].to(dev); ok = ~torch.isnan(ya)
                la = Fn.binary_cross_entropy_with_logits(ax.float()[ok], ya[ok]) if ok.any() else torch.zeros((), device=dev)
                tot = loss + A.aux * la
                if b % 20 == 0:
                    ta += float(la)
            else:
                tot = loss
            opt.zero_grad(set_to_none=True); tot.backward(); opt.step(); sched.step()
            if b % 20 == 0:
                tl += float(loss); nl += 1
            nimg += len(groups[b]) * A.n_train
        torch.cuda.synchronize(); ept = time.time() - te
        h = dict(epoch=ep + 1, train_loss_sampled=tl / max(nl, 1), aux_loss_sampled=ta / max(nl, 1), epoch_sec=ept, img_per_s=nimg / ept)
        if len(va):
            Lv, _, AXv = predict(model, vols[va])
            lv = Fn.binary_cross_entropy_with_logits(torch.tensor(Lv), torch.tensor(yva, dtype=torch.float32), reduction="none").numpy()
            h.update(val_loss_bal=float((lv * wv).sum() / wv.sum()), val_auc=auroc(yva, Lv), val_auc_bal=auroc(yva, Lv, wv),
                     pred_sec=time.time() - te - ept)
            if AXv is not None:
                for j, k in enumerate(AUXL):
                    yy = AUXY[va, j]; ok = ~np.isnan(yy)
                    h[f"val_auc_aux_{k}"] = auroc(yy[ok], AXv[ok, j])
            if h["val_loss_bal"] < best[0]:
                best = (h["val_loss_bal"], ep + 1); best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        hist.append(h); log(tag, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
    if best_state is None:
        best_state = model.state_dict(); best = (float("nan"), epochs)
    model.load_state_dict(best_state)
    return model, dict(hist=hist, best_epoch=best[1], best_val_loss=best[0], n_tr=len(tr), n_tr_pos=int(ytr.sum()),
                       n_va=len(va), propensity_auc_tr=auroc(ytr, r_tr), draw_diag=diag)


def cohort():
    d = pd.read_csv(f"{R}/work/cohort.csv")
    d = d[d.host.isin(A.hosts.split(","))]
    has = np.array([os.path.exists(f"{CASES}/{v}.npy") for v in d.volume])
    log(f"cohort hosts={A.hosts} patches={A.patches}: {len(d)} rows, {has.sum()} with patches")
    d = d[has].reset_index(drop=True)
    assert d.volume.str.startswith("train_").all() and set(d.split) <= {"train", "dev"}
    assert hashlib.md5(open(C.LABELS, "rb").read()).hexdigest() == C.LABELS_MD5
    L = pd.read_csv(C.LABELS, index_col="volume").reindex(d.volume)
    assert (L.mosaic_attenuation_pattern.values == d.label.values)[d.label.notna().values].all(), "v6 label mismatch"
    d["hard"] = np.nan_to_num(L[HARD].values.astype(float), nan=0.0).sum(1)
    for k in AUXL:
        d[f"aux_{k}"] = L[k].values.astype(float)
    if A.excl != "none":
        nfall = 0; nall = []
        nmiss = 0
        for v in d.volume:
            if not os.path.exists(f"{R}/work/inst/{v}.npz"):
                nmiss += 1; continue
            z = np.load(f"{R}/work/inst/{v}.npz")
            assert abs(float(z["zooms"][2]) - 5) < 1e-3 and abs(float(z["mask_zooms"][2]) - 5) < 1e-3
            m = np.ones(NI, bool)
            if A.excl in ("dorsal", "both"):
                m &= z["post_dist_mm"] >= A.post_mm
            if A.excl in ("dense", "both"):
                m &= z["med12_hu"] <= A.dense_hu
            if m.sum() < 8:
                nfall += 1; m = np.ones(NI, bool)
            AVAIL[v] = m; nall.append(int(m.sum()))
        log(f"excl={A.excl}: allowed instances / case mean {np.mean(nall):.1f}, p5 {np.percentile(nall, 5):.0f}, "
            f"min {min(nall)}; cases falling back to all 128: {nfall}; cases without inst file (all 128): {nmiss}")
    return d


def inner_split(d, tr, seed=0):
    pids = np.unique(d.patient_id.values[tr])
    r = np.random.default_rng(seed + 100); va_p = set(r.choice(pids, int(round(0.1 * len(pids))), replace=False))
    is_va = d.patient_id.isin(va_p).values
    return np.where(tr & ~is_va)[0], np.where(tr & is_va)[0]


def gpu_logger(tag):
    f = open(f"{R}/logs/gpu_{A.cfg}_{tag}.csv", "a")
    return subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader",
                             "-l", "10"], stdout=f, stderr=subprocess.DEVNULL)


def main():
    sha = hashlib.sha256(open(WPATH, "rb").read()).hexdigest()
    assert sha == WSHA, sha
    cfg = dict(vars(A), init="torchvision ImageNet ResNet18 " + sha, patches_dir=CASES, hard_labels=HARD, aux_labels=AUXL,
               labels=C.LABELS, labels_md5=C.LABELS_MD5,
               patch=dict(NI=NI, PS=PS, ch=["fine0.75mm slab k", "fine0.75mm mean(k-1,k+1)", "coarse2.0mm slab k"],
                          window=("residual HU [-250,250] after per-case aerated-lung trend a+b*y+d*z" if A.patches == "v1" else
                                  "residual HU [-250,250] after per-slab piecewise median profile over 6 AP quantile bins"), nonlung=255))
    json.dump(cfg, open(f"{OUT}/config_{A.mode}.json", "w"), indent=1)
    lg = gpu_logger(A.mode)
    try:
        run()
    finally:
        lg.terminate()
        json.dump(C.opened_dirs(), open(f"{OUT}/opened_dirs_{A.mode}.json", "w"), indent=1)


def save_pred(d, idx, L, att, AX, path_csv, path_att):
    o = d.iloc[idx][["volume", "split", "fold"]].copy(); o["logit"] = L
    if AX is not None:
        for j, k in enumerate(AUXL):
            o[f"aux_{k}"] = AX[:, j]
    o.to_csv(path_csv, index=False); np.save(path_att, att.astype(np.float16))


def run():
    d = cohort()
    trn = (d.split == "train").values
    trainable = trn & d.label.notna().values & ~d.mask_qc_bad.astype(bool).values
    fold = d.fold.values.astype(int)
    if A.mode == "cv":
        for k in [int(f) for f in A.folds.split(",")]:
            if os.path.exists(f"{OUT}/oof_fold{k}.csv"):
                log("skip fold", k); continue
            tr, va = inner_split(d, trainable & (fold != k), seed=k)
            model, info = train_one(d, tr, va, A.epochs, f"fold{k}")
            te = np.where(trn & (fold == k))[0]
            L, att, AX = predict(model, d.volume.values[te])
            torch.save(model.state_dict(), f"{OUT}/fold{k}.pt")
            save_pred(d, te, L, att, AX, f"{OUT}/oof_fold{k}.csv", f"{OUT}/att_oof_fold{k}.npy")
            json.dump(info, open(f"{OUT}/hist_fold{k}.json", "w"), indent=1)
            yk = d.label.values[te]; ok = ~np.isnan(yk)
            log(f"fold{k} done best_epoch {info['best_epoch']} fold AUROC {auroc(yk[ok], L[ok]):.4f}")
            del model; torch.cuda.empty_cache()
        if all(os.path.exists(f"{OUT}/oof_fold{k}.csv") for k in range(5)):
            pd.concat([pd.read_csv(f"{OUT}/oof_fold{k}.csv") for k in range(5)]).to_csv(f"{OUT}/oof.csv", index=False)
            open(f"{OUT}/cv.done", "w").write(time.strftime("%F %T")); log("cv complete")
    if A.mode == "final":
        assert not os.path.exists(f"{OUT}/final.done"), "final already run"
        be = [json.load(open(f"{OUT}/hist_fold{k}.json"))["best_epoch"] for k in range(5)]
        E = int(np.median(be)); log("best epochs", be, "-> E*", E)
        model, info = train_one(d, np.where(trainable)[0], np.array([], int), E, "final")
        torch.save(model.state_dict(), f"{OUT}/final.pt")
        dv = np.where(d.split.values == "dev")[0]
        L, att, AX = predict(model, d.volume.values[dv])
        save_pred(d, dv, L, att, AX, f"{OUT}/dev.csv", f"{OUT}/att_dev.npy")
        json.dump(dict(info, E_star=E, best_epochs_cv=be), open(f"{OUT}/hist_final.json", "w"), indent=1)
        open(f"{OUT}/final.done", "w").write(time.strftime("%F %T")); log("final done")


if __name__ == "__main__":
    main()
