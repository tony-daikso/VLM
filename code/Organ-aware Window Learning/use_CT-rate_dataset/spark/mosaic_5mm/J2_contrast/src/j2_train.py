#!/usr/bin/env python3
"""J2_contrast step 2 (GPU, Spark GB10): gated attention-MIL on CONTRAST-type instances (j2_extract.py).  Recipe IDENTICAL to
F_MIL f_train.py v1 (ResNet18 torchvision ImageNet init (sha256 checked), full fine-tune, gated attention 512->128, dropout .25,
AdamW enc 1e-4 / head 1e-3, wd 1e-4, OneCycle cos, 12 epochs, bf16, GPU aug rot90/flip/+-5 % contrast/+-4 grey, confounder-
balanced sampling with propensity e = P(mosaic | age, lung volume, sex) (negatives drawn with e/(1-e), clipped 99th pct),
inner-val confounder-balanced loss for epoch selection, final E* = median best epoch).  Only the instance tensor differs:
  --variant C : work/patches_C  [128,3,64,64]  (R fine | contrast fine | contrast coarse); 64 train instances / bag
  --variant W : work/patches_W  [48,3,96,96]   (R 1.25 mm | R 1.25 mm 2.5D | R 3 mm); 32 train instances / bag (pixel budget ~v1)
  --variant V1: F_MIL work/patches (v1 control, same code path)
modes: cv | final.  --folds lets the queue run one fold per invocation (yield to J1 between folds).
test_locked / official valid are in no index (cohort = train/dev rows of split.csv, asserted)."""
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
import j2_common as C  # noqa: E402

C.guard()
p = argparse.ArgumentParser()
p.add_argument("--mode", default="cv")
p.add_argument("--cfg", default="pilot")
p.add_argument("--variant", default="C", choices=["C", "W", "V1"])
p.add_argument("--hosts", default="spark")
p.add_argument("--folds", default="0,1,2,3,4")
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--draws", type=int, default=6000)
p.add_argument("--n_train", type=int, default=0)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--lr_head", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--drop", type=float, default=0.25)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--io_threads", type=int, default=8)
p.add_argument("--pred_nb", type=int, default=16)
A = p.parse_args()
R = C.ROOT
CASES = {"C": f"{R}/work/patches_C", "W": f"{R}/work/patches_W", "V1": f"{C.FROOT}/work/patches"}[A.variant]
NI, PS = {"C": (128, 64), "W": (48, 96), "V1": (128, 64)}[A.variant]
if A.n_train == 0:
    A.n_train = {"C": 64, "W": 32, "V1": 64}[A.variant]
OUT = f"{R}/runs/{A.cfg}"
os.makedirs(OUT, exist_ok=True)
LABELS = (C.I2ROOT.replace("mosaic_5mm/I2_MILv2", "CT-rate/label_v6_1/in/labels_disease18.csv") if C.HOST == "spark"
          else "/media/daikso/Tony/CT-rate/owl18/labels_disease18.csv")
LABELS_MD5 = "9f639f477e75c686e84e176466bbe6a6"
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
T0 = time.time()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
WPATH = f"{C.FROOT}/weights/resnet18-f37072fd.pth"
WSHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(f"{OUT}/log_{A.mode}.txt", "a").write(s + "\n")


class MIL(nn.Module):
    def __init__(self, drop=0.25):
        super().__init__()
        m = torchvision.models.resnet18()
        m.load_state_dict(torch.load(WPATH, map_location="cpu"))
        m.fc = nn.Identity()
        self.enc = m
        self.V = nn.Linear(512, 128); self.U = nn.Linear(512, 128); self.w = nn.Linear(128, 1)
        self.drop = nn.Dropout(drop); self.cls = nn.Linear(512, 1)

    def forward(self, x, nb):
        h = self.enc(x).float().view(nb, -1, 512)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        a = torch.softmax(a, 1)
        z = (a.unsqueeze(-1) * h).sum(1)
        return self.cls(self.drop(z)).squeeze(-1), a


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
def predict(model, vols):
    model.eval()
    nb = A.pred_nb
    P, ATT = [], []
    groups = [list(vols[i:i + nb]) for i in range(0, len(vols), nb)]
    for j, xb in zip(groups, batches(groups)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, a = model(prep(xb, False), len(j))
        P.append(lo.float().cpu().numpy()); ATT.append(a.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(ATT)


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
    return m, r


def sample_probs(y, r):
    pr = np.where(y == 1, 0.5 / max((y == 1).sum(), 1), 0.0)
    rn = np.where(y == 0, r, 0.0)
    pr = pr + 0.5 * rn / rn.sum()
    return pr / pr.sum()


def train_one(d, tr, va, epochs, tag):
    torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
    model = MIL(A.drop).to(dev).to(memory_format=torch.channels_last)
    enc_p = list(model.enc.parameters()); head_p = [q for n_, q in model.named_parameters() if not n_.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": A.lr}, {"params": head_p, "lr": A.lr_head}], weight_decay=A.wd)
    ytr = d.label.values[tr].astype(int)
    pm, r_tr = balance_weights(d.iloc[tr], ytr)
    pr = sample_probs(ytr, r_tr)
    neg = ytr == 0
    wneg = pr[neg] / pr[neg].sum()
    diag = dict(pos_age=float(np.nanmean(d.age.values[tr][~neg])), neg_age_w=float(np.nansum(wneg * d.age.values[tr][neg])),
                pos_lung=float(d.lung_ml_5mm.values[tr][~neg].mean()), neg_lung_w=float((wneg * d.lung_ml_5mm.values[tr][neg]).sum()))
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
    hist, best, best_state = [], (1e9, -1), None
    for ep in range(epochs):
        model.train(); te = time.time(); tl = 0.0; nl = 0; nimg = 0
        draw = rng.choice(tr, size=spe * A.bs, replace=True, p=pr)
        groups = [list(vols[draw[b * A.bs:(b + 1) * A.bs]]) for b in range(spe)]
        ys = [torch.tensor(d.label.values[draw[b * A.bs:(b + 1) * A.bs]], dtype=torch.float32) for b in range(spe)]
        insts = [[rng.choice(NI, A.n_train, replace=False) for _ in g] for g in groups]
        for b, xb in enumerate(batches(groups, insts)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, _ = model(prep(xb, True), len(groups[b]))
            loss = Fn.binary_cross_entropy_with_logits(lo.float(), ys[b].to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if b % 20 == 0:
                tl += float(loss); nl += 1
            nimg += len(groups[b]) * A.n_train
        torch.cuda.synchronize(); ept = time.time() - te
        h = dict(epoch=ep + 1, train_loss_sampled=tl / max(nl, 1), epoch_sec=ept, img_per_s=nimg / ept)
        if len(va):
            Lv, _ = predict(model, vols[va])
            lv = Fn.binary_cross_entropy_with_logits(torch.tensor(Lv), torch.tensor(yva, dtype=torch.float32), reduction="none").numpy()
            h.update(val_loss_bal=float((lv * wv).sum() / wv.sum()), val_auc=auroc(yva, Lv), val_auc_bal=auroc(yva, Lv, wv),
                     pred_sec=time.time() - te - ept)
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
    log(f"cohort hosts={A.hosts} variant={A.variant}: {len(d)} rows, {has.sum()} with patches")
    d = d[has].reset_index(drop=True)
    assert d.volume.str.startswith("train_").all() and set(d.split) <= {"train", "dev"}
    assert hashlib.md5(open(LABELS, "rb").read()).hexdigest() == LABELS_MD5
    L = pd.read_csv(LABELS, index_col="volume").reindex(d.volume)
    assert (L.mosaic_attenuation_pattern.values == d.label.values)[d.label.notna().values].all(), "v6 label mismatch"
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


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_w(model, name):
    path = f"{OUT}/{name}"
    torch.save(model.state_dict(), path)
    open(f"{OUT}/weights_md5.txt", "a").write(f"{md5(path)}  runs/{A.cfg}/{name}\n")


def main():
    sha = hashlib.sha256(open(WPATH, "rb").read()).hexdigest()
    assert sha == WSHA, sha
    cfg = dict(vars(A), init="torchvision ImageNet ResNet18 " + sha, patches_dir=CASES, NI=NI, PS=PS, labels=LABELS,
               labels_md5=LABELS_MD5,
               channels={"C": ["R fine 0.75mm slab k (=v1 ch0)", "contrast C fine 0.75mm", "contrast C coarse 2.0mm"],
                         "W": ["R 1.25mm slab k (120mm FOV)", "R 1.25mm mean(k-1,k+1)", "R 3.0mm slab k (288mm FOV)"],
                         "V1": ["v1"]}[A.variant])
    json.dump(cfg, open(f"{OUT}/config_{A.mode}.json", "w"), indent=1)
    lg = gpu_logger(A.mode)
    try:
        run()
    finally:
        lg.terminate()
        json.dump(C.opened_dirs(), open(f"{OUT}/opened_dirs_{A.mode}.json", "w"), indent=1)


def save_pred(d, idx, L, att, path_csv, path_att):
    o = d.iloc[idx][["volume", "split", "fold"]].copy(); o["logit"] = L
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
            L, att = predict(model, d.volume.values[te])
            save_w(model, f"fold{k}.pt")
            save_pred(d, te, L, att, f"{OUT}/oof_fold{k}.csv", f"{OUT}/att_oof_fold{k}.npy")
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
        save_w(model, "final.pt")
        dv = np.where(d.split.values == "dev")[0]
        L, att = predict(model, d.volume.values[dv])
        save_pred(d, dv, L, att, f"{OUT}/dev.csv", f"{OUT}/att_dev.npy")
        json.dump(dict(info, E_star=E, best_epochs_cv=be), open(f"{OUT}/hist_final.json", "w"), indent=1)
        open(f"{OUT}/final.done", "w").write(time.strftime("%F %T")); log("final done")


if __name__ == "__main__":
    main()
