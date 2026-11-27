#!/usr/bin/env python3
"""bronchiectasis_mil5 step 2 (GPU, nano5): gated attention-MIL over SIMULATED-5 mm lung-wide 2.5D patches.

Recipe = fibrosis_mil fm_train.py c1 (ResNet18 ImageNet init, full fine-tune, gated attention V,U 512->128, dropout .25,
AdamW enc 1e-4 / head 1e-3, wd 1e-4, OneCycle cos, 12 epochs, 8 bags/step x 128 of 192 instances, bf16, GPU aug rot90/flip/
+-5 % contrast/+-4 grey) with the head changed to K sigmoid outputs:
  c1: K=2 [bronchiectasis (main), peribronchial_thickening (aux)], BCE with per-output pos_weight = neg/pos of the train fold
  c2: K=1 [bronchiectasis]
NaN labels are masked out of the loss.  Epoch = min inner-val (10 % patients) pos-weighted BCE of bronchiectasis.
Data : per-case uint8 npy [192,3,96,96] (cases_dir) listed in --index (columns volume, fold, patient_id, y_bx, y_pbt);
       loaded once into CPU RAM (or GPU with --gpu_resident).  Every case is a 5 mm-sim patch set (bx_extract.py).
modes cv / final / bench / predict (final: train on all, predict --dev_index once; refuses to run twice).
test_locked / official valid are in no index."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torchvision

p = argparse.ArgumentParser()
p.add_argument("--mode", default="cv")
p.add_argument("--root", default="/work/u3254574/Tony/bronchiectasis_mil5")
p.add_argument("--cfg", default="c1")
p.add_argument("--tasks", default="y_bx,y_pbt")
p.add_argument("--index", required=True)
p.add_argument("--dev_index", default="")
p.add_argument("--cases_dir", default="")
p.add_argument("--folds", default="0,1,2,3,4")
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--n_train", type=int, default=128)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--lr_head", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--drop", type=float, default=0.25)
p.add_argument("--bench_steps", type=int, default=60)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_cases", type=int, default=0)
p.add_argument("--io_threads", type=int, default=8)
p.add_argument("--gpu_resident", type=int, default=0)
A = p.parse_args()
R = A.root
CASES = A.cases_dir or f"{R}/cases"
OUT = f"{R}/runs/{A.cfg}"
os.makedirs(OUT, exist_ok=True)
TASKS = A.tasks.split(",")
K = len(TASKS)
assert TASKS[0] == "y_bx"
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
T0 = time.time()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(f"{OUT}/log_{A.mode}.txt", "a").write(s + "\n")


class MIL(nn.Module):
    def __init__(self, k, drop=0.25):
        super().__init__()
        m = torchvision.models.resnet18()
        m.load_state_dict(torch.load(f"{R}/weights/resnet18-f37072fd.pth", map_location="cpu"))
        m.fc = nn.Identity()
        self.enc = m
        self.V = nn.Linear(512, 128); self.U = nn.Linear(512, 128); self.w = nn.Linear(128, 1)
        self.drop = nn.Dropout(drop); self.cls = nn.Linear(512, k)

    def forward(self, x, nb):
        h = self.enc(x).float().view(nb, -1, 512)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        a = torch.softmax(a, 1)
        z = (a.unsqueeze(-1) * h).sum(1)
        return self.cls(self.drop(z)), a


def prep(xu8, train):
    nb, n = xu8.shape[:2]
    x = xu8.reshape(nb * n, 3, 96, 96).float()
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


def auroc(y, s):
    y = np.asarray(y, float); s = np.asarray(s, float)
    if y.min() == y.max():
        return float("nan")
    o = np.argsort(s, kind="mergesort"); s, y = s[o], y[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, 1 - y); posw = np.bincount(inv, y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


POOL = ThreadPoolExecutor(max(A.io_threads, 1))


def fetch(X, j, inst=None):
    if X.is_cuda:
        jt = torch.as_tensor(j, device=dev)
        return X[jt] if inst is None else X[jt.unsqueeze(1), inst.to(dev)]
    jt = torch.as_tensor(j)
    xb = X[jt] if inst is None else X[jt.unsqueeze(1), inst]
    return xb.pin_memory()


def batches(X, groups, insts=None, ahead=8):
    futs = []
    for i in range(len(groups)):
        futs.append(POOL.submit(fetch, X, groups[i], None if insts is None else insts[i]))
        if len(futs) > ahead:
            yield futs.pop(0).result().to(dev, non_blocking=True)
    for f in futs:
        yield f.result().to(dev, non_blocking=True)


@torch.no_grad()
def predict(model, X, idx, nb=16):
    model.eval()
    P, ATT = [], []
    groups = [idx[i:i + nb] for i in range(0, len(idx), nb)]
    for j, xb in zip(groups, batches(X, groups)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, a = model(prep(xb, False), len(j))
        P.append(lo.float().cpu().numpy()); ATT.append(a.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(ATT)          # logits [n, K], attention [n, 192]


def bce_masked(lo, yt, pw):
    m = ~torch.isnan(yt)
    l = Fn.binary_cross_entropy_with_logits(lo, torch.nan_to_num(yt), pos_weight=pw, reduction="none")
    return (l * m).sum() / m.sum().clamp(min=1)


def train_one(X, Y, tr_idx, va_idx, epochs, tag, bench=0):
    torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
    model = MIL(K, A.drop).to(dev).to(memory_format=torch.channels_last)
    enc_p = list(model.enc.parameters()); head_p = [q for n_, q in model.named_parameters() if not n_.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": A.lr}, {"params": head_p, "lr": A.lr_head}], weight_decay=A.wd)
    Yt = Y[tr_idx]
    pos = np.nansum(Yt, 0); neg = np.sum(~np.isnan(Yt), 0) - pos
    pw = torch.tensor(neg / np.maximum(pos, 1), dtype=torch.float32, device=dev)
    spe = len(tr_idx) // A.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[A.lr, A.lr_head], total_steps=max(spe * epochs, 1), pct_start=0.08,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    YT = torch.as_tensor(Y, device=dev, dtype=torch.float32)
    hist, best, best_state = [], (1e9, -1), None
    step = 0
    for ep in range(epochs):
        model.train(); perm = rng.permutation(tr_idx); te = time.time(); tl = 0.0; nimg = 0
        groups = [perm[b * A.bs:(b + 1) * A.bs] for b in range(spe)]
        insts = [torch.stack([torch.randperm(192)[:A.n_train] for _ in j]) for j in groups]
        for b, xb in enumerate(batches(X, groups, insts)):
            jt = torch.as_tensor(groups[b], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, _ = model(prep(xb, True), len(groups[b]))
            loss = bce_masked(lo.float(), YT[jt], pw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += float(loss) if b % 20 == 0 else 0.0; nimg += len(groups[b]) * A.n_train; step += 1
            if bench and step == 10:
                torch.cuda.synchronize(); tb = time.time()
            if bench and step == bench:
                torch.cuda.synchronize(); dt = time.time() - tb
                log(f"BENCH {tag}: {(bench - 10) * A.bs * A.n_train / dt:.0f} img/s train, {(bench - 10) * A.bs / dt:.1f} bags/s, "
                    f"est epoch {spe / ((bench - 10) / dt):.0f} s for {len(tr_idx)} bags; mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                t1 = time.time(); predict(model, X, va_idx[:256]); torch.cuda.synchronize()
                log(f"BENCH predict: {min(256, len(va_idx)) / (time.time() - t1):.1f} bags/s (192 inst)")
                return None, None
        torch.cuda.synchronize(); ept = time.time() - te
        if not len(va_idx):
            hist.append(dict(epoch=ep + 1, train_loss_sampled=tl / max(spe // 20, 1), epoch_sec=ept, img_per_s=nimg / ept))
            log(tag, json.dumps(hist[-1])); continue
        Lv, _ = predict(model, X, va_idx)
        yv = Y[va_idx, 0]; ok = ~np.isnan(yv)
        lv = Fn.binary_cross_entropy_with_logits(torch.tensor(Lv[ok, 0]), torch.tensor(yv[ok]), pos_weight=pw[0].cpu(), reduction="none")
        wv = np.where(yv[ok] == 1, float(pw[0]), 1.0)
        vloss = float((lv.numpy()).sum() / wv.sum())
        h = dict(epoch=ep + 1, train_loss_sampled=tl / max(spe // 20, 1), val_loss=vloss, val_auc_bx=auroc(yv[ok], Lv[ok, 0]),
                 epoch_sec=ept, img_per_s=nimg / ept)
        if K > 1:
            y2 = Y[va_idx, 1]; o2 = ~np.isnan(y2); h["val_auc_pbt"] = auroc(y2[o2], Lv[o2, 1])
        hist.append(h); log(tag, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
        if vloss < best[0]:
            best = (vloss, ep + 1); best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        best_state = model.state_dict(); best = (float("nan"), epochs)
    model.load_state_dict(best_state)
    return model, dict(hist=hist, best_epoch=best[1], best_val_loss=best[0])


def load_cases(index_csv):
    idx = pd.read_csv(index_csv)
    n = len(idx) if not A.max_cases else min(A.max_cases, len(idx))
    idx = idx.iloc[:n].reset_index(drop=True)
    assert idx.volume.str.startswith("train_").all()
    t = time.time()
    X = torch.empty((n, 192, 3, 96, 96), dtype=torch.uint8)
    Xn = X.numpy()

    def rd(i):
        Xn[i] = np.load(f"{CASES}/{idx.volume[i]}.npy")
    list(POOL.map(rd, range(n)))
    log(f"loaded {n} cases from {CASES} to CPU RAM in {time.time() - t:.0f} s ({X.numel() / 1e9:.1f} GB)")
    if A.gpu_resident:
        X = X.to(dev); log("moved to GPU")
    return idx, X


def inner_split(idx, tr, seed=0):
    pids = np.unique(idx.patient_id.values[tr])
    r = np.random.default_rng(seed + 100); va_p = set(r.choice(pids, int(round(0.1 * len(pids))), replace=False))
    is_va = idx.patient_id.isin(va_p).values
    return np.where(tr & ~is_va)[0], np.where(tr & is_va)[0]


def save_pred(d, L, att, path, attpath):
    for t_, nm in enumerate(TASKS):
        d["logit_" + nm[2:]] = L[:, t_]
    d.to_csv(path, index=False); np.save(attpath, att.astype(np.float16))


def main():
    json.dump(vars(A), open(f"{OUT}/args_{A.mode}.json", "w"), indent=1)
    idx, X = load_cases(A.index)
    Y = idx[TASKS].values.astype(np.float32)
    lab = ~np.isnan(Y[:, 0])
    fold = idx.fold.values.astype(int)
    if A.mode == "bench":
        tr, va = inner_split(idx, lab & (fold != 0))
        train_one(X, Y, tr, va, 1, "bench", bench=A.bench_steps)
        return
    if A.mode == "cv":
        for k in [int(f) for f in A.folds.split(",")]:
            if os.path.exists(f"{OUT}/oof_fold{k}.csv"):
                log("skip fold", k); continue
            tr, va = inner_split(idx, lab & (fold != k), seed=k)
            model, info = train_one(X, Y, tr, va, A.epochs, f"fold{k}")
            te = np.where(fold == k)[0]
            L, att = predict(model, X, te)
            torch.save(model.state_dict(), f"{OUT}/fold{k}.pt")
            d = idx.iloc[te][["volume"]].copy(); d["fold"] = k
            save_pred(d, L, att, f"{OUT}/oof_fold{k}.csv", f"{OUT}/att_oof_fold{k}.npy")
            json.dump(info, open(f"{OUT}/hist_fold{k}.json", "w"), indent=1)
            yk = Y[te, 0]; ok = ~np.isnan(yk)
            log(f"fold{k} done best_epoch {info['best_epoch']} fold AUROC bx {auroc(yk[ok], L[ok, 0]):.4f}")
            del model; torch.cuda.empty_cache()
        if all(os.path.exists(f"{OUT}/oof_fold{k}.csv") for k in range(5)):
            O_ = pd.concat([pd.read_csv(f"{OUT}/oof_fold{k}.csv") for k in range(5)])
            O_.to_csv(f"{OUT}/oof.csv", index=False)
            att = {k: np.load(f"{OUT}/att_oof_fold{k}.npy") for k in range(5)}
            order = np.concatenate([np.where(fold == k)[0] for k in range(5)])
            A_ = np.zeros((len(idx), 192), np.float16); A_[order] = np.concatenate([att[k] for k in range(5)])
            np.save(f"{OUT}/att_oof.npy", A_)
            open(f"{OUT}/cv.done", "w").write(time.strftime("%F %T"))
            log("cv complete")
    if A.mode == "final":
        assert not os.path.exists(f"{OUT}/final.done"), "final already run"
        assert A.dev_index, "need --dev_index"
        be = [json.load(open(f"{OUT}/hist_fold{k}.json"))["best_epoch"] for k in range(5)]
        E = int(np.median(be))
        log("best epochs", be, "-> E*", E)
        model, info = train_one(X, Y, np.where(lab)[0], np.array([], int), E, "final")
        torch.save(model.state_dict(), f"{OUT}/final.pt")
        del X; torch.cuda.empty_cache()
        didx, Xd = load_cases(A.dev_index)
        L, att = predict(model, Xd, np.arange(len(didx)))
        save_pred(didx[["volume"]].copy(), L, att, f"{OUT}/dev.csv", f"{OUT}/att_dev.npy")
        json.dump(dict(info, E_star=E, best_epochs_cv=be), open(f"{OUT}/hist_final.json", "w"), indent=1)
        open(f"{OUT}/final.done", "w").write(time.strftime("%F %T"))
        log("final done")


if __name__ == "__main__":
    main()
