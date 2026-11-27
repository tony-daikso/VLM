#!/usr/bin/env python3
"""fibrosis_mil — step 2 (GPU): gated attention-MIL over simulated-5 mm subpleural patches, ONE 3-class softmax head
(0 陰性 / 1 輕微疤痕或條帶 / 2 明顯纖維化); masked cases (灰區 / v6 uncertain) are never in the loss.

Encoder : torchvision ResNet18, ImageNet init (local weights file), full fine-tune; NO CT-RATE-trained weights.
Head    : gated attention pooling (Ilse et al. 2018; V,U 512->128) -> dropout -> Linear(512, 3).
Data    : shards/{train,dev}_x.npy uint8 [N,192,3,96,96]; the whole shard is put on the GPU once (uint8) and
          augmented on the GPU (flip / rot90 / small intensity jitter), so the dataloader cannot bottleneck.
Train   : per step B bags x n_train instances (random subset of the 192), AdamW, bf16 autocast, cosine LR, class-weighted CE.
modes
  cv    : for each fold k (split.csv fold, patient-grouped): train on cohort folds != k (inner-val 10 % of patients for the epoch
          choice: min inner-val CE), predict fold k (all 192 instances) -> runs/<cfg>/oof.csv + att_oof.npy + fold<k>.pt
  final : train on ALL labelled cohort cases for E* epochs (median best epoch of cv), save final.pt, predict dev ONCE
          -> runs/<cfg>/dev.csv + att_dev.npy  (refuses to run twice: runs/<cfg>/final.done)
  bench : 1 fold, n steps, prints throughput (images/s) only.
test_locked / official valid are not in any shard."""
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
p.add_argument("--root", default="/work/james128333/Tony/fibrosis_mil")
p.add_argument("--cfg", default="c1")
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
p.add_argument("--train_index", default="")      # full-train scale-up: per-case npy files in CPU RAM (does not fit on the GPU)
p.add_argument("--cases_dir", default="")
p.add_argument("--io_threads", type=int, default=6)
A = p.parse_args()
R = A.root
OUT = f"{R}/runs/{A.cfg}"
os.makedirs(OUT, exist_ok=True)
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
    def __init__(self, drop=0.25):
        super().__init__()
        m = torchvision.models.resnet18()
        m.load_state_dict(torch.load(f"{R}/weights/resnet18-f37072fd.pth", map_location="cpu"))
        m.fc = nn.Identity()
        self.enc = m
        self.V = nn.Linear(512, 128); self.U = nn.Linear(512, 128); self.w = nn.Linear(128, 1)
        self.drop = nn.Dropout(drop); self.cls = nn.Linear(512, 3)

    def forward(self, x, nb):                       # x [nb*n, 3, H, W] float normalised
        h = self.enc(x).float().view(nb, -1, 512)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)    # [nb, n]
        a = torch.softmax(a, 1)
        z = (a.unsqueeze(-1) * h).sum(1)
        return self.cls(self.drop(z)), a


def prep(xu8, train):
    """xu8 uint8 [nb, n, 3, 96, 96] on GPU -> normalised float (channels_last)."""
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
    """uint8 bag batch on the GPU. X on GPU: direct gather; X on CPU: gather in a worker thread + pinned async copy."""
    if X.is_cuda:
        jt = torch.as_tensor(j, device=dev)
        return X[jt] if inst is None else X[jt.unsqueeze(1), inst.to(dev)]
    jt = torch.as_tensor(j)
    xb = X[jt] if inst is None else X[jt.unsqueeze(1), inst]
    return xb.pin_memory()


def batches(X, groups, insts=None, ahead=6):
    """yield GPU uint8 batches in order, prefetching `ahead` CPU gathers in the thread pool."""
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
        P.append(torch.softmax(lo.float(), 1).cpu().numpy()); ATT.append(a.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(ATT)


def train_one(X, y, tr_idx, va_idx, epochs, tag, bench=0):
    torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
    model = MIL(A.drop).to(dev).to(memory_format=torch.channels_last)
    enc_p = list(model.enc.parameters()); head_p = [q for n_, q in model.named_parameters() if not n_.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": A.lr}, {"params": head_p, "lr": A.lr_head}], weight_decay=A.wd)
    cnt = np.bincount(y[tr_idx].astype(int), minlength=3)
    cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device=dev)
    spe = len(tr_idx) // A.bs
    total = spe * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[A.lr, A.lr_head], total_steps=max(total, 1), pct_start=0.08,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    yt = torch.as_tensor(y, device=dev).long()
    hist, best, best_state = [], (1e9, -1), None
    step = 0
    for ep in range(epochs):
        model.train(); perm = rng.permutation(tr_idx); te = time.time(); tl = 0.0; nimg = 0
        groups = [perm[b * A.bs:(b + 1) * A.bs] for b in range(spe)]
        insts = [torch.stack([torch.randperm(192)[:A.n_train] for _ in j]) for j in groups]
        for b, xb in enumerate(batches(X, groups, insts)):                    # xb [bs, n_train, 3, 96, 96] uint8 on GPU
            j = groups[b]
            jt = torch.as_tensor(j, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, _ = model(prep(xb, True), len(j))
            loss = Fn.cross_entropy(lo.float(), yt[jt], weight=cw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += float(loss) if b % 20 == 0 else 0.0; nimg += len(j) * A.n_train; step += 1
            if bench and step == 10:
                torch.cuda.synchronize(); tb = time.time()
            if bench and step == bench:
                torch.cuda.synchronize(); dt = time.time() - tb
                log(f"BENCH {tag}: {(bench - 10) * A.bs * A.n_train / dt:.0f} img/s train, {(bench - 10) * A.bs / dt:.1f} bags/s, "
                    f"est epoch {spe / ((bench - 10) / dt):.0f} s for {len(tr_idx)} bags; mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                t1 = time.time(); Pv, _ = predict(model, X, va_idx[:256]); torch.cuda.synchronize()
                log(f"BENCH predict: {256 / (time.time() - t1):.1f} bags/s (192 inst)")
                return None, None
        torch.cuda.synchronize(); ept = time.time() - te
        if not len(va_idx):
            hist.append(dict(epoch=ep + 1, train_loss_sampled=tl / max(spe // 20, 1), epoch_sec=ept, img_per_s=nimg / ept))
            log(tag, json.dumps(hist[-1])); continue
        Pv, _ = predict(model, X, va_idx)
        yv = y[va_idx].astype(int)
        vloss = float(np.mean(-np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-9, 1)) * (cw.cpu().numpy()[yv])) / np.mean(cw.cpu().numpy()[yv]))
        m = (yv == 2) | (yv == 0)
        v_m1 = auroc(yv[m] == 2, np.log(Pv[m, 2] + 1e-9) - np.log(Pv[m, 0] + 1e-9))
        h = dict(epoch=ep + 1, train_loss_sampled=tl / max(spe // 20, 1), val_loss=vloss, val_M1=v_m1, epoch_sec=ept,
                 img_per_s=nimg / ept)
        hist.append(h); log(tag, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
        if len(va_idx) and vloss < best[0]:
            best = (vloss, ep + 1); best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        best_state = model.state_dict(); best = (float("nan"), epochs)
    model.load_state_dict(best_state)
    return model, dict(hist=hist, best_epoch=best[1], best_val_loss=best[0])


def load_cases():
    idx = pd.read_csv(A.train_index)
    n = len(idx) if not A.max_cases else min(A.max_cases, len(idx))
    idx = idx.iloc[:n].reset_index(drop=True)
    t = time.time()
    X = torch.empty((n, 192, 3, 96, 96), dtype=torch.uint8)
    Xn = X.numpy()

    def rd(i):
        Xn[i] = np.load(f"{A.cases_dir}/{idx.volume[i]}.npy")
    list(POOL.map(rd, range(n)))
    log(f"loaded {n} cases from {A.cases_dir} to CPU RAM in {time.time() - t:.0f} s ({X.numel() / 1e9:.1f} GB)")
    return idx, X


def load(split):
    if split == "train" and A.train_index:
        return load_cases()
    idx = pd.read_csv(f"{R}/shards/{split}_index.csv")
    xm = np.load(f"{R}/shards/{split}_x.npy", mmap_mode="r")
    n = len(idx) if not A.max_cases else min(A.max_cases, len(idx))
    t = time.time()
    X = torch.empty((n,) + xm.shape[1:], dtype=torch.uint8, device=dev)
    for i in range(0, n, 256):
        X[i:i + 256] = torch.from_numpy(np.ascontiguousarray(xm[i:min(i + 256, n)])).to(dev)
    log(f"loaded {split} {tuple(X.shape)} to GPU in {time.time() - t:.0f} s ({X.numel() / 1e9:.1f} GB)")
    return idx.iloc[:n].reset_index(drop=True), X


def inner_split(idx, tr, seed=0):
    pids = np.unique(idx.patient_id.values[tr])
    r = np.random.default_rng(seed + 100); va_p = set(r.choice(pids, int(round(0.1 * len(pids))), replace=False))
    is_va = idx.patient_id.isin(va_p).values
    return np.where(tr & ~is_va)[0], np.where(tr & is_va)[0]


def main():
    json.dump(vars(A), open(f"{OUT}/args_{A.mode}.json", "w"), indent=1)
    idx, X = load("train")
    y = np.nan_to_num(idx.fib3.values, nan=-1).astype(int)
    lab = y >= 0
    fold = idx.fold.values.astype(int)
    if A.mode == "bench":
        k = 0
        tr, va = inner_split(idx, lab & (fold != k))
        train_one(X, y, tr, va, 1, "bench", bench=A.bench_steps)
        return
    if A.mode == "cv":
        res = {}
        for k in [int(f) for f in A.folds.split(",")]:
            if os.path.exists(f"{OUT}/oof_fold{k}.csv"):
                log("skip fold", k); continue
            tr, va = inner_split(idx, lab & (fold != k), seed=k)
            model, info = train_one(X, y, tr, va, A.epochs, f"fold{k}")
            te = np.where(fold == k)[0]                                      # predict ALL fold-k cases (incl. masked 灰區)
            P, att = predict(model, X, te)
            torch.save(model.state_dict(), f"{OUT}/fold{k}.pt")
            d = idx.iloc[te][["volume"]].copy(); d["fold"] = k
            d[["p0", "p1", "p2"]] = P
            d.to_csv(f"{OUT}/oof_fold{k}.csv", index=False); np.save(f"{OUT}/att_oof_fold{k}.npy", att.astype(np.float16))
            json.dump(info, open(f"{OUT}/hist_fold{k}.json", "w"), indent=1)
            yk = y[te]; m = (yk == 2) | (yk == 0)
            log(f"fold{k} done best_epoch {info['best_epoch']} fold M1 {auroc(yk[m] == 2, np.log(P[m, 2]) - np.log(P[m, 0])):.4f}")
            del model; torch.cuda.empty_cache()
        if all(os.path.exists(f"{OUT}/oof_fold{k}.csv") for k in range(5)):
            O = pd.concat([pd.read_csv(f"{OUT}/oof_fold{k}.csv") for k in range(5)])
            O.to_csv(f"{OUT}/oof.csv", index=False)
            att = {k: np.load(f"{OUT}/att_oof_fold{k}.npy") for k in range(5)}
            order = np.concatenate([np.where(fold == k)[0] for k in range(5)])
            A_ = np.zeros((len(idx), 192), np.float16); A_[order] = np.concatenate([att[k] for k in range(5)])
            np.save(f"{OUT}/att_oof.npy", A_)
            open(f"{OUT}/cv.done", "w").write(time.strftime("%F %T"))
            log("cv complete")
    if A.mode == "final":
        assert not os.path.exists(f"{OUT}/final.done"), "final already run"
        be = [json.load(open(f"{OUT}/hist_fold{k}.json"))["best_epoch"] for k in range(5)]
        E = int(np.median(be))
        log("best epochs", be, "-> E*", E)
        tr = np.where(lab)[0]
        model, info = train_one(X, y, tr, np.array([], int), E, "final")
        torch.save(model.state_dict(), f"{OUT}/final.pt")
        del X; torch.cuda.empty_cache()
        didx, Xd = load("dev")
        P, att = predict(model, Xd, np.arange(len(didx)))
        d = didx[["volume"]].copy(); d[["p0", "p1", "p2"]] = P
        d.to_csv(f"{OUT}/dev.csv", index=False); np.save(f"{OUT}/att_dev.npy", att.astype(np.float16))
        json.dump(dict(info, E_star=E, best_epochs_cv=be), open(f"{OUT}/hist_final.json", "w"), indent=1)
        open(f"{OUT}/final.done", "w").write(time.strftime("%F %T"))
        log("final done")


if __name__ == "__main__":
    main()
