#!/usr/bin/env python3
"""fib5 — step 2 (GPU): gated attention-MIL, recipe full_c1 unchanged, on the 5 mm-compliant patch cache (fib5_extract.py).

Copied from fibrosis_mil/src/fm_train.py (old file untouched).  Model / optimiser / augmentation / epochs / folds / inner-val
rule / E* rule are identical (cfg c1: epochs 12, n_train 128, bs 8, lr 1e-4 enc / 1e-3 head, wd 1e-4, drop .25, seed 0).
Changes:
  * data = fib5/work/patches/<vol>.npy (5 mm vol5 + 5 mm TS lung mask only), read per batch by a thread pool from disk
    (the 112 GB cache does not fit in RAM on the 3080 box); cohort / folds / labels = copies of the old cohort files.
  * init = torchvision ImageNet ResNet18 file, sha256 checked (must start with f37072fd, the official torchvision hash);
    NO old MIL / CT-RATE weights: the guard below forbids opening anything under fibrosis_mil*/ and any thin-slice asset.
  * every model is saved (fold<k>.pt, final.pt).
modes: bench | cv | final (dev predicted ONCE; refuses twice).
test_locked / official valid are not in the cohort files."""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "/fibrosis_mil", "valid_fixed", "test_locked", "/masks_thin")


def _audit(ev, args):
    if ev == "open" and args and isinstance(args[0], str):
        for f in FORBID:
            if f in args[0]:
                raise PermissionError(f"fib5 guard: forbidden path opened: {args[0]}")


sys.addaudithook(_audit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
import torchvision  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--mode", default="cv")
p.add_argument("--root", default="/media/daikso/Tony/CT-rate/owl18/fib5")
p.add_argument("--cfg", default="full_c1_5mm")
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
p.add_argument("--io_threads", type=int, default=8)
p.add_argument("--ahead", type=int, default=24)
p.add_argument("--cases_dir", default="")
p.add_argument("--ram", type=int, default=0)          # 1 = preload all cases into CPU RAM (nano5b: 200 GB); 0 = read files per batch
p.add_argument("--max_cases", type=int, default=0)    # bench only
A = p.parse_args()
R = A.root
CASES = A.cases_dir or f"{R}/work/patches"
OUT = f"{R}/runs/{A.cfg}"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
T0 = time.time()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
WFILE = f"{R}/weights/resnet18-f37072fd.pth"


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(f"{OUT}/log_{A.mode}.txt", "a").write(s + "\n")


def check_weights():
    h = hashlib.sha256(open(WFILE, "rb").read()).hexdigest()
    assert h.startswith("f37072fd"), f"not the torchvision ImageNet ResNet18 file: {h}"
    return h


class MIL(nn.Module):
    def __init__(self, drop=0.25):
        super().__init__()
        m = torchvision.models.resnet18()
        m.load_state_dict(torch.load(WFILE, map_location="cpu"))
        m.fc = nn.Identity()
        self.enc = m
        self.V = nn.Linear(512, 128); self.U = nn.Linear(512, 128); self.w = nn.Linear(128, 1)
        self.drop = nn.Dropout(drop); self.cls = nn.Linear(512, 3)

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
VOLS = None
XRAM = None


def load_ram(vols):
    t = time.time()
    X = torch.empty((len(vols), 192, 3, 96, 96), dtype=torch.uint8)
    Xn = X.numpy()

    def rd(i):
        Xn[i] = np.load(f"{CASES}/{vols[i]}.npy")
    list(POOL.map(rd, range(len(vols))))
    log(f"loaded {len(vols)} cases to CPU RAM in {time.time() - t:.0f} s ({X.numel() / 1e9:.1f} GB)")
    return X


def fetch(j, inst=None):
    """uint8 bag batch [len(j), n, 3, 96, 96] read from the per-case npy files, pinned for async copy."""
    if XRAM is not None:
        jt = torch.as_tensor(j)
        return (XRAM[jt] if inst is None else XRAM[jt.unsqueeze(1), inst]).pin_memory()
    xs = []
    for t, i in enumerate(j):
        a = np.load(f"{CASES}/{VOLS[i]}.npy")
        xs.append(a if inst is None else a[inst[t].numpy()])
    return torch.from_numpy(np.stack(xs)).pin_memory()


def batches(groups, insts=None, ahead=None):
    ahead = ahead or A.ahead
    futs = []
    for i in range(len(groups)):
        futs.append(POOL.submit(fetch, groups[i], None if insts is None else insts[i]))
        if len(futs) > ahead:
            yield futs.pop(0).result().to(dev, non_blocking=True)
    for f in futs:
        yield f.result().to(dev, non_blocking=True)


@torch.no_grad()
def predict(model, idx, nb=16):
    model.eval()
    P, ATT = [], []
    groups = [idx[i:i + nb] for i in range(0, len(idx), nb)]
    for j, xb in zip(groups, batches(groups)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, a = model(prep(xb, False), len(j))
        P.append(torch.softmax(lo.float(), 1).cpu().numpy()); ATT.append(a.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(ATT)


def train_one(y, tr_idx, va_idx, epochs, tag, bench=0):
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
        for b, xb in enumerate(batches(groups, insts)):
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
                t1 = time.time(); predict(model, va_idx[:256]); torch.cuda.synchronize()
                log(f"BENCH predict: {256 / (time.time() - t1):.1f} bags/s (192 inst)")
                return None, None
        torch.cuda.synchronize(); ept = time.time() - te
        if not len(va_idx):
            hist.append(dict(epoch=ep + 1, train_loss_sampled=tl / max(spe // 20, 1), epoch_sec=ept, img_per_s=nimg / ept))
            log(tag, json.dumps(hist[-1])); continue
        Pv, _ = predict(model, va_idx)
        yv = y[va_idx].astype(int)
        vloss = float(np.mean(-np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-9, 1)) * (cw.cpu().numpy()[yv])) / np.mean(cw.cpu().numpy()[yv]))
        m = (yv == 2) | (yv == 0)
        v_m1 = auroc(yv[m] == 2, np.log(Pv[m, 2] + 1e-9) - np.log(Pv[m, 0] + 1e-9))
        h = dict(epoch=ep + 1, train_loss_sampled=tl / max(spe // 20, 1), val_loss=vloss, val_M1=v_m1, epoch_sec=ept,
                 img_per_s=nimg / ept)
        hist.append(h); log(tag, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
        if vloss < best[0]:
            best = (vloss, ep + 1); best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        best_state = model.state_dict(); best = (float("nan"), epochs)
    model.load_state_dict(best_state)
    return model, dict(hist=hist, best_epoch=best[1], best_val_loss=best[0])


def load_index(split):
    f = f"{R}/work/{'cohort_full.csv' if split == 'train' else 'cohort_dev.csv'}"
    C = pd.read_csv(f)
    assert set(C.split) == {split}
    ok = np.array([os.path.exists(f"{CASES}/{v}.npy") for v in C.volume])
    log(f"{split}: {len(C)} cohort rows, {ok.sum()} with patches, missing {list(C.volume[~ok])[:10]}")
    C = C[ok].reset_index(drop=True)
    if A.max_cases:
        C = C.iloc[:A.max_cases].reset_index(drop=True)
    return C


def inner_split(idx, tr, seed=0):
    pids = np.unique(idx.patient_id.values[tr])
    r = np.random.default_rng(seed + 100); va_p = set(r.choice(pids, int(round(0.1 * len(pids))), replace=False))
    is_va = idx.patient_id.isin(va_p).values
    return np.where(tr & ~is_va)[0], np.where(tr & is_va)[0]


def main():
    global VOLS, XRAM
    sha = check_weights()
    json.dump(dict(vars(A), init_sha256=sha, cases_dir=CASES), open(f"{OUT}/args_{A.mode}.json", "w"), indent=1)
    idx = load_index("train")
    VOLS = list(idx.volume)
    if A.ram:
        XRAM = load_ram(VOLS)
    y = np.nan_to_num(idx.fib3.values, nan=-1).astype(int)
    lab = y >= 0
    fold = idx.fold.values.astype(int)
    if A.mode == "bench":
        tr, va = inner_split(idx, lab & (fold != 0))
        train_one(y, tr, va, 1, "bench", bench=A.bench_steps)
        return
    if A.mode == "cv":
        for k in [int(f) for f in A.folds.split(",")]:
            if os.path.exists(f"{OUT}/oof_fold{k}.csv"):
                log("skip fold", k); continue
            tr, va = inner_split(idx, lab & (fold != k), seed=k)
            model, info = train_one(y, tr, va, A.epochs, f"fold{k}")
            torch.save(model.state_dict(), f"{OUT}/fold{k}.pt")
            te = np.where(fold == k)[0]
            P, att = predict(model, te)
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
        model, info = train_one(y, tr, np.array([], int), E, "final")
        torch.save(model.state_dict(), f"{OUT}/final.pt")
        didx = load_index("dev")
        VOLS = list(didx.volume)
        if A.ram:
            XRAM = None; XRAM = load_ram(VOLS)
        P, att = predict(model, np.arange(len(didx)))
        d = didx[["volume"]].copy(); d[["p0", "p1", "p2"]] = P
        d.to_csv(f"{OUT}/dev.csv", index=False); np.save(f"{OUT}/att_dev.npy", att.astype(np.float16))
        json.dump(dict(info, E_star=E, best_epochs_cv=be), open(f"{OUT}/hist_final.json", "w"), indent=1)
        open(f"{OUT}/final.done", "w").write(time.strftime("%F %T"))
        log("final done")


if __name__ == "__main__":
    main()
