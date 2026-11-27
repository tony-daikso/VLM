#!/usr/bin/env python3
"""fib_xres / model — MIL train x test resolution matrix for 肺纖維化 (thin vs 5 mm; thin allowed ONLY inside fib_xres).

Copied from fib5/src/fib5_train.py (fib5 file untouched). Model / optimiser / augmentation / epochs / folds / inner-val rule /
seeds are identical to full_c1_5mm (cfg c1: epochs 12, n_train 128, bs 8, lr 1e-4 enc / 1e-3 head, wd 1e-4, drop .25,
seed 0, ImageNet ResNet18 init sha256 f37072fd..., inner val = 10 % of training patients, best epoch by inner val loss).
Data: two PAIRED patch caches with the SAME 192 instances per case (fx_thin_extract.py, bit-exact 5 mm check):
  --dir5    fib5 5 mm patches (vol5 slab 5 mm)        --dirthin  thin twin (1.5 mm slab, same centres / grid / window)
Changes vs fib5_train.py:
  --res thin | 5mm | mix  training resolution.  mix = every epoch each training case is drawn ONCE, at a resolution assigned by
                          a balanced random 50/50 split (rng seed+7, independent of the case-order rng -> same batches as
                          thin / 5 mm runs); same number of steps as a single-resolution run. Inner val loss for model
                          selection = mean of the thin and 5 mm inner-val losses (mix only).
  OOF: each fold model predicts its held-out fold at BOTH resolutions -> oof_fold<k>_{thin,5mm}.csv -> oof_{thin,5mm}.csv
  mode xinfer: load fold<k>.pt of an existing run (--xinfer_run, e.g. fib5 full_c1_5mm) and predict its held-out fold at
               --xres (cell 3 = 5 mm model on thin; also re-predict at 5 mm as a reproduction check of the original OOF).
  NO final / dev mode (no dev evaluation in this comparison; cohort_dev is never opened).
Case set = train cohort rows that have BOTH patch files and thin status ok (lists/ids_pair_ok.txt), identical for all cells.
modes: bench | cv | xinfer"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

FORBID = ("test_locked", "valid_fixed", "cohort_dev", "/CTDATA")


def _audit(ev, args):
    if ev == "open" and args and isinstance(args[0], str):
        for f in FORBID:
            if f in args[0]:
                raise PermissionError(f"fib_xres guard: forbidden path opened: {args[0]}")


sys.addaudithook(_audit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
import torchvision  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--mode", default="cv")
p.add_argument("--root", required=True)                 # fib_xres/model root (lists/, weights/, runs/)
p.add_argument("--cfg", required=True)                  # run name, e.g. thin_c1 / mix_c1 / xinfer_5mm_c1
p.add_argument("--res", default="thin", choices=["thin", "5mm", "mix"])
p.add_argument("--dir5", required=True)
p.add_argument("--dirthin", required=True)
p.add_argument("--ids", default="")                     # default <root>/lists/ids_pair_ok.txt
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
p.add_argument("--io_threads", type=int, default=12)
p.add_argument("--ahead", type=int, default=24)
p.add_argument("--ram", default="")                     # comma list of resolutions preloaded into CPU RAM, e.g. "thin,5mm"
p.add_argument("--max_cases", type=int, default=0)      # bench only
p.add_argument("--xinfer_run", default="")              # xinfer: dir holding fold<k>.pt
p.add_argument("--xres", default="thin,5mm")            # xinfer: resolutions to predict
A = p.parse_args()
R = A.root
DIRS = {"5mm": A.dir5, "thin": A.dirthin}
OUT = f"{R}/runs/{A.cfg}"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
T0 = time.time()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
WFILE = f"{R}/weights/resnet18-f37072fd.pth"
RES2I = {"thin": 0, "5mm": 1}


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(f"{OUT}/log_{A.mode}.txt", "a").write(s + "\n")


def check_weights():
    h = hashlib.sha256(open(WFILE, "rb").read()).hexdigest()
    assert h.startswith("f37072fd"), f"not the torchvision ImageNet ResNet18 file: {h}"
    return h


class MIL(nn.Module):
    def __init__(self, drop=0.25, pretrained=True):
        super().__init__()
        m = torchvision.models.resnet18()
        if pretrained:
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
XRAM = {}


def load_ram(vols, res):
    t = time.time()
    X = torch.empty((len(vols), 192, 3, 96, 96), dtype=torch.uint8)
    Xn = X.numpy()

    def rd(i):
        Xn[i] = np.load(f"{DIRS[res]}/{vols[i]}.npy")
    list(POOL.map(rd, range(len(vols))))
    log(f"loaded {len(vols)} {res} cases to CPU RAM in {time.time() - t:.0f} s ({X.numel() / 1e9:.1f} GB)")
    return X


def fetch(j, res, inst=None):
    """uint8 bag batch [len(j), n, 3, 96, 96]; res = per-bag resolution list."""
    xs = []
    for t, i in enumerate(j):
        r = res[t]
        if r in XRAM:
            a = XRAM[r][int(i)] if inst is None else XRAM[r][int(i)][inst[t]]
            xs.append(a)
        else:
            a = np.load(f"{DIRS[r]}/{VOLS[i]}.npy")
            xs.append(torch.from_numpy(a if inst is None else a[inst[t].numpy()]))
    return torch.stack(xs).pin_memory()


def batches(groups, resl, insts=None, ahead=None):
    ahead = ahead or A.ahead
    futs = []
    for i in range(len(groups)):
        futs.append(POOL.submit(fetch, groups[i], resl[i], None if insts is None else insts[i]))
        if len(futs) > ahead:
            yield futs.pop(0).result().to(dev, non_blocking=True)
    for f in futs:
        yield f.result().to(dev, non_blocking=True)


@torch.no_grad()
def predict(model, idx, res, nb=16):
    model.eval()
    P, ATT = [], []
    groups = [idx[i:i + nb] for i in range(0, len(idx), nb)]
    resl = [[res] * len(g) for g in groups]
    for j, xb in zip(groups, batches(groups, resl)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, a = model(prep(xb, False), len(j))
        P.append(torch.softmax(lo.float(), 1).cpu().numpy()); ATT.append(a.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(ATT)


def wloss(P, yv, cw):
    return float(np.mean(-np.log(np.clip(P[np.arange(len(yv)), yv], 1e-9, 1)) * cw[yv]) / np.mean(cw[yv]))


def m1(yv, P):
    m = (yv == 2) | (yv == 0)
    return auroc(yv[m] == 2, np.log(P[m, 2] + 1e-9) - np.log(P[m, 0] + 1e-9))


def train_one(y, tr_idx, va_idx, epochs, tag, bench=0):
    torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed); rrng = np.random.default_rng(A.seed + 7)
    model = MIL(A.drop).to(dev).to(memory_format=torch.channels_last)
    enc_p = list(model.enc.parameters()); head_p = [q for n_, q in model.named_parameters() if not n_.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": A.lr}, {"params": head_p, "lr": A.lr_head}], weight_decay=A.wd)
    cnt = np.bincount(y[tr_idx].astype(int), minlength=3)
    cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device=dev)
    cwn = cw.cpu().numpy()
    spe = len(tr_idx) // A.bs
    total = spe * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[A.lr, A.lr_head], total_steps=max(total, 1), pct_start=0.08,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    yt = torch.as_tensor(y, device=dev).long()
    vres = ["thin", "5mm"] if A.res == "mix" else [A.res]
    hist, best, best_state = [], (1e9, -1), None
    step = 0
    for ep in range(epochs):
        model.train(); perm = rng.permutation(tr_idx); te = time.time(); tl = 0.0; nimg = 0
        if A.res == "mix":
            rr = np.array(["thin"] * (len(perm) // 2) + ["5mm"] * (len(perm) - len(perm) // 2)); rrng.shuffle(rr)
        else:
            rr = np.array([A.res] * len(perm))
        groups = [perm[b * A.bs:(b + 1) * A.bs] for b in range(spe)]
        resl = [list(rr[b * A.bs:(b + 1) * A.bs]) for b in range(spe)]
        insts = [torch.stack([torch.randperm(192)[:A.n_train] for _ in j]) for j in groups]
        for b, xb in enumerate(batches(groups, resl, insts)):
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
                log(f"BENCH {tag} res={A.res}: {(bench - 10) * A.bs * A.n_train / dt:.0f} img/s train, {(bench - 10) * A.bs / dt:.1f} bags/s, "
                    f"est epoch {spe / ((bench - 10) / dt):.0f} s for {len(tr_idx)} bags; mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                for r in vres:
                    t1 = time.time(); predict(model, va_idx[:256], r); torch.cuda.synchronize()
                    log(f"BENCH predict {r}: {256 / (time.time() - t1):.1f} bags/s (192 inst)")
                return None, None
        torch.cuda.synchronize(); ept = time.time() - te
        yv = y[va_idx].astype(int)
        h = dict(epoch=ep + 1, train_loss_sampled=tl / max(spe // 20, 1), epoch_sec=ept, img_per_s=nimg / ept)
        vl = []
        for r in vres:
            Pv, _ = predict(model, va_idx, r)
            h[f"val_loss_{r}"] = wloss(Pv, yv, cwn); h[f"val_M1_{r}"] = m1(yv, Pv); vl.append(h[f"val_loss_{r}"])
        h["val_loss"] = float(np.mean(vl))
        hist.append(h); log(tag, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
        if h["val_loss"] < best[0]:
            best = (h["val_loss"], ep + 1); best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, dict(hist=hist, best_epoch=best[1], best_val_loss=best[0])


def load_index():
    C = pd.read_csv(f"{R}/lists/cohort_full.csv")
    assert set(C.split) == {"train"}
    ids = [l.strip() for l in open(A.ids or f"{R}/lists/ids_pair_ok.txt") if l.strip()]
    keep = C.volume.isin(set(ids)).values
    ok = np.array([all(os.path.exists(f"{DIRS[r]}/{v}.npy") for r in ("thin", "5mm")) for v in C.volume])
    log(f"train: {len(C)} cohort rows, {keep.sum()} in pair-ok list, {(keep & ok).sum()} with both patch files; "
        f"dropped {list(C.volume[~(keep & ok)])[:10]}")
    C = C[keep & ok].reset_index(drop=True)
    if A.max_cases:
        C = C.iloc[:A.max_cases].reset_index(drop=True)
    return C


def inner_split(idx, tr, seed=0):
    pids = np.unique(idx.patient_id.values[tr])
    r = np.random.default_rng(seed + 100); va_p = set(r.choice(pids, int(round(0.1 * len(pids))), replace=False))
    is_va = idx.patient_id.isin(va_p).values
    return np.where(tr & ~is_va)[0], np.where(tr & is_va)[0]


def write_oof(idx, fold, y, k, model_or_P, tag_res):
    te = np.where(fold == k)[0]
    for r in tag_res:
        P, att = predict(model_or_P, te, r)
        d = idx.iloc[te][["volume"]].copy(); d["fold"] = k
        d[["p0", "p1", "p2"]] = P
        d.to_csv(f"{OUT}/oof_fold{k}_{r}.csv", index=False); np.save(f"{OUT}/att_oof_fold{k}_{r}.npy", att.astype(np.float16))
        log(f"fold{k} test-res {r}: fold M1 {m1(y[te], P):.4f} (n={len(te)})")


def merge_oof(fold, tag_res):
    for r in tag_res:
        if all(os.path.exists(f"{OUT}/oof_fold{k}_{r}.csv") for k in range(5)):
            pd.concat([pd.read_csv(f"{OUT}/oof_fold{k}_{r}.csv") for k in range(5)]).to_csv(f"{OUT}/oof_{r}.csv", index=False)
            log(f"oof_{r}.csv written")


def main():
    global VOLS, XRAM
    sha = check_weights()
    json.dump(dict(vars(A), init_sha256=sha), open(f"{OUT}/args_{A.mode}.json", "w"), indent=1)
    idx = load_index()
    VOLS = list(idx.volume)
    for r in [s for s in A.ram.split(",") if s]:
        XRAM[r] = load_ram(VOLS, r)
    y = np.nan_to_num(idx.fib3.values, nan=-1).astype(int)
    lab = y >= 0
    fold = idx.fold.values.astype(int)
    if A.mode == "bench":
        tr, va = inner_split(idx, lab & (fold != 0))
        train_one(y, tr, va, 1, "bench", bench=A.bench_steps)
        return
    if A.mode == "cv":
        for k in [int(f) for f in A.folds.split(",")]:
            if os.path.exists(f"{OUT}/fold{k}.pt") and all(os.path.exists(f"{OUT}/oof_fold{k}_{r}.csv") for r in ("thin", "5mm")):
                log("skip fold", k); continue
            tr, va = inner_split(idx, lab & (fold != k), seed=k)
            model, info = train_one(y, tr, va, A.epochs, f"fold{k}")
            torch.save(model.state_dict(), f"{OUT}/fold{k}.pt")
            json.dump(info, open(f"{OUT}/hist_fold{k}.json", "w"), indent=1)
            log(f"fold{k} best_epoch {info['best_epoch']}")
            write_oof(idx, fold, y, k, model, ["thin", "5mm"])
            del model; torch.cuda.empty_cache()
        merge_oof(fold, ["thin", "5mm"])
        if all(os.path.exists(f"{OUT}/oof_{r}.csv") for r in ("thin", "5mm")):
            open(f"{OUT}/cv.done", "w").write(time.strftime("%F %T"))
            log("cv complete")
    if A.mode == "xinfer":
        xr = [s for s in A.xres.split(",") if s]
        for k in [int(f) for f in A.folds.split(",")]:
            model = MIL(A.drop, pretrained=False).to(dev).to(memory_format=torch.channels_last)
            sd = torch.load(f"{A.xinfer_run}/fold{k}.pt", map_location="cpu")
            model.load_state_dict(sd)
            write_oof(idx, fold, y, k, model, xr)
            del model; torch.cuda.empty_cache()
        merge_oof(fold, xr)
        json.dump(dict(source_run=A.xinfer_run, res=xr, sha256_fold0=hashlib.sha256(open(f"{A.xinfer_run}/fold0.pt", "rb").read()).hexdigest()),
                  open(f"{OUT}/xinfer.json", "w"), indent=1)
        open(f"{OUT}/xinfer.done", "w").write(time.strftime("%F %T"))
        log("xinfer complete")


if __name__ == "__main__":
    main()
