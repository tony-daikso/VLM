#!/usr/bin/env python3
"""atelectasis_severe_img step B (GPU): whole-lung 3D CNN for severe atelectasis, multi-task.

Input  : data/hu.u8, data/lobe.u8 raw uint8 [N,112,88,120] (3 mm, lung crop from TS lobes; built on CT-rate by b_prep.py),
         data/labels_b.csv (train labels only; dev rows have NaN labels -> never in any loss).
         channels = HU wide window (-1024..276), HU soft-tissue window (-160..240), 5 lobe one-hot  -> 7 x 112 x 88 x 120
Model  : 3D ResNet (from scratch, no CT-RATE-trained weights) widths 32-64-128-256, GAP+GMP -> heads
Heads  : (1) atel3 3-class CE (0 neg / 1 mild / 2 severe; grey and NaN masked), class-balanced weights, no-effusion severe x3
         (2) pleural effusion BCE (report label)  (3) per-lobe location BCE (severe with stated lobes; negatives = 0) x0.5
Train  : AdamW, bf16, cosine, light aug on GPU (shift +-6 vox, intensity jitter; no LR flip: lobes are side-specific).
         inner-val 10 % of training patients: epoch choice = max inner-val (AUROC S1 + AUROC S1b) / 2.
modes  : cv     fold k: train folds != k, predict fold k (OOF) -> runs/<cfg>/oof_f<k>.csv, fold<k>.pt
         final  train all train rows for E* epochs, predict dev rows once -> runs/<cfg>/dev.csv, final.pt (refuses if final.done)
         bench  n steps, throughput only
test_locked / official valid are not in the data files."""
import argparse, json, os, time, threading, queue
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as Fn

p = argparse.ArgumentParser()
p.add_argument("--mode", default="cv"); p.add_argument("--root", default="/work/james128333/Tony/atelectasis_severe_img")
p.add_argument("--data", default=""); p.add_argument("--cfg", default="p1"); p.add_argument("--folds", default="0")
p.add_argument("--epochs", type=int, default=16); p.add_argument("--bs", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=5e-2)
p.add_argument("--width", type=int, default=32); p.add_argument("--nope_w", type=float, default=3.0)
p.add_argument("--loc_w", type=float, default=0.5); p.add_argument("--pe_w", type=float, default=0.5)
p.add_argument("--bench_steps", type=int, default=50); p.add_argument("--seed", type=int, default=0)
p.add_argument("--final_epochs", type=int, default=0); p.add_argument("--workers", type=int, default=3)
A = p.parse_args()
R = A.root; DATA = A.data or f"{R}/data"; OUT = f"{R}/runs/{A.cfg}"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
G = (112, 88, 120)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


LB = pd.read_csv(f"{DATA}/labels_b.csv")
N = len(LB)
HU = np.memmap(f"{DATA}/hu.u8", dtype=np.uint8, mode="r", shape=(N,) + G)
LO = np.memmap(f"{DATA}/lobe.u8", dtype=np.uint8, mode="r", shape=(N,) + G)
LOCS = [f"loc_{k}" for k in ["LUL", "LLL", "RUL", "RML", "RLL"]]
y3 = LB.atel3.values.astype(float).copy(); y3[LB.grey.values == 1] = np.nan
ype = LB.pe.values.astype(float); yloc = LB[LOCS].values.astype(float)
fold = LB.fold.values.astype(int); split = LB.split.values; pid = LB.patient_id.values


def auroc(y, s):
    y = np.asarray(y, float); s = np.asarray(s, float); ok = ~np.isnan(y) & ~np.isnan(s); y, s = y[ok], s[ok]
    if len(y) == 0 or y.min() == y.max():
        return np.nan
    r = pd.Series(s).rank().values; npos = y.sum(); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


# ------------------------------------------------------------------ model
class Block(nn.Module):
    def __init__(s, ci, co, st):
        super().__init__()
        s.c1 = nn.Conv3d(ci, co, 3, st, 1, bias=False); s.b1 = nn.BatchNorm3d(co)
        s.c2 = nn.Conv3d(co, co, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm3d(co)
        s.sk = None if (ci == co and st == 1) else nn.Sequential(nn.Conv3d(ci, co, 1, st, bias=False), nn.BatchNorm3d(co))

    def forward(s, x):
        h = Fn.relu(s.b1(s.c1(x)), inplace=True); h = s.b2(s.c2(h))
        return Fn.relu(h + (x if s.sk is None else s.sk(x)), inplace=True)


class Net(nn.Module):
    def __init__(s, w=32):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv3d(7, w, 3, 2, 1, bias=False), nn.BatchNorm3d(w), nn.ReLU(inplace=True))
        s.l1 = nn.Sequential(Block(w, w, 1), Block(w, w, 1))
        s.l2 = nn.Sequential(Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1))
        s.l3 = nn.Sequential(Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1))
        s.l4 = nn.Sequential(Block(4 * w, 8 * w, 2), Block(8 * w, 8 * w, 1))
        f = 16 * w
        s.drop = nn.Dropout(0.3)
        s.h3 = nn.Linear(f, 3); s.hpe = nn.Linear(f, 1); s.hloc = nn.Linear(f, 5)

    def forward(s, x):
        h = s.l4(s.l3(s.l2(s.l1(s.stem(x)))))
        z = torch.cat([h.mean((2, 3, 4)), h.amax((2, 3, 4))], 1)
        z = s.drop(z)
        return s.h3(z), s.hpe(z)[:, 0], s.hloc(z)


WL = torch.tensor([1.0], device=dev)


def to_input(hu, lo, aug):
    """hu, lo uint8 [B,Z,Y,X] on GPU -> float [B,7,Z,Y,X]"""
    h = hu.float() * (1300.0 / 255.0) - 1024.0
    if aug:
        B = h.shape[0]
        h = h * (1 + 0.04 * torch.randn(B, 1, 1, 1, device=dev)) + 15 * torch.randn(B, 1, 1, 1, device=dev)
    wide = (h + 1024.0) / 1300.0
    soft = ((h + 160.0) / 400.0).clamp(0, 1)
    oh = Fn.one_hot(lo.long(), 6)[..., 1:].permute(0, 4, 1, 2, 3).float()
    x = torch.cat([wide[:, None], soft[:, None], oh], 1)
    if aug:   # random shift +-6 voxels per axis (zero pad = air / no lobe)
        B = x.shape[0]
        out = torch.zeros_like(x)
        for b in range(B):
            sz, sy, sx = [int(v) for v in torch.randint(-6, 7, (3,))]
            src = [slice(max(0, -sz), G[0] - max(0, sz)), slice(max(0, -sy), G[1] - max(0, sy)), slice(max(0, -sx), G[2] - max(0, sx))]
            dst = [slice(max(0, sz), G[0] - max(0, -sz)), slice(max(0, sy), G[1] - max(0, -sy)), slice(max(0, sx), G[2] - max(0, -sx))]
            out[b, :, dst[0], dst[1], dst[2]] = x[b, :, src[0], src[1], src[2]]
        x = out
    return x.contiguous(memory_format=torch.channels_last_3d)


class Loader:
    """background threads gather uint8 batches from the memmaps (page cache / RAM) into pinned tensors."""

    def __init__(s, idx, bs, shuffle, nthreads=3, qsize=6):
        s.idx, s.bs, s.shuffle = np.asarray(idx), bs, shuffle
        s.q = queue.Queue(qsize); s.nthreads = nthreads

    def __iter__(s):
        order = np.random.permutation(s.idx) if s.shuffle else s.idx
        batches = [order[i:i + s.bs] for i in range(0, len(order), s.bs)]
        if s.shuffle and len(batches[-1]) < s.bs:
            batches = batches[:-1]
        bq = queue.Queue()
        for i, b in enumerate(batches):
            bq.put((i, b))
        res = {}; lock = threading.Condition()

        def work():
            while True:
                try:
                    i, b = bq.get_nowait()
                except queue.Empty:
                    return
                bs_ = np.sort(b)
                hu = torch.from_numpy(np.ascontiguousarray(HU[bs_])).pin_memory()
                lo = torch.from_numpy(np.ascontiguousarray(LO[bs_])).pin_memory()
                with lock:
                    while len(res) > 8 and i > min(res):
                        lock.wait(0.05)
                    res[i] = (bs_, hu, lo); lock.notify_all()
        th = [threading.Thread(target=work, daemon=True) for _ in range(s.nthreads)]
        for t in th:
            t.start()
        for i in range(len(batches)):
            with lock:
                while i not in res:
                    lock.wait(0.05)
                item = res.pop(i); lock.notify_all()
            yield item


def class_weights(rows):
    c = np.bincount(y3[rows].astype(int), minlength=3).astype(float)
    return torch.tensor(c.sum() / (3 * np.maximum(c, 1)), device=dev, dtype=torch.float32)


def loss_fn(out, b, cw):
    l3, lpe, lloc = out
    yb = torch.tensor(y3[b], device=dev); pb = torch.tensor(ype[b], device=dev); lb = torch.tensor(yloc[b], device=dev)
    m3 = ~torch.isnan(yb)
    loss = torch.zeros((), device=dev)
    if m3.any():
        ce = Fn.cross_entropy(l3[m3].float(), yb[m3].long(), weight=cw, reduction="none")
        w = torch.ones_like(ce)
        nope = torch.tensor((ype[b] != 1), device=dev)[m3] & (yb[m3] == 2)
        w = torch.where(nope, torch.full_like(w, A.nope_w), w)
        loss = loss + (ce * w).sum() / w.sum()
    mp = ~torch.isnan(pb)
    if mp.any():
        loss = loss + A.pe_w * Fn.binary_cross_entropy_with_logits(lpe[mp].float(), pb[mp])
    ml = ~torch.isnan(lb)
    if ml.any():
        loss = loss + A.loc_w * Fn.binary_cross_entropy_with_logits(lloc.float()[ml], lb[ml])
    return loss


@torch.no_grad()
def predict(net, rows):
    net.eval(); outs = []
    for b, hu, lo in Loader(rows, 32, False, A.workers):
        x = to_input(hu.to(dev, non_blocking=True), lo.to(dev, non_blocking=True), False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l3, lpe, lloc = net(x)
        p3 = torch.softmax(l3.float(), 1).cpu().numpy()
        outs.append(np.c_[b, p3, torch.sigmoid(lpe.float()).cpu().numpy(), torch.sigmoid(lloc.float()).cpu().numpy()])
    o = np.concatenate(outs)
    df = pd.DataFrame(o, columns=["row", "p0", "p1", "p2", "ppe"] + [c.replace("loc_", "ploc_") for c in LOCS])
    df["row"] = df.row.astype(int); df["volume"] = LB.volume.values[df.row]
    return df


def inner_metric(df):
    r = df.row.values; a3 = y3[r]; pe = ype[r]
    s1 = np.where(a3 == 2, 1, np.where(a3 == 0, 0, np.nan))
    s1b = np.where((a3 == 2) & (pe != 1), 1, np.where((a3 == 0) & (pe != 1), 0, np.nan))
    a, b = auroc(s1, df.p2.values), auroc(s1b, df.p2.values)
    return a, b, (a + b) / 2


def train(tr_rows, va_rows, epochs, tag):
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    net = Net(A.width).to(dev).to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=A.wd)
    fit = tr_rows[~np.isnan(y3[tr_rows]) | ~np.isnan(ype[tr_rows])]
    steps = epochs * (len(fit) // A.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=A.lr, total_steps=steps, pct_start=0.1)
    cw = class_weights(fit[~np.isnan(y3[fit])])
    hist = []; best = (-1, None, -1)
    for ep in range(epochs):
        net.train(); t = time.time(); tl = n = 0
        for b, hu, lo in Loader(fit, A.bs, True, A.workers):
            x = to_input(hu.to(dev, non_blocking=True), lo.to(dev, non_blocking=True), True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
            loss = loss_fn(out, b, cw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            tl += loss.item(); n += 1
            if A.mode == "bench" and n >= A.bench_steps:
                dt = time.time() - t
                log(f"bench {n} steps bs {A.bs}: {n * A.bs / dt:.1f} vol/s, {dt / n:.3f} s/step, max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
                return None, None
        rec = {"epoch": ep + 1, "train_loss": tl / max(n, 1), "sec": time.time() - t}
        if va_rows is not None and len(va_rows):
            dfv = predict(net, va_rows); a, b2, m = inner_metric(dfv)
            rec.update(inner_S1=a, inner_S1b=b2, inner_score=m)
            if m > best[0]:
                best = (m, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep + 1)
        hist.append(rec); log(tag, json.dumps(rec))
    if va_rows is not None and best[1] is not None:
        net.load_state_dict(best[1])
    return net, (hist, best[2])


def main():
    tr_all = np.where(split == "train")[0]
    if A.mode in ("cv", "bench"):
        for k in [int(f) for f in A.folds.split(",")]:
            rng = np.random.default_rng(100 + k)
            trk = tr_all[fold[tr_all] != k]
            pids = np.unique(pid[trk]); vp = set(rng.choice(pids, int(.1 * len(pids)), replace=False))
            isv = np.array([q in vp for q in pid[trk]])
            net, info = train(trk[~isv], trk[isv], A.epochs, f"f{k}")
            if A.mode == "bench":
                return
            hist, be = info
            torch.save({"state": net.state_dict(), "args": vars(A), "best_epoch": be, "fold": k}, f"{OUT}/fold{k}.pt")
            df = predict(net, tr_all[fold[tr_all] == k]); df.to_csv(f"{OUT}/oof_f{k}.csv", index=False)
            json.dump({"hist": hist, "best_epoch": be}, open(f"{OUT}/hist_f{k}.json", "w"), indent=1)
            log(f"fold {k} done best_epoch {be}; OOF fold metrics (S1, S1b, mean):", inner_metric(df))
    elif A.mode == "final":
        assert not os.path.exists(f"{OUT}/final.done"), "final already run"
        E = A.final_epochs
        net, _ = train(tr_all, None, E, "final")
        torch.save({"state": net.state_dict(), "args": vars(A), "epochs": E}, f"{OUT}/final.pt")
        dvr = np.where(split == "dev")[0]
        predict(net, dvr).to_csv(f"{OUT}/dev.csv", index=False)
        open(f"{OUT}/final.done", "w").write(time.strftime("%F %T"))
        log("final done")


if __name__ == "__main__":
    main()
