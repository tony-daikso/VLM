#!/usr/bin/env python3
"""nod_mil5 V-series (copy of nm_train.py, pilot file untouched): + --up (bilinear input upsampling on GPU, V1),
--susp <tag> (bag = HU-rule suspicious patches work/susp_<tag>, train AND inference, V2/V4), --eval_every.
nod_mil5 pilot step 2 (GPU): gated attention-MIL over on-the-fly 2.5D 64 px patches of the 5 mm lung crop.

Architecture = fib5/src/fib5_train.py (copied, old file untouched): torchvision ImageNet ResNet18 (sha256 f37072fd...) ->
512-d, gated attention (V/U 128, w), dropout .25, linear 3 classes; AdamW lr 1e-4 enc / 1e-3 head, wd 1e-4, OneCycle,
class-weighted CE; aug rot90 / flip / gain+bias jitter; bf16 autocast.
Changes: patch 64 px @0.7 mm (44.8 mm), channels = 5 mm slabs s-1, s, s+1, HU window [-1000, 400] -> 0-255;
training bag = 256 patches drawn at random (per case, per epoch) from the case's full grid; inference = ALL grid patches
(embeddings in chunks, attention softmax over the full bag).
Data = nod_mil5/work/crops (5 mm vol5 + 5 mm TS lung mask only), preloaded to RAM as windowed uint8.
Pilot only: one patient-grouped fold (cohort_pilot.csv part tr / val); no dev, no test.
usage: nm_train2.py --epochs 12 [--n_train 256 --bs 8]"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_common as C  # noqa: E402  (installs the 5 mm file guard)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
import torchvision  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--cfg", default="pilot_f0")
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--n_train", type=int, default=256)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--lr_head", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--drop", type=float, default=0.25)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=6)
p.add_argument("--chunk", type=int, default=2048)
p.add_argument("--max_cases", type=int, default=0)
p.add_argument("--up", type=int, default=1)
p.add_argument("--susp", default="")
p.add_argument("--eval_every", type=int, default=1)
A = p.parse_args()
OUT = f"{C.ROOT}/runs/{A.cfg}"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
T0 = time.time()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
PS = C.PS
POOL = ThreadPoolExecutor(A.threads)
D3 = np.arange(3)[:, None, None]; DX = np.arange(PS)[None, :, None]; DY = np.arange(PS)[None, None, :]


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(f"{OUT}/log.txt", "a").write(s + "\n")


class MIL(nn.Module):
    def __init__(self, drop=0.25):
        super().__init__()
        m = torchvision.models.resnet18()
        m.load_state_dict(torch.load(C.WFILE, map_location="cpu"))
        m.fc = nn.Identity()
        self.enc = m
        self.V = nn.Linear(512, 128); self.U = nn.Linear(512, 128); self.w = nn.Linear(128, 1)
        self.drop = nn.Dropout(drop); self.cls = nn.Linear(512, 3)

    def pool(self, h):                     # h [nb, n, 512]
        a = torch.softmax(self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1), 1)
        return self.cls(self.drop((a.unsqueeze(-1) * h).sum(1))), a

    def forward(self, x, nb):
        return self.pool(self.enc(x).float().view(nb, -1, 512))


def prep(xu8, train):
    x = xu8.float()
    if train:
        k = int(torch.randint(4, (1,)))
        x = torch.rot90(x, k, (2, 3))
        if torch.rand(1) < 0.5:
            x = x.flip(3)
        n = x.shape[0]
        g = 1 + 0.1 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)
        b = 8 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)
        x = (x * g + b).clamp(0, 255)
    x = (x - MEAN) / STD
    if A.up > 1:
        x = Fn.interpolate(x, scale_factor=A.up, mode="bilinear", align_corners=False)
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


def load_all(vols):
    t = time.time()

    def rd(v):
        R = np.load(f"{C.ROOT}/work/crops/{v}.npy")
        W = np.clip((R.astype(np.float32) - C.HU0) * (255.0 / (C.HU1 - C.HU0)), 0, 255)
        W = (W + 0.5).astype(np.uint8)
        g = np.load(f"{C.ROOT}/work/meta/{v}.npz")["grid"].astype(np.int32)
        if A.susp:
            g = g[np.load(f"{C.ROOT}/work/susp_{A.susp}/{v}.npz")["keep"]]
        return W, g
    out = list(POOL.map(rd, vols))
    log(f"loaded {len(vols)} crops in {time.time() - t:.0f} s, RAM {sum(o[0].nbytes for o in out) / 1e9:.1f} GB, "
        f"patches/case median {int(np.median([len(o[1]) for o in out]))}")
    return [o[0] for o in out], [o[1] for o in out]


def gather(W, G):
    """W uint8 (S, X, Y), G (n, 3) top-left (centre slab s, x0, y0) -> uint8 (n, 3, 64, 64) (slabs s-1, s, s+1)."""
    s = G[:, 0, None, None, None] - 1 + D3
    x = G[:, 1, None, None, None] + DX
    y = G[:, 2, None, None, None] + DY
    return W[s, x, y]


def train_batch(j, rng_seed):
    r = np.random.default_rng(rng_seed)
    xs = []
    for i in j:
        g = GRIDS[i]
        if len(g) >= A.n_train:
            sel = r.choice(len(g), A.n_train, replace=False)
        else:
            sel = np.r_[r.permutation(len(g)), r.choice(len(g), A.n_train - len(g), replace=True)]
        xs.append(gather(VOLS[i], g[sel]))
    return torch.from_numpy(np.stack(xs)).pin_memory()


@torch.no_grad()
def predict(model, idx):
    model.eval()
    P, ATT = [], []
    for i in idx:
        g = GRIDS[i]
        H = []
        futs = [POOL.submit(lambda a, b: torch.from_numpy(gather(VOLS[i], g[a:b])).pin_memory(), a, a + A.chunk)
                for a in range(0, len(g), A.chunk)]
        for f in futs:
            xb = f.result().to(dev, non_blocking=True)
            nr = xb.shape[0]
            if nr < A.chunk:      # fixed shape -> no cudnn re-benchmark per case
                xb = torch.cat([xb, xb.new_zeros((A.chunk - nr,) + tuple(xb.shape[1:]))])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                H.append(model.enc(prep(xb, False)).float()[:nr])
        lo, a = model.pool(torch.cat(H)[None])
        P.append(torch.softmax(lo.float(), 1).cpu().numpy()[0]); ATT.append(a[0].cpu().numpy())
    return np.stack(P), ATT


def metrics(P, yv, deny):
    m = dict()
    for c, nm in enumerate(["neg", "possible", "definite"]):
        m[f"auc_ovr_{nm}"] = auroc(yv == c, P[:, c])
    k = (yv == 2) | deny
    m["auc_def_vs_deny"] = auroc(yv[k] == 2, np.log(P[k, 2] + 1e-9) - np.log(P[k, 0] + 1e-9))
    k = (yv == 2) | (yv == 0)
    m["auc_def_vs_neg"] = auroc(yv[k] == 2, np.log(P[k, 2] + 1e-9) - np.log(P[k, 0] + 1e-9))
    m["auc_any_vs_neg"] = auroc(yv >= 1, 1 - P[:, 0])
    return m


def main():
    global VOLS, GRIDS
    sha = hashlib.sha256(open(C.WFILE, "rb").read()).hexdigest()
    assert sha.startswith("f37072fd"), sha
    json.dump(dict(vars(A), init_sha256=sha, script="nm_train2.py", hu=[C.HU0, C.HU1], ps=PS, stride=C.STRIDE, lung_frac=C.LUNG_FRAC),
              open(f"{OUT}/args.json", "w"), indent=1)
    D = pd.read_csv(f"{C.ROOT}/work/cohort_pilot.csv")
    ok = np.array([os.path.exists(f"{C.ROOT}/work/meta/{v}.npz") for v in D.volume])
    log(f"cohort {len(D)} rows, with crops {ok.sum()}")
    D = D[ok].reset_index(drop=True)
    if A.max_cases:
        D = D.groupby("part").head(A.max_cases // 2).reset_index(drop=True)
    VOLS, GRIDS = load_all(list(D.volume))
    y = D.y.values.astype(int); deny = D.deny.values.astype(bool)
    tr = np.where(D.part == "tr")[0]; va = np.where(D.part == "val")[0]
    assert not set(D.patient_id[tr]) & set(D.patient_id[va])
    log(f"train {len(tr)} {np.bincount(y[tr], minlength=3).tolist()}  val {len(va)} {np.bincount(y[va], minlength=3).tolist()} "
        f"val deny {deny[va].sum()}")
    torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
    model = MIL(A.drop).to(dev).to(memory_format=torch.channels_last)
    enc_p = list(model.enc.parameters()); head_p = [q for n_, q in model.named_parameters() if not n_.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": A.lr}, {"params": head_p, "lr": A.lr_head}], weight_decay=A.wd)
    cnt = np.bincount(y[tr], minlength=3)
    cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device=dev)
    spe = len(tr) // A.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[A.lr, A.lr_head], total_steps=spe * A.epochs, pct_start=0.08,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    yt = torch.as_tensor(y, device=dev).long()
    hist, best = [], (1e9, -1)
    for ep in range(A.epochs):
        model.train(); perm = rng.permutation(tr); te = time.time(); tl = []; nimg = 0; twait = 0.0
        groups = [perm[b * A.bs:(b + 1) * A.bs] for b in range(spe)]
        seeds = rng.integers(1 << 31, size=spe)
        futs = [POOL.submit(train_batch, groups[b], seeds[b]) for b in range(min(16, spe))]
        for b in range(spe):
            tw = time.time(); xb = futs[b].result(); twait += time.time() - tw
            if b + 16 < spe:
                futs.append(POOL.submit(train_batch, groups[b + 16], seeds[b + 16]))
            futs[b] = None
            j = groups[b]; nb = len(j)
            xb = xb.to(dev, non_blocking=True).view(nb * A.n_train, 3, PS, PS)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, _ = model(prep(xb, True), nb)
            loss = Fn.cross_entropy(lo.float(), yt[torch.as_tensor(j, device=dev)], weight=cw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if b % 10 == 0:
                tl.append(float(loss))
            nimg += nb * A.n_train
        torch.cuda.synchronize(); ept = time.time() - te
        if (ep + 1) % A.eval_every and ep + 1 != A.epochs:
            hist.append(dict(epoch=ep + 1, train_loss=float(np.mean(tl)), epoch_sec=ept, img_per_s=nimg / ept))
            log(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in hist[-1].items()}))
            torch.save(model.state_dict(), f"{OUT}/last.pt")
            json.dump(dict(hist=hist, best_epoch=best[1], best_val_loss=best[0]), open(f"{OUT}/hist.json", "w"), indent=1)
            continue
        tv = time.time()
        Pv, att = predict(model, va)
        tvs = time.time() - tv
        nv = sum(len(GRIDS[i]) for i in va)
        yv = y[va]
        vloss = float(np.mean(-np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-9, 1)) * cw.cpu().numpy()[yv]) / np.mean(cw.cpu().numpy()[yv]))
        h = dict(epoch=ep + 1, train_loss=float(np.mean(tl)), val_loss=vloss, **metrics(Pv, yv, deny[va]), epoch_sec=ept,
                 img_per_s=nimg / ept, data_wait_sec=twait, val_sec=tvs, val_img_per_s=nv / tvs, val_patches=nv,
                 gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        hist.append(h)
        log(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
        torch.save(model.state_dict(), f"{OUT}/last.pt")
        if vloss < best[0]:
            best = (vloss, ep + 1)
            torch.save(model.state_dict(), f"{OUT}/best.pt")
            d = D.iloc[va][["volume", "y", "deny"]].copy(); d[["p0", "p1", "p2"]] = Pv
            d.to_csv(f"{OUT}/val_pred_best.csv", index=False)
            np.savez_compressed(f"{OUT}/val_att_best.npz", **{D.volume.iloc[i]: a.astype(np.float16) for i, a in zip(va, att)},
                                **{D.volume.iloc[i] + "__grid": GRIDS[i].astype(np.int16) for i in va})
        json.dump(dict(hist=hist, best_epoch=best[1], best_val_loss=best[0]), open(f"{OUT}/hist.json", "w"), indent=1)
    d = D.iloc[va][["volume", "y", "deny"]].copy(); d[["p0", "p1", "p2"]] = Pv
    d.to_csv(f"{OUT}/val_pred_last.csv", index=False)
    np.savez_compressed(f"{OUT}/val_att_last.npz", **{D.volume.iloc[i]: a.astype(np.float16) for i, a in zip(va, att)},
                       **{D.volume.iloc[i] + "__grid": GRIDS[i].astype(np.int16) for i in va})
    open(f"{OUT}/done", "w").write(time.strftime("%F %T"))
    log("done; best epoch", best[1], "opened data dirs", sorted(C.OPENED))


if __name__ == "__main__":
    main()
