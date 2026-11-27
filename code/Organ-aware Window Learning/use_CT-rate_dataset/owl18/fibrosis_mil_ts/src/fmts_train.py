#!/usr/bin/env python3
"""fibrosis_mil_ts — fold-0 pilot (nano5 GPU): same gated attention-MIL + 3-class head as fibrosis_mil c1, but the patch
encoder is the CT-pretrained det5mm encoder (TotalSegmentator Dataset913 lung-nodule ResEnc-L, fine-tuned by us on
CT-RATE train 5 mm simulations = Dataset951 nnUNetTrainer_D5FT, checkpoint_final.pth).  Encoder only (stem + 6 stages);
deepest stage (320 ch, 1x3x3) global-average-pooled -> one 320-d vector per instance.  No CT-RATE weights from others.

Instances: the EXISTING c1 per-case patches (fibrosis_mil/cases/<vol>.npy uint8 [192, 3, 96, 96]; channels = 5 mm slabs
k-1, k, k+1; 0.70 mm in-plane; HU [-1024, 200] -> uint8).  On the GPU each instance is turned into the encoder's
training geometry/intensity: z linear (grid-mode, edge-replicate) 3 slabs @5 mm -> 12 slices @1.25 mm (= how det5mm's
_s5 input was made: 5 mm boxcar slabs linearly re-interpolated), in-plane 96 px @0.70 -> 90 px @0.742 mm (trilinear),
then nnU-Net CTNormalization with the 913 intensity properties (clip [-1024, 100], (x - mean) / std).
Skip-path AvgPool3d wrapped to edge-replicate odd dims first (odd sizes 45 / 23 / 3 / 1 at our patch size; no effect on even sizes).
Numerics: those 913 properties are degenerate (std 1.3e7), so normalised inputs differ only in the 5th significant digit;
in bf16/TF32 that is ~100 HU per level.  We therefore feed x~ = (clip(HU) + 462) / 562 and absorb the affine map into the
stem conv (w~ = w * 562 / std, b~ = b + sum(w) * (-462 - mean) / std) with the stem's zero padding made explicit at the
value that corresponds to normalised 0; the stem conv is further scaled by alpha (~1e4, O(1) weights) with the stem
InstanceNorm eps scaled by alpha^2, and runs in fp32 (exact same function, checked in fp64 at start-up:
log 'reparam_rel_err_fp64').

modes
  bench : timed training steps (several configs) + timed prediction; prints s/step and instances/s.
  fold0 : train on labelled cases of folds 1-4 (inner-val 10 % of patients, same split rule as fm_train), epoch choice by
          min inner-val CE, predict ALL fold-0 cases with all 192 instances -> runs/<cfg>/oof_fold0.csv, att_oof_fold0.npy,
          fold0.pt (full MIL state dict), hist_fold0.json.  Arm B (full fine-tune).
  frozen: arm C - frozen encoder: pooled features of all 192 instances of every case once (feats_fp16.npy), then the same
          attention head trained on them (fold0_head.pt; encoder = the unchanged det5mm checkpoint).
test_locked / official valid are not in cases/ (train_* only)."""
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

p = argparse.ArgumentParser()
p.add_argument("--mode", default="fold0")
p.add_argument("--root", default="/work/james128333/Tony/fibrosis_mil_ts")
p.add_argument("--data", default="/work/james128333/Tony/fibrosis_mil")
p.add_argument("--ckpt", default="/work/james128333/Tony/det5mm/nnUNet_results/Dataset951_CTRATE5mmNod/"
                                 "nnUNetTrainer_D5FT__nnUNetResEncUNetLPlans__3d_fullres/fold_0/checkpoint_final.pth")
p.add_argument("--cfg", default="ts_b")
p.add_argument("--epochs", type=int, default=6)
p.add_argument("--n_train", type=int, default=64)
p.add_argument("--n_val", type=int, default=96)          # instances per inner-val bag (fixed, evenly spaced)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--lr_head", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--drop", type=float, default=0.25)
p.add_argument("--freeze", type=int, default=0)
p.add_argument("--compile", type=int, default=0)
p.add_argument("--pred_nb", type=int, default=4)
p.add_argument("--bench_sec", type=float, default=150)
p.add_argument("--bench_cfgs", default="8x64")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_cases", type=int, default=0)
p.add_argument("--io_threads", type=int, default=8)
p.add_argument("--cases_dir", default="")
p.add_argument("--stem_fix", type=int, default=0)      # 1: edge-replicate stem padding + stem IN eps 1e-5 (see diag)
p.add_argument("--pool_stage", type=int, default=5)    # GAP of this encoder stage (stages after it are dropped)
A = p.parse_args()
OUT = f"{A.root}/runs/{A.cfg}"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
T0 = time.time()
ZD, XY = 12, 90                          # 3 slabs x 5 mm -> 12 x 1.25 mm ; 96 x 0.70 mm -> 90 x 0.742 mm
HU_C, HU_H = -462.0, 562.0               # x~ = (clip(HU, -1024, 100) - HU_C) / HU_H  in [-1, 1]


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(f"{OUT}/log_{A.mode}.txt", "a").write(s + "\n")


class EvenAvgPool(nn.Module):
    """AvgPool3d(k=s=2) that first edge-replicates odd dims to even (= ceil-mode pooling averaging in-bounds voxels only);
    identical to the original for even sizes."""
    def __init__(self, pool):
        super().__init__()
        self.pool = pool

    def forward(self, x):
        pad = []
        for d in (x.shape[4], x.shape[3], x.shape[2]):
            pad += [0, d % 2]
        if any(pad):
            x = Fn.pad(x, pad, mode="replicate")
        return self.pool(x)


class RepPadConv(nn.Module):
    """stem fix: edge-replicate padding instead of the constant (normalised-0 = HU -199,106) padding."""
    def __init__(self, pc):
        super().__init__()
        self.c = pc

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            x = x if x.dtype == torch.float64 else x.float()
            return self.c.conv(Fn.pad(x, self.c.pad, mode="replicate"))


class PadConv(nn.Module):
    """explicit constant padding + unpadded conv = the original zero-padded stem conv on normalised input."""
    def __init__(self, conv, padv):
        super().__init__()
        self.pad = [int(k // 2) for k in conv.kernel_size[::-1] for _ in (0, 1)]
        self.padv = float(padv)
        self.conv = nn.Conv3d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, padding=0, bias=True)

    def forward(self, x):                     # fp32 (TF32 inputs are fine: x~ is O(1)); output kept fp32 for the stem norm
        with torch.autocast("cuda", enabled=False):
            x = x if x.dtype == torch.float64 else x.float()
            return self.conv(Fn.pad(x, self.pad, value=self.padv))


def build_encoder():
    import pydoc
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    ck = torch.load(A.ckpt, map_location="cpu", weights_only=False)
    try:
        plans = ck["init_args"]["plans"]
    except (KeyError, TypeError):
        plans = json.load(open(os.path.join(os.path.dirname(os.path.dirname(A.ckpt)), "plans.json")))
    cfg = plans["configurations"]["3d_fullres"]
    ak = dict(cfg["architecture"]["arch_kwargs"])
    for k in cfg["architecture"]["_kw_requires_import"]:
        if ak[k] is not None:
            ak[k] = pydoc.locate(ak[k])
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["network_weights"].items()}
    nout = sd["decoder.seg_layers.0.weight"].shape[0]
    net = ResidualEncoderUNet(input_channels=1, num_classes=nout, deep_supervision=True, **ak)
    net.load_state_dict(sd, strict=True)
    ip = plans["foreground_intensity_properties_per_channel"]["0"]
    mean, std = float(ip["mean"]), float(ip["std"])
    lo, hi = float(ip["percentile_00_5"]), float(ip["percentile_99_5"])
    assert (lo, hi) == (-1024.0, 100.0), (lo, hi)
    assert list(cfg["spacing"]) == [1.25, 0.7421877384185791, 0.7421877384185791]
    enc = net.encoder
    enc.return_skips = False
    # residual skip paths downsample with AvgPool(k=stride); nnU-Net patches are multiples of 32, ours (12 x 90 x 90) are not.
    # ceil_mode lets odd sizes match the strided conv (ceil); identical output for even sizes, edge windows average in-bounds voxels.
    n_pool = 0
    for parent in list(enc.modules()):
        for nm, ch in list(parent.named_children()):
            if isinstance(ch, nn.AvgPool3d):
                setattr(parent, nm, EvenAvgPool(ch)); n_pool += 1
    blk = enc.stem.convs[0]
    old = blk.conv
    ref = None
    # fp64 reference of the ORIGINAL encoder on a random-ish patch (for the reparam check)
    g = torch.Generator().manual_seed(0)
    hu = (torch.rand((1, 1, ZD, 40, 40), generator=g, dtype=torch.float64) * 1124 - 1024)
    enc64 = enc.double().eval()
    with torch.no_grad():
        ref = enc64((hu - mean) / std)
    # reparam (fp64)
    # alpha: rescale the stem conv to O(1) weights (AdamW steps of 1e-4 would otherwise exceed the 1e-4-sized weights) and
    # compensate exactly with eps * alpha^2 in the following InstanceNorm (IN(alpha*y; eps*alpha^2) == IN(y; eps)).
    newc = PadConv(old, (0.0 * std + mean - HU_C) / HU_H).double()
    with torch.no_grad():
        w = old.weight.double(); b = old.bias.double() if old.bias is not None else torch.zeros(old.out_channels, dtype=torch.float64)
        alpha = 1.0 / float((w * HU_H / std).abs().max())
        newc.conv.weight.copy_(w * HU_H / std * alpha)
        newc.conv.bias.copy_((b + w.sum((1, 2, 3, 4)) * (HU_C - mean) / std) * alpha)
    blk.conv = newc; blk.all_modules[0] = newc
    assert isinstance(blk.norm, nn.InstanceNorm3d) and blk.all_modules[1] is blk.norm
    eps0 = blk.norm.eps; blk.norm.eps = eps0 * alpha ** 2
    with torch.no_grad():
        out = enc64((hu - HU_C) / HU_H)
    rel = float((out - ref).abs().max() / ref.abs().max())
    enc = enc.float()
    info = dict(n_avgpool_even=n_pool, mean=mean, std=std, clip=(lo, hi), stem_w_absmax_orig=float(old.weight.abs().max()),
                stem_w_absmax_reparam=float(newc.conv.weight.abs().max()), alpha=alpha, stem_norm_eps=blk.norm.eps, pad_value=newc.padv, reparam_rel_err_fp64=rel,
                epoch_ckpt=ck.get("current_epoch"), trainer=ck.get("trainer_name"), n_params=sum(q.numel() for q in enc.parameters()))
    if A.stem_fix:
        blk.conv = RepPadConv(newc); blk.all_modules[0] = blk.conv; blk.norm.eps = 1e-5
    if A.pool_stage < 5:
        enc.stages = enc.stages[:A.pool_stage + 1]
    info.update(stem_fix=A.stem_fix, pool_stage=A.pool_stage, feat_dim=int(ak["features_per_stage"][A.pool_stage]))
    del ck, net
    return enc, info


class MIL(nn.Module):
    def __init__(self, enc, drop=0.25, d=320):
        super().__init__()
        self.enc = enc
        self.d = d
        self.V = nn.Linear(d, 128); self.U = nn.Linear(d, 128); self.w = nn.Linear(128, 1)
        self.drop = nn.Dropout(drop); self.cls = nn.Linear(d, 3)

    def embed(self, x):
        return self.enc(x).float().mean((2, 3, 4))

    def head(self, h):                            # h [nb, n, d]
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        a = torch.softmax(a, 1)
        z = (a.unsqueeze(-1) * h).sum(1)
        return self.cls(self.drop(z)), a

    def forward(self, x, nb):
        return self.head(self.embed(x).view(nb, -1, self.d))


def prep(xu8, train):
    """uint8 [nb, n, 3, 96, 96] on GPU -> x~ float [nb*n, 1, 12, 90, 90] (channels_last_3d)."""
    nb, n = xu8.shape[:2]
    x = xu8.reshape(nb * n, 3, 96, 96).float()
    if train:                                   # identical augmentation to fm_train c1 (in uint8 units)
        k = int(torch.randint(4, (1,)))
        x = torch.rot90(x, k, (2, 3))
        if torch.rand(1) < 0.5:
            x = x.flip(3)
        g = 1 + 0.1 * (torch.rand(nb * n, 1, 1, 1, device=x.device) - 0.5)
        b = 8 * (torch.rand(nb * n, 1, 1, 1, device=x.device) - 0.5)
        x = (x * g + b).clamp(0, 255)
    hu = x * (1224.0 / 255.0) - 1024.0
    hu = Fn.interpolate(hu.unsqueeze(1), size=(ZD, XY, XY), mode="trilinear", align_corners=False)
    x = (hu.clamp(-1024.0, 100.0) - HU_C) / HU_H
    return x.contiguous(memory_format=torch.channels_last_3d)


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
    jt = torch.as_tensor(j)
    xb = X[jt] if inst is None else X[jt.unsqueeze(1), inst]
    return xb.pin_memory()


def batches(X, groups, insts=None, ahead=6):
    futs = []
    for i in range(len(groups)):
        futs.append(POOL.submit(fetch, X, groups[i], None if insts is None else insts[i]))
        if len(futs) > ahead:
            yield futs.pop(0).result().to(dev, non_blocking=True)
    for f in futs:
        yield f.result().to(dev, non_blocking=True)


@torch.no_grad()
def predict(model, X, idx, nb=None, inst=None):
    """all 192 instances (or the fixed subset `inst`) per bag."""
    model.eval()
    nb = nb or A.pred_nb
    P, ATT = [], []
    groups = [idx[i:i + nb] for i in range(0, len(idx), nb)]
    insts = None if inst is None else [inst.unsqueeze(0).expand(len(j), -1) for j in groups]
    for j, xb in zip(groups, batches(X, groups, insts)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, a = model(prep(xb, False), len(j))
        P.append(torch.softmax(lo.float(), 1).cpu().numpy()); ATT.append(a.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(ATT)


FEAT_D = [32, 64, 128, 256, 320, 320]


def make_model(enc):
    model = MIL(enc, A.drop, d=FEAT_D[A.pool_stage]).to(dev)
    model.enc.to(memory_format=torch.channels_last_3d)
    if A.freeze:
        for q in model.enc.parameters():
            q.requires_grad_(False)
    return model


def train_one(enc, X, y, tr_idx, va_idx, epochs, tag, bench_bs=None, bench_n=None, comp=None):
    torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
    bs = bench_bs or A.bs; ntr = bench_n or A.n_train
    comp = A.compile if comp is None else comp
    model = make_model(enc)
    fwd = torch.compile(model) if comp else model
    enc_p = [q for q in model.enc.parameters() if q.requires_grad]
    head_p = [q for n_, q in model.named_parameters() if not n_.startswith("enc.")]
    groups_p = [{"params": head_p, "lr": A.lr_head}] + ([{"params": enc_p, "lr": A.lr}] if enc_p else [])
    opt = torch.optim.AdamW(groups_p, weight_decay=A.wd)
    cnt = np.bincount(y[tr_idx].astype(int), minlength=3)
    cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device=dev)
    spe = len(tr_idx) // bs
    total = spe * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups_p], total_steps=max(total, 1), pct_start=0.08,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    yt = torch.as_tensor(y, device=dev).long()
    inst_val = torch.linspace(0, 191, A.n_val).round().long()
    hist, best, best_state = [], (1e9, -1), None
    step = 0
    for ep in range(epochs):
        if A.freeze:
            model.train(); model.enc.eval()
        else:
            model.train()
        perm = rng.permutation(tr_idx); te = time.time(); tl = 0.0; nl = 0
        groups = [perm[b * bs:(b + 1) * bs] for b in range(spe)]
        insts = [torch.stack([torch.randperm(192)[:ntr] for _ in j]) for j in groups]
        for b, xb in enumerate(batches(X, groups, insts)):
            j = groups[b]
            jt = torch.as_tensor(j, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, _ = fwd(prep(xb, True), len(j))
            loss = Fn.cross_entropy(lo.float(), yt[jt], weight=cw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if b % 20 == 0:
                tl += float(loss); nl += 1
            step += 1
            if bench_bs and step == 10:
                torch.cuda.synchronize(); tb = time.time()
            if bench_bs and step > 10 and (step - 10) % 20 == 0:
                torch.cuda.synchronize(); dt = time.time() - tb
                if dt >= A.bench_sec:
                    ns = step - 10
                    r = dict(cfg=f"{bs}x{ntr}", compile=comp, freeze=A.freeze, s_per_step=dt / ns, inst_per_s=ns * bs * ntr / dt,
                             est_epoch_s_fold0=(len(tr_idx) // bs) * dt / ns, mem_gb=torch.cuda.max_memory_allocated() / 1e9)
                    log("BENCH train", json.dumps(r))
                    t1 = time.time(); predict(model, X, va_idx[:96]); torch.cuda.synchronize(); dtp = time.time() - t1
                    r2 = dict(pred_bags_per_s=96 / dtp, pred_inst_per_s=96 * 192 / dtp)
                    log("BENCH predict(192 inst)", json.dumps(r2))
                    return None, dict(r, **r2)
            if step % 200 == 0:
                log(f"{tag} ep{ep + 1} step {step}/{total} loss~{tl / max(nl, 1):.4f} {(time.time() - te) / (b + 1):.3f} s/step")
        torch.cuda.synchronize(); ept = time.time() - te
        if bench_bs:
            continue
        tv = time.time()
        Pv, _ = predict(model, X, va_idx, inst=inst_val)
        yv = y[va_idx].astype(int)
        cwn = cw.cpu().numpy()
        vloss = float(np.mean(-np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-9, 1)) * cwn[yv]) / np.mean(cwn[yv]))
        m = (yv == 2) | (yv == 0)
        v_m1 = auroc(yv[m] == 2, np.log(Pv[m, 2] + 1e-9) - np.log(Pv[m, 0] + 1e-9))
        h = dict(epoch=ep + 1, train_loss_sampled=tl / max(nl, 1), val_loss=vloss, val_M1=v_m1, epoch_sec=ept,
                 val_sec=time.time() - tv, inst_per_s=spe * bs * ntr / ept)
        hist.append(h); log(tag, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
        if vloss < best[0]:
            best = (vloss, ep + 1); best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        torch.save(model.state_dict(), f"{OUT}/last.pt")
        json.dump(dict(hist=hist, best_epoch=best[1], best_val_loss=best[0]), open(f"{OUT}/hist_fold0.json", "w"), indent=1)
    model.load_state_dict(best_state)
    return model, dict(hist=hist, best_epoch=best[1], best_val_loss=best[0])


def load_cases(sub=None):
    idx = pd.read_csv(f"{A.data}/shards/train_full_index.csv")
    if sub is not None:
        idx = idx.iloc[sub].reset_index(drop=True)
    n = len(idx)
    t = time.time()
    X = torch.empty((n, 192, 3, 96, 96), dtype=torch.uint8)
    Xn = X.numpy()

    def rd(i):
        Xn[i] = np.load(f"{A.cases_dir or A.data + '/cases'}/{idx.volume[i]}.npy")
    list(POOL.map(rd, range(n)))
    log(f"loaded {n} cases to CPU RAM in {time.time() - t:.0f} s ({X.numel() / 1e9:.1f} GB)")
    return idx, X


def inner_split(idx, tr, seed=0):
    pids = np.unique(idx.patient_id.values[tr])
    r = np.random.default_rng(seed + 100); va_p = set(r.choice(pids, int(round(0.1 * len(pids))), replace=False))
    is_va = idx.patient_id.isin(va_p).values
    return np.where(tr & ~is_va)[0], np.where(tr & is_va)[0]


@torch.no_grad()
def extract(enc, X, n_cases, nb=None):
    """frozen encoder (InstanceNorm only, no running stats / dropout -> train == eval) -> pooled 320-d features, fp16."""
    nb = nb or A.pred_nb
    enc = enc.to(dev).to(memory_format=torch.channels_last_3d).eval()
    F_ = torch.empty((n_cases, 192, 320), dtype=torch.float16)
    groups = [np.arange(i, min(i + nb, n_cases)) for i in range(0, n_cases, nb)]
    t = time.time()
    for g, xb in zip(groups, batches(X, groups)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = enc(prep(xb, False)).float().mean((2, 3, 4))
        F_[g[0]:g[-1] + 1] = h.view(len(g), 192, 320).half().cpu()
        if g[0] % 2000 < nb:
            log(f"extract {g[-1] + 1}/{n_cases} {(g[-1] + 1) * 192 / (time.time() - t):.0f} inst/s")
    return F_


def frozen(enc, info, idx, X, y, tr, va, fold):
    """arm C: frozen det5mm encoder features (no augmentation) + the same gated-attention head, same recipe as fm_train c1
    (12 epochs, 128 of 192 instances per bag, bs 8, AdamW 1e-3 head, OneCycle, inner-val CE epoch choice)."""
    F_ = extract(enc, X, len(idx))
    del X
    np.save(f"{OUT}/feats_fp16.npy", F_.numpy())
    Fg = F_.to(dev)
    head = MIL(nn.Identity(), A.drop).to(dev)
    torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
    opt = torch.optim.AdamW(head.parameters(), lr=A.lr_head, weight_decay=A.wd)
    cnt = np.bincount(y[tr], minlength=3); cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device=dev)
    spe = len(tr) // A.bs; total = spe * A.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=A.lr_head, total_steps=total, pct_start=0.08, anneal_strategy="cos",
                                                div_factor=10, final_div_factor=100)
    yt = torch.as_tensor(y, device=dev).long()

    def pred(ii):
        head.eval(); P, AT = [], []
        with torch.no_grad():
            for i in range(0, len(ii), 256):
                j = torch.as_tensor(ii[i:i + 256], device=dev)
                lo, a = head.head(Fg[j].float())
                P.append(torch.softmax(lo, 1).cpu().numpy()); AT.append(a.cpu().numpy())
        return np.concatenate(P), np.concatenate(AT)
    hist, best, best_state = [], (1e9, -1), None
    for ep in range(A.epochs):
        head.train(); perm = rng.permutation(tr); tl = []
        for b in range(spe):
            j = torch.as_tensor(perm[b * A.bs:(b + 1) * A.bs], device=dev)
            inst = torch.stack([torch.randperm(192, device=dev)[:128] for _ in range(len(j))])
            lo, _ = head.head(Fg[j.unsqueeze(1), inst].float())
            loss = Fn.cross_entropy(lo, yt[j], weight=cw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl.append(float(loss))
        Pv, _ = pred(va); yv = y[va]; cwn = cw.cpu().numpy()
        vloss = float(np.mean(-np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-9, 1)) * cwn[yv]) / np.mean(cwn[yv]))
        m = (yv == 2) | (yv == 0)
        h = dict(epoch=ep + 1, train_loss=float(np.mean(tl)), val_loss=vloss,
                 val_M1=auroc(yv[m] == 2, np.log(Pv[m, 2] + 1e-9) - np.log(Pv[m, 0] + 1e-9)))
        hist.append(h); log("frozen", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
        if vloss < best[0]:
            best = (vloss, ep + 1); best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    te = np.where(fold == 0)[0]
    P, att = pred(te)
    torch.save(head.state_dict(), f"{OUT}/fold0_head.pt")
    d = idx.iloc[te][["volume"]].copy(); d["fold"] = 0; d[["p0", "p1", "p2"]] = P
    d.to_csv(f"{OUT}/oof_fold0.csv", index=False); np.save(f"{OUT}/att_oof_fold0.npy", att.astype(np.float16))
    json.dump(dict(hist=hist, best_epoch=best[1], best_val_loss=best[0], encoder=info), open(f"{OUT}/hist_fold0.json", "w"), indent=1)
    yk = y[te]; m = (yk == 2) | (yk == 0)
    log(f"frozen done best_epoch {best[1]} fold-0 M1 {auroc(yk[m] == 2, np.log(P[m, 2]) - np.log(P[m, 0])):.4f}")
    open(f"{OUT}/fold0.done", "w").write(time.strftime("%F %T"))


def main():
    json.dump(vars(A), open(f"{OUT}/args_{A.mode}.json", "w"), indent=1)
    enc, info = build_encoder()
    log("encoder", json.dumps(info))
    assert info["reparam_rel_err_fp64"] < 1e-6, "stem reparametrisation is not exact"
    full = pd.read_csv(f"{A.data}/shards/train_full_index.csv")
    k = 0
    if A.mode == "bench":
        rng = np.random.default_rng(1)
        sub = np.sort(rng.choice(len(full), A.max_cases or 2500, replace=False))
        idx, X = load_cases(sub)
    else:
        idx, X = load_cases(np.arange(A.max_cases) if A.max_cases else None)     # max_cases: smoke tests only
    y = np.nan_to_num(idx.fib3.values, nan=-1).astype(int)
    lab = y >= 0
    fold = idx.fold.values.astype(int)
    tr, va = inner_split(idx, lab & (fold != k), seed=k)
    log(f"fold {k}: train {len(tr)} inner-val {len(va)} test(all fold-0) {(fold == k).sum()}  class counts train {np.bincount(y[tr], minlength=3).tolist()}")
    if A.mode == "bench":
        res = []
        tr_full, _ = inner_split(full.assign(), (np.nan_to_num(full.fib3.values, nan=-1) >= 0) & (full.fold.values != k), seed=k)
        import copy
        for c in A.bench_cfgs.split(","):
            comp = int(c.endswith("c")); bs, n = (int(v) for v in c.rstrip("c").split("x"))
            _, r = train_one(copy.deepcopy(enc), X, y, tr, va, 50, "bench", bench_bs=bs, bench_n=n, comp=comp)
            r["est_epoch_s_fold0"] = r["s_per_step"] * (len(tr_full) // bs)
            r["n_train_bags_fold0"] = len(tr_full)
            res.append(r); log("BENCH summary", json.dumps(r))
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        json.dump(res, open(f"{OUT}/bench.json", "w"), indent=1)
        return
    assert not os.path.exists(f"{OUT}/oof_fold0.csv"), "fold 0 already done"
    if A.mode == "frozen":
        frozen(enc, info, idx, X, y, tr, va, fold)
        return
    model, hinfo = train_one(enc, X, y, tr, va, A.epochs, "fold0")
    te = np.where(fold == k)[0]
    t = time.time()
    P, att = predict(model, X, te)
    log(f"predicted fold 0 ({len(te)} cases, 192 inst) in {time.time() - t:.0f} s")
    torch.save(model.state_dict(), f"{OUT}/fold0.pt")
    d = idx.iloc[te][["volume"]].copy(); d["fold"] = k
    d[["p0", "p1", "p2"]] = P
    d.to_csv(f"{OUT}/oof_fold0.csv", index=False); np.save(f"{OUT}/att_oof_fold0.npy", att.astype(np.float16))
    json.dump(dict(hinfo, encoder=info), open(f"{OUT}/hist_fold0.json", "w"), indent=1)
    yk = y[te]; m = (yk == 2) | (yk == 0)
    log(f"fold0 done best_epoch {hinfo['best_epoch']} fold-0 M1 {auroc(yk[m] == 2, np.log(P[m, 2]) - np.log(P[m, 0])):.4f}")
    open(f"{OUT}/fold0.done", "w").write(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
