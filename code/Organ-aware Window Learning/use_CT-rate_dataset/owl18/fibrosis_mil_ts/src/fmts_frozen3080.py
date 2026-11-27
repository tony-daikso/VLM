#!/usr/bin/env python3
"""fibrosis_mil_ts — frozen-encoder arms on the CT-rate RTX 3080 (no nano5 cost).
stage feat : stream every case of shards/train_full_index.csv (work/patches, 192 instances) through three FROZEN encoders,
             per-instance pooled features (fp16) -> runs/frozen3080/F_<name>.npy [21166, 192, d]
               ts_exact : det5mm encoder exactly as pretrained (as in arm B), deepest stage GAP (320)
               ts_fix   : det5mm encoder, stem fixed (edge-replicate padding instead of the degenerate normalised-0 padding,
                          stem InstanceNorm eps 1e-5 instead of the effective 1e3 regime), stage-2 GAP (128)
               r18      : ImageNet ResNet18, 2.5D 96 px input as in fibrosis_mil c1, GAP (512)
stage head <name> : same gated-attention head + recipe as fmts_train --mode frozen (12 epochs, 128/192 instances, bs 8,
             AdamW 1e-3, OneCycle, inner-val CE epoch choice), trained on folds 1-4, fold-0 predictions
             -> runs/<cfg>/oof_fold0.csv, fold0_head.pt, hist_fold0.json.  Fold 0 only; dev/test never read."""
import json
import os
import sys
import threading
import queue
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

TSD = "/media/daikso/Tony/CT-rate/owl18/fibrosis_mil_ts"
FM = "/media/daikso/Tony/CT-rate/owl18/fibrosis_mil"
OUT = TSD + "/runs/frozen3080"
os.makedirs(OUT, exist_ok=True)
CK = ("/media/daikso/Tony/CT-rate/owl18/det5mm/from_nano5/nnUNet_results/Dataset951_CTRATE5mmNod/"
      "nnUNetTrainer_D5FT__nnUNetResEncUNetLPlans__3d_fullres/fold_0/checkpoint_final.pth")
st = sys.argv[1]
sys.argv = [sys.argv[0], "--mode", "x", "--root", TSD + "/smoke", "--ckpt", CK, "--cfg", "frozen3080"] + sys.argv[3 if st == "head" else 2:]
sys.path.insert(0, TSD + "/src")
import fmts_train as T  # noqa: E402

dev = torch.device("cuda")
IDX = pd.read_csv(FM + "/shards/train_full_index.csv")


def log(*a):
    s = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); open(OUT + "/log.txt", "a").write(s + "\n")


class Rep(nn.Module):
    def __init__(self, pc):
        super().__init__(); self.c = pc

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            return self.c.conv(Fn.pad(x.float(), self.c.pad, mode="replicate"))


def feat():
    import copy
    import torchvision
    ex, info = T.build_encoder()
    fx = copy.deepcopy(ex)
    b = fx.stem.convs[0]; b.conv = Rep(b.conv); b.all_modules[0] = b.conv; b.norm.eps = 1e-5
    fx.stages = fx.stages[:3]
    ex = ex.to(dev).eval().to(memory_format=torch.channels_last_3d)
    fx = fx.to(dev).eval().to(memory_format=torch.channels_last_3d)
    r18 = torchvision.models.resnet18()
    r18.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))); r18.fc = nn.Identity()
    r18 = r18.to(dev).eval().to(memory_format=torch.channels_last)
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
    STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
    n = len(IDX)
    WANT = os.environ.get("ENCS", "ts_fix,r18").split(",")
    F = {k: np.lib.format.open_memmap(f"{OUT}/F_{k}.tmp.npy", "w+", np.float16, (n, 192, d))
         for k, d in (("ts_exact", 320), ("ts_fix", 128), ("r18", 512)) if k in WANT}
    q = queue.Queue(16)

    def reader():
        for i, v in enumerate(IDX.volume):
            q.put((i, torch.from_numpy(np.load(f"{FM}/work/patches/{v}.npy")).pin_memory()))
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()
    t = time.time()
    with torch.no_grad():
        while True:
            it = q.get()
            if it is None:
                break
            i, x = it
            x = x.to(dev, non_blocking=True)                      # [192, 3, 96, 96] uint8
            xp = T.prep(x.unsqueeze(0), False)
            for h in (0, 96):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if "ts_exact" in F:
                        F["ts_exact"][i, h:h + 96] = ex(xp[h:h + 96]).float().mean((2, 3, 4)).half().cpu().numpy()
                    if "ts_fix" in F:
                        F["ts_fix"][i, h:h + 96] = fx(xp[h:h + 96]).float().mean((2, 3, 4)).half().cpu().numpy()
            if "r18" in F:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    F["r18"][i] = r18(((x.float() - MEAN) / STD).contiguous(memory_format=torch.channels_last)).float().half().cpu().numpy()
            if (i + 1) % 500 == 0:
                log(f"feat {i + 1}/{n} {(i + 1) / (time.time() - t):.2f} cases/s")
    for k in list(F):
        F[k].flush(); del F[k]
        os.replace(f"{OUT}/F_{k}.tmp.npy", f"{OUT}/F_{k}.npy")
    json.dump(info, open(OUT + "/encoder_info.json", "w"), indent=1)
    log("feat done", WANT, time.time() - t)


def head(name):
    cfg = {"ts_exact": "ts_c", "ts_fix": "ts_c_fix", "r18": "r18_frozen"}[name]
    od = f"{TSD}/runs/{cfg}"; os.makedirs(od, exist_ok=True)
    assert not os.path.exists(f"{od}/oof_fold0.csv")
    Fg = torch.from_numpy(np.load(f"{OUT}/F_{name}.npy")).to(dev)
    d = Fg.shape[-1]
    y = np.nan_to_num(IDX.fib3.values, nan=-1).astype(int); lab = y >= 0; fold = IDX.fold.values.astype(int)
    tr, va = T.inner_split(IDX, lab & (fold != 0), seed=0)
    hd = T.MIL(nn.Identity(), 0.25, d=d).to(dev)
    torch.manual_seed(0); rng = np.random.default_rng(0)
    E, BS, LR = 12, 8, 1e-3
    opt = torch.optim.AdamW(hd.parameters(), lr=LR, weight_decay=1e-4)
    cnt = np.bincount(y[tr], minlength=3); cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device=dev)
    spe = len(tr) // BS
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=spe * E, pct_start=0.08, anneal_strategy="cos",
                                                div_factor=10, final_div_factor=100)
    yt = torch.as_tensor(y, device=dev).long()

    def pred(ii):
        hd.eval(); P, AT = [], []
        with torch.no_grad():
            for i in range(0, len(ii), 256):
                j = torch.as_tensor(ii[i:i + 256], device=dev)
                lo, a = hd.head(Fg[j].float())
                P.append(torch.softmax(lo, 1).cpu().numpy()); AT.append(a.cpu().numpy())
        return np.concatenate(P), np.concatenate(AT)
    hist, best, bs_ = [], (1e9, -1), None
    for ep in range(E):
        hd.train(); perm = rng.permutation(tr); tl = []
        for b in range(spe):
            j = torch.as_tensor(perm[b * BS:(b + 1) * BS], device=dev)
            inst = torch.stack([torch.randperm(192, device=dev)[:128] for _ in range(len(j))])
            lo, _ = hd.head(Fg[j.unsqueeze(1), inst].float())
            loss = Fn.cross_entropy(lo, yt[j], weight=cw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl.append(float(loss))
        Pv, _ = pred(va); yv = y[va]; cwn = cw.cpu().numpy()
        vl = float(np.mean(-np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-9, 1)) * cwn[yv]) / np.mean(cwn[yv]))
        m = (yv == 2) | (yv == 0)
        h = dict(epoch=ep + 1, train_loss=float(np.mean(tl)), val_loss=vl, val_M1=T.auroc(yv[m] == 2, np.log(Pv[m, 2] + 1e-9) - np.log(Pv[m, 0] + 1e-9)))
        hist.append(h); log(cfg, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in h.items()}))
        if vl < best[0]:
            best = (vl, ep + 1); bs_ = {k: v.detach().clone() for k, v in hd.state_dict().items()}
    hd.load_state_dict(bs_)
    te = np.where(fold == 0)[0]
    P, att = pred(te)
    torch.save(hd.state_dict(), f"{od}/fold0_head.pt")
    o = IDX.iloc[te][["volume"]].copy(); o["fold"] = 0; o[["p0", "p1", "p2"]] = P
    o.to_csv(f"{od}/oof_fold0.csv", index=False); np.save(f"{od}/att_oof_fold0.npy", att.astype(np.float16))
    json.dump(dict(hist=hist, best_epoch=best[1], features=name), open(f"{od}/hist_fold0.json", "w"), indent=1)
    yk = y[te]; m = (yk == 2) | (yk == 0)
    log(cfg, f"done best_epoch {best[1]} fold-0 M1 {T.auroc(yk[m] == 2, np.log(P[m, 2]) - np.log(P[m, 0])):.4f}")


if __name__ == "__main__":
    feat() if st == "feat" else head(sys.argv[-1] if False else os.environ["HEAD"])
