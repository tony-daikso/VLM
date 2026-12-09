#!/usr/bin/env python
"""AMOS22 分割探針：編碼器（預訓練或隨機）+ UNETR 式解碼頭，frozen 或 ft（編碼器低 lr）。train 擬合、val 評估（Dice）。

  python scripts/eval_seg_train.py --encoder pilot=/path/encoder_final.pt --mode frozen --seed 0 --iters 2000 \
      --table <masks>/amos_table.csv --out-dir <dir>
--max-val N 只評前 N 個 val 體積（benchmark）；--bench 只跑訓練 iters 並報吞吐。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.data.cache import CacheVolume  # noqa: E402
from fm.eval.encoder_io import load_encoder, parse_encoder_args  # noqa: E402
from fm.eval.seg import (AmosCropDS, ORGAN_NAMES, ORGAN_IDS, SegModel, dice_per_class, remap_labels,  # noqa: E402
                         sliding_window, soft_dice_loss)

NC = len(ORGAN_IDS) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--mode", choices=["frozen", "ft"], default="frozen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--enc-lr-mult", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    name, spec = next(iter(parse_encoder_args([a.encoder]).items()))
    tag = f"{name}_{a.mode}_s{a.seed}"
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda")
    t = pd.read_csv(a.table)
    tr, va = t[t.split == "train"], t[t.split == "val"]
    assert set(t.split) <= {"train", "val"}
    if a.max_val:
        va = va.iloc[:a.max_val]
    enc = load_encoder(spec)
    model = SegModel(enc, NC, freeze=a.mode == "frozen").to(dev)
    head_params = list(model.head.parameters())
    groups = [{"params": head_params, "lr": a.lr}]
    if a.mode == "ft":
        groups.append({"params": list(enc.parameters()), "lr": a.lr * a.enc_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    base = [g["lr"] for g in opt.param_groups]
    ds = AmosCropDS(list(zip(tr.ct, tr["mask"])), n_samples=a.iters * a.bs, seed=a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=a.workers, prefetch_factor=4,
                                     persistent_workers=True)
    log = open(os.path.join(a.out_dir, f"log_{tag}.jsonl"), "w")
    model.train()
    t0 = time.time(); wait = 0.0; tl = time.time(); ema = None
    for it, (x, y) in enumerate(dl, 1):
        wait += time.time() - tl
        warm = min(1.0, it / 100)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * warm * 0.5 * (1 + math.cos(math.pi * it / a.iters))
        x, y = x.to(dev).float(), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x)
        loss = F.cross_entropy(lg.float(), y.long()) + soft_dice_loss(lg, y, NC)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if it % 50 == 0 or it == a.iters:
            el = time.time() - t0
            rec = {"it": it, "loss_ema": round(ema, 4), "samples_per_s": round(it * a.bs / el, 2),
                   "data_wait_frac": round(wait / el, 3), "elapsed_s": round(el)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
        tl = time.time()
    train_s = time.time() - t0
    res = {"tag": tag, "encoder": name, "enc_spec": spec, "mode": a.mode, "seed": a.seed, "iters": a.iters, "bs": a.bs,
           "n_train": len(tr), "n_val": len(va), "train_s": round(train_s, 1),
           "samples_per_s": round(a.iters * a.bs / train_s, 2), "data_wait_frac": round(wait / train_s, 3)}
    if a.bench:
        json.dump(res, open(os.path.join(a.out_dir, f"bench_{tag}.json"), "w"), indent=1)
        print(json.dumps(res)); return
    model.eval()
    t1 = time.time()
    dices = []
    for _, r in va.iterrows():
        ct = CacheVolume(r.ct); mk = CacheVolume(r["mask"])
        pred = sliding_window(model, ct.read_all(), dev, n_classes=NC)
        gt = remap_labels(mk.read_all())
        dices.append(dice_per_class(pred, gt, NC))
    D = np.array(dices)
    per_organ = {n: float(np.nanmean(D[:, i])) for i, n in enumerate(ORGAN_NAMES)}
    res.update({"val_dice_mean": float(np.nanmean(D)), "val_dice_per_organ": per_organ, "val_eval_s": round(time.time() - t1, 1),
                "val_cases": va.case_id.tolist()})
    np.save(os.path.join(a.out_dir, f"dice_{tag}.npy"), D)
    json.dump(res, open(os.path.join(a.out_dir, f"result_{tag}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "val_cases"}), flush=True)


if __name__ == "__main__":
    main()
