#!/usr/bin/env python
"""M3 分割 sanity 訓練：編碼器（預訓練或 random:S）+ SegNet 頭 + marginal partial-label loss，多資料集混訓。
  python scripts/m3_seg_train.py --encoder vitb_100k=<encoder_final.pt> --train-table seg_train.csv --val-table seg_val.csv \
      --head hybrid --mode ft --iters 1200 --bs 4 --out-dir <dir> [--max-val-per-set 12]
規則：train 表過 select_training_items（政策／split／heldout）；val 的 uid 全數加入 heldout，確保零重疊。
--arch tiny 供本機 CPU 煙霧測試（vit_t，crop 32）。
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.data.cache import CacheVolume  # noqa: E402
from fm.eval.encoder_io import build_random_encoder, load_encoder, parse_encoder_args  # noqa: E402
from fm.seg.data import SegCropDS, collate_groups, select_training_items  # noqa: E402
from fm.seg.head import SegHeadConfig, SegNet, resize_patch_embed  # noqa: E402
from fm.seg.labels import NODES, LabelSpace, resolve_dataset  # noqa: E402
from fm.seg.loss import marginal_seg_loss  # noqa: E402
from fm.seg.metrics import eval_case  # noqa: E402

TINY = dict(name="vit_t", img_size=(32, 32, 32), patch_size=(16, 16, 16), dim=48, depth=12, heads=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--train-table", required=True)
    ap.add_argument("--val-table", required=True)
    ap.add_argument("--head", choices=["linear", "unetr", "hybrid"], default="hybrid")
    ap.add_argument("--mode", choices=["frozen", "ft"], default="ft")
    ap.add_argument("--patch", type=int, default=16, help="8 = 把 patch-embed 插值縮小（需 ft）")
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--enc-lr-mult", type=float, default=0.1)
    ap.add_argument("--layer-decay", type=float, default=0.9)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-val-per-set", type=int, default=12)
    ap.add_argument("--arch", default="vitb", choices=["vitb", "tiny"])
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name, spec = next(iter(parse_encoder_args([a.encoder]).items()))
    tag = f"{name}_{a.head}_{a.mode}_p{a.patch}_s{a.seed}"
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    space = LabelSpace(NODES, 1)
    tr = pd.read_csv(a.train_table).to_dict("records")
    va = pd.read_csv(a.val_table).to_dict("records")
    tr, rep = select_training_items(tr, heldout_uids={r["uid"] for r in va})
    sets_tr = sorted({r["label_set"] for r in tr})
    specs = {n: resolve_dataset(n, space) for n in sorted({r["label_set"] for r in tr} | {r["label_set"] for r in va})}
    print("train filter:", json.dumps(rep), "sets:", sets_tr, flush=True)
    assert not ({r["uid"] for r in tr} & {r["uid"] for r in va})

    if a.arch == "tiny":
        enc = build_random_encoder(a.seed, TINY); skip = (1, 2, 3)
    else:
        enc = load_encoder(spec); skip = (3, 6, 9)
    if a.patch != enc.cfg.patch_size[0]:
        enc = resize_patch_embed(enc, a.patch)
    L = int(math.log2(a.patch))
    dec = (256, 128, 64, 32) if L == 4 else (256, 128, 64)
    cnn = (16, 32, 64, 128) if L == 4 else (16, 32, 64)
    net = SegNet(enc, SegHeadConfig(kind=a.head, n_classes=space.n_classes, dec_ch=dec, cnn_ch=cnn),
                 skip_layers=skip, freeze=a.mode == "frozen").to(dev)
    opt = torch.optim.AdamW(net.param_groups(a.lr, a.enc_lr_mult, a.layer_decay))
    base = [g["lr"] for g in opt.param_groups]
    ds = SegCropDS(tr, specs, crop=a.crop, n_samples=a.iters * a.bs, seed=a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=a.workers, persistent_workers=a.workers > 0,
                                     prefetch_factor=4 if a.workers > 0 else None, collate_fn=lambda b: collate_groups(b, specs))
    log = open(os.path.join(a.out_dir, f"log_{tag}.jsonl"), "w")
    net.train(); t0 = time.time(); ema = None
    for it, b in enumerate(dl, 1):
        for g, bl in zip(opt.param_groups, base):
            g["lr"] = bl * min(1.0, it / 50) * 0.5 * (1 + math.cos(math.pi * it / a.iters))
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = net(b["x"])
        o = marginal_seg_loss(lg, b["y"], b["G"], b["k_valid"], b["sample_weight"], b["bg_weight"])
        opt.zero_grad(set_to_none=True); o["loss"].backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        ema = o["loss"].item() if ema is None else 0.98 * ema + 0.02 * o["loss"].item()
        if it % 25 == 0 or it == a.iters:
            rec = {"it": it, "loss_ema": round(ema, 4), "ce": round(o["ce"].item(), 4), "dice_loss": round(o["dice_loss"].item(), 4),
                   "elapsed_s": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
    train_s = time.time() - t0
    # ---- 評估：每個資料集各取前 N 例 val
    net.eval(); res = {"tag": tag, "train_s": round(train_s, 1), "iters": a.iters, "bs": a.bs, "filter": rep, "val": {},
           "samples_per_s": round(a.iters * a.bs / train_s, 2), "n_classes": space.n_classes,
           "peak_mem_train_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None,
           "n_params_head_M": round(sum(p.numel() for p in net.head.parameters()) / 1e6, 2)}
    t1 = time.time()
    for n in sorted({r["label_set"] for r in va}):
        rows = [r for r in va if r["label_set"] == n][:a.max_val_per_set]
        D = []
        for r in rows:
            ct, mk = CacheVolume(r["ct"]), CacheVolume(r["mask"])
            D.append(eval_case(net, ct.read_all(), mk.read_all(), specs[n], dev, crop=a.crop))
        D = np.array(D)
        res["val"][n] = {"n_cases": len(rows), "mean_dice": float(np.nanmean(D)),
                         "per_group": {specs[n].group_names[i + 1]: float(np.nanmean(D[:, i])) for i in range(D.shape[1])}}
        print(n, "mean dice", res["val"][n]["mean_dice"], flush=True)
    res["eval_s"] = round(time.time() - t1, 1)
    res["peak_mem_total_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None
    json.dump(res, open(os.path.join(a.out_dir, f"result_{tag}.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
