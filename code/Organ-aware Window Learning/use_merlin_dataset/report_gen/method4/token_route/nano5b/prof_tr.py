#!/usr/bin/env python3
"""Step-time profile of train_tr.py (arm X2 setup) on one GPU. Builds the model / data exactly as train_tr.main
(build(), TRDataset, collate, AdamW groups) and times every micro-step phase with cuda-synchronised timers:
wait (next batch from the DataLoader), h2d, fwd, bwd, and per optimizer step: clip + opt. Then a torch.profiler
table for 2 micro-steps, a DataLoader-only throughput test (workers 0 / N), and optional configs (no grad ckpt).
Writes nothing but logs; no weights saved. Train rows only (val untouched).
usage: prof_tr.py --code <token_route/code> --root <ROOT> --llm <Lingshu-7B> --init <S1 final dir> [--steps 8]
"""
import argparse
import functools
import json
import os
import random
import sys
import time
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--llm", required=True)
ap.add_argument("--init", required=True)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--micro-bs", type=int, default=8)
ap.add_argument("--grad-accum", type=int, default=2)
ap.add_argument("--num-workers", type=int, default=8)
ap.add_argument("--skip-dl", action="store_true")
ap.add_argument("--prof-cudnn", default="off", choices=["on", "off"])
ap.add_argument("--configs", default="8_on,8_off,4_off", help="comma list <micro-bs>_<on|off> (grad ckpt)")
p = ap.parse_args()
sys.argv = [sys.argv[0]]
for _p in (os.path.dirname(p.code.rstrip("/")), os.path.join(p.code, "m4lib"), p.code):
    sys.path.insert(0, _p)

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import train_tr  # noqa: E402
from m4_data import CueGT  # noqa: E402
from tr_data import TRDataset, collate  # noqa: E402

print("cpus affinity", len(os.sched_getaffinity(0)), "SLURM_CPUS_PER_TASK", os.environ.get("SLURM_CPUS_PER_TASK"),
      "torch threads", torch.get_num_threads(), flush=True)

a = SimpleNamespace(stage=2, arm="X2", llm=p.llm, root=p.root, init=p.init, dtype="bf16", backbone="lingshu7b",
                    tok_dim=1024, tok_depth=1, tok_heads=8, tok_ff=2, aux_weight=0.5, aux_layers=[14, 27],
                    lora_r=16, lora_alpha=32, lora_dropout=0.05, grad_ckpt=True, max_len=1536, lr=2e-4, tok_lr=1e-4,
                    aux_lr=1e-3, cue_dropout=0.3, aux_fx_other="neg")
random.seed(20261124)
torch.manual_seed(20261124)
dev = torch.device("cuda")
t = time.time()
tk, layout, model = train_tr.build(a, dev)
print(f"[build] {time.time() - t:.0f}s", flush=True)
dec, _ = train_tr.causal_lm_parts(model.llm) if hasattr(train_tr, "causal_lm_parts") else (None, None)
if dec is None:
    from tr_model import causal_lm_parts
    dec, _ = causal_lm_parts(model.llm)
print("attn_implementation", getattr(dec.config, "_attn_implementation", None),
      "param dtypes", sorted({str(q.dtype) for q in model.parameters()}),
      "trainable dtypes", sorted({str(q.dtype) for q in model.parameters() if q.requires_grad}), flush=True)

cue = CueGT(os.path.join(p.root, "data/cue_gt.json"), a.cue_dropout, "sample", unclear="omit")
ds = TRDataset(os.path.join(p.root, "data/train.jsonl"), tk, layout, os.path.join(p.root, "features"), a.max_len, 0,
               a.backbone, True, cue, 1.0, True, a.aux_fx_other)
col = functools.partial(collate, pad_id=tk.pad_token_id, train=True)

# ---- DataLoader-only throughput
for nw in (() if p.skip_dl else (0, p.num_workers)):
    dl = DataLoader(ds, batch_size=p.micro_bs, shuffle=True, collate_fn=col, num_workers=nw, drop_last=True,
                    persistent_workers=False)
    it = iter(dl)
    next(it)
    n = 6 if nw == 0 else 24
    t = time.time()
    for _ in range(n):
        b = next(it)
    dt = (time.time() - t) / n
    L = b["input_ids"].shape[1]
    print(f"[dataloader] workers {nw}: {dt:.3f} s per micro-batch of {p.micro_bs} (last batch L={L}, "
          f"nonpad {int(b['attention_mask'].sum())}/{b['attention_mask'].numel()})", flush=True)
    del it, dl

# per-item CPU cost breakdown (workers 0)
if not p.skip_dl:
  t0 = time.time(); [ds.features(ds.rows[i]) for i in range(32)]; tf = (time.time() - t0) / 32
  t0 = time.time(); [ds[i] for i in range(32)]; ti = (time.time() - t0) / 32
  print(f"[item] features npz {tf * 1e3:.1f} ms, full __getitem__ {ti * 1e3:.1f} ms", flush=True)


def run(cfg, steps):
    parts = cfg.split("_")                       # <mbs>_<on|off>[_nocudnn][_fixed], e.g. 8_on_nocudnn
    mbs, ckpt, flags = int(parts[0]), parts[1] == "on", parts[2:]
    torch.backends.cuda.enable_cudnn_sdp("nocudnn" not in flags)
    ga = 16 // mbs
    fixed = None
    if "longest" in flags:                       # worst-case memory: the mbs longest train rows (by target chars)
        idx = sorted(range(len(ds)), key=lambda i: -len(ds.rows[i].get("target", "")))[:mbs]
        fixed = col([ds[i] for i in idx])
        print(f"[{cfg}] longest batch L={fixed['input_ids'].shape[1]}", flush=True)
    dcm = model.llm
    if ckpt:
        dcm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        dcm.gradient_checkpointing_disable()
    groups = [{"params": list(model.unit_tok.parameters()), "lr": a.tok_lr},
              {"params": [q for q in model.llm.parameters() if q.requires_grad], "lr": a.lr},
              {"params": list(model.aux.parameters()), "lr": a.aux_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    dl = DataLoader(ds, batch_size=mbs, shuffle=True, collate_fn=col, num_workers=p.num_workers, drop_last=True,
                    persistent_workers=True)
    it = iter(dl)
    torch.cuda.reset_peak_memory_stats()
    T = {k: 0.0 for k in ("wait", "h2d", "fwd", "bwd", "opt")}
    n_step = 0
    t_all = None
    for s in range(steps + 1):
        if s == 1:                                  # step 0 = warm-up, not counted
            T = {k: 0.0 for k in T}
            torch.cuda.synchronize(); t_all = time.time()
        for _ in range(ga):
            t = time.time(); b = fixed if fixed is not None else next(it); t1 = time.time(); T["wait"] += t1 - t
            if "fixed" in flags:
                fixed = b
            x = {k: (v.to(dev, non_blocking=False) if torch.is_tensor(v) else v) for k, v in b.items()}
            torch.cuda.synchronize(); t2 = time.time(); T["h2d"] += t2 - t1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(x["input_ids"], x["attention_mask"], x["labels"], x["tok"], x["mask"],
                          loss_w=x.get("loss_w"), aux_y=x.get("aux_y"), aux_weight=a.aux_weight)
            torch.cuda.synchronize(); t3 = time.time(); T["fwd"] += t3 - t2
            (o.loss / ga).backward()
            torch.cuda.synchronize(); t4 = time.time(); T["bwd"] += t4 - t3
        torch.nn.utils.clip_grad_norm_([q for g in groups for q in g["params"]], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); T["opt"] += time.time() - t4
        n_step += 1 if s else 0
    tot = time.time() - t_all
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"[{cfg}] mbs {mbs} ga {ga}: {tot / steps:.2f} s/step; per step " +
          " ".join(f"{k} {v / steps:.2f}" for k, v in T.items()) + f"; peak {peak:.1f} GB", flush=True)
    del it, dl, opt
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return x


x = None
for cfg in p.configs.split(","):
    try:
        x = run(cfg, p.steps)
    except torch.OutOfMemoryError as e:
        print(f"[{cfg}] OOM: {str(e)[:120]}", flush=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

# ---- torch.profiler on 2 micro-steps with fresh batches (new shapes), ckpt on as train_tr
if x is not None:
    torch.backends.cuda.enable_cudnn_sdp(p.prof_cudnn == "on")
    model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    dl = DataLoader(ds, batch_size=p.micro_bs, shuffle=True, collate_fn=col, num_workers=2, drop_last=True)
    it = iter(dl)
    bs2 = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in next(it).items()} for _ in range(2)]
    print("profiler batches L", [b["input_ids"].shape[1] for b in bs2], "cudnn sdp", p.prof_cudnn, flush=True)
    t_p = time.time()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for x in bs2:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(x["input_ids"], x["attention_mask"], x["labels"], x["tok"], x["mask"],
                          aux_y=x.get("aux_y"), aux_weight=a.aux_weight)
            o.loss.backward()
        torch.cuda.synchronize()
    print(f"profiled 2 micro-steps wall {time.time() - t_p:.2f}s", flush=True)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=8), flush=True)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=12), flush=True)
print("PROF_DONE", flush=True)
