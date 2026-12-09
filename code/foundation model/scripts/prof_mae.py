#!/usr/bin/env python
"""MAE 預訓練 profiling／短跑 A/B 工具（不改動 train_mae.py；沿用其 config、資料、模型建構與 loader）。

用法（torchrun，與正式訓練相同設定）：
  torchrun --standalone --nproc_per_node=8 scripts/prof_mae.py --config _runs/vitb_100k/config.yaml \
      --run-name prof8_x --out-root _runs/prof8 --data real|synthetic --steps 300 [--profile] [--compile] \
      [--bucket-mb 100] [--numa-bind] [--bs 64] [--set data.num_workers=24 ...]
輸出（<out-root>/<run-name>/）：ab.json（step_ms／samples_per_s／各 rank wait／loss 曲線）、trace_rank{r}.json（--profile）。
不存 checkpoint。lr 排程與正式訓練相同（total_steps=100000；前幾百步幾乎都在 warmup）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

from fm.utils import dist as D
import train_mae as T


def numa_bind(local_rank: int):
    """GPU0-3 -> NUMA0 的 CPU（0-55,112-167），GPU4-7 -> NUMA1（56-111,168-223）；worker 繼承親和性。"""
    node0 = set(range(0, 56)) | set(range(112, 168))
    node1 = set(range(56, 112)) | set(range(168, 224))
    avail = os.sched_getaffinity(0)
    cpus = (node0 if local_rank < 4 else node1) & avail
    if cpus:
        os.sched_setaffinity(0, cpus)
    return len(cpus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default="prof8")
    ap.add_argument("--out-root", default=str(ROOT / "_runs/prof8"))
    ap.add_argument("--data", choices=["real", "synthetic"], default="real")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--warm", type=int, default=40, help="不計入統計的暖機步數")
    ap.add_argument("--profile", action="store_true", help="在 warm 之後用 torch.profiler 抓 --prof-steps 步")
    ap.add_argument("--prof-steps", type=int, default=25)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--bucket-mb", type=float, default=25.0)
    ap.add_argument("--numa-bind", action="store_true")
    ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--sync-each-step", action="store_true", help="每步 cuda.synchronize（量測用，會降低吞吐）")
    ap.add_argument("--set", nargs="+", action="extend", default=[])
    a = ap.parse_args()
    cfg = T.load_config(a.config, a.set)
    cfg["run_name"] = a.run_name
    if a.bs:
        cfg["train"]["batch_size_per_gpu"] = a.bs
    device = D.init_distributed()
    rank, world, lrank = D.get_rank(), D.get_world_size(), D.get_local_rank()
    ncpu = numa_bind(lrank) if a.numa_bind else len(os.sched_getaffinity(0))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_dir = Path(a.out_root) / a.run_name
    if D.is_main():
        run_dir.mkdir(parents=True, exist_ok=True)
    D.barrier()
    bs = int(cfg["train"]["batch_size_per_gpu"])
    o = cfg["optim"]
    amp = not a.no_amp
    total_steps_cfg = int(cfg["train"]["total_steps"])

    # ---- 資料 ----
    if a.data == "real":
        payload = T.load_pools(cfg)[:3] if D.is_main() else None
        train_df, val_df, maps = D.broadcast_object(payload)
        ds, loader = T.make_train_loader(cfg, train_df, maps, None, rank, world, epoch=0)
        it = iter(loader)
    else:
        loader = T.SyntheticLoader(bs, cfg["data"]["crop"], int(cfg["data"]["seed"]) + rank, a.warm + a.steps + 5,
                                   getattr(torch, cfg["data"]["transfer_dtype"]), device)
        it = iter(loader)

    # ---- 模型 ----
    torch.manual_seed(int(cfg["data"]["seed"]))
    model = T.build_model(cfg).to(device)
    opt = torch.optim.AdamW(T.param_groups(model, float(o["weight_decay"])), lr=T.peak_lr(cfg, world),
                            betas=tuple(o["betas"]), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: T.lr_at(s, cfg, world) / T.peak_lr(cfg, world))
    torch.manual_seed(int(cfg["data"]["seed"]) * 100003 + rank * 7919)
    if D.is_dist():
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[device.index], find_unused_parameters=False, broadcast_buffers=False,
                    bucket_cap_mb=a.bucket_mb)
    if a.compile:
        model = torch.compile(model)
    model.train()

    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    losses, step_ms_log, wait_log = [], [], []
    w_n, w_wait, w_loss = 0, 0.0, torch.zeros((), device=device)
    t0 = None
    prof = None
    n_total = a.warm + a.steps
    prof_start = a.warm + 20 if a.profile else -1
    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
    rf = torch.profiler.record_function
    ph = {"data": 0.0, "h2d": 0.0, "fwd": 0.0, "bwd": 0.0, "clip": 0.0, "opt": 0.0}  # CPU 端 launch 時間（無同步）
    t_win = None
    for step in range(1, n_total + 1):
        if step == a.warm + 1:
            torch.cuda.synchronize()
            D.barrier()
            t0 = time.perf_counter()
            t_win = t0
            w_n, w_wait = 0, 0.0
            ph = {k: 0.0 for k in ph}
        if prof is not None and step == prof_start:
            torch.cuda.synchronize()
            D.barrier()
            prof.start()
        t1 = time.perf_counter()
        with rf("data_next"):
            batch = next(it)
        t2 = time.perf_counter()
        with rf("h2d"):
            x = batch["image"].to(device, non_blocking=True).float()
        t3 = time.perf_counter()
        with rf("fwd"):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss, _, _ = model(x)
        t4 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with rf("bwd"):
            loss.backward()
        t5 = time.perf_counter()
        with rf("clip"):
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(o["grad_clip"]))
        t6 = time.perf_counter()
        with rf("opt"):
            opt.step()
            sched.step()
        t7 = time.perf_counter()
        if a.sync_each_step:
            torch.cuda.synchronize()
        if prof is not None and step == prof_start + a.prof_steps - 1:
            torch.cuda.synchronize()
            prof.stop()
            prof.export_chrome_trace(str(run_dir / f"trace_rank{rank}.json")) if rank in (0, 3, 7) else None
        w_loss += loss.detach()
        if step > a.warm:
            w_n += 1
            w_wait += t2 - t1
            for k, v in zip(ph, (t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6)):
                ph[k] += v
            if w_n % 20 == 0:
                torch.cuda.synchronize()
                now = time.perf_counter()
                m = D.all_reduce_mean(w_loss / 20, device)
                g = [torch.zeros(1, device=device) for _ in range(world)]
                wm = torch.tensor([w_wait / 20 * 1000], device=device)
                torch.distributed.all_gather(g, wm) if D.is_dist() else None
                allw = [float(x) for x in torch.cat(g).tolist()] if D.is_dist() else [float(wm)]
                if rank == 0:
                    losses.append(round(float(m), 6))
                    step_ms_log.append(round((now - t_win) / 20 * 1000, 1))
                    wait_log.append([round(x, 1) for x in allw])
                w_loss.zero_()
                w_wait = 0.0
                t_win = time.perf_counter()
    torch.cuda.synchronize()
    D.barrier()
    el = time.perf_counter() - t0
    n = a.steps
    cpu_ph = {k: round(v / n * 1000, 2) for k, v in ph.items()}
    allph = [None] * world
    if D.is_dist():
        torch.distributed.all_gather_object(allph, cpu_ph)
    else:
        allph = [cpu_ph]
    if D.is_main():
        res = {"run": a.run_name, "args": vars(a), "world": world, "bs": bs, "ncpu_rank0": ncpu,
               "step_ms": round(el / n * 1000, 2), "samples_per_s": round(n * bs * world / el, 1),
               "step_ms_windows": step_ms_log, "loss_windows": losses, "wait_ms_per_rank_windows": wait_log,
               "cpu_phase_ms_per_rank": allph, "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "host": os.uname().nodename, "torch": torch.__version__}
        (run_dir / "ab.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("run", "step_ms", "samples_per_s", "peak_mem_gb")}), flush=True)
        print("loss", losses[:3], "...", losses[-2:], flush=True)
        print("wait_per_rank(last)", wait_log[-1] if wait_log else None, flush=True)
        print("cpu_phase_ms rank0", allph[0], flush=True)
    D.barrier()
    it = None
    D.cleanup()
    os._exit(0)  # 不等 persistent workers 收尾


if __name__ == "__main__":
    main()
