"""torchrun / DDP 工具。單進程（無 torchrun 環境變數）時全部退化為 no-op。"""
from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def is_main() -> bool:
    return get_rank() == 0


def init_distributed(backend: str | None = None, timeout_min: int = 30) -> torch.device:
    """依 torchrun 的環境變數初始化；回傳本 rank 的 device。"""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and not is_dist():
        if backend is None:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(get_local_rank())
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=timeout_min))
    if torch.cuda.is_available():
        return torch.device("cuda", get_local_rank() if is_dist() else 0)
    return torch.device("cpu")


def cleanup() -> None:
    if is_dist():
        dist.destroy_process_group()


def barrier() -> None:
    if is_dist():
        dist.barrier()


def all_reduce_mean(x: torch.Tensor | float, device=None) -> torch.Tensor:
    """跨 rank 平均；單進程原樣回傳 tensor。"""
    t = x if torch.is_tensor(x) else torch.tensor(float(x), device=device or "cpu")
    t = t.detach().clone().float()
    if is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= get_world_size()
    return t


def broadcast_object(obj, src: int = 0):
    if not is_dist():
        return obj
    lst = [obj]
    dist.broadcast_object_list(lst, src=src)
    return lst[0]


def wrap_ddp(model: torch.nn.Module, device: torch.device, **kw):
    if is_dist():
        from torch.nn.parallel import DistributedDataParallel as DDP
        return DDP(model, device_ids=[device.index] if device.type == "cuda" else None, **kw)
    return model


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    m = model.module if hasattr(model, "module") else model
    return getattr(m, "_orig_mod", m)  # torch.compile 包裝
