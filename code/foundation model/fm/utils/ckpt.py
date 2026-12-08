"""checkpoint 存取：model/optimizer/scheduler/scaler/step/RNG，原子寫入（tmp + fsync + rename），可續訓。"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

from fm.utils.dist import is_main, unwrap, get_rank


def get_rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])
        except Exception:  # GPU 數量改變
            pass


def atomic_save(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, step: int = 0,
                    extra: dict | None = None, only_main: bool = True) -> None:
    """預設只在 rank0 寫。RNG 為各 rank 自己的狀態；多 rank 續訓時只還原 rank0 的（足夠）。"""
    if only_main and not is_main():
        return
    state = {
        "model": unwrap(model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": int(step),
        "rng": get_rng_state(),
        "extra": extra or {},
    }
    atomic_save(state, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu",
                    restore_rng: bool = True, strict: bool = True) -> dict:
    st = torch.load(path, map_location=map_location, weights_only=False)
    unwrap(model).load_state_dict(st["model"], strict=strict)
    if optimizer is not None and st.get("optimizer") is not None:
        optimizer.load_state_dict(st["optimizer"])
    if scheduler is not None and st.get("scheduler") is not None:
        scheduler.load_state_dict(st["scheduler"])
    if scaler is not None and st.get("scaler") is not None:
        scaler.load_state_dict(st["scaler"])
    if restore_rng and st.get("rng") is not None:
        set_rng_state(st["rng"])
    return {"step": st["step"], "extra": st.get("extra", {})}


def latest_checkpoint(dir_: str | Path, pattern: str = "ckpt_*.pt") -> Path | None:
    files = sorted(Path(dir_).glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def prune_checkpoints(dir_: str | Path, keep: int = 3, pattern: str = "ckpt_step*.pt") -> None:
    if not is_main():
        return
    files = sorted(Path(dir_).glob(pattern), key=lambda p: p.stat().st_mtime)
    for p in files[:-keep] if keep > 0 else files:
        p.unlink(missing_ok=True)
