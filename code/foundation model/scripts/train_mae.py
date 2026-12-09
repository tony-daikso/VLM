#!/usr/bin/env python
"""M2：3D MAE 預訓練（DDP / torchrun，bf16，AdamW + warmup/cosine，可續訓）。

用法（單 GPU 煙霧測試；正式請用 slurm/train_mae.sbatch）：
  python scripts/train_mae.py --config configs/train/mae_vit_b.yaml --run-name smoke --synthetic --max-steps 200 \
      --set train.total_steps=200 train.warmup_steps=20
  torchrun --standalone --nproc_per_node=8 scripts/train_mae.py --config configs/train/mae_vit_b.yaml --resume auto
  python scripts/train_mae.py --config ... --dry-run-data 50      # 只跑 dataloader（不碰模型），量 crop/s 與資料集分佈

使用原則（成本 = GPU 數 × 小時，不要空轉）：
  1) 先 1 GPU 小規模跑 `--max-steps 300`，看日誌中的 gpu_util_1min、data_wait_frac、samples_per_s；
  2) GPU 使用率 >= 70%（且 data_wait_frac 低）才擴大到單節點 8 GPU；8 GPU 也穩定 >= 70% 才考慮多節點；
  3) 日誌若出現「資料載入瓶頸」警告 -> 先增加 num_workers / 檢查 I/O，不要加 GPU；
  4) 任何作業都要有 --time 上限；本腳本支援 --time-limit-min，到點會存檔後正常結束。

輸出：<out_root>/<run_name>/{ckpt_step*.pt, ckpt_ms*.pt, log.jsonl, config.yaml, run_info.json, encoder_final.pt}
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from fm.utils import dist as D
from fm.utils.ckpt import (atomic_save, latest_checkpoint, load_checkpoint, prune_checkpoints,
                           save_checkpoint)

DEFAULT_OUT_ROOT = "/mnt/shared/p01/Tony/foundation_model/_runs"
DEFAULT_INDEX = "/mnt/shared/p01/Tony/fm_index/ALL.parquet"
DEFAULT_CACHE = "/mnt/shared/p01/Tony/fm_cache"

DEFAULT_CFG = {
    "run_name": "mae_run",
    "model": {"name": "vit_b", "patch_size": [16, 16, 16], "pos_embed": "sincos", "drop_path": 0.0,
              "mask_ratio": 0.75, "decoder_dim": 512, "decoder_depth": 4, "decoder_heads": 16,
              "norm_pix_loss": False,
              # 覆寫 VIT_SPECS（測試用小模型）：dim/depth/heads
              "dim": None, "depth": None, "heads": None},
    "data": {"index": DEFAULT_INDEX, "cache_root": DEFAULT_CACHE, "crop": [128, 128, 128],
             "dataset_temperature": 0.5, "hu_window": [-1000, 1000], "num_workers": 16, "prefetch_factor": 4,
             "min_foreground_frac": 0.1, "flip": True,
             "K": 1, "align": 0, "fg_stride": 4,  # 每體積連續取 K 個 crop；align>0 起點對齊 chunk（改變分佈）；前景檢查子取樣
             "transfer_dtype": "float16",  # worker->主程序->GPU 的傳輸型別；float16 把 IPC／pin 流量減半，GPU 上轉 float32
             "seed": 0, "val_volumes": 500, "val_seed": 12345},
    "optim": {"base_lr": 1.5e-4, "lr_ref_batch": 256, "weight_decay": 0.05, "betas": [0.9, 0.95],
              "warmup_steps": 2000, "min_lr_ratio": 0.01, "grad_clip": 1.0},
    "train": {"batch_size_per_gpu": 64, "steps_per_epoch": 5000, "total_steps": 100000, "amp": "bf16",
              "log_every": 20, "val_every": 1000, "val_batch_size": 16, "save_every": 1000,
              "keep_last": 3, "milestone_every": 20000, "time_limit_min": None, "sync_every": 10,
              "out_root": DEFAULT_OUT_ROOT},
    "monitor": {"gpu_sample_s": 5, "util_window_s": 60, "util_warn_pct": 70, "util_warn_minutes": 5,
                "wait_warn_frac": 0.2},
}


# ------------------------------------------------------------------ 設定 ----
def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CFG)
    if path:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for ov in overrides or []:  # a.b.c=value（value 以 yaml 解析）
        k, v = ov.split("=", 1)
        cur = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(v)
    return cfg


def global_batch(cfg: dict, world: int) -> int:
    return int(cfg["train"]["batch_size_per_gpu"]) * world


def peak_lr(cfg: dict, world: int) -> float:
    o = cfg["optim"]
    return float(o["base_lr"]) * global_batch(cfg, world) / float(o["lr_ref_batch"])


def lr_at(step: int, cfg: dict, world: int) -> float:
    """第 step 步（0-based）使用的 lr：線性 warmup 後 cosine 衰減到 min_lr_ratio×peak。"""
    o, t = cfg["optim"], cfg["train"]
    pk, w, total = peak_lr(cfg, world), int(o["warmup_steps"]), int(t["total_steps"])
    if step < w:
        return pk * (step + 1) / max(1, w)
    prog = min(1.0, (step - w) / max(1, total - w))
    mn = pk * float(o["min_lr_ratio"])
    return mn + 0.5 * (pk - mn) * (1 + math.cos(math.pi * prog))


def build_model(cfg: dict):
    from fm.models.vit3d import ViT3DConfig
    from fm.ssl.mae import MAE3D
    m, crop = cfg["model"], tuple(cfg["data"]["crop"])
    enc = ViT3DConfig(name=m["name"], img_size=crop, patch_size=tuple(m["patch_size"]), pos_embed=m["pos_embed"],
                      drop_path=m["drop_path"], dim=m.get("dim"), depth=m.get("depth"), heads=m.get("heads"))
    return MAE3D(enc, mask_ratio=m["mask_ratio"], decoder_dim=m["decoder_dim"], decoder_depth=m["decoder_depth"],
                 decoder_heads=m["decoder_heads"], norm_pix_loss=m["norm_pix_loss"],
                 grad_loss_weight=float(m.get("grad_loss_weight", 0.0)), norm_pix_eps=float(m.get("norm_pix_eps", 1e-6)))


def param_groups(model, wd: float):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith("mask_token") else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


# ------------------------------------------------------------------ 日誌／監控 ----
class JsonlLog:
    def __init__(self, path: Path | None):
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, rec: dict, echo: bool = True):
        if not D.is_main():
            return
        rec = {"t": round(time.time(), 1), **rec}
        if self.path is not None:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if echo:
            print(json.dumps(rec, ensure_ascii=False), flush=True)


class GpuSampler(threading.Thread):
    """rank0 背景執行緒：每 interval 秒用 nvidia-smi 取樣可見 GPU（Slurm cgroup 下只有分配到的）的平均使用率。"""

    def __init__(self, interval: float = 5.0, window_s: float = 60.0):
        super().__init__(daemon=True)
        self.interval, self.window_s = interval, window_s
        self.buf: deque = deque()
        self._stop_evt = threading.Event()
        self.ok = shutil.which("nvidia-smi") is not None

    def run(self):
        if not self.ok:
            return
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
        while not self._stop_evt.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.split()
                vals = [float(v) for v in out]
                if vals:
                    self.buf.append((time.time(), sum(vals) / len(vals), min(vals)))
            except Exception:
                pass
            self._stop_evt.wait(self.interval)

    def recent(self):
        """回傳 (最近 window_s 秒平均使用率 或 None, 最近一次)。"""
        now = time.time()
        while self.buf and now - self.buf[0][0] > self.window_s:
            self.buf.popleft()
        if not self.buf:
            return None, None
        return sum(b[1] for b in list(self.buf)) / len(self.buf), self.buf[-1][1]

    def stop(self):
        self._stop_evt.set()


class LowUtilWatch:
    """GPU 使用率連續 minutes 分鐘 < thr 且資料等待比例 > wait_thr -> 警告（一次警告後重新計時）。"""

    def __init__(self, thr=70.0, minutes=5.0, wait_thr=0.2):
        self.thr, self.sec, self.wait_thr = thr, minutes * 60, wait_thr
        self.since = None

    def update(self, util, wait_frac, now=None) -> bool:
        now = time.time() if now is None else now
        if util is not None and util < self.thr and wait_frac > self.wait_thr:
            if self.since is None:
                self.since = now
            elif now - self.since >= self.sec:
                self.since = now
                return True
        else:
            self.since = None
        return False


# ------------------------------------------------------------------ 資料 ----
def read_done_union(cache_root: str, dataset: str) -> dict:
    """合併 <cache_root>/<dataset>/_done*.tsv（含建構中的分片 _done.s*.tsv）-> {uid: 路徑}；
    另外掃描目錄中已存在的 .fmc（寫入為 tmp+rename 原子操作，存在即完整），補上沒進 _done 的記錄由呼叫端以 cache_path 比對。"""
    out: dict = {}
    d = os.path.join(cache_root, dataset)
    for p in sorted(glob.glob(os.path.join(d, "_done*.tsv"))):
        try:
            with open(p, newline="") as f:
                rows = list(csv.reader(f, delimiter="\t"))
        except OSError:
            continue
        if not rows:
            continue
        hdr = rows[0]
        iu, ip = (hdr.index("uid"), hdr.index("path")) if "uid" in hdr and "path" in hdr else (0, 1)
        for r in rows[1:] if "uid" in hdr else rows:
            if len(r) > max(iu, ip) and r[ip].endswith(".fmc"):  # 正在寫的最後一行可能被截斷
                out[r[iu]] = r[ip] if os.path.isabs(r[ip]) else os.path.join(d, r[ip])
    return out


def build_done_maps(df, cache_root: str) -> dict:
    """對 df 內每個資料集，回傳 {dataset: {uid: path}}：_done*.tsv 優先，其餘以 cache_path 存在與否補（目錄掃描一次）。"""
    from fm.data.cache import cache_path
    maps: dict = {}
    for ds, sub in df.groupby("dataset", sort=True):
        done = read_done_union(cache_root, ds)
        from fm.data.cache import ALIAS_OWNER
        owner_dir = os.path.join(cache_root, ALIAS_OWNER.get(ds, ds))
        try:
            present = set(os.listdir(owner_dir))
        except OSError:
            present = set()
        m = {}
        for uid, cid in zip(sub["uid"], sub["case_id"].astype(str)):
            if uid in done:
                m[uid] = done[uid]
            else:
                p = cache_path(cache_root, ds, cid)
                if os.path.basename(p) in present:
                    m[uid] = p
        maps[ds] = m
    return maps


def load_pools(cfg: dict):
    """回傳 (train_df, val_df, done_maps, info)。train = select_pool(ssl, include_val=False)；
    val = select_pool(include_val=True) 扣掉 train；兩者都只保留快取已存在者。

    val 洩漏防護：select_pool(include_val=False) 已明確以 `dup_of_heldout` 排除「指紋群組內有成員屬於 val／test／test_locked」
    的 train 記錄（見 fm/data/pool.py），不再依賴 build_done_maps 只用 both 建表的偶然行為。
    info 區分：train_missing（真缺快取）、train_excluded_dup_of_heldout（因 dup_of_heldout 排除，不在 train_pool 內）、
    train_not_in_both（train 不在 val 含入池 both 內者，理論上應為 0，非 0 代表 select_pool 兩次呼叫不一致）。"""
    from fm.data.pool import select_pool
    from fm.data.schema import read_table
    df = read_table(cfg["data"]["index"])
    train, st_tr = select_pool(df, task="ssl", include_val=False)
    both, st_all = select_pool(df, task="ssl", include_val=True)
    val = both[~both["uid"].isin(set(train["uid"]))].reset_index(drop=True)
    maps = build_done_maps(both, cfg["data"]["cache_root"])
    have = {u for m in maps.values() for u in m}
    n_tr0, n_va0 = len(train), len(val)
    n_not_in_both = int((~train["uid"].isin(set(both["uid"]))).sum())
    keep = ["uid", "dataset", "case_id", "intensity_kind"]  # 瘦身，方便 broadcast
    train = train[train["uid"].isin(have)][keep].reset_index(drop=True)
    val = val[val["uid"].isin(have)][keep].reset_index(drop=True)
    info = {"train_pool": n_tr0, "train_cached": len(train), "train_missing": n_tr0 - len(train),
            "train_excluded_dup_of_heldout": int(st_tr["excluded_by_reason"].get("dup_of_heldout", 0)),
            "train_not_in_both": n_not_in_both,
            "val_pool": n_va0, "val_cached": len(val), "val_missing": n_va0 - len(val),
            "train_by_dataset": {k: int(v) for k, v in train["dataset"].value_counts().items()},
            "val_by_dataset": {k: int(v) for k, v in val["dataset"].value_counts().items()}}
    return train, val, maps, info


def make_train_loader(cfg: dict, train_df, maps, epoch_len_per_rank: int | None, rank: int, world: int, epoch: int = 0):
    """epoch_len_per_rank=None：無限串流＋persistent workers，DataLoader 整個訓練只建一次（正式訓練用）。
    種子 = (seed, epoch, rank, worker)；persistent workers 下 set_epoch 傳不到 worker，所以 epoch 在**建構時**指定
    （續訓時傳 start_step // steps_per_epoch，使續訓不重播先前的取樣序列）。
    epoch_len_per_rank=整數：有限長度、非 persistent（--dry-run-data 等診斷用；每個 (rank×worker) 樣本數相同）。"""
    from fm.data.ssl_dataset import CTCropDataset, make_loader
    d, t = cfg["data"], cfg["train"]
    nw = int(d["num_workers"])
    bs = int(t["batch_size_per_gpu"])
    if epoch_len_per_rank is None:
        length, persistent = None, nw > 0
    else:
        per_stream = math.ceil(epoch_len_per_rank / max(1, nw))
        length, persistent = per_stream * max(1, nw) * world, False
    ds = CTCropDataset(train_df, d["cache_root"], crop=tuple(d["crop"]), length=length,
                       dataset_temperature=d["dataset_temperature"], seed=int(d["seed"]),
                       hu_window=tuple(d["hu_window"]), flip=d["flip"], min_foreground_frac=d["min_foreground_frac"],
                       rank=rank, world_size=world, done_paths=maps,
                       K=int(d.get("K", 1)), align=int(d.get("align", 0)), fg_stride=int(d.get("fg_stride", 4)),
                       out_dtype=getattr(torch, d["transfer_dtype"]))
    ds.set_epoch(epoch)
    loader = make_loader(ds, batch_size=bs, num_workers=nw, prefetch_factor=int(d["prefetch_factor"]),
                         pin_memory=torch.cuda.is_available(), persistent_workers=persistent, drop_last=True,
                         in_order=False)
    return ds, loader


def build_val_set(cfg: dict, val_df, maps, rank: int, world: int, device):
    """固定驗證集：最多 val_volumes 個 val 體積（依資料集分層、固定種子挑），每體積用固定種子取固定 crop。
    各 rank 只載入自己的切片（i % world == rank）。回傳 (tensor [n,1,D,H,W] float16 或 None, 總體積數)。"""
    from fm.data.ssl_dataset import CTCropDataset
    d = cfg["data"]
    n_max = int(d["val_volumes"])
    if n_max <= 0 or len(val_df) == 0:
        return None, 0
    ds = CTCropDataset(val_df, d["cache_root"], crop=tuple(d["crop"]), hu_window=tuple(d["hu_window"]),
                       flip=False, min_foreground_frac=d["min_foreground_frac"], rank=0, world_size=1,
                       done_paths=maps)
    rs = np.random.default_rng(int(d["val_seed"]))
    per_ds = max(1, math.ceil(n_max / max(1, len(ds.datasets))))
    chosen = []
    for items in ds.items:
        idx = rs.permutation(len(items))[:per_ds]
        chosen += [items[i] for i in sorted(idx)]
    chosen = sorted(chosen, key=lambda it: it[0])
    if len(chosen) > n_max:
        chosen = [chosen[i] for i in sorted(rs.permutation(len(chosen))[:n_max])]
    mine, n_total = [], len(chosen)
    for i, (uid, path, _ds) in enumerate(chosen):
        if i % world != rank:
            continue
        try:
            vol = ds.factory(path)
            rng = np.random.default_rng(np.random.SeedSequence([int(d["val_seed"]), i]))
            arr = ds._sample_crop(vol, rng)
            x = ds._normalize(arr, (getattr(vol, "meta", None) or {}).get("intensity_kind") == "windowed_uint8")
            mine.append(torch.from_numpy(np.ascontiguousarray(x))[None].half())
        except Exception as e:  # noqa: BLE001
            print(f"[val] skip {uid}: {type(e).__name__}", flush=True)
    if not mine:
        return None, n_total
    return torch.stack(mine), n_total


class SyntheticLoader:
    """合成資料（驗證訓練流程）：低頻隨機場，在 CPU 產生，形狀 [B,1,*crop]，值域 [-1,1]。"""

    def __init__(self, bs, crop, seed, steps, dtype=torch.float16, device="cpu"):
        self.bs, self.crop, self.seed, self.steps, self.dtype = bs, tuple(crop), seed, steps, dtype
        self.device = torch.device(device)  # 在 GPU 上產生，避免 CPU 插值成為瓶頸（合成模式只驗證訓練流程）
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        g = torch.Generator(device=self.device).manual_seed(self.seed * 1000003 + self.epoch)
        for _ in range(self.steps):
            lo = torch.randn(self.bs, 1, 4, 4, 4, generator=g, device=self.device)
            x = torch.nn.functional.interpolate(lo, size=self.crop, mode="trilinear", align_corners=False)
            yield {"image": x.clamp(-1, 1).to(self.dtype), "dataset": ["synthetic"] * self.bs}


# ------------------------------------------------------------------ 驗證 ----
@torch.no_grad()
def run_val(model, val_x, bs: int, device, amp: bool, seed: int = 4321):
    """固定遮罩種子的重建損失；各 rank 算自己的切片後 all-reduce。回傳 val loss 或 None。"""
    if val_x is None:
        return None
    model.eval()
    tot = torch.zeros(2, device=device)
    for i in range(0, len(val_x), bs):
        x = val_x[i:i + bs].to(device).float()
        g = torch.Generator(device=device).manual_seed(seed + i)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            loss, _, _ = model(x, generator=g)
        tot += torch.stack([loss.float() * len(x), torch.tensor(float(len(x)), device=device)])
    model.train()
    if D.is_dist():
        torch.distributed.all_reduce(tot)
    return float(tot[0] / tot[1].clamp(min=1))


# ------------------------------------------------------------------ 主訓練 ----
def git_commit() -> str | None:
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


def save_encoder(path: Path, model, cfg: dict, step: int):
    enc = D.unwrap(model).encoder
    atomic_save({"encoder": enc.state_dict(), "encoder_cfg": asdict(enc.cfg), "step": int(step),
                 "pretrain_cfg": cfg}, path)


class StopFlag:
    def __init__(self):
        self.flag = False
        for s in (signal.SIGTERM, signal.SIGUSR1):
            try:
                signal.signal(s, self._h)
            except (ValueError, OSError):
                pass

    def _h(self, *a):
        self.flag = True


def train(cfg: dict, args) -> dict:
    t_start = time.time()
    device = D.init_distributed()
    rank, world = D.get_rank(), D.get_world_size()
    synthetic = bool(args.synthetic)
    t, o = cfg["train"], cfg["optim"]
    run_dir = Path(args.out_root or t["out_root"]) / cfg["run_name"]
    amp = (t["amp"] == "bf16") and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    log = JsonlLog(run_dir / "log.jsonl" if D.is_main() else None)
    if D.is_main():
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        (run_dir / "run_info.json").write_text(json.dumps({
            "git_commit": git_commit(), "world_size": world, "global_batch": global_batch(cfg, world),
            "peak_lr": peak_lr(cfg, world), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "host": os.uname().nodename, "torch": torch.__version__, "argv": sys.argv}, indent=1))
    D.barrier()

    # ---- 資料 ----
    bs = int(t["batch_size_per_gpu"])
    spe = int(t["steps_per_epoch"])
    train_df = val_x = maps = None
    if not synthetic:
        if D.is_main():
            train_df, val_df, maps, info = load_pools(cfg)
            log.write({"event": "pool", **info})
            if info["train_cached"] == 0:
                raise RuntimeError("快取內沒有任何可用的訓練體積")
            payload = (train_df, val_df, maps)
        else:
            payload = None
        train_df, val_df, maps = D.broadcast_object(payload)  # 所有 rank 看到同一份（快取仍在增長時也一致）
        val_x, n_val_total = build_val_set(cfg, val_df, maps, rank, world, device)
        log.write({"event": "val_set", "volumes_total": n_val_total, "rank0_loaded": 0 if val_x is None else len(val_x)})
    else:
        n = int(cfg["data"]["val_volumes"])
        g = torch.Generator().manual_seed(777 + rank)
        v = torch.nn.functional.interpolate(torch.randn(8, 1, 4, 4, 4, generator=g),
                                            size=tuple(cfg["data"]["crop"]), mode="trilinear", align_corners=False)
        val_x = v.clamp(-1, 1).half() if n > 0 else None

    # ---- 模型／優化器 ----
    torch.manual_seed(int(cfg["data"]["seed"]))  # 所有 rank 相同初始權重（DDP 也會 broadcast）
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(param_groups(model, float(o["weight_decay"])), lr=peak_lr(cfg, world),
                            betas=tuple(o["betas"]), fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, cfg, world) / peak_lr(cfg, world))
    start_step, start_epoch_step = 0, 0
    resume = args.resume
    ck_path = None
    if resume == "auto":
        ck_path = latest_checkpoint(run_dir, "ckpt_*.pt")
    elif resume and resume != "none":
        ck_path = Path(resume)
    if ck_path is not None:
        st = load_checkpoint(ck_path, model, opt, sched, map_location="cpu", restore_rng=True)
        start_step = int(st["step"])
        log.write({"event": "resume", "from": str(ck_path), "step": start_step})
    # 各 rank 的 RNG 不同（遮罩、合成資料），在載入後依 rank 重新偏移
    torch.manual_seed(int(cfg["data"]["seed"]) * 100003 + rank * 7919 + start_step)
    model = D.wrap_ddp(model, device, find_unused_parameters=False, broadcast_buffers=False)
    model.train()

    total = int(t["total_steps"])
    end_step = min(total, args.max_steps) if args.max_steps else total
    sampler = GpuSampler(cfg["monitor"]["gpu_sample_s"], cfg["monitor"]["util_window_s"])
    watch = LowUtilWatch(cfg["monitor"]["util_warn_pct"], cfg["monitor"]["util_warn_minutes"],
                         cfg["monitor"]["wait_warn_frac"])
    if D.is_main():
        sampler.start()
        log.write({"event": "start", "params_M": round(n_params / 1e6, 1), "world": world, "global_batch": global_batch(cfg, world),
                   "peak_lr": peak_lr(cfg, world), "start_step": start_step, "end_step": end_step,
                   "workers_per_rank": cfg["data"]["num_workers"], "synthetic": synthetic, "amp": amp,
                   "device": str(device)})
    stopper = StopFlag()
    limit_s = (float(args.time_limit_min or t["time_limit_min"]) * 60) if (args.time_limit_min or t["time_limit_min"]) else None
    sync_every = max(1, int(t["sync_every"]))
    step = start_step
    stop_reason = None

    def ckpt_path(kind, s):
        return run_dir / f"ckpt_{kind}{s:08d}.pt"

    def save(s, epoch):
        save_checkpoint(ckpt_path("step", s), model, opt, sched, step=s, extra={"epoch": epoch, "cfg": cfg})
        if D.is_main():
            ms = int(t["milestone_every"])
            if ms and s % ms == 0:
                try:
                    if ckpt_path("ms", s).exists():
                        ckpt_path("ms", s).unlink()
                    os.link(ckpt_path("step", s), ckpt_path("ms", s))
                except OSError:
                    shutil.copy2(ckpt_path("step", s), ckpt_path("ms", s))
            prune_checkpoints(run_dir, keep=int(t["keep_last"]), pattern="ckpt_step*.pt")

    # 視窗統計
    w_loss = torch.zeros((), device=device)
    w_gn = torch.zeros((), device=device)
    w_n, w_wait, w_t0 = 0, 0.0, time.time()
    last_val = None
    epoch = start_step // spe
    done = False
    # 真實資料：無限串流＋persistent workers，DataLoader 只建一次（不再每個 epoch 重建，省掉 worker 啟動的 ~18 s/次）；
    # 種子以 start_step // spe 當起始 epoch 在建構時決定（續訓不重播）。合成資料仍每個 epoch 建一個（很便宜）。
    real_ds = real_loader = real_it = None
    if not synthetic:
        real_ds, real_loader = make_train_loader(cfg, train_df, maps, None, rank, world, epoch=epoch)
        real_it = iter(real_loader)
    while step < end_step and not done:
        ep_steps = min(spe - step % spe, end_step - step)
        if synthetic:
            loader = SyntheticLoader(bs, cfg["data"]["crop"], int(cfg["data"]["seed"]) + rank, ep_steps,
                                     getattr(torch, cfg["data"]["transfer_dtype"]), device)
            loader.set_epoch(epoch)
            it = iter(loader)
        else:
            it = real_it
        batch = None
        exhausted = False
        for _ in range(ep_steps):
            tw = time.perf_counter()
            if not exhausted:
                try:
                    batch = next(it)
                except StopIteration:  # 理論上不會發生；留待下一次同步時全體結束本 epoch，期間重用前一批
                    exhausted = True
                    if batch is None:
                        raise
            w_wait += time.perf_counter() - tw  # data_wait 只計 dataloader 取批，不含 .to(device)（H2D 排在 GPU 佇列後面，會誤報）
            x = batch["image"].to(device, non_blocking=True).float()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss, _, _ = model(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(o["grad_clip"]))
            opt.step()
            sched.step()
            step += 1
            if step == start_step + 1:  # 第一步含 worker 啟動／cudnn 暖機，不計入吞吐統計
                if device.type == "cuda":
                    torch.cuda.synchronize()
                w_n, w_wait, w_t0 = 0, 0.0, time.time()
                continue
            w_loss += loss.detach()
            w_gn += gn.detach()
            w_n += 1

            if step % sync_every == 0 or step == end_step:
                flags = torch.tensor([float(exhausted), float(stopper.flag or (
                    limit_s is not None and rank == 0 and time.time() - t_start > limit_s))], device=device)
                if D.is_dist():
                    torch.distributed.all_reduce(flags)
                if flags[1] > 0:
                    stop_reason = "time_limit_or_signal"
                if flags[0] > 0 or flags[1] > 0:
                    done = stop_reason is not None
                    break

            if step % int(t["log_every"]) == 0 or step == end_step:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - w_t0
                m = D.all_reduce_mean(torch.stack([w_loss / w_n, w_gn / w_n]), device)
                rec = {"step": step, "epoch": epoch, "loss": round(float(m[0]), 5), "grad_norm": round(float(m[1]), 3),
                       "lr": opt.param_groups[0]["lr"], "samples_per_s": round(w_n * bs * world / dt, 1),
                       "step_ms": round(dt / w_n * 1000, 1), "data_wait_frac": round(w_wait / dt, 3)}
                # 每個 rank 的 data_wait（秒／步，只計 next(loader)）：彙整 min／mean／max 並各寫 log_rank{r}.jsonl
                wait_ms = w_wait / w_n * 1000
                allw = [wait_ms]
                if D.is_dist():
                    g = [torch.zeros(1, device=device) for _ in range(world)]
                    torch.distributed.all_gather(g, torch.tensor([wait_ms], device=device))
                    allw = [float(x) for x in torch.cat(g).tolist()]
                rec.update({"wait_ms_min": round(min(allw), 1), "wait_ms_mean": round(sum(allw) / len(allw), 1),
                            "wait_ms_max": round(max(allw), 1), "wait_ms_argmax": int(np.argmax(allw))})
                try:
                    with open(run_dir / f"log_rank{rank}.jsonl", "a") as f:
                        f.write(json.dumps({"t": round(time.time(), 1), "rank": rank, "step": step,
                                            "step_ms": round(dt / w_n * 1000, 1), "wait_ms": round(wait_ms, 1)}) + "\n")
                except OSError:
                    pass
                if D.is_main():
                    if device.type == "cuda":
                        rec["gpu_mem_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                        rec["gpu_mem_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                    u1, ul = sampler.recent()
                    rec["gpu_util_1min"] = None if u1 is None else round(u1, 1)
                    rec["gpu_util_last"] = ul
                    log.write(rec)
                    if watch.update(u1, rec["data_wait_frac"]):
                        print(f"[警告] 資料載入瓶頸：GPU 使用率連續 {cfg['monitor']['util_warn_minutes']} 分鐘 < "
                              f"{cfg['monitor']['util_warn_pct']}%（目前 1 分鐘平均 {u1:.0f}%），資料等待比例 "
                              f"{rec['data_wait_frac']:.2f}。請增加 num_workers 或檢查 I/O，不要增加 GPU。", flush=True)
                w_loss.zero_(); w_gn.zero_()
                w_n, w_wait, w_t0 = 0, 0.0, time.time()

            if step % int(t["val_every"]) == 0 and step < end_step:
                last_val = run_val(D.unwrap(model), val_x, int(t["val_batch_size"]), device, amp)
                log.write({"event": "val", "step": step, "val_loss": last_val})
                w_t0 = time.time(); w_wait = 0.0; w_n = 0; w_loss.zero_(); w_gn.zero_()
            if step % int(t["save_every"]) == 0 and step < end_step:
                save(step, epoch)
        it = None
        epoch += 1
    real_it = real_loader = real_ds = None  # 關閉 persistent workers

    last_val = run_val(D.unwrap(model), val_x, int(t["val_batch_size"]), device, amp)
    log.write({"event": "val", "step": step, "val_loss": last_val, "final": True})
    save(step, epoch)
    if D.is_main():
        name = "encoder_final.pt" if stop_reason is None else "encoder_latest.pt"
        save_encoder(run_dir / name, model, cfg, step)
        log.write({"event": "end", "step": step, "stop_reason": stop_reason, "elapsed_min": round((time.time() - t_start) / 60, 2),
                   "final_val_loss": last_val})
        sampler.stop()
    D.barrier()
    return {"step": step, "run_dir": str(run_dir), "val_loss": last_val, "stop_reason": stop_reason}


# ------------------------------------------------------------------ 資料診斷 ----
def dry_run_data(cfg: dict, args) -> dict:
    device = D.init_distributed()
    rank, world = D.get_rank(), D.get_world_size()
    run_dir = Path(args.out_root or cfg["train"]["out_root"]) / cfg["run_name"]
    bs = int(cfg["train"]["batch_size_per_gpu"])
    n = int(args.dry_run_data)
    if D.is_main():
        run_dir.mkdir(parents=True, exist_ok=True)
        train_df, val_df, maps, info = load_pools(cfg)
        payload = (train_df, maps)
        print(json.dumps({"event": "pool", **info}, ensure_ascii=False), flush=True)
    else:
        payload = None
    train_df, maps = D.broadcast_object(payload)
    ds, loader = make_train_loader(cfg, train_df, maps, max(n + 5, 10) * bs, rank, world)
    probs = ds.dataset_probs()
    it = iter(loader)
    for _ in range(2):  # warmup（worker 啟動）
        next(it)
    waits, cnt = [], Counter()
    t0 = time.perf_counter()
    got = 0
    for _ in range(n):
        tw = time.perf_counter()
        try:
            b = next(it)
        except StopIteration:
            break
        waits.append(time.perf_counter() - tw)
        got += b["image"].shape[0]
        cnt.update(b["dataset"])
    dt = time.perf_counter() - t0
    res = {"rank": rank, "batches": len(waits), "crops": got, "seconds": round(dt, 2), "crops_per_s": round(got / dt, 1),
           "mean_wait_ms": round(1000 * float(np.mean(waits)), 1) if waits else None,
           "p95_wait_ms": round(1000 * float(np.percentile(waits, 95)), 1) if waits else None,
           "workers": cfg["data"]["num_workers"], "bs": bs, "transfer_dtype": cfg["data"]["transfer_dtype"],
           "runtime_skipped": int(ds.runtime_skipped.value), "n_missing_ds": ds.n_missing}
    tot = D.all_reduce_mean(torch.tensor(res["crops_per_s"]), device) * world
    if D.is_main():
        res["total_crops_per_s_all_ranks"] = round(float(tot), 1)
        res["empirical_dataset_share"] = {k: round(v / max(1, got), 3) for k, v in cnt.most_common()}
        res["target_dataset_share"] = {k: round(v, 3) for k, v in sorted(probs.items(), key=lambda kv: -kv[1])}
        print(json.dumps({"event": "dry_run_data", **res}, ensure_ascii=False), flush=True)
        (run_dir / "dry_run_data.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    D.barrier()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="3D MAE 預訓練")
    ap.add_argument("--config", default=str(ROOT / "configs/train/mae_vit_b.yaml"))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--resume", default="auto", help="auto（最新 ckpt，沒有就從頭）| none | ckpt 路徑")
    ap.add_argument("--max-steps", type=int, default=0, help="只跑到這一步（煙霧測試；lr 排程仍依 total_steps）")
    ap.add_argument("--synthetic", action="store_true", help="合成資料（驗證訓練流程，不讀索引／快取）")
    ap.add_argument("--dry-run-data", type=int, default=0, metavar="N", help="只跑 dataloader N 批，量吞吐與分佈")
    ap.add_argument("--time-limit-min", type=float, default=None, help="牆鐘上限（分），到點存檔後正常結束")
    ap.add_argument("--set", nargs="+", action="extend", default=[], metavar="K=V", help="覆寫設定，例如 train.batch_size_per_gpu=32")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.run_name:
        cfg["run_name"] = args.run_name
    try:
        if args.dry_run_data:
            return dry_run_data(cfg, args)
        return train(cfg, args)
    finally:
        D.cleanup()


if __name__ == "__main__":
    main()
