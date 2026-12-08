#!/usr/bin/env python
"""單 GPU benchmark：合成資料下 MAE 前向+反向+AdamW 的吞吐量、顯存、GPU 使用率。

用法（Slurm 內，1 張 GPU）：
  python scripts/bench_gpu.py --out-dir /mnt/shared/p01/Tony/foundation_model/_bench --docs-md docs/gpu_benchmark.md
子程序模式（內部使用）：--single '{"model":"vit_b","bs":8,"compile":0,"ckpt":0}'
每個設定獨立子程序，OOM 或 compile 失敗不會拖垮整體。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class GpuSampler(threading.Thread):
    """每 0.5 秒呼叫 nvidia-smi（Slurm cgroup 下只看得到分配到的那張）。"""

    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval, self.util, self.mem = interval, [], []
        self._stop_evt = threading.Event()

    def run(self):
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
        while not self._stop_evt.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
                u, m = [float(v) for v in out.split(",")]
                self.util.append(u)
                self.mem.append(m)
            except Exception:
                pass
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=3)

    def summary(self):
        import numpy as np
        if not self.util:
            return {}
        u = np.array(self.util)
        return {"util_mean": float(u.mean()), "util_p10": float(np.percentile(u, 10)),
                "util_p50": float(np.percentile(u, 50)), "util_p90": float(np.percentile(u, 90)),
                "util_n": len(u), "smi_mem_mib_max": float(max(self.mem))}


def run_single(spec: dict) -> dict:
    import torch
    from fm.models.vit3d import ViT3DConfig
    from fm.ssl.mae import MAE3D

    name, bs = spec["model"], int(spec["bs"])
    steps, warm = int(spec.get("steps", 20)), int(spec.get("warmup", 5))
    min_s = float(spec.get("min_s", 8))
    res = dict(spec, status="ok")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = ViT3DConfig(name=name, img_size=(128,) * 3, patch_size=tuple(spec.get("patch", (16, 16, 16))),
                      use_checkpoint=bool(spec.get("ckpt")))
    model = MAE3D(cfg, mask_ratio=0.75, decoder_dim=512, decoder_depth=4, decoder_heads=16,
                  decoder_checkpoint=bool(spec.get("ckpt"))).to(dev)
    res["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
    res["encoder_params_M"] = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05, fused=True)
    fwd = torch.compile(model) if spec.get("compile") else model

    if spec.get("real_loader"):
        from fm.data.ssl_dataset import make_loader  # type: ignore
        loader = iter(make_loader(batch_size=bs))
        get = lambda: next(loader).to(dev, non_blocking=True)
    else:
        x0 = (torch.rand(bs, 1, 128, 128, 128, device=dev) * 2 - 1)
        get = lambda: x0

    sampler = GpuSampler()
    try:
        torch.cuda.reset_peak_memory_stats()
        t_c0 = time.time()
        for i in range(warm):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _ = fwd(get())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        res["warmup_s"] = time.time() - t_c0
        sampler.start()
        times = []
        t_loop = time.time()
        i = 0
        while i < steps or (time.time() - t_loop) < min_s:  # 至少 min_s 秒，讓 nvidia-smi 取樣有足夠點數
            i += 1
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _ = fwd(get())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            times.append(time.time() - t0)
        sampler.stop()
        import numpy as np
        t = np.array(times)
        res.update(step_s_mean=float(t.mean()), step_s_p50=float(np.median(t)), step_s_p90=float(np.percentile(t, 90)),
                   samples_per_s=float(bs / t.mean()), peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30,
                   loss=float(loss), **sampler.summary())
    except torch.cuda.OutOfMemoryError:
        sampler.stop()
        res["status"] = "oom"
    except Exception as e:  # compile 失敗等
        sampler.stop()
        res.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
    res["gpu"] = torch.cuda.get_device_name(0)
    return res


def launch(spec: dict, timeout: int) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--single", json.dumps(spec)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        for line in reversed(p.stdout.strip().splitlines()):
            if line.startswith("RESULT "):
                return json.loads(line[7:])
        return dict(spec, status="error", error=(p.stderr or p.stdout)[-300:])
    except subprocess.TimeoutExpired:
        return dict(spec, status="timeout")


def fmt_row(r):
    if r["status"] != "ok":
        return f"| {r['model']} | {r['bs']} | {int(r.get('compile',0))} | {int(r.get('ckpt',0))} | {r['status'].upper()} | | | | |"
    return (f"| {r['model']} | {r['bs']} | {int(r.get('compile',0))} | {int(r.get('ckpt',0))} | "
            f"{r['samples_per_s']:.1f} | {r['step_s_mean']*1000:.0f} | {r['peak_mem_gib']:.1f} | "
            f"{r.get('util_mean',float('nan')):.0f} / {r.get('util_p10',float('nan')):.0f} / {r.get('util_p90',float('nan')):.0f} | "
            f"{r.get('warmup_s',0):.0f} |")


def write_md(results, path, meta):
    head = ["# GPU benchmark（合成資料，MAE 前向+反向+AdamW，bf16 autocast）", "",
            f"- GPU：{meta.get('gpu')}　torch：{meta.get('torch')}　輸入 [B,1,128,128,128]，patch 16³ → 512 token，遮罩 75%（encoder 128 token）",
            f"- 日期：{meta.get('date')}　job：{meta.get('job')}",
            "- 欄位：samples/s、step 時間（ms）、peak 顯存（GiB，torch allocated）、GPU util（nvidia-smi 平均 / p10 / p90 %）、warmup（含 compile）秒數",
            "- 合成資料無資料載入開銷，數字是真實資料載入時的**吞吐量上限**；真實管線需達到此值的 ≥70% 才算不被資料載入拖累。", "",
            "| 模型 | batch | compile | act-ckpt | samples/s | ms/step | peak GiB | util mean/p10/p90 | warmup s |",
            "|---|---|---|---|---|---|---|---|---|"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(head + [fmt_row(r) for r in results]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single")
    ap.add_argument("--models", default="vit_s,vit_b,vit_l")
    ap.add_argument("--batch-sizes", default="2,4,8,16,32,64")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out-dir", default=str(ROOT / "_bench_out"))
    ap.add_argument("--docs-md", default=None)
    ap.add_argument("--budget-min", type=float, default=34, help="超過後不再啟動新設定")
    ap.add_argument("--no-extra", action="store_true", help="只做基線 batch 掃描")
    ap.add_argument("--real-loader", action="store_true", help="預留：使用 fm.data.ssl_dataset.make_loader")
    a = ap.parse_args()

    if a.single:
        spec = json.loads(a.single)
        print("RESULT " + json.dumps(run_single(spec)))
        return

    if a.real_loader:
        try:
            import fm.data.ssl_dataset  # noqa: F401
        except Exception as e:
            print(f"[bench_gpu] --real-loader：fm.data.ssl_dataset 尚不存在或無法匯入（{e}）；請於資料層完成後再用。已退出。")
            return

    import torch
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    meta = dict(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", torch=torch.__version__,
                date=time.strftime("%Y-%m-%d %H:%M"), job=os.environ.get("SLURM_JOB_ID", "-"))
    t_start = time.time()
    results = []

    def save():
        (out / "bench_results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1))
        write_md(results, out / "gpu_benchmark.md", meta)
        if a.docs_md:
            write_md(results, a.docs_md, meta)

    def run(spec):
        if (time.time() - t_start) / 60 > a.budget_min:
            print("budget exceeded, skip", spec, flush=True)
            return None
        spec = dict(spec, steps=a.steps, real_loader=a.real_loader)
        r = launch(spec, timeout=600)
        results.append(r)
        print(fmt_row(r), flush=True)
        save()
        return r

    bss = [int(v) for v in a.batch_sizes.split(",")]
    best = {}
    for m in a.models.split(","):
        ok = []
        for bs in bss:
            r = run(dict(model=m, bs=bs, compile=0, ckpt=0))
            if r is None:
                break
            if r["status"] != "ok":
                break
            ok.append(r)
        if ok:
            best[m] = (max(ok, key=lambda r: r["samples_per_s"])["bs"], max(r["bs"] for r in ok), len(ok) < len(bss))
    if not a.no_extra:
        for m, (bbs, maxbs, hit_oom) in best.items():
            run(dict(model=m, bs=bbs, compile=1, ckpt=0))
            run(dict(model=m, bs=bbs, compile=0, ckpt=1))
            if m != "vit_s":
                run(dict(model=m, bs=bbs, compile=1, ckpt=1))
            if hit_oom:  # ckpt 能否把 OOM 的 batch 救回來
                run(dict(model=m, bs=min(2 * maxbs, 128), compile=0, ckpt=1))
    save()
    print(f"done in {(time.time()-t_start)/60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
