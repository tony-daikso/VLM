"""單進程 cProfile：量 CTCropDataset 每 crop 的 CPU 時間分解（num_workers=0，K=1/align=0 與正式訓練相同）。"""
import cProfile, pstats, sys, time, io, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch
import train_mae as T
cfg = T.load_config(sys.argv[1], ["data.num_workers=0", "data.K=1", "data.align=0"])
train_df, val_df, maps, info = T.load_pools(cfg)
ds, loader = T.make_train_loader(cfg, train_df, maps, None, 0, 8, epoch=0)
it = iter(ds)
for _ in range(10): next(it)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 150
pr = cProfile.Profile(); t0 = time.perf_counter(); pr.enable()
xs = []
for _ in range(N):
    xs.append(next(it))
pr.disable(); dt = time.perf_counter() - t0
print(f"{N} crops, {dt/N*1000:.1f} ms/crop (cProfile 開銷含在內)")
t0 = time.perf_counter()
for _ in range(N): next(it)
print(f"無 profiler：{(time.perf_counter()-t0)/N*1000:.1f} ms/crop")
t0 = time.perf_counter(); b = torch.stack([x["image"] for x in xs[:64]]); print(f"stack 64 crops {1000*(time.perf_counter()-t0):.1f} ms", b.shape, b.dtype)
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14); print(s.getvalue()[:3500])
