"""Shape sweep: where do single large volumes stop fitting (10 GiB cap)?  Imports build/Net/run from bench_gpu.py.
usage: python bench_sweep.py --group ts|ctfm [--bench 0|1]"""
import sys, json, argparse
sys.argv, extra = sys.argv[:1], sys.argv[1:]
p = argparse.ArgumentParser(); p.add_argument("--group"); p.add_argument("--bench", type=int, default=1); p.add_argument("--vram-gb", type=float, default=10)
p.add_argument("--nw", type=int, default=1); p.add_argument("--tf", type=int, default=2); p.add_argument("--ck", type=int, default=1)
p.add_argument("--fp32", type=int, default=0)
q = p.parse_args(extra)
sys.argv = [sys.argv[0], "--group", q.group, "--only", "NONE", "--vram-gb", str(q.vram_gb), "--out", "logs/bench_sweep_dummy.jsonl"]
import bench_gpu as B, torch
torch.backends.cudnn.benchmark = bool(q.bench)
if q.fp32:
    import contextlib
    torch.autocast = lambda *a_, **k_: contextlib.nullcontext()
for shape in [(112, 112, 128), (128, 128, 160), (144, 128, 176), (160, 144, 192), (176, 144, 208), (192, 160, 224)]:
    st, ch = B.build(q.group)
    r = B.run(f"sweep_{q.group}_nw{q.nw}_tf{q.tf}_ck{q.ck}_bench{q.bench}_fp32{q.fp32}", shape, q.nw, q.tf, bool(q.ck), st, ch)
    r["mvox"] = round(shape[0] * shape[1] * shape[2] / 1e6, 2)
    print(json.dumps(r), flush=True)
    with open("logs/bench_sweep.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
