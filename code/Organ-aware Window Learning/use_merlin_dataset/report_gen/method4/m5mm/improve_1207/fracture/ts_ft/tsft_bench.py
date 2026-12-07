import sys, time, subprocess, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "/mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/ts_ft")
from tsft_common import *
bs = int(sys.argv[1]); mode = sys.argv[2]  # mode: full | last2 (freeze stages 0-2)
nw = int(sys.argv[3]); ck = int(sys.argv[4]) if len(sys.argv) > 4 else 0
dev = "cuda"
tr, va = get_split(0)
print("train", len(tr), tr.y_cs.sum(), "val(fold0)", len(va), va.y_cs.sum())
# loader throughput
ds = DS(tr.study_id[:400], tr.y_cs[:400], True)
dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=nw, shuffle=False, drop_last=True, persistent_workers=False)
m = TSCls().to(dev).to(memory_format=torch.channels_last_3d)
if mode == "last2":
    for n, p in m.encoder.named_parameters():
        if not any(f"stages.{i}." in n for i in (3, 4)): p.requires_grad = False
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], 1e-4)
if ck:
    for s in m.encoder.stages: pass
def step(x, y):
    with torch.autocast("cuda", torch.bfloat16):
        lo = m(x)
    loss = F.binary_cross_entropy_with_logits(lo.float(), y)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); return loss.item()
t0 = time.time(); tl = 0; n = 0; tg = 0; ug = []
torch.cuda.reset_peak_memory_stats()
for i, (x, y) in enumerate(dl):
    tl += time.time() - t0
    x, y = x.to(dev, non_blocking=True), y.to(dev)
    t1 = time.time(); l = step(x, y); torch.cuda.synchronize(); tg += time.time() - t1; n += 1
    if i == 2: tg = 0; n = 0; tl = 0; t00 = time.time()  # warmup
    if i % 10 == 0:
        u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        print(i, "loss", round(l, 3), "gpu", u, flush=True)
    t0 = time.time()
tot = time.time() - t00
print(f"RESULT bs={bs} mode={mode} nw={nw} steps={n} gpu_step={tg/n:.3f}s load_wait={tl/n:.3f}s wall/step={tot/n:.3f}s  img/s={n*bs/tot:.2f} peakmem={torch.cuda.max_memory_allocated()/1e9:.1f}GB")
