#!/usr/bin/env python3
"""肺浸潤 E_MIL 步驟 1（GPU）：凍結 encoder 把 bronchiectasis_mil5 的 5 mm 全肺 patch（每例 192 個 96×96×3 uint8，HU[-1024,200]，
12 mm 全肺格點、patch 位置只來自 5 mm TS 肺葉 mask）轉成 512 維 embedding。

encoder：
  imnet     ImageNet ResNet18（無 CT 權重），肺窗（原 patch）
  imnetggo  同上，GGO 窗：uint8 重映射到 HU[-800,-300]（v = (HU+1024)·255/1224 → 46.7..150.8 拉到 0..255）
  bx0..bx4  bronchiectasis_mil5 full_c2 fold<k>.pt 的 encoder（fold≠k 的 train 5 mm patch 訓練；巢狀：fold k 只用 bx<k>）
  bxfinal   full_c2 final.pt（只用於 dev／全 train 重擬合）
輸出 emb/<enc>.npy fp16 [N,192,512]、emb/index.csv、emb/pos.npz（lobe、dist_mm、z_frac、depth_frac）。
usage: [PART=spark|ct] lo_embed.py bench <n> | full     ENCS env 可覆寫 encoder 清單。"""
import os, sys, time, json, hashlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lo_common import *  # noqa
install_guard()
import pandas as pd
import torch, torch.nn as nn, torchvision

stage = sys.argv[1]
nb_bench = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ENCS = os.environ.get("ENCS", "imnet,imnetggo,bx0,bx1,bx2,bx3,bx4,bxfinal").split(",")
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
G0, G1 = (-800 + 1024) * 255 / 1224, (-300 + 1024) * 255 / 1224
T0 = time.time()
os.makedirs(LG, exist_ok=True)
LOGF = f"{LG}/embed_{stage}.log"


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True); open(LOGF, "a").write(s + "\n")


def enc_model(name):
    m = torchvision.models.resnet18(); m.fc = nn.Identity()
    if name.startswith("imnet"):
        h = hashlib.sha256(open(IMNET, "rb").read()).hexdigest(); assert h.startswith("f37072fd"), h
        sd = torch.load(IMNET, map_location="cpu")
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")})
    else:
        f = f"{BXW}/{'final' if name == 'bxfinal' else 'fold' + name[2]}.pt"
        sd = torch.load(f, map_location="cpu")
        m.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("enc.")})
    return m.to(dev).eval().half().to(memory_format=torch.channels_last)


L = pd.read_csv(LABELS, index_col="volume")
where = {}
PART = os.environ.get("PART", "")          # "" = all dirs; "spark" / "ct" = one patch dir -> emb/part_<PART>
for d in ([PATCH_DIRS[0]] if PART == "spark" else [PATCH_DIRS[1]] if PART == "ct" else PATCH_DIRS):
    if os.path.isdir(d + "/patches"):
        for f in os.listdir(d + "/patches"):
            if f.endswith(".npy") and ".tmp" not in f:
                where.setdefault(f[:-4], d)
vols = [v for v in L.index if v in where]
if stage == "bench":
    vols = vols[:nb_bench]; out_dir = W + "/bench_emb"
else:
    out_dir = EMB + (f"/part_{PART}" if PART else "")
os.makedirs(out_dir, exist_ok=True)
N = len(vols)
log(f"stage {stage}: {N} cases with 5 mm bx patches ({len(L) - len([v for v in L.index if v in where])} label rows without patches); encs {ENCS}")
pd.DataFrame({"volume": vols, "src": [where[v] for v in vols]}).to_csv(f"{out_dir}/index.csv", index=False)
mm = {e: np.lib.format.open_memmap(f"{out_dir}/{e}.npy", mode="w+", dtype=np.float16, shape=(N, 192, 512)) for e in ENCS}
models = {e: enc_model(e) for e in ENCS}
POS = {k: np.zeros((N, 192), np.float16) for k in ("dist_mm", "z_frac", "depth_frac")}
POS["lobe"] = np.zeros((N, 192), np.uint8)


def load(i):
    v = vols[i]; d = where[v]
    x = np.load(f"{d}/patches/{v}.npy")
    assert x.shape == (192, 3, 96, 96) and x.dtype == np.uint8, (v, x.shape)
    m = np.load(f"{d}/meta/{v}.npz")
    assert abs(float(m["zooms"][2]) - 5.0) < 1e-3, (v, m["zooms"])          # 5 mm slab spacing (bx_extract asserts too)
    assert str(m["src"]).startswith(v + "."), (v, m["src"])                  # vol5 file name (all5mm/vol5)
    return i, x, m["lobe"], m["dist_mm"], m["z_frac"], m["depth_frac"]


pool = ThreadPoolExecutor(8)
CH = 8
futs = [pool.submit(load, i) for i in range(min(N, 64))]
nxt = len(futs); done = 0
with torch.no_grad():
    while done < N:
        batch = []
        while len(batch) < CH and done + len(batch) < N:
            batch.append(futs.pop(0).result())
            if nxt < N:
                futs.append(pool.submit(load, nxt)); nxt += 1
        idx = [b[0] for b in batch]
        x = torch.from_numpy(np.stack([b[1] for b in batch])).to(dev, non_blocking=True).view(-1, 3, 96, 96).float()
        xl = ((x - MEAN) / STD).half().contiguous(memory_format=torch.channels_last)
        xg = None
        for e in ENCS:
            if e == "imnetggo":
                if xg is None:
                    xg = (((x - G0) * (255.0 / (G1 - G0))).clamp(0, 255) - MEAN) / STD
                    xg = xg.half().contiguous(memory_format=torch.channels_last)
                inp = xg
            else:
                inp = xl
            h = models[e](inp).view(len(batch), 192, 512).float().cpu().numpy().astype(np.float16)
            for j, i in enumerate(idx):
                mm[e][i] = h[j]
        for b in batch:
            POS["lobe"][b[0]] = b[2]; POS["dist_mm"][b[0]] = b[3]; POS["z_frac"][b[0]] = b[4]; POS["depth_frac"][b[0]] = b[5]
        done += len(batch)
        if done % 400 < CH or done == N:
            el = time.time() - T0
            log(f"{done}/{N} cases, {done / el:.2f} case/s, {done * 192 * len(ENCS) / el:.0f} img/s, ETA {(N - done) / (done / el) / 60:.1f} min")
for e in ENCS:
    mm[e].flush()
np.savez(f"{out_dir}/pos.npz", vols=np.array(vols), **POS)
open(f"{out_dir}/DONE", "w").write(json.dumps({"N": N, "sec": round(time.time() - T0), "encs": ENCS}))
log("DONE")
