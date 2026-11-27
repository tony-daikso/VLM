#!/usr/bin/env python3
"""E_MIL 步驟 1（GPU）：凍結 encoder 把 fib5 的 5 mm patch（每例 192 個 96×96×3 uint8，胸膜下 20 mm 帶）轉成 512 維 embedding。

encoder（一次讀檔、全部跑過）：
  imnet          torchvision ImageNet ResNet18（sha256 f37072fd，無任何 CT 權重）
  f0..f4         fib5/runs/full_c1_5mm/fold<k>.pt 的 ResNet18（只在 fold≠k 的 train 5 mm patch 上以纖維化標籤訓練）
  ffinal         fib5 final.pt（全 train；只用於 dev 預測／全 train 重擬合）
巢狀使用規則（emil_train.py）：fold k 的 head 一律用 f<k> embedding（fold k 本身對 encoder 是 out-of-sample），
dev 用 ffinal。輸出 emb/<enc>.f16 memmap [N,192,512]，emb/index.csv（列序），emb/pos.npz（每 patch 肺葉／距胸膜 mm／z_frac）。
stages: bench <n> | full。不讀任何薄切產物（guard）。"""
import os, sys, time, json, hashlib, subprocess
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emil_common import *  # noqa
install_guard()
import pandas as pd
import torch, torch.nn as nn, torchvision

stage = sys.argv[1]
nb_bench = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ENCS = ["imnet", "f0", "f1", "f2", "f3", "f4", "ffinal"]
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
T0 = time.time()
LOGF = f"{LG}/embed_{stage}.log"


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True); open(LOGF, "a").write(s + "\n")


def enc_model(name):
    m = torchvision.models.resnet18(); m.fc = nn.Identity()
    if name == "imnet":
        h = hashlib.sha256(open(IMNET, "rb").read()).hexdigest(); assert h.startswith("f37072fd"), h
        sd = torch.load(IMNET, map_location="cpu")
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")})
    else:
        f = f"{FIBRUN}/{'final' if name == 'ffinal' else 'fold' + name[1]}.pt"
        sd = torch.load(f, map_location="cpu")
        m.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("enc.")})
    return m.to(dev).eval().half().to(memory_format=torch.channels_last)


L = pd.read_csv(LABELS, index_col="volume")
have = set(f[:-4] for f in os.listdir(PATCH))
vols = [v for v in L.index if v in have]
if stage == "bench":
    vols = vols[:nb_bench]
    out_dir = W + "/bench_emb"
else:
    out_dir = EMB
os.makedirs(out_dir, exist_ok=True)
N = len(vols)
log(f"stage {stage}: {N} cases with fib5 patches ({len(L) - len([v for v in L.index if v in have])} label rows without patches)")
pd.DataFrame({"volume": vols}).to_csv(f"{out_dir}/index.csv", index=False)
mm = {e: np.lib.format.open_memmap(f"{out_dir}/{e}.npy", mode="w+", dtype=np.float16, shape=(N, 192, 512)) for e in ENCS}
models = {e: enc_model(e) for e in ENCS}
lobe = np.zeros((N, 192), np.uint8); dist = np.zeros((N, 192), np.float16); zf = np.zeros((N, 192), np.float16)


def load(i):
    v = vols[i]
    x = np.load(f"{PATCH}/{v}.npy")
    assert x.shape == (192, 3, 96, 96) and x.dtype == np.uint8, (v, x.shape)
    m = np.load(f"{META}/{v}.npz")
    src = json.loads(str(m["src"]))
    assert "/all5mm/vol5/" in src["vol5"] and ("/all5mm/features/masks/" in src["mask"] or "/nod5/masks5/" in src["mask"]), (v, src)  # 5 mm 血統逐例檢查（Spark 的 nod5/masks5 是 all5mm 5 mm mask 副本）
    return i, x, m["lobe"], m["dist_mm"], m["z_frac"]


pool = ThreadPoolExecutor(8)
CH = 4   # cases per GPU batch (768 patches)
futs = [pool.submit(load, i) for i in range(min(N, 64))]
nxt = len(futs)
done = 0
with torch.no_grad():
    while done < N:
        batch = []
        while len(batch) < CH and done + len(batch) < N:
            batch.append(futs.pop(0).result())
            if nxt < N:
                futs.append(pool.submit(load, nxt)); nxt += 1
        idx = [b[0] for b in batch]
        x = torch.from_numpy(np.stack([b[1] for b in batch])).to(dev, non_blocking=True).view(-1, 3, 96, 96).float()
        x = ((x - MEAN) / STD).half().contiguous(memory_format=torch.channels_last)
        for e in ENCS:
            h = models[e](x).view(len(batch), 192, 512).float().cpu().numpy().astype(np.float16)
            for j, i in enumerate(idx):
                mm[e][i] = h[j]
        for j, b in enumerate(batch):
            lobe[b[0]] = b[2]; dist[b[0]] = b[3]; zf[b[0]] = b[4]
        done += len(batch)
        if done % 1000 < CH or done == N:
            el = time.time() - T0
            log(f"{done}/{N} cases, {done / el:.2f} case/s, {done * 192 * len(ENCS) / el:.0f} img/s, ETA {(N - done) / (done / el) / 60:.1f} min")
for e in ENCS:
    mm[e].flush()
np.savez(f"{out_dir}/pos.npz", lobe=lobe, dist_mm=dist, z_frac=zf, vols=np.array(vols))
open(f"{out_dir}/DONE", "w").write(json.dumps({"N": N, "sec": round(time.time() - T0), "encs": ENCS}))
log("DONE")
