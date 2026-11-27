#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm 重做 C：裂孔局部 3D CNN（純 5 mm 血統）。
輸入：work/crops_hu.npy / crops_lab.npy / crops_meta.csv（c_crop.py + c_merge.py；24×72×72，z = 原生 5 mm slab，in-plane 2 mm）
      work/master.csv（volume, split, fold, patient_id, age, y；y = labels_disease18.csv hiatal_hernia，報告衍生）
架構參考舊 hh_cnn.py（只取架構與超參數，舊權重／數字不使用）：4 通道（縱膈窗、肺窗、食道 mask、胃 mask），
4 個 conv block 24-48-96-160；pool 改為各向異性 (1,2,2)→(2,2,2)→(2,2,2)（z 5 mm、xy 2 mm）。
增強：整數平移（z ±1 slab、xy ±4 px）＋強度抖動。沒有任何 slab 厚度增強（厚度固定 5.0 mm）。
訓練只用 train 的其他 fold；dev = 各 fold 模型平均。test_locked／官方 valid 不在 master 內。
usage: python c_cnn.py --folds 0,1,2,3,4 --epochs 12 --seed 0 [--max-min 30]
"""
import argparse, os, sys, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--max-min", type=float, default=0)
ap.add_argument("--tag", default="")
a = ap.parse_args()
R = a.root; W = R + "/work"; OUT = f"{W}/cnn/s{a.seed}{a.tag}"; os.makedirs(OUT, exist_ok=True)
folds = [int(x) for x in a.folds.split(",")]
torch.backends.cudnn.benchmark = True
dev = torch.device("cuda")


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(y) & ~np.isnan(s)
    return roc_auc_score(y[ok], s[ok])


def matched_auc(y, p, age, tol=2.0):
    y = np.asarray(y, float); p = np.asarray(p, float); age = np.asarray(age, float)
    ok = ~np.isnan(y) & ~np.isnan(age) & ~np.isnan(p); y, p, age = y[ok], p[ok], age[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; num = den = 0.0
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]; near = np.abs(age[c][:, None] - age[neg][None]) <= tol
        d = p[c][:, None] - p[neg][None]
        num += ((d > 0) & near).sum() + .5 * ((d == 0) & near).sum(); den += near.sum()
    return num / den


Mst = pd.read_csv(f"{W}/master.csv")
meta = pd.read_csv(f"{W}/crops_meta.csv")
assert (meta.volume.values == Mst.volume.values).all()
assert set(Mst.split) <= {"train", "dev"}
print("loading crops", flush=True); t0 = time.time()
H = np.ascontiguousarray(np.load(f"{W}/crops_hu.npy", mmap_mode="r"))
L = np.ascontiguousarray(np.load(f"{W}/crops_lab.npy", mmap_mode="r"))
print(f"loaded {H.shape} {time.time() - t0:.0f}s", flush=True)
y = Mst.y.values.astype(np.float32); split = Mst.split.values; fold = Mst.fold.values; age = Mst.age.values
ok = meta.ok.values.astype(bool) & ~np.isnan(y)
dev_idx = np.where((split == "dev") & ok)[0]

# shared GPU: the free-GPU scavenger jobs (d117 free_runner) yield after their current case once a foreign pid appears;
# wait (max 15 min) until enough memory is free before allocating batches.
torch.zeros(1, device=dev)
for _ in range(90):
    fr, tot = torch.cuda.mem_get_info()
    if fr > 6e9 or tot - fr < 1e9:
        break
    print(f"waiting for GPU memory: free {fr / 1e9:.1f} GB", flush=True); time.sleep(10)


def batch(idx, aug=False):
    h = torch.from_numpy(H[idx]).to(dev, non_blocking=True).float()
    l = torch.from_numpy(L[idx]).to(dev, non_blocking=True)
    med = ((h.clamp(-160, 240) + 160) / 400 - .5) * 2
    lun = ((h.clamp(-1000, 200) + 1000) / 1200 - .5) * 2
    x = torch.stack([med, lun, (l == 1).float(), (l == 2).float()], 1)
    if aug:
        sz = int(np.random.randint(-1, 2)); sy, sx = (int(v) for v in np.random.randint(-4, 5, 2))
        x = torch.roll(x, shifts=(sz, sy, sx), dims=(2, 3, 4))
        n = len(idx)
        x[:, :2] = x[:, :2] * (1 + .05 * torch.randn(n, 1, 1, 1, 1, device=dev)) + .05 * torch.randn(n, 1, 1, 1, 1, device=dev)
    return x


def blk(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1, bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True),
                         nn.Conv3d(o, o, 3, padding=1, bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True))


POOLS = [(1, 2, 2), (2, 2, 2), (2, 2, 2)]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = nn.ModuleList([blk(4, 24), blk(24, 48), blk(48, 96), blk(96, 160)])
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(320, 1))

    def forward(self, x):
        for i, b in enumerate(self.b):
            x = b(x)
            if i < 3:
                x = Fn.max_pool3d(x, POOLS[i])
        return self.head(torch.cat([x.mean((2, 3, 4)), x.amax((2, 3, 4))], 1)).squeeze(1)


def predict(net, idx, bs=128):
    net.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), bs):
            out.append(torch.sigmoid(net(batch(idx[i:i + bs])).float()).cpu().numpy())
    return np.concatenate(out)


res = []
oof = np.full(len(Mst), np.nan); devp = {}
T0 = time.time()
for k in folds:
    tr_idx = np.where((split == "train") & (fold != k) & ok)[0]; va_idx = np.where((split == "train") & (fold == k) & ok)[0]
    torch.manual_seed(1000 * a.seed + k); np.random.seed(1000 * a.seed + k)
    net = Net().to(dev).to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    bs = a.bs; steps = a.epochs * (len(tr_idx) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=.15)
    t = time.time(); log = []
    for ep in range(a.epochs):
        net.train(); perm = np.random.permutation(tr_idx); tl = 0; nb = 0
        for i in range(0, len(perm) - bs + 1, bs):
            b = np.sort(perm[i:i + bs])
            x = batch(b, aug=True); yt = torch.from_numpy(y[b]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = Fn.binary_cross_entropy_with_logits(net(x).float(), yt)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            tl += loss.item(); nb += 1
        pv = predict(net, va_idx)
        r = dict(fold=k, ep=ep, loss=tl / nb, val_auroc=auroc(y[va_idx], pv), val_matched=matched_auc(y[va_idx], pv, age[va_idx]),
                 sec=time.time() - t)
        log.append(r); print(json.dumps(r), flush=True)
        if a.max_min and (time.time() - T0) / 60 > a.max_min:
            print(f"max-min {a.max_min} reached; stop after ep {ep}", flush=True); break
    torch.save(net.state_dict(), f"{OUT}/fold{k}.pt")
    pd.DataFrame(log).to_csv(f"{OUT}/log_fold{k}.csv", index=False)
    oof[va_idx] = pv
    devp[k] = predict(net, dev_idx)
    res.append(dict(fold=k, oof=auroc(y[va_idx], pv), oof_matched=matched_auc(y[va_idx], pv, age[va_idx]),
                    dev_this_fold=auroc(y[dev_idx], devp[k]), dev_this_fold_matched=matched_auc(y[dev_idx], devp[k], age[dev_idx]),
                    epochs_done=len(log), sec=time.time() - t))
    print(res[-1], flush=True)
    tag = "_".join(map(str, folds))
    sc = pd.DataFrame({"volume": Mst.volume, "oof": oof})
    sc["dev"] = np.nan
    if devp:
        sc.loc[dev_idx, "dev"] = np.mean(list(devp.values()), 0)
    sc.to_csv(f"{OUT}/scores_f{tag}.csv", index=False)
    pd.DataFrame(res).to_csv(f"{OUT}/res_f{tag}.csv", index=False)
    np.save(f"{OUT}/dev_perfold_f{tag}.npy", np.stack([devp[j] for j in sorted(devp)]))
print(pd.DataFrame(res).to_string())
print(f"total {time.time() - T0:.0f}s")
open(f"{OUT}/DONE_f{'_'.join(map(str, folds))}", "w").write("ok\n")
