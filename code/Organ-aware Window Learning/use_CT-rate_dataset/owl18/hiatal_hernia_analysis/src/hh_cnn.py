"""Local hiatus-crop 3D CNN pilot (image only, report-derived v6 labels, train folds only; dev = mean of fold models).
Input: work/crops_hu.npy / crops_lab.npy (40x48x48 @ 3 mm around the distal TS oesophagus) -> 4 channels
(mediastinal window, lung/air window, oesophagus mask, stomach mask).  Saves weights work/cnn/fold<k>.pt and scores.
usage: python hh_cnn.py <folds e.g. 0 or 0,1,2,3,4> <epochs>"""
import sys, time, os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *

torch.backends.cudnn.benchmark = True
folds = [int(x) for x in sys.argv[1].split(",")]; EP = int(sys.argv[2])
OUT = FA + "/work/cnn/"; os.makedirs(OUT, exist_ok=True)
Mst = pd.read_pickle(FA + "/work/master.pkl")
ids = pd.read_csv(FA + "/work/crops_ids.csv")
assert (ids.volume.values == Mst.index.values).all()
H = np.load(FA + "/work/crops_hu.npy", mmap_mode="r"); L = np.load(FA + "/work/crops_lab.npy", mmap_mode="r")
print("loading crops to RAM", flush=True); t0 = time.time()
H = np.ascontiguousarray(H); L = np.ascontiguousarray(L)
print(f"loaded {time.time() - t0:.0f}s", flush=True)
y = Mst.y.values.astype(np.float32); split = Mst.split.values; fold = Mst.fold.values
ok = ids.ok.values & ~np.isnan(y)
dev_idx = np.where((split == "dev") & ok)[0]
dev = torch.device("cuda")


def batch(idx, aug=False):
    h = torch.from_numpy(H[idx].astype(np.float32)).to(dev, non_blocking=True)
    l = torch.from_numpy(L[idx]).to(dev, non_blocking=True)
    med = ((h.clamp(-160, 240) + 160) / 400 - .5) * 2
    lun = ((h.clamp(-1000, 200) + 1000) / 1200 - .5) * 2
    x = torch.stack([med, lun, (l == 1).float(), (l == 2).float()], 1)
    if aug:
        s = np.random.randint(-3, 4, 3)
        x = torch.roll(x, shifts=tuple(int(v) for v in s), dims=(2, 3, 4))
        x[:, :2] = x[:, :2] * (1 + .05 * torch.randn(len(idx), 1, 1, 1, 1, device=dev)) + .05 * torch.randn(len(idx), 1, 1, 1, 1, device=dev)
    return x


def blk(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1, bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True),
                         nn.Conv3d(o, o, 3, padding=1, bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = nn.ModuleList([blk(4, 24), blk(24, 48), blk(48, 96), blk(96, 160)])
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(320, 1))

    def forward(self, x):
        for i, b in enumerate(self.b):
            x = b(x)
            if i < 3:
                x = Fn.max_pool3d(x, 2)
        return self.head(torch.cat([x.mean((2, 3, 4)), x.amax((2, 3, 4))], 1)).squeeze(1)


def predict(net, idx, bs=256):
    net.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(idx), bs):
            out.append(torch.sigmoid(net(batch(idx[i:i + bs])).float()).cpu().numpy())
    return np.concatenate(out)


res = []
oof = pd.Series(np.nan, index=Mst.index); devp = []
for k in folds:
    tr_idx = np.where((split == "train") & (fold != k) & ok)[0]; va_idx = np.where((split == "train") & (fold == k) & ok)[0]
    torch.manual_seed(k); np.random.seed(k)
    net = Net().to(dev).to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    bs = 64; steps = EP * (len(tr_idx) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=.15)
    scaler = torch.amp.GradScaler()
    t = time.time()
    for ep in range(EP):
        net.train(); perm = np.random.permutation(tr_idx); tl = 0
        for i in range(0, len(perm) - bs + 1, bs):
            b = np.sort(perm[i:i + bs])
            x = batch(b, aug=True); yt = torch.from_numpy(y[b]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = Fn.binary_cross_entropy_with_logits(net(x).float(), yt)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tl += loss.item()
        pv = predict(net, va_idx)
        print(f"fold {k} ep {ep} loss {tl / (len(perm) // bs):.4f} val AUROC {auroc(y[va_idx], pv):.4f} "
              f"matched {matched_auc(y[va_idx], pv, Mst.age.values[va_idx]):.4f} {time.time() - t:.0f}s", flush=True)
    torch.save(net.state_dict(), OUT + f"fold{k}.pt")
    oof.iloc[va_idx] = pv
    pd_ = predict(net, dev_idx); devp.append(pd_)
    s_cur = Mst.s.values[va_idx]
    res.append({"fold": k, "cnn": auroc(y[va_idx], pv), "cnn_matched": matched_auc(y[va_idx], pv, Mst.age.values[va_idx]),
                "current": auroc(y[va_idx], s_cur), "current_matched": matched_auc(y[va_idx], s_cur, Mst.age.values[va_idx]),
                "dev_cnn_this_fold": auroc(y[dev_idx], pd_), "sec": time.time() - t})
    print(res[-1], flush=True)
tag = "_".join(map(str, folds))
dv = pd.Series(np.nan, index=Mst.index); dv.iloc[dev_idx] = np.mean(devp, 0)
pd.DataFrame({"oof": oof, "dev": dv}).to_pickle(OUT + f"scores_f{tag}.pkl")
pd.DataFrame(res).to_csv(OUT + f"res_f{tag}.csv", index=False)
print(pd.DataFrame(res).to_string())
