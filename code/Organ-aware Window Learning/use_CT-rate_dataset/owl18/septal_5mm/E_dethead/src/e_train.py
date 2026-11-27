#!/usr/bin/env python3
"""E_dethead 步驟 2（GPU）：小葉間隔增厚專屬偵測頭（弱監督，只用報告衍生 3 類標籤＋肺浸潤報告標籤當輔助任務）。
輸入：work/crops/<id>.npz（e_prep.py；純 5 mm vol5 + 5 mm TS mask）。
模型（2.5D，高平面解析度 0.8 mm、384²）：
  每個 token = 一張 5 mm slab 的 [k-1, k, k+1] 三個相鄰 slab 當 3 通道（肺窗 -1024..+251 HU）
  ImageNet ResNet18（torchvision 權重；非醫學、非薄切）只到 layer3（stride 16 → 24×24 格，每格 12.8 mm ≈ 次級肺小葉尺度），
  stem+layer1 凍結（部分微調），layer2–3 微調。
  每格位置特徵：肺比例、胸膜下比例（dpl ≤ 10 mm）、平均胸膜距離、z 位置（0=肺尖 1=肺底）、下葉比例 → 與影像特徵串接
  兩個 gated-attention MIL pool（只看肺內格）：septal pool → 累積二元兩個 logit（≥灰區、＝陽性）；opacity pool → 肺浸潤 logit（多任務）
  另外加 top-k（k=16）平均的格分數，讓「少數格有線」也能觸發。
損失：BCE(c1, y≥灰) + BCE(c2, y=陽) + λ·BCE(op, 肺浸潤 v6)（遮罩列不計）。
選擇：固定排程（不看 held-out fold）；held-out fold 的分數就是 OOF。
usage: python e_train.py --fold 0 --epochs 6 [--max-train N] [--bench 100]"""
import os, sys, json, time, argparse, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e_common import *  # noqa
install_guard()
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from e_prep import unpack

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--cases-per-step", type=int, default=4)
ap.add_argument("--slabs", type=int, default=16)
ap.add_argument("--eval-slabs", type=int, default=40)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--lam-op", type=float, default=0.5)
ap.add_argument("--workers", type=int, default=5)
ap.add_argument("--max-train", type=int, default=0)
ap.add_argument("--bench", type=int, default=0, help="只跑 N 個 step 量測吞吐")
ap.add_argument("--tag", default="pilot")
ap.add_argument("--crops", default=CROPS)
ap.add_argument("--perm", action="store_true", help="陰性對照：train 標籤（y3＋肺浸潤一起）隨機置換")
ap.add_argument("--predict-dev", action="store_true", help="另外輸出 dev 分數（只在最後一次用）")
ap.add_argument("--all-train", action="store_true", help="全部 train 訓練（refit），不留 fold")
args = ap.parse_args()
torch.backends.cudnn.benchmark = True
dev_ = torch.device("cuda")
OUTD = f"{E}/models/{args.tag}"; os.makedirs(OUTD, exist_ok=True)
WPATH = f"{OUTD}/" + ("all_train.pt" if args.all_train else f"fold{args.fold}.pt")

L = pd.read_csv(LABELS)
L = L[L.y3 != "masked"].copy()
have = set(f[:-4] for f in os.listdir(args.crops) if f.endswith(".npz") and not f.startswith("."))
L = L[L.volume.isin(have)]
L["yi"] = L.y3.map(Y3MAP).astype(int)
L["op"] = L.lung_opacity_v6
TR = L[(L.split == "train") & ((L.fold != args.fold) | args.all_train)]
VA = L[(L.split == "train") & (L.fold == args.fold)] if not args.all_train else L.iloc[:0]
if args.max_train:
    TR = TR.sample(n=min(args.max_train, len(TR)), random_state=0)
if args.perm:
    TR = TR.copy(); rp = np.random.default_rng(123).permutation(len(TR))
    TR["yi"] = TR.yi.values[rp]; TR["op"] = TR.op.values[rp]
DV = L[L.split == "dev"] if args.predict_dev else L.iloc[:0]
print(f"train {len(TR)} {TR.yi.value_counts().to_dict()} | heldout fold{args.fold} {len(VA)} | dev {len(DV)}", flush=True)


class DS(torch.utils.data.Dataset):
    def __init__(self, df, train):
        self.v = df.volume.values; self.y = df.yi.values; self.op = df.op.values.astype(np.float32); self.train = train

    def __len__(self):
        return len(self.v)

    def __getitem__(self, i):
        z = np.load(f"{args.crops}/{self.v[i]}.npz")
        img, lob, dpl = unpack(z, "img"), unpack(z, "lob"), unpack(z, "dpl")
        S = img.shape[0]
        area = (lob > 0).reshape(S, -1).mean(1)
        cand = np.where(area > 0.02)[0]
        if len(cand) == 0:
            cand = np.arange(S)
        n = args.slabs if self.train else args.eval_slabs
        if self.train:
            if len(cand) >= n:
                idx = np.sort(np.random.choice(cand, n, replace=False))
            else:
                idx = np.sort(np.random.choice(cand, n, replace=True))
        else:
            idx = cand[np.round(np.linspace(0, len(cand) - 1, min(n, len(cand)))).astype(int)]
            if len(idx) < n:
                idx = np.concatenate([idx, np.full(n - len(idx), idx[-1])])
        km, kp = np.clip(idx - 1, 0, S - 1), np.clip(idx + 1, 0, S - 1)
        x = np.stack([img[km], img[idx], img[kp]], 1)                    # n,3,H,W
        lb, dp = lob[idx], dpl[idx]
        zl = cand.min(), cand.max()
        zf = ((zl[1] - idx) / max(zl[1] - zl[0], 1)).astype(np.float32)  # z 軸：canonical S 向上 → idx 大 = 頭側；0=肺尖 1=肺底
        if self.train:
            sx, sy = np.random.randint(-16, 17, 2)
            x = np.roll(x, (sx, sy), (2, 3)); lb = np.roll(lb, (sx, sy), (1, 2)); dp = np.roll(dp, (sx, sy), (1, 2))
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(lb)),
                torch.from_numpy(np.ascontiguousarray(dp)), torch.from_numpy(zf), int(self.y[i]), float(self.op[i]), i)


class GatedPool(nn.Module):
    def __init__(self, d, h=128):
        super().__init__()
        self.a = nn.Linear(d, h); self.b = nn.Linear(d, h); self.w = nn.Linear(h, 1)

    def forward(self, t, m):                     # t: B,N,d ; m: B,N bool
        s = self.w(torch.tanh(self.a(t)) * torch.sigmoid(self.b(t))).squeeze(-1)
        s = s.masked_fill(~m, -1e4)
        a = torch.softmax(s, 1)
        return (a.unsqueeze(-1) * t).sum(1), a


class SeptNet(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18()
        r.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"), map_location="cpu"))
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        for p in self.stem.parameters():
            p.requires_grad = False
        self.l2, self.l3 = r.layer2, r.layer3
        self.proj = nn.Sequential(nn.Conv2d(256, 192, 1), nn.GELU())
        d = 192 + 5
        self.tok = nn.Sequential(nn.Linear(d, 192), nn.GELU(), nn.LayerNorm(192))
        self.pool_s, self.pool_o = GatedPool(192), GatedPool(192)
        self.cell = nn.Linear(192, 1)
        self.head_s = nn.Linear(192 + 1, 2)
        self.head_o = nn.Linear(192, 1)
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, lob, dpl, zf):          # x B,n,3,H,W uint8
        B, n = x.shape[:2]
        x = x.flatten(0, 1).float() / 255.0
        x = (x - self.mu) / self.sd
        self.stem.eval()
        with torch.no_grad():
            f = self.stem(x)
        f = self.proj(self.l3(self.l2(f)))                     # Bn,192,24,24
        g = f.shape[-1]
        lung = (lob.flatten(0, 1) > 0).float().unsqueeze(1)
        lower = ((lob.flatten(0, 1) == 2) | (lob.flatten(0, 1) == 5)).float().unsqueeze(1)   # 左下葉 11→2、右下葉 14→5
        dp = dpl.flatten(0, 1).float().unsqueeze(1)
        sub = (dp > 0) & (dp <= 10)
        pl = F.adaptive_avg_pool2d(lung, g)
        ps = F.adaptive_avg_pool2d(sub.float(), g)
        pd_ = F.adaptive_avg_pool2d(dp, g) / 60.0
        pw = F.adaptive_avg_pool2d(lower, g)
        pz = zf.flatten().view(-1, 1, 1, 1).expand(-1, 1, g, g)
        pos = torch.cat([pl, ps, pd_, pz, pw], 1)
        t = torch.cat([f, pos.to(f.dtype)], 1).flatten(2).transpose(1, 2)    # Bn,g²,d
        t = self.tok(t).reshape(B, n * g * g, -1)
        m = (pl.flatten(2).transpose(1, 2).reshape(B, n * g * g) > 0.3)
        zs, _ = self.pool_s(t, m)
        zo, _ = self.pool_o(t, m)
        cs = self.cell(t).squeeze(-1).masked_fill(~m, -1e4)
        topk = cs.topk(16, 1).values.mean(1, keepdim=True)
        c = self.head_s(torch.cat([zs, topk], 1))
        return c[:, 0], c[:, 1], self.head_o(zo).squeeze(-1)


def loss_fn(c1, c2, o, y, op):
    l = F.binary_cross_entropy_with_logits(c1, (y >= 1).float()) + F.binary_cross_entropy_with_logits(c2, (y == 2).float())
    mo = ~torch.isnan(op)
    if mo.any():
        l = l + args.lam_op * F.binary_cross_entropy_with_logits(o[mo], op[mo])
    return l


def run_pred(model, df, name):
    if len(df) == 0:
        return None
    dl = torch.utils.data.DataLoader(DS(df, False), batch_size=1, num_workers=args.workers, pin_memory=True)
    model.eval(); R = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, lb, dp, zf, y, op, i in dl:
            c1, c2, o = model(x.to(dev_, non_blocking=True), lb.to(dev_), dp.to(dev_), zf.to(dev_))
            R.append((df.volume.values[int(i)], float(c1), float(c2), float(o)))
    out = pd.DataFrame(R, columns=["volume", "c1", "c2", "op"]).set_index("volume")
    out.to_csv(f"{OUTD}/{name}.csv")
    return out


model = SeptNet().to(dev_).to(memory_format=torch.channels_last)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW([{"params": [p for n_, p in model.named_parameters() if p.requires_grad and (n_.startswith("l2") or n_.startswith("l3"))], "lr": args.lr / 3},
                         {"params": [p for n_, p in model.named_parameters() if p.requires_grad and not (n_.startswith("l2") or n_.startswith("l3"))], "lr": args.lr}],
                        weight_decay=1e-4)
dl = torch.utils.data.DataLoader(DS(TR, True), batch_size=args.cases_per_step, shuffle=True, num_workers=args.workers,
                                 pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)
steps = args.bench if args.bench else args.epochs * len(dl)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr / 3, args.lr], total_steps=steps, pct_start=0.1)
scaler = torch.amp.GradScaler()
step = 0; t0 = time.time(); tl = []
log = open(f"{OUTD}/train_log.jsonl", "a")
for ep in range(args.epochs if not args.bench else 10 ** 6):
    model.train()
    for x, lb, dp, zf, y, op, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            c1, c2, o = model(x.to(dev_, non_blocking=True), lb.to(dev_), dp.to(dev_), zf.to(dev_))
            l = loss_fn(c1.float(), c2.float(), o.float(), y.to(dev_), op.to(dev_).float())
        opt.zero_grad(set_to_none=True)
        scaler.scale(l).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 2.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        tl.append(float(l))
        if step % 50 == 0:
            el = time.time() - t0
            msg = {"ep": ep, "step": step, "of": steps, "loss50": float(np.mean(tl[-50:])), "s_per_step": el / step,
                   "cases_per_s": step * args.cases_per_step / el, "mem_gb": torch.cuda.max_memory_allocated() / 2**30}
            print(json.dumps(msg), flush=True); log.write(json.dumps(msg) + "\n"); log.flush()
        if step >= steps:
            break
    if step >= steps:
        break
    torch.save(model.state_dict(), WPATH)
el = time.time() - t0
print("train_s", round(el), flush=True)
if args.bench:
    json.dump({"steps": step, "s": el, "s_per_step": el / step, "cases_per_s": step * args.cases_per_step / el,
               "mem_gb": torch.cuda.max_memory_allocated() / 2**30, "n_train": len(TR)}, open(f"{OUTD}/bench.json", "w"), indent=1)
    sys.exit()
torch.save(model.state_dict(), WPATH)
t1 = time.time()
run_pred(model, VA, f"heldout_fold{args.fold}")
print("pred_s", round(time.time() - t1), flush=True)
run_pred(model, DV, "dev")
json.dump(vars(args) | {"n_train": len(TR), "n_heldout": len(VA), "train_s": el}, open(f"{OUTD}/run_" + ("all_train" if args.all_train else f"fold{args.fold}") + ".json", "w"), indent=1)
print("DONE", flush=True)
