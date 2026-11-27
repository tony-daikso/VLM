#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm — I_mil step B（GPU）：沿食道下段→胃的重疊 3D 小塊 bag，gated attention MIL（Ilse 2018）＋padding mask。
資料（I_mil/src/i_a_bags.py 產出，純 5 mm 血統，細節見 bag_design.txt），job 開始時一次整包放上 GPU（uint8，~19 GB）：
  bags_<tag>.npy        uint8 (N, 64, 3, 4, 32, 32)  ch0 縱膈窗 0..255、ch1 肺窗 0..255、ch2 label 碼（1 食道 2 胃 3 心 4 肺 5 肝 6 主動脈）
  coords_<tag>.npy      float32 (N, 64, 16)           COORD_COLS（col0 valid = 真小塊；padding 全 0）
  bags_meta_<tag>.csv   volume, ok, ...              （順序同 npy）
  多個 tag（例如 ct / spark 兩半）會依序串接；--tags 可指定。
fold / split / label 一律取 A_baseline/baseline_scores.csv 副本（meta/labels.csv）；strata（sizeg/typeg）取 C_cnn master.csv 副本。
輸入通道（GPU 上即時）：縱膈窗、肺窗 → [-1,1]；label → 6 個 one-hot（食道、胃、心、肺、肝、主動脈）＝ 8 通道。
小塊編碼器 = C_cnn backbone 縮小版（--widths，pool 依 5 mm×2 mm 物理間距：4×32×32 → (1,2,2),(2,2,2),(2,2,2)），mean+max → emb；
  另加小塊位置 MLP（相對食道最低點／胃質心的 mm 座標、食道/胃佔比），--pos 0 可關。
pool：gated（注意力）或 topk（每塊 instance logit，取前 k 平均；對照組）。BCE 不加權（同 C_cnn），AdamW + OneCycle，bf16。
增強：每 bag 整數 xy 平移（±--shift px，零補，不 wrap）、強度抖動、隨機丟塊（--drop_patch，至少保留 1 塊）。沒有 z 平移（小塊只有 4 slab）。
modes:
  cv       train 其他 fold → 存 fold<k>.pt、OOF（score_logit）、OOF 注意力；**不碰 dev**
  dev      讀既有 fold<k>.pt，對 dev 平均 logit（只在最終設定定案後跑一次；已有 dev 檔就拒絕）
  smoke    隨機假 bag（同格式），跑幾個 step（CPU 可）
test_locked / 官方 valid 不在 labels.csv 內；guard 禁止開啟任何薄切資產路徑。"""
import argparse, glob, json, os, sys, time

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "thin_slice", "_thin")


def _audit(ev, args):
    if ev == "open" and args and isinstance(args[0], str):
        low = args[0].lower()
        for f in FORBID:
            if f.lower() in low and "site-packages" not in low and "/envs/" not in low:
                raise PermissionError(f"I_mil guard: forbidden path opened: {args[0]}")


sys.addaudithook(_audit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

B_ = "/work/u3254574/Tony/hiatal_hernia_5mm/I_mil"
ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="cv", choices=["cv", "dev", "smoke"])
ap.add_argument("--data", default=f"{B_}/data")
ap.add_argument("--tags", default="", help="comma list of bag tags; default = all bags_*.npy in --data except pilot*")
ap.add_argument("--labels", default=f"{B_}/meta/labels.csv")
ap.add_argument("--strata", default=f"{B_}/meta/strata.csv")
ap.add_argument("--ref", default=f"{B_}/meta/ref_oof.csv")  # case_id, base, cnn (train OOF only)
ap.add_argument("--out", default=f"{B_}/runs")
ap.add_argument("--tag", default="gated")
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--pool", default="gated", choices=["gated", "topk"])
ap.add_argument("--topk", type=int, default=4)
ap.add_argument("--widths", default="16,32,64,128")
ap.add_argument("--emb", type=int, default=128)
ap.add_argument("--att", type=int, default=64)
ap.add_argument("--z_mm", type=float, default=5.0)
ap.add_argument("--xy_mm", type=float, default=2.0)
ap.add_argument("--pos", type=int, default=1, help="1 = add patch-coordinate MLP to each patch embedding")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--bs", type=int, default=32, help="bags per step")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-3)
ap.add_argument("--drop", type=float, default=0.3)
ap.add_argument("--drop_patch", type=float, default=0.2)
ap.add_argument("--shift", type=int, default=3)
ap.add_argument("--round", type=int, default=256, help="encode valid patches padded up to a multiple of this (few distinct shapes for cudnn)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gpu_budget_gb", type=float, default=40)
ap.add_argument("--max_min", type=float, default=0)
ap.add_argument("--smoke_steps", type=int, default=2)
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = dev.type == "cuda"
torch.backends.cudnn.benchmark = True
T0 = time.time()
NLAB = 6                      # label codes 1..6 -> one-hot
POS_COLS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]   # z_rel_eso, x/y_rel_anchor, x/y/z_rel_sto, dist_anchor (mm), cov, eso_frac, sto_frac
POS_SCALE = np.array([50, 50, 50, 50, 50, 50, 50, 1, 1, 1], np.float32)


def log(*s):
    print(f"[{time.time() - T0:7.0f}s]", *s, flush=True)


# ---------------------------------------------------------------- metrics
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, float); s = np.asarray(s, float); ok = ~np.isnan(y) & ~np.isnan(s)
    return roc_auc_score(y[ok], s[ok]) if len(np.unique(y[ok])) == 2 else np.nan


def matched_auc(y, p, age, tol=2.0):  # identical to C_cnn
    y = np.asarray(y, float); p = np.asarray(p, float); age = np.asarray(age, float)
    ok = ~np.isnan(y) & ~np.isnan(age) & ~np.isnan(p); y, p, age = y[ok], p[ok], age[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; num = den = 0.0
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]; near = np.abs(age[c][:, None] - age[neg][None]) <= tol
        d = p[c][:, None] - p[neg][None]
        num += ((d > 0) & near).sum() + .5 * ((d == 0) & near).sum(); den += near.sum()
    return num / den if den else np.nan


# ---------------------------------------------------------------- data
def load_data():
    if a.mode == "smoke":
        rng = np.random.default_rng(0); N, K = 96, 64
        X = rng.integers(0, 256, (N, K, 3, 4, 32, 32)).astype(np.uint8); X[:, :, 2] = rng.integers(0, 7, (N, K, 4, 32, 32))
        Cc = np.zeros((N, K, 16), np.float32)
        for i in range(N):
            n = rng.integers(1, K + 1); Cc[i, :n, 0] = 1; Cc[i, :n, 1:11] = rng.normal(0, 40, (n, 10))
        X[Cc[..., 0] == 0] = 0
        cid = np.array([f"fake_{i}" for i in range(N)])
        lab = pd.DataFrame(dict(case_id=cid, split=np.where(np.arange(N) < 80, "train", "dev"), fold=np.arange(N) % 5,
                                label=(rng.random(N) < .2).astype(int), age=rng.integers(30, 80, N).astype(float)))
        return X, Cc, cid, lab
    if a.tags:
        tags = a.tags.split(",")
    else:
        tags = sorted(os.path.basename(p)[5:-4] for p in glob.glob(f"{a.data}/bags_*.npy"))
        tags = [t for t in tags if not t.startswith("pilot")]
    assert tags, f"no bags_*.npy in {a.data}"
    Xs, Cs, ids = [], [], []
    for t in tags:
        x = np.load(f"{a.data}/bags_{t}.npy", mmap_mode="r"); c = np.load(f"{a.data}/coords_{t}.npy")
        m = pd.read_csv(f"{a.data}/bags_meta_{t}.csv")
        assert x.shape[0] == c.shape[0] == len(m), (t, x.shape, c.shape, len(m))
        okm = m.ok.astype(bool).values
        c = c.copy(); c[~okm] = 0                                          # failed cases -> empty bag
        Xs.append(x); Cs.append(c); ids.append(m.volume.astype(str).values)
        log(f"tag {t}: {x.shape} ok {okm.sum()}/{len(m)}")
    cid = np.concatenate(ids)
    assert len(set(cid)) == len(cid), "duplicate case ids across tags"
    X = np.concatenate([np.asarray(x) for x in Xs]) if len(Xs) > 1 else np.asarray(Xs[0])
    lab = pd.read_csv(a.labels)
    assert set(lab.split) <= {"train", "dev"}, set(lab.split)
    return X, np.concatenate(Cs), cid, lab


X, CO, CID, LAB = load_data()
N, K, C, D, HH, WW = X.shape
assert X.dtype == np.uint8 and C == 3, (X.dtype, X.shape)
MK = CO[..., 0] > 0
lab = LAB.set_index("case_id").reindex(CID)
y = lab.label.values.astype(np.float32); split = lab.split.values; fold = lab.fold.values; age = lab.age.values.astype(float)
has = ~np.isnan(y) & MK.any(1)
nolab = int(np.isnan(y).sum())
log(f"bags {X.shape} {X.dtype}; with label {int((~np.isnan(y)).sum())} (no label {nolab}); usable {int(has.sum())}; "
    f"empty bags {int((~MK.any(1)).sum())}; valid patches mean {MK.sum(1).mean():.1f} median {np.median(MK.sum(1)):.0f}; "
    f"train pos rate {np.nanmean(y[split == 'train']):.3f}; labels-not-in-bags {len(set(LAB.case_id) - set(CID))}")
CIN = 2 + NLAB
PF = np.nan_to_num(CO[..., POS_COLS] / POS_SCALE, nan=0.0).astype(np.float32)
PF[~MK] = 0

t = time.time()
on_gpu = dev.type == "cuda" and X.nbytes / 1e9 < a.gpu_budget_gb
XT = torch.from_numpy(np.ascontiguousarray(X))
if on_gpu:
    XT = XT.to(dev)
elif dev.type == "cuda":
    XT = XT.pin_memory()
MT = torch.from_numpy(MK).to(dev); PT = torch.from_numpy(PF).to(dev)
log(f"data loaded {X.nbytes / 1e9:.1f} GB on {'GPU' if on_gpu else 'CPU'} in {time.time() - t:.0f}s")
del X


def make_batch(idx, aug=False):
    ii = torch.as_tensor(np.asarray(idx), device=XT.device)
    x = XT.index_select(0, ii).to(dev, non_blocking=True)          # (B,K,3,D,H,W) uint8
    ii = ii.to(dev); m = MT.index_select(0, ii).clone(); p = PT.index_select(0, ii)
    B = x.shape[0]
    img = (x[:, :, :2].float() / 255 - .5) * 2
    lb = x[:, :, 2].long()
    oh = Fn.one_hot(lb, NLAB + 1)[..., 1:].permute(0, 1, 5, 2, 3, 4).float()   # (B,K,6,D,H,W)
    if aug:
        img = img * (1 + .05 * torch.randn(B, K, 2, 1, 1, 1, device=dev)) + .05 * torch.randn(B, K, 2, 1, 1, 1, device=dev)
    xx = torch.cat([img, oh], 2)
    xx = torch.where(m[:, :, None, None, None, None], xx, torch.zeros_like(xx))
    if aug and a.shift > 0:
        s = a.shift
        xp = Fn.pad(xx.view(B * K, CIN * D, HH, WW), (s, s, s, s)).view(B, K, CIN, D, HH + 2 * s, WW + 2 * s)
        # zero-pad border for image channels = value of "outside" (0 in uint8 -> -1 after scaling)
        xp[:, :, :2, :, :s] = -1; xp[:, :, :2, :, -s:] = -1; xp[:, :, :2, :, :, :s] = -1; xp[:, :, :2, :, :, -s:] = -1
        sh = np.random.randint(0, 2 * s + 1, (B, 2))
        xx = torch.stack([xp[b, :, :, :, sh[b, 0]:sh[b, 0] + HH, sh[b, 1]:sh[b, 1] + WW] for b in range(B)])
    if aug and a.drop_patch > 0:
        keep = (torch.rand(B, K, device=dev) >= a.drop_patch) & m
        m = torch.where(keep.any(1, keepdim=True), keep, m)
    return xx, m, p


# ---------------------------------------------------------------- model
def blk(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1, bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True),
                         nn.Conv3d(o, o, 3, padding=1, bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True))


def plan_pools(d, h, w, nb):
    """xy pool every stage; z pool once z voxel (mm) < 2x current xy voxel -> 24x72x72 @ (5,2,2) mm gives C_cnn's (1,2,2),(2,2,2),(2,2,2)."""
    pools = []; zm, xm = a.z_mm, a.xy_mm
    for _ in range(nb - 1):
        pz = 2 if d >= 2 and zm < 2 * xm else 1
        ph = 2 if h >= 2 else 1; pw = 2 if w >= 2 else 1
        pools.append((pz, ph, pw)); d //= pz; h //= ph; w //= pw; zm *= pz; xm *= ph
    return pools


class Enc(nn.Module):
    def __init__(self, cin, widths, emb):
        super().__init__()
        ws = [cin] + widths
        self.b = nn.ModuleList([blk(ws[i], ws[i + 1]) for i in range(len(widths))])
        self.pools = plan_pools(D, HH, WW, len(widths))
        self.proj = nn.Sequential(nn.Linear(2 * widths[-1], emb), nn.ReLU(inplace=True))

    def forward(self, x):
        for i, b in enumerate(self.b):
            x = b(x)
            if i < len(self.pools) and self.pools[i] != (1, 1, 1):
                x = Fn.max_pool3d(x, self.pools[i])
        return self.proj(torch.cat([x.mean((2, 3, 4)), x.amax((2, 3, 4))], 1))


class MIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Enc(CIN, [int(v) for v in a.widths.split(",")], a.emb)
        self.posm = nn.Sequential(nn.Linear(len(POS_COLS), 64), nn.ReLU(inplace=True), nn.Linear(64, a.emb)) if a.pos else None
        self.V = nn.Linear(a.emb, a.att); self.U = nn.Linear(a.emb, a.att); self.w = nn.Linear(a.att, 1)
        self.drop = nn.Dropout(a.drop)
        self.cls = nn.Linear(a.emb, 1)

    def forward(self, x, m, p):
        B = x.shape[0]
        flat = m.reshape(-1)
        sel = torch.nonzero(flat).squeeze(1)
        if a.round > 1:                                       # pad with padding-slot indices -> few distinct conv shapes
            n = sel.numel(); tgt = min(B * K, -(-n // a.round) * a.round)
            if tgt > n:
                sel = torch.cat([sel, torch.nonzero(~flat).squeeze(1)[:tgt - n]])
        xv = x.reshape(B * K, *x.shape[2:]).index_select(0, sel)
        if xv.is_cuda:
            xv = xv.contiguous(memory_format=torch.channels_last_3d)
        hv = self.enc(xv)
        h = torch.zeros(B * K, hv.shape[1], device=x.device, dtype=hv.dtype)
        h[sel] = hv
        h = h.view(B, K, -1)
        if self.posm is not None:
            h = h + self.posm(p).to(h.dtype)
        if a.pool == "gated":
            s = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1).float()
            s = s.masked_fill(~m, float("-inf"))
            att = torch.softmax(s, 1)
            z = (att.unsqueeze(-1) * h.float()).sum(1)
            logit = self.cls(self.drop(z.to(h.dtype))).squeeze(-1).float()
            inst = self.cls(h).squeeze(-1).float().masked_fill(~m, float("nan"))
            return logit, att, inst
        inst = self.cls(self.drop(h)).squeeze(-1).float()
        il = inst.masked_fill(~m, float("-inf"))
        k = min(a.topk, K)
        top, _ = il.topk(k, 1)
        nv = m.sum(1).clamp(max=k)
        selk = torch.arange(k, device=x.device)[None] < nv[:, None]
        logit = top.masked_fill(~selk, 0).sum(1) / nv
        att = torch.softmax(il, 1)    # for inspection only: relative instance weight
        return logit, att, inst.masked_fill(~m, float("nan"))


def predict(net, idx, bs=64):
    net.eval(); L, A_, I_ = [], [], []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=AMP):
        for i in range(0, len(idx), bs):
            x, m, p = make_batch(idx[i:i + bs])
            lg, at, ins = net(x, m, p)
            L.append(lg.float().cpu().numpy()); A_.append(at.float().cpu().numpy()); I_.append(ins.float().cpu().numpy())
    return np.concatenate(L), np.concatenate(A_), np.concatenate(I_)


def att_long(idx, att, ins):
    ii, kk = np.where(MK[idx])
    rows = idx[ii]
    return pd.DataFrame(dict(case_id=CID[rows], patch_idx=kk, attn=att[ii, kk], inst_logit=ins[ii, kk],
                             z_rel_eso_mm=CO[rows, kk, 1], x_rel_anchor_mm=CO[rows, kk, 2], y_rel_anchor_mm=CO[rows, kk, 3],
                             eso_frac=CO[rows, kk, 9], sto_frac=CO[rows, kk, 10]))


def strata_report(idx, logit):
    """fold-level OOF report vs baseline / CNN on the same cases; size / type strata (positives of group vs all negatives)."""
    d = pd.DataFrame(dict(case_id=CID[idx], y=y[idx], age=age[idx], mil=logit))
    cols = ["mil"]
    if os.path.exists(a.ref):
        ref = pd.read_csv(a.ref); d = d.merge(ref, on="case_id", how="left"); cols += [c for c in ["base", "cnn"] if c in ref]
    if os.path.exists(a.strata):
        d = d.merge(pd.read_csv(a.strata)[["case_id", "sizeg", "typeg"]], on="case_id", how="left")
    out = [dict(group="all", npos=int(d.y.sum()), nneg=int((d.y == 0).sum()),
                **{c: auroc(d.y, d[c]) for c in cols}, **{c + "_matched": matched_auc(d.y, d[c], d.age) for c in cols})]
    if "sizeg" in d:
        neg = d[d.y == 0]
        for gcol, g in [("sizeg", "large"), ("sizeg", "small"), ("sizeg", "nosize"), ("typeg", "parae"), ("typeg", "sliding"),
                        ("typeg", "notype")]:
            p = d[(d.y == 1) & (d[gcol] == g)]
            if len(p) < 3:
                continue
            dd = pd.concat([p, neg])
            out.append(dict(group=f"{gcol}={g}", npos=len(p), nneg=len(neg), **{c: auroc(dd.y, dd[c]) for c in cols},
                            **{c + "_matched": matched_auc(dd.y, dd[c], dd.age) for c in cols}))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- train
def train_fold(k, OUT):
    if a.mode == "smoke":
        tr_idx = np.where((split == "train") & has)[0]; va_idx = tr_idx[:16]
    else:
        tr_idx = np.where((split == "train") & (fold != k) & has)[0]; va_idx = np.where((split == "train") & (fold == k) & has)[0]
    nmiss = int(((split == "train") & (fold == k) & ~np.isnan(y) & ~MK.any(1)).sum()) if a.mode != "smoke" else 0
    torch.manual_seed(1000 * a.seed + k); np.random.seed(1000 * a.seed + k)
    net = MIL().to(dev)
    if dev.type == "cuda":
        net = net.to(memory_format=torch.channels_last_3d)
    log(f"fold {k}: pools {net.enc.pools}; params {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M; "
        f"train {len(tr_idx)} val {len(va_idx)} (val empty bags -> NaN score: {nmiss})")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    bs = a.bs; spe = len(tr_idx) // bs
    steps = a.epochs * spe if a.mode != "smoke" else a.smoke_steps
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 2), pct_start=.15)
    t = time.time(); hist = []; done = 0
    for ep in range(a.epochs):
        net.train(); perm = np.random.permutation(tr_idx); tl = 0; nb = 0
        for i in range(0, len(perm) - bs + 1, bs):
            b = np.sort(perm[i:i + bs])
            x, m, p = make_batch(b, aug=True); yt = torch.from_numpy(y[b]).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=AMP):
                lg, _, _ = net(x, m, p)
            loss = Fn.binary_cross_entropy_with_logits(lg.float(), yt)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            tl += loss.item(); nb += 1; done += 1
            if a.mode == "smoke" and done >= steps:
                break
            if nb == 100 and ep == 0:
                log(f"fold {k}: 100 steps in {time.time() - t:.0f}s ({(time.time() - t) / 100:.3f} s/step, {spe} steps/epoch)")
        lg, att, ins = predict(net, va_idx)
        r = dict(fold=k, ep=ep, loss=tl / max(nb, 1), val_auroc=auroc(y[va_idx], lg), val_matched=matched_auc(y[va_idx], lg, age[va_idx]),
                 sec=round(time.time() - t, 1))
        hist.append(r); log(json.dumps(r))
        if a.mode == "smoke":
            break
        if a.max_min and (time.time() - T0) / 60 > a.max_min:
            log(f"max_min {a.max_min} reached; stop after ep {ep}"); break
    torch.save(dict(state=net.state_dict(), args=vars(a), K=K, C=C, D=D, H=HH, W=WW), f"{OUT}/fold{k}.pt")
    pd.DataFrame(hist).to_csv(f"{OUT}/log_fold{k}.csv", index=False)
    sc = pd.DataFrame(dict(case_id=CID[va_idx], split="train", fold=fold[va_idx], score_logit=lg))
    sc.to_csv(f"{OUT}/oof_fold{k}.csv", index=False)
    att_long(va_idx, att, ins).to_csv(f"{OUT}/attn_oof_fold{k}.csv.gz", index=False)
    if a.mode != "smoke":
        rep = strata_report(va_idx, lg); rep.insert(0, "fold", k); rep.to_csv(f"{OUT}/strata_fold{k}.csv", index=False)
        log("\n" + rep.round(4).to_string())
    return sc


def main():
    OUT = f"{a.out}/{a.tag}_s{a.seed}" if a.mode != "smoke" else f"{a.out}/smoke_{a.pool}"
    os.makedirs(OUT, exist_ok=True)
    json.dump(vars(a), open(f"{OUT}/args_{a.mode}.json", "w"), indent=1)
    if a.mode in ("cv", "smoke"):
        folds = [int(v) for v in a.folds.split(",")] if a.mode == "cv" else [0]
        allsc = [train_fold(k, OUT) for k in folds]
        if a.mode == "cv":
            pd.concat(allsc).to_csv(f"{OUT}/oof_f{'_'.join(map(str, folds))}.csv", index=False)
            open(f"{OUT}/DONE_cv_f{'_'.join(map(str, folds))}", "w").write("ok\n")
        else:
            net = MIL().to(dev); dv = np.where((split == "dev") & has)[0]
            lg, att, ins = predict(net, dv); log(f"smoke dev-path predict ok: {lg.shape} att row sums {att.sum(1)[:3]}")
        log("done"); return
    # mode dev: average fold-model logits over dev, once
    devf = f"{OUT}/dev_scores.csv"
    if os.path.exists(devf):
        sys.exit(f"refuse: {devf} already exists (dev is computed once)")
    dv = np.where((split == "dev") & has)[0]
    lgs, atts, inss = [], [], []
    for k in range(5):
        ck = torch.load(f"{OUT}/fold{k}.pt", map_location=dev)
        net = MIL().to(dev); net.load_state_dict(ck["state"])
        lg, att, ins = predict(net, dv); lgs.append(lg); atts.append(att); inss.append(ins)
    lg = np.mean(lgs, 0); att = np.mean(atts, 0); ins = np.nanmean(inss, 0)
    pd.DataFrame(dict(case_id=CID[dv], split="dev", fold=fold[dv], score_logit=lg)).to_csv(devf, index=False)
    np.save(f"{OUT}/dev_perfold_logit.npy", np.stack(lgs))
    att_long(dv, att, ins).to_csv(f"{OUT}/attn_dev.csv.gz", index=False)
    log(f"dev auroc {auroc(y[dv], lg):.4f} matched {matched_auc(y[dv], lg, age[dv]):.4f} (n={len(dv)}; empty bags skipped "
        f"{int(((split == 'dev') & ~np.isnan(y) & ~MK.any(1)).sum())})")


main()
