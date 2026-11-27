#!/usr/bin/env python3
"""E_MIL 步驟 2（GPU，小）：在凍結 5 mm patch embedding 上訓練 attention-MIL head（小葉間隔增厚 3 類：陰性／灰區／陽性）。

head 變體（全部 gated attention；輸入 = 192 個胸膜下 patch 的 512 維 embedding）
  att   : 單一 attention 分支 → 3 類 softmax（class-balanced CE）
  ord   : 單一 attention 分支 → 兩個累積 sigmoid 頭（≥灰區、=陽性）；P 由兩頭推出
  pos   : instance 特徵加位置編碼（肺葉 one-hot、距胸膜 mm、z_frac、基底旗標）→ 讓 attention 可偏好胸膜下／基底
  lobe  : 每個肺葉各自 attention pooling（5 個向量）＋全肺 pooling → 分類（肺葉池化）
  opac  : 雙 attention 分支（間隔／肺浸潤），肺浸潤 v6 標籤當輔助 BCE；分類器看兩個 pooled 向量（肺浸潤感知 attention）
encoder：imnet（ImageNet ResNet18）或 fib（fib5 纖維化 MIL encoder；fold k 的 head 用 f<k>，dev 用 ffinal）

巢狀規則：train 5-fold（split.csv fold，patient-grouped）。fold k：在 fold≠k 中依病人抽 10% 當 inner-val 選 epoch（val CE 最低），
預測 fold k → OOF。3 個 seed 平均。final：全 train、epoch = 5 fold 最佳 epoch 中位數、3 seed，存權重；dev 只在 emil_eval --dev 時使用一次。
stages: cv <enc> <variant> | final <enc> <variant>"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emil_common import *  # noqa
install_guard()
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

stage, ENC, VARS = sys.argv[1], sys.argv[2], sys.argv[3].split(",")   # cv 可一次多個變體（每個 fold 只載入一次 embedding；sda IO 是瓶頸）
VAR = VARS[0]
SEEDS = [0, 1, 2]
EPOCHS, BS, NTR, LR, WD = 20, 64, 128, 3e-4, 1e-3
dev = torch.device("cuda")
T0 = time.time()
TAG = f"{ENC}_{VAR}"
for v_ in VARS:
    os.makedirs(f"{MD}/{ENC}_{v_}", exist_ok=True)
LOGF = f"{LG}/train_{ENC}_{'+'.join(VARS)}_{stage}.log"


def log(*a):
    s = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True); open(LOGF, "a").write(s + "\n")


idx = pd.read_csv(EMB + "/index.csv").volume.values
POSF = np.load(EMB + "/pos.npz")
assert (POSF["vols"] == idx).all()
L = pd.read_csv(LABELS, index_col="volume").reindex(idx)
y3 = L.y3_int.values.astype(float); y3[y3 < 0] = np.nan
op = L.lung_opacity_v6.values.astype(float)
split, fold, pid = L.split.values, L.fold.values, L.patient_id.values
TR = split == "train"


def posenc():
    lobe = POSF["lobe"].astype(int); d = POSF["dist_mm"].astype(np.float32); z = POSF["z_frac"].astype(np.float32)
    oh = np.zeros(lobe.shape + (5,), np.float32)
    for j, lb in enumerate(range(10, 15)):
        oh[..., j] = lobe == lb
    return np.concatenate([oh, (d / 20.0)[..., None], z[..., None], (z < 0.33)[..., None].astype(np.float32)], -1)  # [N,192,8]


PE = torch.from_numpy(posenc()).to(dev, torch.float16)
LOBE = torch.from_numpy(POSF["lobe"].astype(np.int64) - 10).to(dev).clamp(0, 4)


class Head(nn.Module):
    def __init__(self, var, din=512, hd=128, drop=0.25):
        super().__init__()
        self.var = var
        dpe = 8 if var == "pos" else 0
        self.proj = nn.Sequential(nn.Linear(din + dpe, 256), nn.GELU(), nn.Dropout(0.1))
        nb = 2 if var == "opac" else 1
        self.V = nn.ModuleList([nn.Linear(256, hd) for _ in range(nb)]); self.U = nn.ModuleList([nn.Linear(256, hd) for _ in range(nb)])
        self.w = nn.ModuleList([nn.Linear(hd, 1) for _ in range(nb)])
        self.drop = nn.Dropout(drop)
        dz = 256 * (6 if var == "lobe" else nb)
        self.cls = nn.Linear(dz, 2 if var == "ord" else 3)
        if var == "opac":
            self.aux = nn.Linear(256, 1)

    def att(self, h, b, mask=None):
        a = self.w[b](torch.tanh(self.V[b](h)) * torch.sigmoid(self.U[b](h))).squeeze(-1)
        if mask is not None:
            a = a.masked_fill(~mask, -1e4)
        return torch.softmax(a, 1)

    def forward(self, x, pe, lobe):
        if self.var == "pos":
            x = torch.cat([x, pe], -1)
        h = self.proj(x)
        a = self.att(h, 0)
        z = (a.unsqueeze(-1) * h).sum(1)
        aux = None
        if self.var == "lobe":
            zs = [z]
            for lb in range(5):
                m = lobe == lb
                has = m.any(1, keepdim=True)
                al = self.att(h, 0, m | ~has)
                zs.append((al.unsqueeze(-1) * h).sum(1) * has.float())
            z = torch.cat(zs, -1)
        elif self.var == "opac":
            a2 = self.att(h, 1)
            z2 = (a2.unsqueeze(-1) * h).sum(1)
            aux = self.aux(z2).squeeze(-1)
            z = torch.cat([z, z2], -1)
        return self.cls(self.drop(z)), a, aux


def probs(out):
    if VAR == "ord":
        a = torch.sigmoid(out[:, 0]); b = torch.minimum(torch.sigmoid(out[:, 1]), a)
        return torch.stack([1 - a, a - b, b], 1)
    return torch.softmax(out, 1)


def loss_fn(out, aux, y, o, cw):
    if VAR == "ord":
        l = 0
        for j, k in enumerate((1, 2)):
            t = (y >= k).float(); p = t.mean().clamp(1e-3, 1 - 1e-3)
            l = l + F.binary_cross_entropy_with_logits(out[:, j], t, pos_weight=((1 - p) / p).detach())
        l = l / 2
    else:
        l = F.cross_entropy(out, y, weight=cw)
    if aux is not None:
        m = ~torch.isnan(o)
        if m.any():
            l = l + 0.5 * F.binary_cross_entropy_with_logits(aux[m], o[m])
    return l


def load_emb(name):
    t = time.time()
    X = torch.from_numpy(np.load(f"{EMB}/{name}.npy", mmap_mode="r")[:]).to(dev)   # fp16 [N,192,512] ≈ 4.6 GB
    log(f"loaded {name} {tuple(X.shape)} in {time.time() - t:.0f}s")
    return X


def predict(model, X, rows):
    model.eval(); P = []; A = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(rows), 256):
            r = torch.from_numpy(rows[i:i + 256]).to(dev)
            out, a, _ = model(X[r].float(), PE[r].float(), LOBE[r])
            P.append(probs(out.float()).cpu().numpy()); A.append(a.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(A)


def train(X, tr, va, epochs, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Head(VAR).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=epochs * ((len(tr) + BS - 1) // BS), pct_start=0.1)
    ytr = y3[tr].astype(int)
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32, device=dev)
    yt = torch.from_numpy(np.nan_to_num(y3, nan=0).astype(np.int64)).to(dev); ot = torch.from_numpy(op.astype(np.float32)).to(dev)
    hist, best, best_sd = [], (np.inf, -1), None
    for ep in range(epochs):
        model.train(); perm = rng.permutation(tr)
        for i in range(0, len(perm), BS):
            r = torch.from_numpy(perm[i:i + BS]).to(dev)
            sub = torch.from_numpy(np.stack([rng.choice(192, NTR, replace=False) for _ in range(len(r))])).to(dev)
            x = torch.gather(X[r], 1, sub.unsqueeze(-1).expand(-1, -1, 512)).float()
            x = F.dropout(x, 0.1)
            pe = torch.gather(PE[r], 1, sub.unsqueeze(-1).expand(-1, -1, 8)).float()
            lb = torch.gather(LOBE[r], 1, sub)
            with torch.autocast("cuda", torch.bfloat16):
                out, _, aux = model(x, pe, lb)
            l = loss_fn(out.float(), None if aux is None else aux.float(), yt[r], ot[r], cw)
            opt.zero_grad(set_to_none=True); l.backward(); opt.step(); sched.step()
        if va is not None:
            P, _ = predict(model, X, va)
            yv = y3[va].astype(int)
            ce = float(np.mean(-np.log(np.clip(P[np.arange(len(yv)), yv], 1e-7, 1)) * cw.cpu().numpy()[yv]) / np.mean(cw.cpu().numpy()[yv]))
            hist.append(ce)
            if ce < best[0]:
                best = (ce, ep + 1); best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if va is not None:
        model.load_state_dict(best_sd)
    return model, best[1], hist


lab = ~np.isnan(y3)
if stage == "cv":
    from sklearn.metrics import roc_auc_score
    acc = {v: {"rows": [], "P": [], "A": [], "info": {}} for v in VARS}
    for k in range(5):
        X = load_emb("imnet" if ENC == "imnet" else f"f{k}")
        trk = np.where(TR & lab & (fold != k))[0]
        pts = np.unique(pid[trk]); rng = np.random.default_rng(100 + k)
        vp = set(rng.choice(pts, int(0.1 * len(pts)), replace=False))
        isv = np.array([p in vp for p in pid[trk]])
        te = np.where(TR & (fold == k))[0]
        for v in VARS:
            VAR = v; TAG = f"{ENC}_{VAR}"
            Ps, As, eps = [], [], []
            for s in SEEDS:
                model, be, hist = train(X, trk[~isv], trk[isv], EPOCHS, s)
                torch.save(model.state_dict(), f"{MD}/{TAG}/fold{k}_s{s}.pt")
                P, A = predict(model, X, te); Ps.append(P); As.append(A); eps.append(be)
            P = np.mean(Ps, 0)
            m = np.isin(y3[te], [0, 2])
            auc = roc_auc_score(y3[te][m] == 2, np.log(P[m, 2] + 1e-7) - np.log(P[m, 0] + 1e-7))
            log(f"{TAG} fold{k} M1 {auc:.4f} epochs {eps}")
            acc[v]["info"][k] = {"best_epochs": eps, "M1": auc}
            acc[v]["rows"].append(te); acc[v]["P"].append(P); acc[v]["A"].append(np.mean(As, 0).astype(np.float16))
        del X; torch.cuda.empty_cache()
    for v in VARS:
        TAG = f"{ENC}_{v}"; a = acc[v]
        te = np.concatenate(a["rows"]); P = np.concatenate(a["P"])
        d = pd.DataFrame(P, columns=["p_neg", "p_grey", "p_pos"]); d.insert(0, "volume", idx[te]); d.insert(1, "fold", fold[te])
        d.to_csv(f"{SC}/oof_{TAG}.csv", index=False)
        np.savez_compressed(f"{SC}/att_oof_{TAG}.npz", rows=te, att=np.concatenate(a["A"]))
        json.dump(a["info"], open(f"{MD}/{TAG}/cv_info.json", "w"), indent=1)
    log("cv done", VARS)
elif stage == "final":
    info = json.load(open(f"{MD}/{TAG}/cv_info.json"))
    E = int(np.median([e for v in info.values() for e in v["best_epochs"]]))
    X = load_emb("imnet" if ENC == "imnet" else "ffinal")
    tr = np.where(TR & lab)[0]
    for s in SEEDS:
        model, _, _ = train(X, tr, None, E, s)
        torch.save(model.state_dict(), f"{MD}/{TAG}/final_s{s}.pt")
    json.dump({"E_star": E, "n_train": int(len(tr)), "seeds": SEEDS}, open(f"{MD}/{TAG}/final_info.json", "w"))
    log(f"final done E*={E}")
elif stage == "dev":   # 只在 OOF 選定後呼叫一次（emil_eval 流程控制）；拒絕第二次
    flag = f"{SC}/dev_{TAG}.done"
    assert not os.path.exists(flag), "dev already predicted once"
    X = load_emb("imnet" if ENC == "imnet" else "ffinal")
    dv = np.where(split == "dev")[0]
    Ps, As = [], []
    for s in SEEDS:
        model = Head(VAR).to(dev); model.load_state_dict(torch.load(f"{MD}/{TAG}/final_s{s}.pt", map_location=dev))
        P, A = predict(model, X, dv); Ps.append(P); As.append(A)
    d = pd.DataFrame(np.mean(Ps, 0), columns=["p_neg", "p_grey", "p_pos"]); d.insert(0, "volume", idx[dv])
    d.to_csv(f"{SC}/dev_{TAG}.csv", index=False)
    np.savez_compressed(f"{SC}/att_dev_{TAG}.npz", rows=dv, att=np.mean(As, 0).astype(np.float16))
    open(flag, "w").write(time.strftime("%F %T"))
    log("dev predicted once")
