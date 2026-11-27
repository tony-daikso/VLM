#!/usr/bin/env python3
"""肺浸潤 E_MIL 步驟 2（GPU，小）：在凍結 5 mm patch embedding 上訓練 MIL head（二元：肺浸潤 v6 標籤，uncertain 排除）。

ENC（embedding 來源；'+' 串接）：
  imnet / imnetggo / bx      — 全肺 5 mm bx patch（lo_embed.py）；bx：fold k 用 bx<k>、dev／final 用 bxfinal
  fib / fibimnet             — septal_5mm/E_MIL 的胸膜下 fib5 patch embedding（fib：f<k>／ffinal；fibimnet：ImageNet）
VAR（'-' 串接的旗標）：
  att   gated attention pooling → 線性 → logit（一定有）
  pos   instance 特徵加位置編碼（肺葉 one-hot、距胸膜、z、depth）
  topk  instance 分類器，bag logit = ½(attention logit + top-8 instance logit 平均)
  lobe  肺葉層級弱監督：每葉 masked attention pooling → 肺葉 logit；陰性病例全部肺葉 = 0；
        陽性且 v6 detail 有列肺葉：列出者 = 1、未列 = 0（權重 0.5）；陽性未列肺葉 → 遮蔽。aux 權重 0.3
  hn    hard negative：陰性且合併肋膜積液／小葉間隔增厚／肺塌陷者 loss 權重 ×2
巢狀：split.csv fold（patient-grouped）。fold k：fold≠k 中依病人抽 10% inner-val 選 epoch（val BCE 最低）→ 預測 fold k。3 seed 平均 logit。
final：全 train、E* = 15 個 (fold,seed) 最佳 epoch 中位數、3 seed，存權重。dev：只允許一次（flag）。
usage: lo_train.py cv|final|dev <ENC> <VAR>"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lo_common import *  # noqa
install_guard()
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

stage, ENC, VAR = sys.argv[1], sys.argv[2], sys.argv[3]
EMB = os.environ.get("EMB_DIR", EMB)
if os.environ.get("SC_DIR"):
    SC, MD = os.environ["SC_DIR"], os.environ["SC_DIR"] + "/models"
FL = set(VAR.split("-"))
SEEDS = [0, 1, 2]
EPOCHS, BS, NTR, LR, WD, TOPK = int(os.environ.get("EPOCHS", 20)), 64, 128, 3e-4, 1e-3, 8
dev = torch.device("cuda")
T0 = time.time()
TAG = f"{ENC}_{VAR}"
os.makedirs(f"{MD}/{TAG}", exist_ok=True); os.makedirs(SC, exist_ok=True)
LOGF = f"{LG}/train_{TAG}_{stage}.log"


def log(*a):
    s = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True); open(LOGF, "a").write(s + "\n")


ENCS = ENC.split("+")
FIBSRC = ENCS[0].startswith("fib")
assert all(e.startswith("fib") == FIBSRC for e in ENCS), "cannot mix bx-patch and fib-patch embeddings (different instances)"

# ---- index / positions
if FIBSRC:
    idx = pd.read_csv(EMBF + "/index.csv").volume.values
    P_ = np.load(EMBF + "/pos.npz"); assert (P_["vols"] == idx).all()
    POSA = {"lobe": P_["lobe"], "dist_mm": P_["dist_mm"], "z_frac": P_["z_frac"], "depth_frac": np.zeros_like(P_["z_frac"])}
    PARTS = None
else:
    PARTS = [p for p in ("part_spark", "part_ct") if os.path.exists(f"{EMB}/{p}/DONE")]
    assert PARTS == ["part_spark", "part_ct"] or os.environ.get("ALLOW_PARTIAL"), PARTS
    idx = np.concatenate([pd.read_csv(f"{EMB}/{p}/index.csv").volume.values for p in PARTS])
    POSA = {}
    for k in ("lobe", "dist_mm", "z_frac", "depth_frac"):
        POSA[k] = np.concatenate([np.load(f"{EMB}/{p}/pos.npz")[k] for p in PARTS])
    assert (np.concatenate([np.load(f"{EMB}/{p}/pos.npz")["vols"] for p in PARTS]) == idx).all()
assert len(set(idx)) == len(idx)
L = pd.read_csv(LABELS, index_col="volume").reindex(idx)
assert L.split.notna().all()
y = L.y.values.astype(float)
split, fold, pid = L.split.values, L.fold.values, L.patient_id.values
TR = split == "train"
N = len(idx)

# hard negatives
HN = (y == 0) & ((L.y_pleural_effusion == 1) | (L.y_interlobular_septal_thickening == 1) | (L.y_atelectasis == 1)).values
# lobe targets: TS ids 10 LUL, 11 LLL, 12 RUL, 13 RML, 14 RLL
LMAP = {"LUL": 0, "LLL": 1, "RUL": 2, "RML": 3, "RLL": 4}
LT = np.zeros((N, 5), np.float32); LW = np.zeros((N, 5), np.float32)
for i, (yy, s) in enumerate(zip(y, L.lobes.fillna("").values)):
    if yy == 0:
        LW[i] = 1.0
    elif yy == 1 and s:
        toks = [t.strip() for t in s.split(",") if t.strip()]
        if toks and all(t in LMAP for t in toks):
            LW[i] = 0.5
            for t in toks:
                LT[i, LMAP[t]] = 1.0; LW[i, LMAP[t]] = 1.0
lobe_np = POSA["lobe"].astype(np.int64)
present = np.stack([(lobe_np == 10 + j).any(1) for j in range(5)], 1)
LW = LW * present
log(f"N {N} train {TR.sum()} labeled-train {(TR & ~np.isnan(y)).sum()} hardneg {HN[TR].sum()} lobe-supervised pos {((y == 1) & (LW.sum(1) > 0) & TR).sum()}")


def posenc():
    lobe = lobe_np; d = POSA["dist_mm"].astype(np.float32); z = POSA["z_frac"].astype(np.float32); dp = POSA["depth_frac"].astype(np.float32)
    oh = np.stack([(lobe == 10 + j) for j in range(5)], -1).astype(np.float32)
    return np.concatenate([oh, np.clip(d / 40.0, 0, 3)[..., None], z[..., None], dp[..., None]], -1)  # [N,192,8]


PE = torch.from_numpy(posenc()).to(dev, torch.float16)
LOBE = torch.from_numpy(lobe_np - 10).to(dev).clamp(-1, 4)
LOBE[torch.from_numpy(~np.isin(lobe_np, range(10, 15))).to(dev)] = -1


class Head(nn.Module):
    def __init__(self, din, hd=128, drop=0.25):
        super().__init__()
        dpe = 8 if "pos" in FL else 0
        self.proj = nn.Sequential(nn.Linear(din + dpe, 256), nn.GELU(), nn.Dropout(0.1))
        self.V = nn.Linear(256, hd); self.U = nn.Linear(256, hd); self.w = nn.Linear(hd, 1)
        self.drop = nn.Dropout(drop)
        self.cls = nn.Linear(256, 1)
        if "topk" in FL:
            self.inst = nn.Linear(256, 1)
        if "lobe" in FL:
            self.lcls = nn.Linear(256, 1)

    def att(self, h, mask=None):
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        if mask is not None:
            a = a.masked_fill(~mask, -1e4)
        return torch.softmax(a, 1)

    def forward(self, x, pe, lobe):
        if "pos" in FL:
            x = torch.cat([x, pe], -1)
        h = self.proj(x)
        a = self.att(h)
        z = (a.unsqueeze(-1) * h).sum(1)
        out = self.cls(self.drop(z)).squeeze(-1)
        if "topk" in FL:
            il = self.inst(h).squeeze(-1)
            out = 0.5 * (out + il.topk(TOPK, 1).values.mean(1))
        lob = None
        if "lobe" in FL:
            ls = []
            for lb in range(5):
                m = lobe == lb
                has = m.any(1, keepdim=True)
                al = self.att(h, m | ~has)
                ls.append(self.lcls(self.drop((al.unsqueeze(-1) * h).sum(1))).squeeze(-1))
            lob = torch.stack(ls, 1)
        return out, a, lob


def load_emb(fold_k):
    """fold_k: int (cv fold) or 'final'."""
    t = time.time(); Xs = []
    for e in ENCS:
        if e == "bx":
            nm = "bxfinal" if fold_k == "final" else f"bx{fold_k}"
        elif e == "fib":
            nm = "ffinal" if fold_k == "final" else f"f{fold_k}"
        elif e == "fibimnet":
            nm = "imnet"
        else:
            nm = e
        if FIBSRC:
            a = np.load(f"{EMBF}/{nm}.npy", mmap_mode="r")
            Xs.append(torch.from_numpy(np.ascontiguousarray(a)).to(dev))
        else:
            Xs.append(torch.cat([torch.from_numpy(np.ascontiguousarray(np.load(f"{EMB}/{p}/{nm}.npy", mmap_mode="r"))).to(dev) for p in PARTS]))
    X = Xs[0] if len(Xs) == 1 else torch.cat(Xs, -1)
    del Xs
    log(f"loaded {ENCS} fold {fold_k} {tuple(X.shape)} in {time.time() - t:.0f}s")
    return X


def predict(model, X, rows):
    model.eval(); P = []; A = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(rows), 256):
            r = torch.from_numpy(rows[i:i + 256]).to(dev)
            out, a, _ = model(X[r].float(), PE[r].float(), LOBE[r])
            P.append(out.float().cpu().numpy()); A.append(a.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(A)


yt = torch.from_numpy(np.nan_to_num(y, nan=0).astype(np.float32)).to(dev)
wt = torch.from_numpy(np.where(HN & ("hn" in FL), 2.0, 1.0).astype(np.float32)).to(dev)
LTt = torch.from_numpy(LT).to(dev); LWt = torch.from_numpy(LW).to(dev)


def train(X, tr, va, epochs, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    D = X.shape[-1]
    model = Head(D).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=epochs * ((len(tr) + BS - 1) // BS), pct_start=0.1)
    hist, best, best_sd = [], (np.inf, -1), None
    for ep in range(epochs):
        model.train(); perm = rng.permutation(tr)
        for i in range(0, len(perm), BS):
            r = torch.from_numpy(perm[i:i + BS]).to(dev)
            sub = torch.from_numpy(np.stack([rng.choice(192, NTR, replace=False) for _ in range(len(r))])).to(dev)
            x = torch.gather(X[r], 1, sub.unsqueeze(-1).expand(-1, -1, D)).float()
            x = F.dropout(x, 0.1)
            pe = torch.gather(PE[r], 1, sub.unsqueeze(-1).expand(-1, -1, 8)).float()
            lb = torch.gather(LOBE[r], 1, sub)
            with torch.autocast("cuda", torch.bfloat16):
                out, _, lob = model(x, pe, lb)
            l = (F.binary_cross_entropy_with_logits(out.float(), yt[r], reduction="none") * wt[r]).sum() / wt[r].sum()
            if lob is not None:
                lw = LWt[r] * torch.stack([(lb == j).any(1) for j in range(5)], 1).float()
                if lw.sum() > 0:
                    l = l + 0.3 * (F.binary_cross_entropy_with_logits(lob.float(), LTt[r], reduction="none") * lw).sum() / lw.sum()
            opt.zero_grad(set_to_none=True); l.backward(); opt.step(); sched.step()
        if va is not None:
            P, _ = predict(model, X, va)
            yv = y[va]
            bce = float(np.mean(np.logaddexp(0, P) - yv * P))
            hist.append(bce)
            if bce < best[0]:
                best = (bce, ep + 1); best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if va is not None:
        model.load_state_dict(best_sd)
    return model, best[1], hist


lab = ~np.isnan(y)
if stage == "cv":
    rows_oof, P_oof, A_oof, info = [], [], [], {}
    for k in range(5):
        X = load_emb(k)
        trk = np.where(TR & lab & (fold != k))[0]
        pts = np.unique(pid[trk]); rng = np.random.default_rng(100 + k)
        vp = set(rng.choice(pts, int(0.1 * len(pts)), replace=False))
        isv = np.array([p in vp for p in pid[trk]])
        te = np.where(TR & (fold == k))[0]
        Ps, As, eps = [], [], []
        for s in SEEDS:
            model, be, hist = train(X, trk[~isv], trk[isv], EPOCHS, s)
            torch.save(model.state_dict(), f"{MD}/{TAG}/fold{k}_s{s}.pt")
            P, A = predict(model, X, te); Ps.append(P); As.append(A); eps.append(be)
            log(f"fold{k} seed{s} best_ep {be} val_bce {min(hist):.4f} fold-auc {auroc(y[te], P):.4f}")
        P = np.mean(Ps, 0)
        info[k] = {"best_epochs": eps, "auc": auroc(y[te], P)}
        log(f"fold{k} AUROC {info[k]['auc']:.4f} (base s5 {auroc(y[te], L.s5.values[te]):.4f}) epochs {eps}")
        rows_oof.append(te); P_oof.append(P); A_oof.append(np.mean(As, 0).astype(np.float16))
        del X; torch.cuda.empty_cache()
    te = np.concatenate(rows_oof); P = np.concatenate(P_oof)
    d = pd.DataFrame({"volume": idx[te], "fold": fold[te], "logit": P})
    d.to_csv(f"{SC}/oof_{TAG}.csv", index=False)
    np.savez_compressed(f"{SC}/att_oof_{TAG}.npz", vols=idx[te], att=np.concatenate(A_oof))
    json.dump(info, open(f"{MD}/{TAG}/cv_info.json", "w"), indent=1)
    log(f"cv done OOF AUROC {auroc(y[te], P):.4f} vs s5 {auroc(y[te], L.s5.values[te]):.4f}")
elif stage == "final":
    info = json.load(open(f"{MD}/{TAG}/cv_info.json"))
    E_ = int(np.median([e for v in info.values() for e in v["best_epochs"]]))
    X = load_emb("final")
    tr = np.where(TR & lab)[0]
    for s in SEEDS:
        model, _, _ = train(X, tr, None, E_, s)
        torch.save(model.state_dict(), f"{MD}/{TAG}/final_s{s}.pt")
    json.dump({"E_star": E_, "n_train": int(len(tr)), "seeds": SEEDS}, open(f"{MD}/{TAG}/final_info.json", "w"))
    log(f"final done E*={E_}")
elif stage == "dev":
    flag = f"{SC}/dev_{TAG}.done"
    assert not os.path.exists(flag), "dev already predicted once"
    X = load_emb("final")
    dv = np.where(split == "dev")[0]
    Ps, As = [], []
    for s in SEEDS:
        model = Head(X.shape[-1]).to(dev); model.load_state_dict(torch.load(f"{MD}/{TAG}/final_s{s}.pt", map_location=dev))
        P, A = predict(model, X, dv); Ps.append(P); As.append(A)
    pd.DataFrame({"volume": idx[dv], "logit": np.mean(Ps, 0)}).to_csv(f"{SC}/dev_{TAG}.csv", index=False)
    np.savez_compressed(f"{SC}/att_dev_{TAG}.npz", vols=idx[dv], att=np.mean(As, 0).astype(np.float16))
    open(flag, "w").write(time.strftime("%F %T"))
    log("dev predicted once")
