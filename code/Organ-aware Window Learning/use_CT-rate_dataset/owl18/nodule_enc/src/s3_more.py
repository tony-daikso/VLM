#!/usr/bin/env python3
"""第 3 步補充（softmax 主模型）：a–d 之後的便宜試驗，只看 train OOF；結果寫 s3/results_more.md，基底寫進 bases_mc.pkl。
  f1  M5 multinomial LR with a lower C grid (a–d picked the grid edge 1e-4)
  f2  block-wise multinomial LR bases (lung-level / top-1 candidate / max-over-candidates) stacked with S5-GBM + R4
  f3  attention-MIL softmax over the 5 candidate tokens + lung vector (full data, GPU, 3 seeds)
  f4  ceiling check on the 7,402 cases that also have native-resolution detector stats (stage 1): same recipe with
      NAT stats vs S5 stats (both + M5 + R4), main metric OOF on that subset
Reference = b (+標籤 v2) from s3_softmax.py.  dev never touched here.
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ne_common as N  # noqa: E402
import s2_eval as S2  # noqa: E402
import s3_full as F  # noqa: E402
import s3_softmax as M  # noqa: E402

t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def stack_lr(Z, tr, dv, cols, y, fold, Cs=(0.003, 0.01, 0.03, 0.1, 1.0), rows=None):
    """multinomial LR stack (sklearn), C on OOF main metric; rows = optional subset of tr positions."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.concatenate(cols, 1)
    trs = tr if rows is None else tr[rows]
    mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    best = None
    for C in Cs:
        oof = np.zeros((len(trs), 3))
        for k in np.unique(fold[trs]):
            fi = trs[(fold[trs] != k) & ~np.isnan(y[trs])]
            te = np.where(fold[trs] == k)[0]
            oof[te] = mk(C).fit(X[fi], y[fi].astype(int)).predict_log_proba(X[trs[te]])
        sc = M.main_metric(Z, trs, oof[:, 2])
        if best is None or sc > best[0]:
            best = (sc, C, oof)
    return best


def main():
    Z = F.load()
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    fold = Z["fold"]
    y = Z["cls_v2"]
    ok = np.ones(len(Z["vol"]), bool)
    Xs = S2.log1p_nonneg(Z["S5"].astype(float), ok)
    lung, tok, valid, cn = Z["lung"], Z["tok"], Z["valid"], Z["cn"]
    Xm = S2.m5_flat(lung, tok, valid, cn)
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    pf = os.path.join(F.CACHE, "bases_mc.pkl")
    BS = pickle.load(open(pf, "rb"))

    def col(k):
        v = np.zeros((len(Z["vol"]), 3))
        v[tr], v[dv] = BS[k]["oof"], BS[k]["dev"]
        return v

    def base(name, fn, X, **kw):
        k = f"{name}|v2"
        if k not in BS:
            o, d, inf, m = fn(X, y, fold, tr, dv, **kw)
            BS[k] = dict(oof=o, dev=d, info=inf)
            pickle.dump(m, open(os.path.join(F.CACHE, f"mcmodel_{name}__v2.pkl"), "wb"))
            pickle.dump(BS, open(pf, "wb"))
            say("base", k, inf)
        return k

    R = {}
    b = stack_lr(Z, tr, dv, [col("S5gbm|v2"), col("M5lr|v2"), XR], y, fold)
    R["b 參考（S5gbm＋M5lr＋R4）"] = b
    # f1 lower C
    k1 = base("M5lr_lowC", M.mc_lr_oof, Xm, Cs=(1e-5, 3e-5, 1e-4))
    R["f1 M5 LR 低 C"] = stack_lr(Z, tr, dv, [col("S5gbm|v2"), col(k1), XR], y, fold)
    # f2 block-wise
    nt = valid.any(1)[:, None].astype(np.float32)
    t = tok.copy()
    t[~valid] = -1e4
    mx = t.max(1)
    mx[~valid.any(1)] = 0
    kl = base("M5blk_lung", M.mc_lr_oof, lung, Cs=(3e-5, 1e-4, 3e-4, 1e-3))
    kt = base("M5blk_top1", M.mc_lr_oof, np.concatenate([tok[:, 0], np.log1p(cn)[:, None], nt], 1), Cs=(1e-4, 3e-4, 1e-3, 3e-3))
    km = base("M5blk_max", M.mc_lr_oof, np.concatenate([mx, np.log1p(cn)[:, None], nt], 1), Cs=(1e-4, 3e-4, 1e-3, 3e-3))
    R["f2 區塊 LR 堆疊（全肺／top1／max＋S5gbm＋R4）"] = stack_lr(Z, tr, dv, [col("S5gbm|v2"), col(kl), col(kt), col(km), XR], y, fold)
    R["f2b 區塊＋整體 M5 LR 堆疊"] = stack_lr(Z, tr, dv, [col("S5gbm|v2"), col("M5lr|v2"), col(kl), col(kt), col(km), XR], y, fold)
    # f3 attention MIL softmax
    k3 = "MIL|v2"
    if k3 not in BS:
        import torch
        oof3, dev3, inf3, states = mil3(tok, valid, lung, cn, y, fold, tr, dv)
        BS[k3] = dict(oof=oof3, dev=dev3, info=inf3)
        torch.save(states, os.path.join(F.CACHE, "mil3_states.pt"))
        pickle.dump(BS, open(pf, "wb"))
        say("base", k3, inf3)
    R["f3 attention-MIL 單獨"] = (M.main_metric(Z, tr, BS[k3]["oof"][:, 2]), None, BS[k3]["oof"])
    R["f3b 堆疊（b＋MIL）"] = stack_lr(Z, tr, dv, [col("S5gbm|v2"), col("M5lr|v2"), col(k3), XR], y, fold)
    # f4 ceiling on the 7,402 native-stat cases
    nat = pd.read_csv(os.path.join(N.NE, "s1", "features_stats.csv"), index_col=0)
    has = np.isin(Z["vol"][tr], nat.index)
    rows = np.where(has)[0]
    Xn = np.zeros_like(Xs)
    sub = np.isin(Z["vol"], nat.index)
    Xn[sub] = S2.log1p_nonneg(nat.reindex(Z["vol"][sub]).values.astype(float), np.ones(sub.sum(), bool))
    from sklearn.ensemble import HistGradientBoostingClassifier
    def gbm_sub(X):
        g = dict(max_depth=3, learning_rate=0.05, max_iter=300)
        trs = tr[rows]
        oof = np.zeros((len(trs), 3))
        for k in np.unique(fold[trs]):
            fi = trs[(fold[trs] != k) & ~np.isnan(y[trs])]
            te = np.where(fold[trs] == k)[0]
            oof[te] = np.log(np.clip(HistGradientBoostingClassifier(min_samples_leaf=40, l2_regularization=1.0, random_state=0, **g)
                                     .fit(X[fi], y[fi].astype(int)).predict_proba(X[trs[te]]), 1e-7, 1))
        v = np.zeros((len(Z["vol"]), 3))
        v[trs] = oof
        return v
    gn, gs = gbm_sub(Xn), gbm_sub(Xs)
    m5 = col("M5lr|v2")
    for nm, cols in [("f4 子集・原生統計 GBM＋M5＋R4", [gn, m5, XR]), ("f4 子集・5mm 統計 GBM＋M5＋R4", [gs, m5, XR]),
                     ("f4 子集・原生統計 GBM＋R4（無 M5）", [gn, XR]), ("f4 子集・5mm 統計 GBM＋R4（無 M5）", [gs, XR]),
                     ("f4 子集・原生＋5mm 統計＋M5＋R4", [gn, gs, m5, XR])]:
        R[nm] = stack_lr(Z, tr, dv, cols, y, fold, rows=rows)
    L = ["# 第 3 步補充試驗（softmax，train OOF 主指標：確定 vs absent）\n",
         f"- f1–f3：全量 train {len(tr)}；f4：train 中另有原生解析度統計的 {len(rows)} 例（同一子集內比較）。dev 未使用。\n",
         "| 設定 | 主指標 OOF | 選的 C |", "|---|---|---|"]
    for k, v in R.items():
        L.append(f"| {k} | {v[0]:.4f} | {v[1]} |")
    L.append("\n基底：" + "；".join(f"{k}: {BS[k]['info']}" for k in BS if k.startswith(("M5lr_lowC", "M5blk", "MIL"))))
    os.makedirs(F.OUT, exist_ok=True)
    pickle.dump({k: (v[0], v[1], v[2]) for k, v in R.items()}, open(os.path.join(F.OUT, "more_oof.pkl"), "wb"))
    open(os.path.join(F.OUT, "results_more.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    say("done")


def mil3(tok, valid, lung, cn, y, fold, tr, dv, epochs=(10, 20, 40), seeds=(0, 1, 2), wds=(1e-2, 1e-1)):
    import torch
    import torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class Net(nn.Module):
        def __init__(s, dt, dl, h=128):
            super().__init__()
            s.tok = nn.Sequential(nn.Dropout(0.2), nn.Linear(dt, h), nn.GELU())
            s.av, s.au, s.aw = nn.Linear(h, 64), nn.Linear(h, 64), nn.Linear(64, 1)
            s.lung = nn.Sequential(nn.Dropout(0.3), nn.Linear(dl, h), nn.GELU())
            s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * h + 2, 3))

        def forward(s, T, V, L, E):
            h = s.tok(T)
            a = s.aw(torch.tanh(s.av(h)) * torch.sigmoid(s.au(h))).squeeze(-1).masked_fill(~V, -1e4)
            w = torch.softmax(a, 1) * V.any(1, keepdim=True)
            return s.head(torch.cat([(w.unsqueeze(-1) * h).sum(1), s.lung(L), E], 1))

    def run(fi, te_list, wd, eps, seed):
        torch.manual_seed(seed)
        vt = valid[fi]
        mu_t, sd_t = tok[fi][vt].mean(0), tok[fi][vt].std(0) + 1e-3
        mu_l, sd_l = lung[fi].mean(0), lung[fi].std(0) + 1e-3
        def prep(ix):
            T = (tok[ix] - mu_t) / sd_t
            T[~valid[ix]] = 0
            return (torch.tensor(T, dtype=torch.float32, device=dev), torch.tensor(valid[ix], device=dev),
                    torch.tensor((lung[ix] - mu_l) / sd_l, dtype=torch.float32, device=dev),
                    torch.tensor(np.stack([np.log1p(cn[ix]), valid[ix].any(1)], 1), dtype=torch.float32, device=dev))
        T, V, L, E = prep(fi)
        Y = torch.tensor(y[fi].astype(int), device=dev)
        net = Net(tok.shape[2], lung.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        out = {}
        for ep in range(1, max(eps) + 1):
            net.train()
            perm = torch.randperm(len(fi), device=dev)
            for i in range(0, len(fi), 256):
                bb = perm[i:i + 256]
                opt.zero_grad()
                nn.functional.cross_entropy(net(T[bb], V[bb], L[bb], E[bb]), Y[bb]).backward()
                opt.step()
            if ep in eps:
                net.eval()
                with torch.no_grad():
                    out[ep] = [torch.softmax(net(*prep(ix)), 1).cpu().numpy() for ix in te_list]
        return out, net
    best = None
    for wd in wds:
        oo = {e: np.zeros((len(tr), 3)) for e in epochs}
        for k in np.unique(fold[tr]):
            fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
            te = np.where(fold[tr] == k)[0]
            for s in seeds:
                o, _ = run(fi, [tr[te]], wd, epochs, s)
                for e in epochs:
                    oo[e][te] += o[e][0] / len(seeds)
        for e in epochs:
            lp = np.log(np.clip(oo[e], 1e-7, 1))
            a = M.macro_ovr(y[tr], lp)
            if best is None or a > best[0]:
                best = (a, dict(wd=wd, ep=e), lp)
    a, hp, oof = best
    fi = tr[~np.isnan(y[tr])]
    d = np.zeros((len(dv), 3))
    states = []
    for s in seeds:
        o, net = run(fi, [dv], hp["wd"], (hp["ep"],), s)
        d += o[hp["ep"]][0] / len(seeds)
        states.append({k: v.cpu() for k, v in net.state_dict().items()})
    return oof, np.log(np.clip(d, 1e-7, 1)), {"hp": hp, "oof_macro": a}, states


if __name__ == "__main__":
    main()
