#!/usr/bin/env python3
"""階段 2 評估：模擬 5 mm 輸入下，TS lung_nodules (Dataset913) 的統計特徵與中間層特徵 × 肺結節三類（pilot 3,500 例）。

Rows: pilot ids (nodule_feats/logs/ids_pilot.txt) with a cases_t5/<id>.npz, non-uncertain cls3; folds = split.csv fold.
Blocks
  NAT  native-resolution detector stats (stage 1 features_stats.csv; upper bound)
  S5   detector stats recomputed on the simulated 5 mm input (same definitions)
  M5   intermediate features on the 5 mm input: lung-level (bn / s8 max, top-k mean, mean, s8 prob-weighted) + top-5
       candidates (decoder mean / max, s4 / s8 / bn at centre, geometry)
  R4   nodule3 RADAR stack scores (OOF / dev; no refit)
Models per head (A 任何 vs 陰性, B 確定 vs 其他); 5-fold OOF (split.csv fold), hyper-parameters on OOF only; dev =
refit on all train, scored once:
  LR / GBM on blocks, M5 also attention-MIL (torch, CPU) over candidate tokens + lung vector (3 seeds),
  stack = LR on OOF logits of chosen bases (second-level CV on the same folds; refit on all train OOF for dev).
Saves: features, OOF / dev predictions, models (pkl / torch state dicts), results md / csv. test_locked never read.
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ne_common as N  # noqa: E402

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nodule_feats/src")
import probe_nod as Q  # noqa: E402

TAG = os.environ.get("NE_TAG", "t5")
CASES = os.path.join(N.NE, f"cases_{TAG}")
OUT = os.environ.get("NE_S2OUT", os.path.join(N.NE, f"s2_{TAG}"))
LUNG_KEYS = ["lung_bn_max", "lung_bn_topk", "lung_bn_mean", "lung_s8_max", "lung_s8_topk", "lung_s8_mean", "lung_s8_pw"]
CAND_KEYS = ["cand_dec_mean", "cand_dec_max", "cand_s4", "cand_s8", "cand_bn"]


def stats_one(z):
    f = {}
    f.update(Q.nod_feats(z["comps"], "nod_"))
    f.update(Q.nod_feats(z["comps_p03"], "n03_"))
    c = z["comps"].reshape(-1, len(Q.COLS))
    g5 = Q.nod_feats(c[c[:, 2] >= 5], "n5_")
    f.update({k: v for k, v in g5.items() if not k.startswith(("n5_n_lt5", "n5_n_3_5", "n5_n_ge3", "n5_n_ge5"))})
    ex = json.loads(str(z["extra"]))
    for k in ("pmax_lung", "pmax_all", "psum", "psum_lung"):
        f["nx_" + k] = ex[k]
    return f


def geo_tok(g):
    """geometry (5,12) -> (5,17): log n_vox / vol, eqd, extents, pmax, pmean, rel pos, lobe one-hot(6)."""
    g = np.nan_to_num(g.astype(np.float32), nan=0.0)
    lob = np.eye(6, dtype=np.float32)[np.clip(g[:, 11].astype(int), 0, 5)]
    return np.concatenate([np.log1p(g[:, :2]), g[:, 2:11], lob], 1)


def load_case(cid):
    z = np.load(os.path.join(CASES, cid + ".npz"))
    s = stats_one(z)
    lung = np.concatenate([z[k].astype(np.float32) for k in LUNG_KEYS])
    cand = np.concatenate([z[k].astype(np.float32) for k in CAND_KEYS], 1)        # (5, 768)
    g = z["cand_geo"]
    valid = ~np.isnan(g[:, 0])
    tok = np.concatenate([cand, geo_tok(g)], 1)                                     # (5, 785)
    tok[~valid] = 0
    return cid, s, lung, tok, valid, int(z["cand_n"])


def build():
    fp = os.path.join(OUT, "features_t5.npz")
    if os.path.exists(fp):
        z = np.load(fp, allow_pickle=True)
        S = pd.DataFrame(z["S"], index=z["ids"], columns=z["scols"])
        return S, z["lung"], z["tok"], z["valid"], z["cn"], list(z["ids"])
    from joblib import Parallel, delayed
    ids = [l.strip() for l in open("/media/daikso/Tony/CT-rate/owl18/nodule_feats/logs/ids_pilot.txt") if l.strip()]
    ids = [i for i in ids if os.path.exists(os.path.join(CASES, i + ".npz"))]
    R = Parallel(n_jobs=8, batch_size=32)(delayed(load_case)(i) for i in ids)
    S = pd.DataFrame([r[1] for r in R], index=[r[0] for r in R])
    lung = np.stack([r[2] for r in R])
    tok = np.stack([r[3] for r in R])
    valid = np.stack([r[4] for r in R])
    cn = np.array([r[5] for r in R])
    np.savez(fp, S=S.values, scols=np.array(S.columns), ids=np.array(S.index), lung=lung, tok=tok, valid=valid, cn=cn)
    return S, lung, tok, valid, cn, list(S.index)


def log1p_nonneg(X, ok):
    X = X.copy()
    nn = np.nanmin(X[ok], 0) >= 0
    X[:, nn] = np.log1p(X[:, nn])
    return X


def m5_flat(lung, tok, valid, cn):
    """flat M5 vector for LR / GBM: lung-level + top-1 candidate + max over candidates + candidate count / has-candidate."""
    t = tok.copy()
    t[~valid] = -1e4
    mx = t.max(1)
    mx[~valid.any(1)] = 0
    return np.concatenate([lung, tok[:, 0], mx, np.log1p(cn)[:, None], valid.any(1)[:, None].astype(np.float32)], 1)


# ------------------------------------------------------------------ attention MIL (CPU torch)
def mil_fit_predict(tok, valid, lung, cn, yA, yB, tr_idx, te_idx, epochs, seed, wd=1e-2, return_model=False):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu_t = tok[tr_idx][valid[tr_idx]].mean(0)
    sd_t = tok[tr_idx][valid[tr_idx]].std(0) + 1e-3
    mu_l, sd_l = lung[tr_idx].mean(0), lung[tr_idx].std(0) + 1e-3
    def prep(ix):
        T = (tok[ix] - mu_t) / sd_t
        T[~valid[ix]] = 0
        L = (lung[ix] - mu_l) / sd_l
        ex = np.stack([np.log1p(cn[ix]), valid[ix].any(1).astype(np.float32)], 1)
        return (torch.tensor(T, dtype=torch.float32), torch.tensor(valid[ix]), torch.tensor(L, dtype=torch.float32),
                torch.tensor(ex, dtype=torch.float32))

    class Net(nn.Module):
        def __init__(s, dt, dl, h=96):
            super().__init__()
            s.tok = nn.Sequential(nn.Dropout(0.2), nn.Linear(dt, h), nn.GELU())
            s.att_v, s.att_u, s.att_w = nn.Linear(h, 48), nn.Linear(h, 48), nn.Linear(48, 1)
            s.lung = nn.Sequential(nn.Dropout(0.3), nn.Linear(dl, h), nn.GELU())
            s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * h + 2, 2))

        def forward(s, T, V, L, E):
            h = s.tok(T)
            a = s.att_w(torch.tanh(s.att_v(h)) * torch.sigmoid(s.att_u(h))).squeeze(-1)
            a = a.masked_fill(~V, -1e4)
            w = torch.softmax(a, 1) * V.any(1, keepdim=True)
            p = (w.unsqueeze(-1) * h).sum(1)
            return s.head(torch.cat([p, s.lung(L), E], 1))

    Ttr, Vtr, Ltr, Etr = prep(tr_idx)
    Y = torch.tensor(np.stack([yA[tr_idx], yB[tr_idx]], 1), dtype=torch.float32)
    net = Net(tok.shape[2], lung.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    pw = torch.tensor([1.0, float((1 - Y[:, 1]).sum() / Y[:, 1].sum().clamp_min(1))]).sqrt()
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    n = len(tr_idx)
    outs = {}
    for ep in range(1, max(epochs) + 1):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            lossf(net(Ttr[b], Vtr[b], Ltr[b], Etr[b]), Y[b]).backward()
            opt.step()
        if ep in epochs:
            net.eval()
            with torch.no_grad():
                outs[ep] = net(*prep(te_idx)).numpy()
    if return_model:
        return outs, net, dict(mu_t=mu_t, sd_t=sd_t, mu_l=mu_l, sd_l=sd_l)
    return outs


def mil_oof(tok, valid, lung, cn, yA, yB, fold, tr, dv, epochs=(15, 30, 60), seeds=(0, 1, 2), wds=(1e-2, 1e-1)):
    """OOF over folds within tr (indices into the arrays); choose (wd, epochs) by mean of head A/B OOF AUROC; refit on all tr for dev."""
    best = None
    res = {}
    for wd in wds:
        oo = {e: np.zeros((len(tr), 2)) for e in epochs}
        for f in np.unique(fold[tr]):
            a, b = tr[fold[tr] != f], np.where(fold[tr] == f)[0]
            for sd in seeds:
                o = mil_fit_predict(tok, valid, lung, cn, yA, yB, a, tr[b], epochs, sd, wd)
                for e in epochs:
                    oo[e][b] += o[e] / len(seeds)
        for e in epochs:
            sc = (N.auroc(yA[tr], oo[e][:, 0]) + N.auroc(yB[tr], oo[e][:, 1])) / 2
            res[(wd, e)] = sc
            if best is None or sc > best[0]:
                best = (sc, wd, e, oo[e])
    _, wd, e, oof = best
    dev = np.zeros((len(dv), 2))
    states = []
    for sd in seeds:
        o, net, norm = mil_fit_predict(tok, valid, lung, cn, yA, yB, tr, dv, (e,), sd, wd, return_model=True)
        dev += o[e] / len(seeds)
        states.append(dict(state={k: v.clone() for k, v in net.state_dict().items()}, norm=norm, seed=sd))
    return oof, dev, dict(wd=wd, epochs=e, grid={f"{k[0]}|{k[1]}": v for k, v in res.items()}), states


def stack_oof(Zo, Zd, y, fold, Cs=(0.01, 0.1, 1.0)):
    return N.lr_oof(Zo, y, fold, Zd, Cs=Cs)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    D = N.rows()
    S5, lung, tok, valid, cn, ids = build()
    print("features", S5.shape, lung.shape, tok.shape, f"{time.time() - t0:.0f}s", flush=True)
    pos = {v: i for i, v in enumerate(D.vol)}
    ri = np.array([pos[i] for i in ids])
    keep = ~np.isnan(D.cls[ri])
    ri, S5, lung, tok, valid, cn = ri[keep], S5[keep], lung[keep], tok[keep], valid[keep], cn[keep]
    istr = D.S[ri] == "train"
    tr, dv = np.where(istr)[0], np.where(~istr)[0]
    print("train", len(tr), "dev", len(dv), flush=True)
    cls, st, pid, fold = D.cls[ri], D.status[ri], D.pid[ri], D.fold[ri]
    yA, yB = (cls >= 1).astype(float), (cls == 2).astype(float)
    y = {"A": yA, "B": yB}
    NAT = pd.read_csv(os.path.join(N.NE, "s1", "features_stats.csv"), index_col=0).reindex(D.vol[ri])
    assert list(NAT.columns) == list(S5.columns)
    ok = np.ones(len(ri), bool)
    Xn = log1p_nonneg(NAT.values.astype(float), ok)
    Xs = log1p_nonneg(S5.values.astype(float), ok)
    Xm = m5_flat(lung, tok, valid, cn)
    x = N.C3.read_scores(os.path.join(N.C3.O3, "stack", "R4"), D.vol[ri], None)
    R4 = {"A": x["A"].values.astype(float), "B": x["B"].values.astype(float)}
    XR = np.stack([N.logit(R4["A"]), N.logit(R4["B"])], 1)
    oof, dev, info, models = {}, {}, {}, {}

    def put(name, o, d):
        oof[name], dev[name] = o, d

    put("a RADAR (R4)", {h: R4[h][tr] for h in "AB"}, {h: R4[h][dv] for h in "AB"})
    base_logit = {}
    for mn, fn, XX in [("NAT 原生統計 GBM", N.gbm_oof, Xn), ("R4+NAT 原生統計 GBM", N.gbm_oof, np.concatenate([Xn, XR], 1)),
                       ("S5 5mm統計 LR", N.lr_oof, Xs), ("S5 5mm統計 GBM", N.gbm_oof, Xs),
                       ("M5 5mm中間層 LR", N.lr_oof, Xm),
                       ("S5+M5 LR", N.lr_oof, np.concatenate([Xs, Xm], 1)),
                       ("R4+S5 GBM", N.gbm_oof, np.concatenate([Xs, XR], 1))]:
        o_, d_ = {}, {}
        for h in "AB":
            kw = {"Cs": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)} if "M5" in mn else {}
            o, d, inf, m = fn(XX[tr], y[h][tr], fold[tr], XX[dv], **kw)
            o_[h], d_[h] = o, d
            info[f"{mn}|{h}"], models[(mn, h)] = inf, m
            print(mn, h, inf.get("C", inf.get("grid")), round(inf["oof_auc"], 4), f"{time.time() - t0:.0f}s", flush=True)
        put(mn, o_, d_)
        base_logit[mn] = (np.stack([o_["A"], o_["B"]], 1), np.stack([d_["A"], d_["B"]], 1))
    # attention MIL on M5
    o, d, inf, states = mil_oof(tok, valid, lung, cn, yA, yB, fold, tr, dv)
    info["M5 MIL"] = inf
    print("MIL", inf["wd"], inf["epochs"], f"{time.time() - t0:.0f}s", flush=True)
    import torch
    torch.save(states, os.path.join(OUT, "mil_states.pt"))
    put("M5 5mm中間層 MIL", {"A": o[:, 0], "B": o[:, 1]}, {"A": d[:, 0], "B": d[:, 1]})
    base_logit["M5 5mm中間層 MIL"] = (o, d)
    # best M5 base by OOF (mean of heads) -> stacks
    m5best = max(["M5 5mm中間層 LR", "M5 5mm中間層 MIL"], key=lambda k: N.auroc(yA[tr], oof[k]["A"]) + N.auroc(yB[tr], oof[k]["B"]))
    info["M5 best (OOF)"] = m5best
    for mn, parts in [("S5+M5 堆疊", ["S5 5mm統計 GBM", m5best]),
                      ("R4+S5+M5 堆疊", ["S5 5mm統計 GBM", m5best, "R"]),
                      ("R4+M5 堆疊", [m5best, "R"])]:
        Zo = np.concatenate([base_logit[p][0] if p != "R" else XR[tr] for p in parts], 1)
        Zd = np.concatenate([base_logit[p][1] if p != "R" else XR[dv] for p in parts], 1)
        o_, d_ = {}, {}
        for h in "AB":
            o, dd, inf, m = stack_oof(Zo, Zd, y[h][tr], fold[tr])
            o_[h], d_[h] = o, dd
            info[f"{mn}|{h}"], models[(mn, h)] = inf, m
        put(mn, o_, d_)
    pickle.dump(dict(models=models, info=info, scols=list(S5.columns)), open(os.path.join(OUT, "models_s2.pkl"), "wb"))
    for part, idx, S in (("oof", tr, oof), ("dev", dv, dev)):
        P = pd.DataFrame({"volume": D.vol[ri][idx], "cls3": cls[idx], "status": st[idx]})
        for mn, s in S.items():
            for h in "AB":
                P[f"{mn}|{h}"] = s[h]
        P.to_csv(os.path.join(OUT, f"pred_{part}.csv"), index=False)
    Ro = N.evaluate(oof, cls[tr], st[tr], pid[tr], ref="a RADAR (R4)", seed=0)
    Rd = N.evaluate(dev, cls[dv], st[dv], pid[dv], ref="a RADAR (R4)", seed=1)
    Ro["part"], Rd["part"] = "OOF", "dev"
    pd.concat([Ro, Rd]).to_csv(os.path.join(OUT, "results_s2.csv"), index=False)
    L = [f"# 階段 2：模擬 5 mm 輸入 × TS lung_nodules 中間層特徵 × 肺結節三類（pilot，tag {TAG}）\n",
         f"- 列：pilot 3,500 例中有 5 mm 萃取結果、非 uncertain → train {len(tr)}、dev {len(dv)}；fold＝split.csv。",
         "- NAT＝原生解析度統計（階段 1 特徵，上限）；S5＝5 mm 輸入重算的同一套統計；M5＝5 mm 輸入的中間層特徵"
         f"（全肺 bottleneck／stride-8 池化 {lung.shape[1]} 維＋前 5 候選 token {tok.shape[2]} 維）。",
         "- 頭 A 分數用於 頭A／可能vs陰性；頭 B 分數用於 頭B／確定vs陰性／確定vs absent；Δ＝相對 RADAR R4 的配對差值。",
         "- 超參數只看 train OOF；dev 每個設定只評一次。test_locked、官方 valid 標籤未讀。",
         "\n設定：" + "；".join(f"{k}: {v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'grid'}}" for k, v in info.items()),
         N.md_table(Ro, "train OOF", ref=True), N.md_table(Rd, "dev（只評一次）", ref=True)]
    open(os.path.join(OUT, "results_s2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
