"""Pilot probe: fine lung tokens (MIL) vs current OWL single lobe token, same pilot cases.

Train pilot (3000, split.csv fold = patient-grouped 5-fold) -> OOF; hyper-parameters chosen on OOF only.
Dev pilot (500): model refit on all 3000 train-pilot cases, scored once. test_locked never touched.
Uncertain labels (NaN) are dropped per disease. CI = patient bootstrap 1000x; delta = paired bootstrap vs baseline.

usage: python probe_fine.py cache   |   python probe_fine.py run [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("/media/daikso/Tony/CT-rate/owl18/fine_lung_pilot")
O = P.parent
C = P / "cache"
R = P / "results"
DIS = ["lung_nodule", "emphysema", "bronchiectasis", "pulmonary_fibrotic_sequela"]
ZH = {"lung_nodule": "肺結節", "emphysema": "肺氣腫", "bronchiectasis": "支氣管擴張", "pulmonary_fibrotic_sequela": "纖維化後遺症"}
WIN_EMB = ["baseline", "lung_L-600_W1500", "mediastinal_L40_W400", "bone_L400_W1800"]
BLK = [(0, 64), (64, 192), (192, 448), (448, 512), (512, 640)]   # mean1 mean2 mean3 max1 max2
MIN_NVOX = 64


SUBSET = 0   # >0: smoke test on cases whose tokens already exist (cache_sub/, results_sub*)


def labels():
    d = pd.read_csv(P / "labels_pilot.csv", index_col=0)
    if SUBSET:
        d = d[[(P / "tokens" / "baseline" / f"{i}.npz").exists() for i in d.index]]
        d = d[d.split == "train"].iloc[:SUBSET].copy()
        d.loc[d.index[d.fold == 4], "split"] = "dev"   # smoke only: fold 4 plays dev (no dev tokens yet)
    sp = pd.read_csv(O / "split.csv", usecols=["volume", "split"]).set_index("volume").split
    assert set(sp.loc[d.index]) <= {"train", "dev"}
    return d


def cache():
    C.mkdir(exist_ok=True)
    d = labels()
    ids = list(d.index)
    for wn in ("lung", "baseline"):
        toks, lob, off, nv, cel = [], [], [0], [], []
        for i in ids:
            z = np.load(P / "tokens" / wn / f"{i}.npz")
            m = z["nvox"] >= MIN_NVOX
            toks.append(z["tok"][m]); lob.append(z["lobe"][m]); nv.append(z["nvox"][m]); cel.append(z["cell"][m])
            off.append(off[-1] + int(m.sum()))
        np.save(C / f"tok_{wn}.npy", np.concatenate(toks))
        np.savez(C / f"meta_{wn}.npz", lobe=np.concatenate(lob), nvox=np.concatenate(nv), cell=np.concatenate(cel),
                 off=np.array(off), ids=np.array(ids))
        print(wn, "tokens", off[-1], "per case median", np.median(np.diff(off)), flush=True)
    E = np.zeros((len(ids), 4, 5, 448), np.float32)
    pres = np.zeros((len(ids), 5), bool)
    for j, i in enumerate(ids):
        for w, wk in enumerate(WIN_EMB):
            z = np.load(O / "emb" / wk / f"{i}.npz")
            E[j, w] = z["emb"][:5]
            pres[j] = z["organ_present"][:5]
    np.savez(C / "emb_owl.npz", E=E, pres=pres, ids=np.array(ids))
    print("emb cached", E.shape)


# ---------------------------------------------------------------- metrics
def auc(y, s, w=None):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s, sample_weight=w)


def boot_w(groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    W = np.zeros((n, len(groups)))
    for b in range(n):
        c = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))
        W[b] = c[inv]
    return W


def ci(y, s, BW, s0=None):
    pt = auc(y, s)
    v = np.array([auc(y, s, w) for w in BW])
    out = dict(auc=pt, lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5))
    if s0 is not None:
        v0 = np.array([auc(y, s0, w) for w in BW])
        dv = v - v0
        out.update(d=pt - auc(y, s0), dlo=np.percentile(dv, 2.5), dhi=np.percentile(dv, 97.5))
    return out


# ---------------------------------------------------------------- features
def l2blocks(X, blocks):
    X = X.astype(np.float32).copy()
    for a, b in blocks:
        X[:, a:b] /= np.linalg.norm(X[:, a:b], axis=1, keepdims=True) + 1e-6
    return X


def pooled_feats(tok, off, kind, cols, k=8):
    out = []
    for j in range(len(off) - 1):
        t = tok[off[j]:off[j + 1]][:, cols]
        parts = []
        if "mean" in kind:
            parts.append(t.mean(0))
        if "max" in kind:
            parts.append(t.max(0))
        if "topk" in kind:
            kk = min(k, len(t))
            parts.append(np.sort(t, 0)[-kk:].mean(0))
        if "std" in kind:
            parts.append(t.std(0))
        out.append(np.concatenate(parts))
    return np.stack(out)


def lr_cv(X, y, fold, Xd, Cs=(0.001, 0.003, 0.01, 0.03, 0.1)):
    """standardise in-fold, LR; C by OOF AUROC; refit on all train for dev."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    best = None
    for c in Cs:
        oof = np.zeros(len(y))
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=c, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
            oof[te] = m.decision_function(sc.transform(X[te]))
        a = auc(y, oof)
        if best is None or a > best[0]:
            best = (a, c, oof)
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=best[1], max_iter=3000).fit(sc.transform(X), y)
    return best[2], m.decision_function(sc.transform(Xd)), {"C": best[1]}


# ---------------------------------------------------------------- MIL (torch)
def mil_fit_predict(tok, off, idx_tr, y_tr, idx_te, lobe, kind="attn", epochs=30, seeds=(0, 1, 2), dev="cuda",
                    hid=128, wd=1e-4, lr=5e-4, drop=0.25, k=4, extra=None):
    """tok: [N_tok, D] float16 normalised+standardised; off case offsets. Returns mean logit over seeds for idx_te."""
    import torch
    import torch.nn as nn
    D = tok.shape[1] + 5
    dev = torch.device(dev)
    T = torch.from_numpy(tok).to(dev)                      # fp16 on GPU
    L = torch.nn.functional.one_hot(torch.from_numpy(lobe.astype(np.int64)), 5).half().to(dev)
    ex = None if extra is None else torch.from_numpy(extra.astype(np.float32)).to(dev)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(D, hid), nn.ReLU(), nn.Dropout(drop))
            self.a_v, self.a_u, self.a_w = nn.Linear(hid, 64), nn.Linear(hid, 64), nn.Linear(64, 1)
            self.inst = nn.Linear(hid, 1)
            ne = 0 if ex is None else ex.shape[1]
            self.g = nn.Sequential(nn.Dropout(drop), nn.Linear(ne, 1)) if ne else None
            self.cls = nn.Linear(hid, 1)

        def forward(self, x, m, e=None):              # x [B,T,D], m [B,T] bool
            h = self.f(x)
            if kind == "attn":
                a = self.a_w(torch.tanh(self.a_v(h)) * torch.sigmoid(self.a_u(h))).squeeze(-1)
                a = a.masked_fill(~m, -1e4).softmax(1)
                z = self.cls((a.unsqueeze(-1) * h).sum(1)).squeeze(-1)
            else:                                        # instance scores -> top-k mean
                s = self.inst(h).squeeze(-1).masked_fill(~m, -1e4)
                z = s.topk(k, dim=1).values.mean(1)
            if self.g is not None:
                z = z + self.g(e).squeeze(-1)
            return z

    lens_all = np.diff(off)
    Tmax = int(lens_all.max())
    gidx = np.full((len(lens_all), Tmax), len(tok), np.int64)          # padded row index; len(tok) = zero row
    for i in range(len(lens_all)):
        gidx[i, :lens_all[i]] = np.arange(off[i], off[i + 1])
    G = torch.from_numpy(gidx).to(dev)
    TL = torch.cat([torch.cat([T, L], 1), torch.zeros(1, D, dtype=T.dtype, device=dev)], 0)
    del T, L
    LEN = torch.from_numpy(lens_all).to(dev)

    def batch(ix):
        ixt = torch.as_tensor(ix, device=dev)
        tm = int(LEN[ixt].max())
        g = G[ixt, :tm]
        x = TL[g].float()
        m = torch.arange(tm, device=dev)[None] < LEN[ixt][:, None]
        return x, m, (None if ex is None else ex[ixt])

    preds = []
    yt = torch.tensor(y_tr, dtype=torch.float32, device=dev)
    for sd in seeds:
        torch.manual_seed(sd)
        rng = np.random.default_rng(sd)
        net = Net().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        nsteps = epochs * int(np.ceil(len(idx_tr) / 32))
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=nsteps)
        for ep in range(epochs):
            net.train()
            perm = rng.permutation(len(idx_tr))
            for b0 in range(0, len(perm), 32):
                pb = perm[b0:b0 + 32]
                x, m, e = batch(idx_tr[pb])
                loss = nn.functional.binary_cross_entropy_with_logits(net(x, m, e), yt[pb])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
        net.eval()
        out = []
        with torch.no_grad():
            for b0 in range(0, len(idx_te), 64):
                x, m, e = batch(idx_te[b0:b0 + 64])
                out.append(net(x, m, e).cpu().numpy())
        preds.append(np.concatenate(out))
    return np.mean(preds, 0)


def mil_cv(tok, off, lobe, y, fold, tr_idx, dv_idx, grid, extra=None):
    """tr_idx/dv_idx: case indices (into off) of labelled train / dev cases. grid: list of dicts. choose by OOF."""
    best = None
    for g in grid:
        oof = np.zeros(len(tr_idx))
        for f in np.unique(fold):
            a, b = fold != f, fold == f
            ex = None if extra is None else extra
            oof[b] = mil_fit_predict(tok, off, tr_idx[a], y[a], tr_idx[b], lobe, extra=ex, **g)
        s = auc(y, oof)
        print("   MIL", g, "OOF %.4f" % s, flush=True)
        if best is None or s > best[0]:
            best = (s, g, oof)
    dvs = mil_fit_predict(tok, off, tr_idx, y, dv_idx, lobe, extra=extra, **best[1])
    return best[2], dvs, best[1]


# ---------------------------------------------------------------- main run
def run(quick=False, only=None):
    import torch
    R.mkdir(exist_ok=True)
    d = labels()
    em = np.load(C / "emb_owl.npz")
    if SUBSET:
        d = d.loc[list(em["ids"])]
    ids = list(d.index)
    is_tr = (d.split == "train").values
    assert list(em["ids"]) == ids
    E, pres = em["E"], em["pres"]
    pw = pres[:, None, :, None].astype(np.float32)
    B_lung = (E[:, 1] * pres[..., None]).sum(1) / pres.sum(1, keepdims=True)        # lobe mean, lung window (448)
    B_4w = ((E * pw).sum(2) / pw.sum(2)).reshape(len(ids), -1)                       # 4 windows x lobe mean (1792)
    B_lobes = E[:, 1].reshape(len(ids), -1)                                           # 5 lobes concat lung (2240)
    tk, mt = {}, {}
    for wn in ("lung", "baseline"):
        mt[wn] = np.load(C / f"meta_{wn}.npz")
        assert list(mt[wn]["ids"]) == ids
        tk[wn] = l2blocks(np.load(C / f"tok_{wn}.npy"), BLK)
    off = mt["lung"]["off"]
    lobe = mt["lung"]["lobe"]
    allc = np.arange(640)
    meanc = np.arange(448)
    feats = {
        "B1 現行單 token｜肺窗 5 葉平均（448）": B_lung,
        "B2 現行單 token｜4 窗 5 葉平均（1792）": B_4w,
        "B3 現行 token｜肺窗 5 葉串接（2240）": B_lobes,
        "F1 細 token 肺窗｜mean+max pooling（1280）": pooled_feats(tk["lung"], off, "mean max", allc),
        "F2 細 token 肺窗｜max+top8 pooling（1280）": pooled_feats(tk["lung"], off, "max topk", allc),
        "F3 細 token 肺窗｜mean+max+top8+std（2560）": pooled_feats(tk["lung"], off, "mean max topk std", allc),
        "F4 細 token 肺+基線窗｜mean+max+top8（3840）": np.hstack([pooled_feats(tk["lung"], off, "mean max topk", allc),
                                                       pooled_feats(tk["baseline"], off, "mean max topk", allc)]),
    }
    feats["C1 B2 + F3（合併）"] = np.hstack([B_4w, feats["F3 細 token 肺窗｜mean+max+top8+std（2560）"]])
    # MIL token matrix: lung tokens, z-scored with train-pilot token stats (unsupervised, labels not used)
    trtok = np.concatenate([np.arange(off[j], off[j + 1]) for j in np.where(is_tr)[0]])
    mu, sd = tk["lung"][trtok].mean(0), tk["lung"][trtok].std(0) + 1e-6
    tokz = ((tk["lung"] - mu) / sd).astype(np.float16)
    ex_b2 = None
    # reference: full-scale OWL / stack scores (trained on 21k train), restricted to pilot cases
    refs = {}
    for name, pth in [("R1 既有全量 OWL E2 最佳設定（21k 訓練）", O / "owl_probe/full/runs/E2__sel__stdunit"),
                      ("R2 既有全量 OWL E1 肺窗平均（21k 訓練）", O / "owl_probe/full/runs/E1_lung__mean")]:
        try:
            oo = pd.read_csv(pth / "oof_scores.csv", index_col=0)
            dd = pd.read_csv(pth / "dev_scores.csv", index_col=0)
            refs[name] = pd.concat([oo, dd])
        except Exception as e:  # noqa: BLE001
            print("ref missing", name, e)
    try:
        st = pd.concat([pd.read_csv(O / "owl_probe/full/calibrated/scores_train_oof_prob.csv", index_col=0),
                        pd.read_csv(O / "owl_probe/full/calibrated/scores_dev_prob.csv", index_col=0)])
        refs["R3 既有全量堆疊 RADAR5+OWL（21k 訓練）"] = st
    except Exception as e:  # noqa: BLE001
        print("stack ref missing", e)
    rows, scores = [], {}
    dis = DIS[:1] if quick else DIS
    for dz in dis:
        y_all = d[dz].values
        ok = ~np.isnan(y_all)
        tr = np.where(is_tr & ok)[0]
        dv = np.where(~is_tr & ok)[0]
        y, yd = y_all[tr].astype(int), y_all[dv].astype(int)
        fold = d.fold.values[tr]
        gtr, gdv = d.patient_id.values[tr], d.patient_id.values[dv]
        BWt, BWd = boot_w(gtr, seed=1), boot_w(gdv, seed=2)
        print(f"== {dz}: train {len(tr)} (pos {y.mean():.3f}) dev {len(dv)} (pos {yd.mean():.3f})", flush=True)
        S = {}
        for name, X in feats.items():
            if only and not any(o in name for o in only):
                continue
            t0 = time.time()
            oof, dvs, hp = lr_cv(X[tr], y, fold, X[dv])
            S[name] = (oof, dvs, hp, time.time() - t0)
            print(f"  {name}: OOF {auc(y, oof):.4f} dev {auc(yd, dvs):.4f} {hp}", flush=True)
        grid = [dict(kind="attn", epochs=20), dict(kind="attn", epochs=40), dict(kind="topk", epochs=20, k=4),
                dict(kind="topk", epochs=40, k=8)]
        if quick:
            grid = grid[:1]
        for kind in ("attn", "topk"):
            g = [x for x in grid if x["kind"] == kind]
            if not g:
                continue
            t0 = time.time()
            nm = "M1 細 token 肺窗｜gated attention MIL" if kind == "attn" else "M2 細 token 肺窗｜instance top-k MIL"
            oof, dvs, hp = mil_cv(tokz, off, lobe, y, fold, tr, dv, g)
            S[nm] = (oof, dvs, hp, time.time() - t0)
            print(f"  {nm}: OOF {auc(y, oof):.4f} dev {auc(yd, dvs):.4f} {hp}", flush=True)
        # MIL + current 4-window single token as extra linear input (z-scored with train-pilot stats)
        from sklearn.preprocessing import StandardScaler
        exz = StandardScaler().fit(B_4w[tr]).transform(B_4w).astype(np.float32)
        t0 = time.time()
        g = [dict(kind="attn", epochs=20, wd=1e-3)] if not quick else []
        if g:
            oof, dvs, hp = mil_cv(tokz, off, lobe, y, fold, tr, dv, g, extra=exz)
            S["C2 attention MIL + B2 全域 token"] = (oof, dvs, hp, time.time() - t0)
            print(f"  C2: OOF {auc(y, oof):.4f} dev {auc(yd, dvs):.4f}", flush=True)
        # rank-average late fusion with B2 (weight on OOF)
        from scipy.stats import rankdata, zscore
        b2o, b2d = S["B2 現行單 token｜4 窗 5 葉平均（1792）"][:2]
        mil_key = max([k for k in S if k.startswith(("M", "F"))], key=lambda k: auc(y, S[k][0]))
        mo, md = S[mil_key][:2]
        bw = max(np.linspace(0, 1, 11), key=lambda w: auc(y, w * zscore(mo) + (1 - w) * zscore(b2o)))
        zs = lambda v, ref: (v - ref.mean()) / ref.std()
        S[f"C3 晚期融合 B2 + 最佳細粒度（{mil_key[:2]}, w={bw:.1f}）"] = (bw * zs(mo, mo) + (1 - bw) * zs(b2o, b2o),
                                                                  bw * zs(md, mo) + (1 - bw) * zs(b2d, b2o), {"w": bw}, 0)
        for rn, rdf in refs.items():
            if dz not in rdf.columns:
                continue
            ro, rd = rdf.loc[[ids[i] for i in tr], dz].values, rdf.loc[[ids[i] for i in dv], dz].values
            S[rn] = (ro, rd, {}, 0)
            if rn.startswith("R3"):
                lo = np.log(np.clip(ro, 1e-6, 1 - 1e-6) / (1 - np.clip(ro, 1e-6, 1 - 1e-6)))
                ld = np.log(np.clip(rd, 1e-6, 1 - 1e-6) / (1 - np.clip(rd, 1e-6, 1 - 1e-6)))
                mu_, sd_ = lo.mean(), lo.std()
                w2 = max(np.linspace(0, 1, 11), key=lambda w: auc(y, w * zscore(mo) + (1 - w) * (lo - mu_) / sd_))
                S[f"C4 R3 堆疊 + 最佳細粒度（{mil_key[:2]}, w={w2:.1f}）"] = (
                    w2 * zscore(mo) + (1 - w2) * (lo - mu_) / sd_,
                    w2 * (md - mo.mean()) / mo.std() + (1 - w2) * (ld - mu_) / sd_, {"w": w2}, 0)
        base = S["B1 現行單 token｜肺窗 5 葉平均（448）"]
        base2 = S["B2 現行單 token｜4 窗 5 葉平均（1792）"]
        for name, (oof, dvs, hp, sec) in S.items():
            o = ci(y, oof, BWt, base[0])
            o2 = ci(y, oof, BWt, base2[0])
            dd_ = ci(yd, dvs, BWd, base[1])
            dd2 = ci(yd, dvs, BWd, base2[1])
            rows.append(dict(disease=dz, method=name, n_tr=len(tr), n_dev=len(dv), hp=json.dumps(hp, ensure_ascii=False),
                             oof=o["auc"], oof_lo=o["lo"], oof_hi=o["hi"], oof_d_b1=o["d"], oof_d_b1_lo=o["dlo"], oof_d_b1_hi=o["dhi"],
                             oof_d_b2=o2["d"], oof_d_b2_lo=o2["dlo"], oof_d_b2_hi=o2["dhi"],
                             dev=dd_["auc"], dev_lo=dd_["lo"], dev_hi=dd_["hi"], dev_d_b1=dd_["d"], dev_d_b1_lo=dd_["dlo"], dev_d_b1_hi=dd_["dhi"],
                             dev_d_b2=dd2["d"], dev_d_b2_lo=dd2["dlo"], dev_d_b2_hi=dd2["dhi"], sec=round(sec)))
            scores[(dz, name)] = (oof, dvs)
        pd.DataFrame(rows).to_csv(R / ("results_quick.csv" if quick else "results.csv"), index=False)
    write_md(pd.DataFrame(rows), quick)


def write_md(df, quick):
    f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else f"-{-x:.3f}".replace("0.", ".", 1)
    sg = lambda x: ("+" if x >= 0 else "") + f3(x)
    L = ["# 細粒度肺葉 token pilot 結果", "",
         "train pilot 3000 例（split.csv 既有 patient-grouped 5 fold，OOF）；dev pilot 500 例（全 train pilot 重訓評一次）。"
         "超參數只依 OOF 選。CI＝依病人 bootstrap 1000 次；Δ＝配對 bootstrap 差值，＊＝95% CI 不含 0。test_locked 未讀未抽。",
         "R* 列為既有全量模型（21k train 訓練）在同一批 pilot 例子的分數，僅供參照，與 pilot 3000 例訓練的模型不可直接比。", ""]
    for dz, g in df.groupby("disease", sort=False):
        L += [f"## {ZH.get(dz, dz)}（train n={g.n_tr.iloc[0]}, dev n={g.n_dev.iloc[0]}）", "",
              "| 方法 | 選定 | OOF [95% CI] | OOF Δ vs B1 | OOF Δ vs B2 | dev [95% CI] | dev Δ vs B1 | dev Δ vs B2 |", "|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            st = lambda a, lo, hi: f"{sg(a)} [{sg(lo)}, {sg(hi)}]" + ("＊" if lo > 0 or hi < 0 else "")
            L.append(f"| {r.method} | `{r.hp}` | {f3(r.oof)} [{f3(r.oof_lo)}, {f3(r.oof_hi)}] | {st(r.oof_d_b1, r.oof_d_b1_lo, r.oof_d_b1_hi)} | "
                     f"{st(r.oof_d_b2, r.oof_d_b2_lo, r.oof_d_b2_hi)} | {f3(r.dev)} [{f3(r.dev_lo)}, {f3(r.dev_hi)}] | "
                     f"{st(r.dev_d_b1, r.dev_d_b1_lo, r.dev_d_b1_hi)} | {st(r.dev_d_b2, r.dev_d_b2_lo, r.dev_d_b2_hi)} |")
        L.append("")
    (R / ("results_quick.md" if quick else "results.md")).write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--subset", type=int, default=0)
    a = ap.parse_args()
    if a.subset:
        SUBSET = a.subset
        C = P / "cache_sub"
        R = P / "results_sub"
    cache() if a.cmd == "cache" else run(a.quick)
