#!/usr/bin/env python3
"""nod_mil5 V-series evaluation of one or more runs (val = pilot fold 0, 400 train rows): AUROCs with 95% bootstrap CI
(2,000 case resamples), train-loss trend, attention vs det5v2 candidates (analysis only), time, GPU util.
usage: nm_eval2.py <cfg> [<cfg> ...]   -> tables/veval_<cfg>.json and a combined table on stdout"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_common as C  # noqa: E402
import nm_cover as V  # noqa: E402

B = 2000


def auroc(y, s):
    y = np.asarray(y, float); s = np.asarray(s, float)
    if y.min() == y.max():
        return float("nan")
    o = np.argsort(s, kind="mergesort"); s, y = s[o], y[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, 1 - y); posw = np.bincount(inv, y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


def mets(y, deny, P):
    m2 = np.log(P[:, 2] + 1e-9) - np.log(P[:, 0] + 1e-9)
    k1 = (y == 2) | deny; k2 = (y == 2) | (y == 0)
    return {"確定vs明確否認": auroc(y[k1] == 2, m2[k1]), "確定vs陰性": auroc(y[k2] == 2, m2[k2]),
            "OvR陰性": auroc(y == 0, P[:, 0]), "OvR可能": auroc(y == 1, P[:, 1]), "OvR確定": auroc(y == 2, P[:, 2])}


def with_ci(d):
    y = d.y.values.astype(int); deny = d.deny.values.astype(bool); P = d[["p0", "p1", "p2"]].values
    pt = mets(y, deny, P)
    r = np.random.default_rng(0); bs = {k: [] for k in pt}
    for _ in range(B):
        i = r.integers(0, len(y), len(y))
        for k, v in mets(y[i], deny[i], P[i]).items():
            bs[k].append(v)
    return {k: [round(pt[k], 3), round(float(np.nanpercentile(bs[k], 2.5)), 3), round(float(np.nanpercentile(bs[k], 97.5)), 3)] for k in pt}


def attn(out, which, D):
    AT = np.load(f"{out}/val_att_{which}.npz")
    rows = []
    for v in D.volume:
        if v + "__grid" in AT.files:
            G = AT[v + "__grid"].astype(int)
        else:
            G = np.load(f"{C.ROOT}/work/meta/{v}.npz")["grid"].astype(int)
        a = AT[v].astype(np.float64); assert len(a) == len(G)
        m = np.load(f"{C.ROOT}/work/meta/{v}.npz")
        d = C.load_det(v); sel = d["pmax"] >= 0.5
        if not sel.any():
            continue
        cs, cx, cy = C.det_to_crop({k: x[sel] for k, x in d.items()}, m)
        u = np.zeros(len(G), bool)
        for j in range(sel.sum()):
            u |= V.contain(G, cs[j], cx[j], cy[j], "any")
        if not u.any():
            rows.append(dict(volume=v, inset=False)); continue
        o = np.argsort(-a); N = len(G); k = int(u.sum())
        rows.append(dict(volume=v, inset=True, top1=bool(u[o[0]]), top10=bool(u[o[:10]].any()), ch1=k / N,
                         ch10=1 - np.prod([(N - k - i) / (N - i) for i in range(min(10, N))]) if N > 10 else 1.0,
                         mass=float(a[u].sum() / (k / N))))
    return pd.DataFrame(rows)


def one(cfg):
    out = f"{C.ROOT}/runs/{cfg}"
    H = json.load(open(f"{out}/hist.json")); h = pd.DataFrame(H["hist"])
    coh = pd.read_csv(f"{C.ROOT}/work/cohort_pilot.csv")[["volume", "y", "deny"]]
    J = dict(cfg=cfg, args=json.load(open(f"{out}/args.json")), best_epoch=H["best_epoch"], epochs=int(h.epoch.max()))
    tl = h.train_loss.values
    J["train_loss_first3_last3"] = [round(float(tl[:3].mean()), 4), round(float(tl[-3:].mean()), 4)]
    J["train_loss_curve"] = [round(float(x), 3) for x in tl]
    for which in ("last", "best"):
        d = pd.read_csv(f"{out}/val_pred_{which}.csv")
        J[which] = with_ci(d)
        A = attn(out, which, d[d.y == 2])
        Ai = A[A.inset]
        J[f"attn_{which}_def"] = dict(cases=int(len(A)), nodule_in_bag=round(float(A.inset.mean()), 3),
                                      top1=round(float(Ai.top1.mean()), 3), chance_top1=round(float(Ai.ch1.mean()), 3),
                                      top10=round(float(Ai.top10.mean()), 3), chance_top10=round(float(Ai.ch10.mean()), 3),
                                      mass_ratio_median=round(float(Ai.mass.median()), 2))
        A0 = attn(out, which, d[d.deny.astype(bool)])
        A0i = A0[A0.inset] if len(A0) else A0
        J[f"attn_{which}_deny_mass_ratio_median"] = round(float(A0i.mass.median()), 2) if len(A0i) else None
    J["epoch_sec_mean"] = round(float(h.epoch_sec.mean()), 1); J["img_per_s"] = round(float(h.img_per_s.median()))
    if "val_sec" in h:
        J["val_sec_mean"] = round(float(h.val_sec.dropna().mean()), 1)
    g = f"{C.ROOT}/logs/gpu_{cfg}.csv"
    if os.path.exists(g):
        u = pd.read_csv(g, header=None)[1].str.replace("%", "").astype(float)
        J["gpu_util_mean_all"] = round(float(u.mean()), 1); J["gpu_util_mean_active"] = round(float(u[u > 0].mean()), 1)
    for l in open(f"{C.ROOT}/logs/train_done.txt"):
        if l.startswith(cfg + " "):
            J["wall"] = l.strip()
    json.dump(J, open(f"{C.ROOT}/tables/veval_{cfg}.json", "w"), indent=1, ensure_ascii=False)
    return J


if __name__ == "__main__":
    for c in sys.argv[1:]:
        J = one(c)
        print(json.dumps({k: v for k, v in J.items() if k != "args"}, ensure_ascii=False))
