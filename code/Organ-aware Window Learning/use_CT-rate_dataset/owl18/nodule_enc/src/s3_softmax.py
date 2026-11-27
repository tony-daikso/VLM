#!/usr/bin/env python3
"""第 3 步（主模型）：單一三類 softmax（陰性／可能／確定），全量 train 5-fold OOF，模擬 5 mm 輸入。

Labels: a = cls3 (v1); b..e = cls_v2 (130 size-unstated mass / tumour / metastasis positives -> 確定; 可能 keeps the
size-unstated cases, nothing masked except uncertain).  Folds = split.csv fold; every choice on train OOF only.
Bases (multiclass, OOF log-probabilities): S5 GBM multiclass, M5 multinomial LR (GPU), d1 GBM multiclass on
S5 + PCA64(M5) + size-sorted top-3 candidates + R4 + cross, d2 GPU MLP (softmax) on S5 + M5 + R4 + cross.
Stack: multinomial LR over base log-probs + R4 logits (A, B) [+ 17 cross logits]; base hyper-parameters chosen on OOF
OvR-macro AUROC, stack C chosen on the OOF main metric.
Scores: P(確定) for 確定 vs absent (main) / vs 明確否認 / vs 全部陰性 / 頭B; 1 - P(陰性) for 頭A; OvR macro AUROC;
3x3 confusion + quadratic weighted kappa with the decision rule (argmax vs OOF-Youden cumulative thresholds) picked on
OOF.  Controls: cumulative two-head results from s3_full.py (s3/pred_oof.csv), and the dedicated 確定 vs absent head (e).
dev: only with --dev <config> (once, final pick).  test_locked never read.
usage: python s3_softmax.py [--dev NAME]
"""
import argparse
import json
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

OUT = F.OUT
CACHE = F.CACHE
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def logsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def macro_ovr(y, lp):
    ok = ~np.isnan(y)
    return float(np.mean([N.auroc((y[ok] == k).astype(float), lp[ok, k]) for k in range(3)]))


# ------------------------------------------------------------------ multiclass learners (y: float 0/1/2, NaN masked)
def gpu_mlr(Xtr, ytr, Xte_list, C, iters=300):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-6
    f = lambda X: torch.tensor(np.nan_to_num((X - mu) / sd), dtype=torch.float32, device=dev)
    X, y = f(Xtr), torch.tensor(ytr.astype(int), device=dev)
    n = len(y)
    W = torch.zeros(X.shape[1], 3, device=dev, requires_grad=True)
    b = torch.zeros(3, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-6)

    def clo():
        opt.zero_grad()
        lo = torch.nn.functional.cross_entropy(X @ W + b, y) + (W * W).sum() / (2 * C * n)
        lo.backward()
        return lo
    opt.step(clo)
    with torch.no_grad():
        outs = [torch.log_softmax(f(Z) @ W + b, 1).cpu().numpy() for Z in Xte_list]
    return outs, dict(mu=mu, sd=sd, W=W.detach().cpu().numpy(), b=b.detach().cpu().numpy(), C=C)


def mc_lr_oof(X, y, fold, tr, dv, Cs):
    best = None
    for C in Cs:
        oof = np.zeros((len(tr), 3))
        for k in np.unique(fold[tr]):
            fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
            te = np.where(fold[tr] == k)[0]
            oof[te] = gpu_mlr(X[fi], y[fi], [X[tr[te]]], C)[0][0]
        a = macro_ovr(y[tr], oof)
        if best is None or a > best[0]:
            best = (a, C, oof)
    fi = tr[~np.isnan(y[tr])]
    (d,), m = gpu_mlr(X[fi], y[fi], [X[dv]], best[1])
    return best[2], d, {"C": best[1], "oof_macro": best[0]}, m


def mc_gbm_oof(X, y, fold, tr, dv, grid=F.GBM_GRID):
    from joblib import Parallel, delayed
    from sklearn.ensemble import HistGradientBoostingClassifier
    mk = lambda g: HistGradientBoostingClassifier(min_samples_leaf=40, l2_regularization=1.0, random_state=0, **g)

    def one(g, k):
        fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
        te = np.where(fold[tr] == k)[0]
        return te, np.log(np.clip(mk(g).fit(X[fi], y[fi].astype(int)).predict_proba(X[tr[te]]), 1e-7, 1))
    best = None
    for g in grid:
        oof = np.zeros((len(tr), 3))
        for te, p in Parallel(n_jobs=5)(delayed(one)(g, k) for k in np.unique(fold[tr])):
            oof[te] = p
        a = macro_ovr(y[tr], oof)
        if best is None or a > best[0]:
            best = (a, g, oof)
    fi = tr[~np.isnan(y[tr])]
    m = mk(best[1]).fit(X[fi], y[fi].astype(int))
    return best[2], np.log(np.clip(m.predict_proba(X[dv]), 1e-7, 1)), {"grid": best[1], "oof_macro": best[0]}, m


def mc_mlp_oof(X, y, fold, tr, dv, h=256, wds=(1e-3, 1e-2), epochs=(10, 25, 50), seeds=(0, 1, 2)):
    import torch
    import torch.nn as nn
    dev = "cuda"

    def run(fi, te_list, wd, eps, seed):
        torch.manual_seed(seed)
        mu, sd = np.nanmean(X[fi], 0), np.nanstd(X[fi], 0) + 1e-6
        f = lambda ix: torch.tensor(np.nan_to_num((X[ix] - mu) / sd), dtype=torch.float32, device=dev)
        Xt, yt = f(fi), torch.tensor(y[fi].astype(int), device=dev)
        net = nn.Sequential(nn.Dropout(0.1), nn.Linear(X.shape[1], h), nn.GELU(), nn.Dropout(0.3), nn.Linear(h, 3)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        out = {}
        for ep in range(1, max(eps) + 1):
            net.train()
            perm = torch.randperm(len(fi), device=dev)
            for i in range(0, len(fi), 256):
                bb = perm[i:i + 256]
                opt.zero_grad()
                nn.functional.cross_entropy(net(Xt[bb]), yt[bb]).backward()
                opt.step()
            if ep in eps:
                net.eval()
                with torch.no_grad():
                    out[ep] = [torch.softmax(net(f(ix)), 1).cpu().numpy() for ix in te_list]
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
            a = macro_ovr(y[tr], lp)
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


def main_metric(Z, idx, p2):
    c, st = Z["cls_v2"][idx], Z["status"][idx]
    k = (c == 2) | (st == "absent")
    return N.auroc((c[k] == 2).astype(float), p2[k])


# ------------------------------------------------------------------ 3-class decision / metrics
def decide(lp, rule):
    if rule["kind"] == "argmax":
        return lp.argmax(1)
    P = np.exp(lp)
    return np.where(P[:, 2] >= rule["tB"], 2, np.where(1 - P[:, 0] >= rule["tA"], 1, 0))


def pick_rule(y, lp):
    """on OOF: argmax vs cumulative Youden thresholds (tA on 1-P0 any-vs-neg, tB on P2 def-vs-rest); pick by QWK."""
    from sklearn.metrics import roc_curve
    ok = ~np.isnan(y)
    yy, P = y[ok].astype(int), np.exp(lp[ok])
    def yd(t, s):
        fpr, tpr, thr = roc_curve(t, s)
        return float(thr[int(np.argmax(tpr - fpr))])
    rules = [{"kind": "argmax"}, {"kind": "youden", "tA": yd((yy >= 1).astype(int), 1 - P[:, 0]), "tB": yd((yy == 2).astype(int), P[:, 2])}]
    sc = [N.C3.qwk(yy, decide(lp[ok], r)) for r in rules]
    r = dict(rules[int(np.argmax(sc))])
    r["qwk_oof_argmax"], r["qwk_oof_youden"] = sc
    return r


def three_class(y, lp, rule):
    ok = ~np.isnan(y)
    yy, yh = y[ok].astype(int), decide(lp[ok], rule)
    return dict(macro=macro_ovr(y, lp), qwk=N.C3.qwk(yy, yh), conf=N.C3.confusion(yy, yh).tolist())


def conf_md(C):
    nm = ["陰性", "可能", "確定"]
    L = ["| 真實＼預測 | 陰性 | 可能 | 確定 | 敏感度 |", "|---|---|---|---|---|"]
    C = np.array(C)
    for i in range(3):
        L.append(f"| {nm[i]} | " + " | ".join(str(v) for v in C[i]) + f" | {C[i, i] / max(C[i].sum(), 1):.3f} |")
    L.append("| PPV | " + " | ".join(f"{C[i, i] / max(C[:, i].sum(), 1):.3f}" for i in range(3)) + " | |")
    return "\n".join(L)


def extra_md(Z, idx, lp, rule):
    """4x3 confusion (陰性 split into absent / unmentioned) and the 5 mm detector summary of 確定 cases predicted 陰性."""
    c, st = Z["cls_v2"][idx], Z["status"][idx]
    ok = ~np.isnan(c)
    yh = decide(lp, rule)
    rows = [("陰性·absent", ok & (c == 0) & (st == "absent")), ("陰性·unmentioned", ok & (c == 0) & (st == "unmentioned")),
            ("可能", ok & (c == 1)), ("確定", ok & (c == 2))]
    L = ["| 真實＼預測 | 陰性 | 可能 | 確定 | n |", "|---|---|---|---|---|"]
    for nm, m in rows:
        cnt = np.bincount(yh[m], minlength=3)
        L.append(f"| {nm} | " + " | ".join(f"{v}（{v / max(m.sum(), 1):.1%}）" for v in cnt) + f" | {int(m.sum())} |")
    sc = list(Z["scols"])
    S = Z["S5"][idx]
    n_det, maxd, n5 = S[:, sc.index("nod_n")], S[:, sc.index("nod_maxd")], S[:, sc.index("nod_n_ge5")]
    def summ(m):
        k = int(m.sum())
        if k == 0:
            return "0 例"
        q = np.percentile(maxd[m], [25, 50, 75, 90])
        return (f"{k} 例；5 mm 偵測器有任何偵測 {np.mean(n_det[m] > 0):.1%}、有 ≥5 mm 偵測 {np.mean(n5[m] > 0):.1%}；"
                f"最大徑（無偵測記 0）P25/中位/P75/P90 = {q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}/{q[3]:.1f} mm")
    d2 = ok & (c == 2)
    L += ["", "「確定」的 5 mm 偵測摘要：",
          f"- 被判成陰性：{summ(d2 & (yh == 0))}",
          f"- 被判成可能：{summ(d2 & (yh == 1))}",
          f"- 判對（確定）：{summ(d2 & (yh == 2))}"]
    return "\n".join(L)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="")
    a = ap.parse_args()
    assert not (F.SMOKE and a.dev)
    Z = F.load()
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    fold = Z["fold"]
    say("rows train", len(tr), "dev", len(dv))
    ok = np.ones(len(Z["vol"]), bool)
    Xs = S2.log1p_nonneg(Z["S5"].astype(float), ok)
    Xm = S2.m5_flat(Z["lung"], Z["tok"], Z["valid"], Z["cn"])
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    XC = Z["cross"].astype(float)
    Y = {"v1": Z["cls3"], "v2": Z["cls_v2"]}
    pf = os.path.join(CACHE, "bases_mc.pkl")
    BS = pickle.load(open(pf, "rb")) if os.path.exists(pf) else {}

    def base(name, fn, X, yk, **kw):
        k = f"{name}|{yk}"
        if k not in BS:
            o, d, inf, m = fn(X, Y[yk], fold, tr, dv, **kw)
            BS[k] = dict(oof=o, dev=d, info=inf)
            pickle.dump(m, open(os.path.join(CACHE, f"mcmodel_{k.replace('|', '__').replace(' ', '_')}.pkl"), "wb"))
            pickle.dump(BS, open(pf, "wb"))
            say("base", k, {kk: vv for kk, vv in inf.items()})
        return BS[k]

    R = {}

    def stack(name, parts, yk, extra=None, Cs=(0.003, 0.01, 0.03, 0.1, 1.0)):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        cols = []
        for p in parts:
            v = np.zeros((len(Z["vol"]), 3))
            v[tr], v[dv] = BS[p]["oof"], BS[p]["dev"]
            cols.append(v)
        cols.append(XR)
        if extra is not None:
            cols.append(extra)
        X = np.concatenate(cols, 1)
        y = Y[yk]
        mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        best = None
        for C in Cs:
            oof = np.zeros((len(tr), 3))
            for k in np.unique(fold[tr]):
                fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
                te = np.where(fold[tr] == k)[0]
                oof[te] = mk(C).fit(X[fi], y[fi].astype(int)).predict_log_proba(X[tr[te]])
            sc = main_metric(Z, tr, oof[:, 2])
            if best is None or sc > best[0]:
                best = (sc, C, oof)
        fi = tr[~np.isnan(y[tr])]
        m = mk(best[1]).fit(X[fi], y[fi].astype(int))
        pickle.dump(m, open(os.path.join(CACHE, f"mcstack_{name.split()[0]}.pkl"), "wb"))
        R[name] = dict(oof=best[2], dev=m.predict_log_proba(X[dv]), info={"C": best[1], "oof_main": best[0], "parts": parts, "cross": extra is not None})
        say("stack", name, R[name]["info"]["C"], round(best[0], 4))

    def single(name, key):
        R[name] = dict(oof=BS[key]["oof"], dev=BS[key]["dev"], info=BS[key]["info"])

    MCs = (1e-4, 3e-4, 1e-3, 3e-3)
    # a: pilot recipe on full data, v1 labels
    base("S5gbm", mc_gbm_oof, Xs, "v1"); base("M5lr", mc_lr_oof, Xm, "v1", Cs=MCs)
    stack("a 全量・pilot 配方（softmax，v1 標籤）", ["S5gbm|v1", "M5lr|v1"], "v1")
    # b: labels v2
    base("S5gbm", mc_gbm_oof, Xs, "v2"); base("M5lr", mc_lr_oof, Xm, "v2", Cs=MCs)
    stack("b +標籤 v2", ["S5gbm|v2", "M5lr|v2"], "v2")
    # c: + 17 cross logits
    stack("c +17 類交叉分數", ["S5gbm|v2", "M5lr|v2"], "v2", extra=XC)
    # d: model forms
    fp = os.path.join(CACHE, "pca_m5.npz")
    if os.path.exists(fp):
        P = np.load(fp)["P"]
    else:
        from sklearn.decomposition import PCA
        mu, sd = Xm[tr].mean(0), Xm[tr].std(0) + 1e-6
        pca = PCA(64, random_state=0).fit((Xm[tr] - mu) / sd)
        P = pca.transform((Xm - mu) / sd).astype(np.float32)
        np.savez(fp, P=P, evr=pca.explained_variance_ratio_)
        pickle.dump(dict(pca=pca, mu=mu, sd=sd), open(os.path.join(CACHE, "pca_m5.pkl"), "wb"))
    g = Z["tok"][:, :, 768:]
    eq = np.where(Z["valid"], Z["tok"][:, :, 770], -1)
    order = np.argsort(-eq, 1)[:, :3]
    tk = np.take_along_axis(np.concatenate([Z["tok"][:, :, :32], g], 2), order[:, :, None], 1).reshape(len(eq), -1)
    XD = np.concatenate([Xs, P, tk, XR, XC], 1)
    XM = np.concatenate([Xs, Xm, XR, XC], 1)
    base("d1gbm", mc_gbm_oof, XD, "v2"); single("d1 GBM 多類[S5+PCA64(M5)+top3 依大小+R4+交叉]", "d1gbm|v2")
    base("d2mlp", mc_mlp_oof, XM, "v2"); single("d2 MLP softmax[S5+M5+R4+交叉]", "d2mlp|v2")
    base("d4lr", mc_lr_oof, XM, "v2", Cs=MCs); single("d4 多項 LR 單層[S5+M5+R4+交叉]", "d4lr|v2")
    stack("d3 堆疊[c＋d1＋d2]", ["S5gbm|v2", "M5lr|v2", "d1gbm|v2", "d2mlp|v2"], "v2", extra=XC)
    # supplementary bases from s3_more.py (block-wise M5 LR, attention-MIL), when present in the cache
    blk = ["M5blk_lung|v2", "M5blk_top1|v2", "M5blk_max|v2"]
    if all(k in BS for k in blk):
        stack("f2b 堆疊[b＋區塊 M5 LR]", ["S5gbm|v2", "M5lr|v2"] + blk, "v2")
    if "MIL|v2" in BS:
        stack("f3b 堆疊[b＋attention-MIL]", ["S5gbm|v2", "M5lr|v2", "MIL|v2"], "v2")
    # ---------------- evaluation
    sm = {k: {"A": 1 - np.exp(v["oof"][:, 0]), "B": np.exp(v["oof"][:, 2])} for k, v in R.items()}
    models = {"RADAR R4（對照）": {"A": Z["R4A"][tr], "B": Z["R4B"][tr]}}
    models.update(sm)
    cp = os.path.join(OUT, "pred_oof.csv")      # cumulative two-head controls + dedicated head (s3_full.py)
    if os.path.exists(cp):
        Cdf = pd.read_csv(cp).set_index("volume").loc[Z["vol"][tr]]
        for nm in ["a 全量・pilot 配方", "b +標籤v2", "c +17類交叉分數", "e1 專用頭（確定 vs absent）堆疊"]:
            if f"{nm}|A" in Cdf.columns:
                models[f"對照・累積雙頭 {nm}"] = {"A": Cdf[f"{nm}|A"].values, "B": Cdf[f"{nm}|B"].values}
    ref = "a 全量・pilot 配方（softmax，v1 標籤）"
    Ro = F.evaluate(models, Z, tr, ref, 0)
    Ro["part"] = "OOF"
    Ro.to_csv(os.path.join(OUT, "results_softmax_oof.csv"), index=False)
    pred = pd.DataFrame({"volume": Z["vol"][tr], "cls_v2": Z["cls_v2"][tr], "status": Z["status"][tr]})
    for k, v in R.items():
        for j in range(3):
            pred[f"{k}|logp{j}"] = v["oof"][:, j]
    pred.to_csv(os.path.join(OUT, "pred_softmax_oof.csv"), index=False)
    tl = [t[0] for t in F.tasks(Z, tr)]
    L = ["# 第 3 步（主模型：單一三類 softmax）全量 train 5-fold OOF，模擬 5 mm\n",
         f"- train {len(tr)}（uncertain 排除）；fold＝split.csv；基底超參數依 OOF OvR macro、堆疊 C 依 OOF 主指標；Δ＝相對 a（softmax）的配對差值。",
         "- softmax 模型：P(確定) 用於主指標／次要／頭B；1−P(陰性) 用於頭A。累積雙頭與專用頭只當對照。",
         "\n### train OOF\n", "| 設定 | " + " | ".join(tl) + " | OvR macro | QWK（規則） |", "|---" * (len(tl) + 3) + "|"]
    rules = {}
    for mn in models:
        d = Ro[Ro.model == mn].set_index("task")
        cells = []
        for t in tl:
            x = d.loc[t]
            s = f"{N.fm(x.auroc)} [{N.fm(x.lo)},{N.fm(x.hi)}]"
            if "d" in d.columns and not pd.isna(x.get("d", np.nan)):
                s += f"<br>Δ{x.d:+.3f} [{x.d_lo:+.3f},{x.d_hi:+.3f}]"
            cells.append(s)
        if mn in R:
            y = Z["cls_v2"][tr]
            rules[mn] = pick_rule(y, R[mn]["oof"])
            tc = three_class(y, R[mn]["oof"], rules[mn])
            cells += [N.fm(tc["macro"]), f"{tc['qwk']:.3f}（{rules[mn]['kind']}）"]
            R[mn]["three_oof"] = tc
        else:
            cells += ["–", "–"]
        L.append(f"| {mn} | " + " | ".join(cells) + " |")
    n = Ro.drop_duplicates("task").set_index("task")
    L.append("\n例數（陽性／陰性）：" + "；".join(f"{t} {n.loc[t, 'n_pos']}／{n.loc[t, 'n_neg']}" for t in tl))
    L.append("\n設定：" + "；".join(f"{k}: {json.dumps(v['info'], default=str, ensure_ascii=False)}" for k, v in R.items()))
    L.append("\n基底：" + "；".join(f"{k}: {json.dumps(v['info'], default=str, ensure_ascii=False)}" for k, v in BS.items()))
    best = max(R, key=lambda k: R[k]["info"].get("oof_main", main_metric(Z, tr, np.exp(R[k]["oof"][:, 2]))))
    L.append(f"\n**依 OOF 主指標最佳的 softmax 設定：{best}**")
    for mn in [best]:
        L += [f"\n#### {mn}：OOF 3×3 混淆矩陣（規則 {rules[mn]}；最後一欄＝各類 recall，最後一列＝各類 PPV）\n", conf_md(R[mn]["three_oof"]["conf"]),
              "\nOOF 4×3（陰性拆 absent／unmentioned）：\n", extra_md(Z, tr, R[mn]["oof"], rules[mn])]
        op = F.oper(Z, tr, dv, np.exp(R[mn]["oof"][:, 2]), None)
        L.append(f"\n主指標子集 OOF Youden 閾值 P(確定)≥{op['thr']:.3f}：recall {op['OOF']['recall']:.3f}／特異度 {op['OOF']['spec']:.3f}／PPV {op['OOF']['ppv']:.3f}")
    if a.dev:
        assert a.dev in R, a.dev
        v = R[a.dev]
        dm = {"RADAR R4（對照）": {"A": Z["R4A"][dv], "B": Z["R4B"][dv]},
              ref: {"A": 1 - np.exp(R[ref]["dev"][:, 0]), "B": np.exp(R[ref]["dev"][:, 2])},
              a.dev: {"A": 1 - np.exp(v["dev"][:, 0]), "B": np.exp(v["dev"][:, 2])}}
        Rd = F.evaluate(dm, Z, dv, ref, 1)
        Rd["part"] = "dev"
        Rd.to_csv(os.path.join(OUT, "results_softmax_dev_final.csv"), index=False)
        y = Z["cls_v2"][dv]
        rule = rules[a.dev]
        tc = three_class(y, v["dev"], rule)
        op = F.oper(Z, tr, dv, np.exp(v["oof"][:, 2]), np.exp(v["dev"][:, 2]))
        L += [f"\n### dev（只評一次；最終設定：{a.dev}；同列 RADAR 與 a 作對照）\n", "| 設定 | " + " | ".join(tl) + " |", "|---" * (len(tl) + 1) + "|"]
        for mn in dm:
            d = Rd[Rd.model == mn].set_index("task")
            L.append(f"| {mn} | " + " | ".join(f"{N.fm(d.loc[t].auroc)} [{N.fm(d.loc[t].lo)},{N.fm(d.loc[t].hi)}]"
                                              + (f"<br>Δ{d.loc[t].d:+.3f} [{d.loc[t].d_lo:+.3f},{d.loc[t].d_hi:+.3f}]" if "d" in d.columns and not pd.isna(d.loc[t].get("d", np.nan)) else "")
                                              for t in tl) + " |")
        L += [f"\ndev 三類：OvR macro {tc['macro']:.3f}；QWK {tc['qwk']:.3f}（OOF 選的規則 {rule['kind']}）\n", conf_md(tc["conf"]),
              "\ndev 4×3（陰性拆 absent／unmentioned）：\n", extra_md(Z, dv, v["dev"], rule),
              f"\n主指標子集（OOF 閾值 {op['thr']:.3f}）dev：recall {op['dev']['recall']:.3f}／特異度 {op['dev']['spec']:.3f}／PPV {op['dev']['ppv']:.3f}"]
        pd.DataFrame({"volume": Z["vol"][dv], **{f"logp{j}": v["dev"][:, j] for j in range(3)}}).to_csv(os.path.join(OUT, "pred_softmax_dev_final.csv"), index=False)
        json.dump(dict(config=a.dev, rule=rule, info=v["info"]), open(os.path.join(OUT, "final_config.json"), "w"), ensure_ascii=False, default=str, indent=1)
    fn = "results_softmax_dev.md" if a.dev else "results_softmax.md"
    open(os.path.join(OUT, fn), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    say("done")


if __name__ == "__main__":
    main()
