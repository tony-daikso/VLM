#!/usr/bin/env python3
"""pilot 3,500（train 3,000／dev 500，模擬 5 mm）單一三類 softmax head — 等全量萃取時的快速版（使用者 11-16 要求）。

Labels v2 (cls_v2: 130 size-unstated mass / tumour / metastasis -> 確定; size-unstated stay 可能; uncertain masked).
Feature sets: (1) RADAR R4 only  (2) 5 mm stats + intermediate (S5 + M5)  (3) R4 + S5 + M5.
Models per set (choose on train OOF main metric = P(確定) 確定 vs absent):
  LR  multinomial logistic: set 1 on R4 logits; sets 2/3 = multinomial-LR stack over the S5-GBM-multiclass and
      M5-multinomial-LR base log-probs (+ R4 logits)
  GBM multiclass: set 1 on R4 logits; sets 2/3 on S5 + PCA64(M5) (+ R4 logits)
Reports OOF (CI) for all; dev once for the single final config (best OOF in set 3).  Data = s3_smoke cache (pilot rows).
Compared with the stage-2 cumulative two-head stack (pilot; 確定 vs absent .874 under v1 labels).
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

os.environ["NE_S3_SMOKE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ne_common as N  # noqa: E402
import s2_eval as S2  # noqa: E402
import s3_full as F  # noqa: E402
import s3_softmax as M  # noqa: E402

OUT = os.path.join(N.NE, "s3_pilot_softmax")


def main():
    os.makedirs(OUT, exist_ok=True)
    Z = F.load()
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    fold = Z["fold"]
    y = Z["cls_v2"]
    ok = np.ones(len(Z["vol"]), bool)
    Xs = S2.log1p_nonneg(Z["S5"].astype(float), ok)
    Xm = S2.m5_flat(Z["lung"], Z["tok"], Z["valid"], Z["cn"])
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    BS = pickle.load(open(os.path.join(F.CACHE, "bases_mc.pkl"), "rb"))
    for k in ("S5gbm|v2", "M5lr|v2"):
        assert k in BS, k
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mu, sd = Xm[tr].mean(0), Xm[tr].std(0) + 1e-6
    P = PCA(64, random_state=0).fit((Xm[tr] - mu) / sd).transform((Xm - mu) / sd)

    def basecol(k):
        v = np.zeros((len(Z["vol"]), 3))
        v[tr], v[dv] = BS[k]["oof"], BS[k]["dev"]
        return v

    def fit_lr(X, Cs=(0.003, 0.01, 0.03, 0.1, 1.0)):
        mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        best = None
        for C in Cs:
            oof = np.zeros((len(tr), 3))
            for k in np.unique(fold[tr]):
                fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
                te = np.where(fold[tr] == k)[0]
                oof[te] = mk(C).fit(X[fi], y[fi].astype(int)).predict_log_proba(X[tr[te]])
            sc = M.main_metric(Z, tr, oof[:, 2])
            if best is None or sc > best[0]:
                best = (sc, C, oof)
        fi = tr[~np.isnan(y[tr])]
        m = mk(best[1]).fit(X[fi], y[fi].astype(int))
        return dict(oof=best[2], dev=m.predict_log_proba(X[dv]), info={"model": "multinomial LR", "C": best[1], "oof_main": best[0]}, m=m)

    def fit_gbm(X):
        grid = [dict(max_depth=2, learning_rate=0.05, max_iter=300), dict(max_depth=3, learning_rate=0.05, max_iter=300),
                dict(max_depth=3, learning_rate=0.03, max_iter=600)]
        mk = lambda g: HistGradientBoostingClassifier(min_samples_leaf=40, l2_regularization=1.0, random_state=0, **g)
        best = None
        for g in grid:
            oof = np.zeros((len(tr), 3))
            for k in np.unique(fold[tr]):
                fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
                te = np.where(fold[tr] == k)[0]
                oof[te] = np.log(np.clip(mk(g).fit(X[fi], y[fi].astype(int)).predict_proba(X[tr[te]]), 1e-7, 1))
            sc = M.main_metric(Z, tr, oof[:, 2])
            if best is None or sc > best[0]:
                best = (sc, g, oof)
        fi = tr[~np.isnan(y[tr])]
        m = mk(best[1]).fit(X[fi], y[fi].astype(int))
        return dict(oof=best[2], dev=np.log(np.clip(m.predict_proba(X[dv]), 1e-7, 1)), info={"model": "GBM multiclass", "grid": best[1], "oof_main": best[0]}, m=m)

    stk = np.concatenate([basecol("S5gbm|v2"), basecol("M5lr|v2")], 1)
    R = {"1 R4 單獨｜LR": fit_lr(XR), "1 R4 單獨｜GBM": fit_gbm(XR),
         "2 5mm 統計＋中間層｜LR（堆疊）": fit_lr(stk), "2 5mm 統計＋中間層｜GBM": fit_gbm(np.concatenate([Xs, P], 1)),
         "3 R4＋5mm 統計＋中間層｜LR（堆疊）": fit_lr(np.concatenate([stk, XR], 1)), "3 R4＋5mm 統計＋中間層｜GBM": fit_gbm(np.concatenate([Xs, P, XR], 1))}
    pickle.dump({k: {kk: vv for kk, vv in v.items()} for k, v in R.items()}, open(os.path.join(OUT, "models_preds.pkl"), "wb"))
    models = {k: {"A": 1 - np.exp(v["oof"][:, 0]), "B": np.exp(v["oof"][:, 2])} for k, v in R.items()}
    cp = os.path.join(F.OUT, "pred_oof.csv")
    if os.path.exists(cp):
        C = pd.read_csv(cp).set_index("volume").loc[Z["vol"][tr]]
        nm = "a 全量・pilot 配方"
        models["對照：階段 2 累積雙頭（R4＋S5＋M5，v1 標籤訓練）"] = {"A": C[f"{nm}|A"].values, "B": C[f"{nm}|B"].values}
    ref = "對照：階段 2 累積雙頭（R4＋S5＋M5，v1 標籤訓練）"
    Ro = F.evaluate(models, Z, tr, ref if ref in models else None, 0)
    Ro.to_csv(os.path.join(OUT, "results_oof.csv"), index=False)
    tl = [t[0] for t in F.tasks(Z, tr)]
    L = ["# pilot 3,500 單一三類 softmax head（模擬 5 mm，標籤 v2）\n",
         f"- train {len(tr)}／dev {len(dv)}（uncertain 排除）；fold＝split.csv；每組特徵在 LR 與 GBM 間、及超參數，皆依 OOF 主指標（P(確定) 的確定 vs absent）選。",
         "- softmax：P(確定) 用於主指標／次要／頭B；1−P(陰性) 用於頭A。Δ＝相對階段 2 累積雙頭（同一 pilot、同一 v2 評估子集）的配對差值。",
         "- 注意：階段 2 報的 .874 是 v1 評估子集（確定 3,078 定義）；在 v2 評估子集（含 130 例腫塊）上同一模型是下表對照列的數值。",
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
            rules[mn] = M.pick_rule(y[tr], R[mn]["oof"])
            tc = M.three_class(y[tr], R[mn]["oof"], rules[mn])
            R[mn]["tc"] = tc
            cells += [N.fm(tc["macro"]), f"{tc['qwk']:.3f}（{rules[mn]['kind']}）"]
        else:
            cells += ["–", "–"]
        L.append(f"| {mn} | " + " | ".join(cells) + " |")
    n = Ro.drop_duplicates("task").set_index("task")
    L.append("\n例數（陽性／陰性）：" + "；".join(f"{t} {n.loc[t, 'n_pos']}／{n.loc[t, 'n_neg']}" for t in tl))
    L.append("\n設定：" + "；".join(f"{k}: {json.dumps(v['info'], default=str, ensure_ascii=False)}" for k, v in R.items()))
    final = max([k for k in R if k.startswith("3")], key=lambda k: R[k]["info"]["oof_main"])
    L += [f"\n**最終設定（第 3 組中 OOF 主指標最佳）：{final}**",
          f"\n#### OOF 3×3（規則 {rules[final]}；最後一欄＝各類 recall，最後一列＝各類 PPV）\n", M.conf_md(R[final]["tc"]["conf"]),
          "\nOOF 4×3（陰性拆 absent／unmentioned）：\n", M.extra_md(Z, tr, R[final]["oof"], rules[final])]
    # dev once, final config only
    v = R[final]
    dm = {final: {"A": 1 - np.exp(v["dev"][:, 0]), "B": np.exp(v["dev"][:, 2])}}
    Rd = F.evaluate(dm, Z, dv, None, 1)
    Rd.to_csv(os.path.join(OUT, "results_dev_final.csv"), index=False)
    tc = M.three_class(y[dv], v["dev"], rules[final])
    op = F.oper(Z, tr, dv, np.exp(v["oof"][:, 2]), np.exp(v["dev"][:, 2]))
    d = Rd.set_index("task")
    L += [f"\n### dev（只評一次：{final}）\n", "| " + " | ".join(tl) + " | OvR macro | QWK |", "|---" * (len(tl) + 2) + "|",
          "| " + " | ".join(f"{N.fm(d.loc[t].auroc)} [{N.fm(d.loc[t].lo)},{N.fm(d.loc[t].hi)}]" for t in tl) + f" | {N.fm(tc['macro'])} | {tc['qwk']:.3f} |",
          f"\ndev 3×3（OOF 選的規則 {rules[final]['kind']}）：\n", M.conf_md(tc["conf"]),
          "\ndev 4×3：\n", M.extra_md(Z, dv, v["dev"], rules[final]),
          f"\n主指標子集（OOF Youden 閾值 P(確定)≥{op['thr']:.3f}）：OOF recall {op['OOF']['recall']:.3f}／特異度 {op['OOF']['spec']:.3f}／PPV {op['OOF']['ppv']:.3f}；"
          f"dev recall {op['dev']['recall']:.3f}／特異度 {op['dev']['spec']:.3f}／PPV {op['dev']['ppv']:.3f}"]
    pd.DataFrame({"volume": Z["vol"][dv], **{f"logp{j}": v["dev"][:, j] for j in range(3)}}).to_csv(os.path.join(OUT, "pred_dev_final.csv"), index=False)
    pd.DataFrame({"volume": Z["vol"][tr], **{f"{k}|logp{j}": R[k]["oof"][:, j] for k in R for j in range(3)}}).to_csv(os.path.join(OUT, "pred_oof.csv"), index=False)
    open(os.path.join(OUT, "results.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
