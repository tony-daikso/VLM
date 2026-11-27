#!/usr/bin/env python3
"""fibrosis_overt_opt — step 2 (CT-rate CPU): models + evaluation for 明顯纖維化 vs 陰性 (primary metric).

stages
  oof [tag] : train rows (fib3 0/2) with features; 5-fold OOF on split.csv folds (patient-grouped).
              - single-feature AUROC / age-matched (5-y bins, min(n_pos,n_neg) weights)  -> tables/single_feature_<tag>.csv
              - quant models: HistGBM / LR, with and without age(+sex); feature-group ablations (where is the signal)
              - stacks with the current best (fibrosis_mil full_c1 stack, log P明顯/P陰性), nested by fold (LR on fold != k)
              - patient bootstrap (1,000) paired Δ vs current stack                     -> tables/models_oof_<tag>.csv
              - subgroups (ILD/扭曲, 重度字眼, ≥3 葉; age bands) for the best configs      -> tables/subgroups_oof_<tag>.csv
              OOF scores -> work/oof_scores_<tag>.csv
  final <cfg> : ONE dev evaluation of the chosen config (guard file work/final.done).  Fits on all train rows, saves models/.
test_locked / official valid never read."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fo_common import (AGE_BANDS, MD, TB, WK, Booter, auroc, bin_auc, fmt, fmtd, frame, matched_auc,  # noqa: E402
                       md_table)

warnings.filterwarnings("ignore")
NJ = int(os.environ.get("FO_NJ", "5"))
ZH_GROUP = {"vol": "肺／肺葉容積與形狀", "dLL": "下葉胸膜下帶密度", "dUL": "上葉／肺尖胸膜下帶密度", "dglob": "全肺／葉／核心密度",
            "tLL": "下葉胸膜下帶紋理", "tUL": "上葉胸膜下帶紋理", "cyst": "蜂巢／氣道代理（空氣小囊計數）", "x": "比值／對稱／梯度衍生"}


def groups(cols):
    g = {k: [] for k in ZH_GROUP}
    for c in cols:
        if c.startswith(("vol_", "geo_", "body_")):
            g["vol"].append(c)
        elif c.startswith("d_"):
            if any(t in c for t in ("_LLband", "_basband", "_LLLband", "_RLLband")):
                g["dLL"].append(c)
            elif any(t in c for t in ("_ULband", "_apiband")):
                g["dUL"].append(c)
            else:
                g["dglob"].append(c)
        elif c.startswith("t_"):
            g["tLL" if ("_LLband" in c or "_basband" in c) else "tUL"].append(c)
        elif c.startswith("c_"):
            g["cyst"].append(c)
        elif c.startswith("x_"):
            g["x"].append(c)
    return g


def gbm():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=False, class_weight="balanced", random_state=0)


def lr(C=0.1):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def _fit_fold(X, y, fold, k, make):
    tr, te = fold != k, fold == k
    p = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return k, np.log(np.clip(p, 1e-9, 1)) - np.log(np.clip(1 - p, 1e-9, 1))


def oof_fit(X, y, fold, make):
    from joblib import Parallel, delayed
    s = np.full(len(y), np.nan)
    for k, v in Parallel(n_jobs=NJ)(delayed(_fit_fold)(X, y, fold, k, make) for k in sorted(set(fold))):
        s[fold == k] = v
    return s


def stack_oof(Z, y, fold):
    """nested: LR on the 2-4 stack inputs, fitted on folds != k (inputs for training rows are themselves OOF)."""
    return oof_fit(Z, y, fold, lambda: lr(C=1.0))


def stage_oof(tag):
    t0 = time.time()
    C, F = frame("train")
    y = C.y.values; fold = C.fold.values.astype(int); age = C.age.values.astype(float)
    print("rows", len(C), "明顯", y.sum(), "陰性", (1 - y).sum(), "features", F.shape[1], flush=True)
    G = groups(F.columns)
    # ------------------------------------------------ single features
    rows = []
    for c in F.columns:
        v = F[c].values.astype(float)
        if np.isnan(v).mean() > 0.2:
            continue
        a = auroc(y, v); sgn = 1 if a >= 0.5 else -1
        grp = next(k for k, cs in G.items() if c in cs) if any(c in cs for cs in G.values()) else "?"
        rows.append({"特徵": c, "群組": ZH_GROUP.get(grp, grp), "方向": "高→明顯" if sgn > 0 else "低→明顯",
                     "AUROC": max(a, 1 - a), "年齡配對(5歲層,min權重)": bin_auc(y, sgn * v, age),
                     "±2歲配對": matched_auc(y, sgn * v, age),
                     "陰性內 Spearman(年齡)": pd.Series(v[y == 0]).corr(pd.Series(age[y == 0]), method="spearman"),
                     "缺值%": np.isnan(v).mean() * 100})
    rows.append({"特徵": "age（年齡）", "群組": "年齡", "方向": "高→明顯", "AUROC": auroc(y, age), "年齡配對(5歲層,min權重)": bin_auc(y, age, age),
                 "±2歲配對": matched_auc(y, age, age), "陰性內 Spearman(年齡)": 1.0, "缺值%": 0})
    SF = pd.DataFrame(rows).sort_values("年齡配對(5歲層,min權重)", ascending=False)
    SF.to_csv(f"{TB}/single_feature_{tag}.csv", index=False)
    print(SF.head(30).round(3).to_string(), flush=True)
    print("single", time.time() - t0, flush=True)
    # ------------------------------------------------ quant models
    A = np.c_[age, C.sexM.values]
    X = F.values.astype(np.float32)
    S = {"現行堆疊（MIL＋R3）": C.stack_ov.values}
    S["年齡"] = age
    S["Q GBM（無年齡）"] = oof_fit(X, y, fold, gbm)
    S["Q GBM＋年齡性別"] = oof_fit(np.c_[X, A], y, fold, gbm)
    S["Q LR（無年齡）"] = oof_fit(X, y, fold, lambda: lr(0.05))
    S["Q LR＋年齡性別"] = oof_fit(np.c_[X, A], y, fold, lambda: lr(0.05))
    print("quant", time.time() - t0, flush=True)
    # feature-group ablations (GBM, no age) — where is the signal
    for k, cs in G.items():
        if len(cs) >= 2:
            S[f"群組 GBM：{ZH_GROUP[k]}"] = oof_fit(F[cs].values.astype(np.float32), y, fold, gbm)
    lowcols = G["dLL"] + G["tLL"] + [c for c in G["cyst"] if "LL" in c]
    upcols = G["dUL"] + G["tUL"] + [c for c in G["cyst"] if "UL" in c]
    S["區域 GBM：下葉／基底帶（密度＋紋理＋囊）"] = oof_fit(F[lowcols].values.astype(np.float32), y, fold, gbm)
    S["區域 GBM：上葉／肺尖帶（密度＋紋理＋囊）"] = oof_fit(F[upcols].values.astype(np.float32), y, fold, gbm)
    print("groups", time.time() - t0, flush=True)
    # stacks (nested)
    st = C.stack_ov.values
    S["堆疊＋年齡（對照）"] = stack_oof(np.c_[st, age], y, fold)
    S["堆疊＋Q GBM"] = stack_oof(np.c_[st, S["Q GBM（無年齡）"]], y, fold)
    S["堆疊＋Q GBM＋年齡"] = stack_oof(np.c_[st, S["Q GBM（無年齡）"], age], y, fold)
    S["堆疊＋Q GBM(含年齡)"] = stack_oof(np.c_[st, S["Q GBM＋年齡性別"]], y, fold)
    S["堆疊＋Q LR"] = stack_oof(np.c_[st, S["Q LR（無年齡）"]], y, fold)
    S["堆疊＋Q GBM＋Q LR"] = stack_oof(np.c_[st, S["Q GBM（無年齡）"], S["Q LR（無年齡）"]], y, fold)
    S["堆疊＋下葉帶 GBM"] = stack_oof(np.c_[st, S["區域 GBM：下葉／基底帶（密度＋紋理＋囊）"]], y, fold)
    S["堆疊＋上葉帶 GBM"] = stack_oof(np.c_[st, S["區域 GBM：上葉／肺尖帶（密度＋紋理＋囊）"]], y, fold)
    # GBM with the stack score as an input feature (stack_ov is OOF for every row)
    S["GBM：堆疊分數＋全部定量"] = oof_fit(np.c_[st, X], y, fold, gbm)
    S["GBM：堆疊分數＋全部定量＋年齡"] = oof_fit(np.c_[st, X, A], y, fold, gbm)
    print("stacks", time.time() - t0, flush=True)
    pd.DataFrame(S, index=C.index).to_csv(f"{WK}/oof_scores_{tag}.csv")
    # ------------------------------------------------ bootstrap metrics
    B = Booter(C, seed=0)
    ref = S["現行堆疊（MIL＋R3）"]
    rows = []
    for k, s in S.items():
        r = {"模型": k}; r.update(B.summary(s, ref if k != "現行堆疊（MIL＋R3）" else None)); rows.append(r)
    R = pd.DataFrame(rows)
    R.insert(1, "n 明顯／陰性", f"{int(y.sum())}／{int((1 - y).sum())}")
    R.to_csv(f"{TB}/models_oof_{tag}.csv", index=False)
    print(R.drop(columns=["5歲層(陽性權重)"]).round(3).to_string(), flush=True)
    # per fold of the main candidates
    pf = []
    for k in range(5):
        m = fold == k
        pf.append({"fold": k, **{n: auroc(y[m], S[n][m]) for n in ("現行堆疊（MIL＋R3）", "堆疊＋Q GBM", "堆疊＋Q GBM＋年齡", "Q GBM（無年齡）")}})
    pd.DataFrame(pf).to_csv(f"{TB}/per_fold_{tag}.csv", index=False); print(pd.DataFrame(pf).round(3))
    # ------------------------------------------------ subgroups / age bands
    sub_models = ["現行堆疊（MIL＋R3）", "Q GBM（無年齡）", "堆疊＋Q GBM", "堆疊＋Q GBM＋年齡", "堆疊＋下葉帶 GBM", "堆疊＋上葉帶 GBM"]
    neg = y == 0
    ild = (C.overt_ild | C.overt_distort).values.astype(bool)
    sev = C.overt_severe_word.values.astype(bool) & ~ild
    l3 = C.overt_ge3lobes.values.astype(bool) & ~ild & ~sev
    slices = [("間質性／架構扭曲（ILD／扭曲）", ild & (y == 1), None), ("重度字眼（非 ILD／扭曲）", sev & (y == 1), None),
              ("只有 ≥3 葉（非 ILD／扭曲／重度）", l3 & (y == 1), None),
              ("旗標：間質性（含重疊）", C.overt_ild.values.astype(bool) & (y == 1), None),
              ("旗標：架構扭曲（含重疊）", C.overt_distort.values.astype(bool) & (y == 1), None),
              ("旗標：重度字眼（含重疊）", C.overt_severe_word.values.astype(bool) & (y == 1), None),
              ("旗標：≥3 葉（含重疊）", C.overt_ge3lobes.values.astype(bool) & (y == 1), None)]
    for lo, hi, lab in AGE_BANDS:
        slices.append((f"年齡 {lab}：明顯 對 陰性", y == 1, (age >= lo) & (age < hi)))
    rows = []
    for nm, pos, band in slices:
        m = (pos | neg) if band is None else ((pos | neg) & band)
        yy = pos[m].astype(int)
        r = {"切片": nm, "n 明顯": int(yy.sum()), "n 陰性": int((1 - yy).sum())}
        for mk in sub_models:
            r[f"{mk} AUROC"] = auroc(yy, S[mk][m])
            r[f"{mk} 年齡配對"] = bin_auc(yy, S[mk][m], age[m])
        r["Δ年齡配對（堆疊＋Q GBM − 現行）"] = r["堆疊＋Q GBM 年齡配對"] - r["現行堆疊（MIL＋R3） 年齡配對"]
        rows.append(r)
    SG = pd.DataFrame(rows); SG.to_csv(f"{TB}/subgroups_oof_{tag}.csv", index=False)
    print(SG.round(3).to_string(), flush=True)
    # GBM permutation-free importance proxy: drop-group Δ for the full Q GBM
    print("done", time.time() - t0)


def stage_final(cfg):
    """cfg in {'stackQ', 'stackQage', 'stackX6', 'stackQA'} — the config chosen on OOF; dev evaluated ONCE."""
    done = f"{WK}/final.done"
    assert not os.path.exists(done), "dev already evaluated"
    Ct, Ft = frame("train"); Cd, Fd = frame("dev")
    yt = Ct.y.values; ft = Ct.fold.values.astype(int)
    Xt, Xd = Ft.values.astype(np.float32), Fd[Ft.columns].values.astype(np.float32)
    # quant GBM on all train; the stack LR is fitted on train OOF quant scores (as in CV)
    oof = pd.read_csv(f"{WK}/oof_scores_full.csv", index_col=0).loc[Ct.index]
    qcol = "Q GBM（無年齡）"
    zpar = None
    if cfg == "stackX6":       # age-residualised quant (z within 5-y bins, reference = all train 陰性)
        oof = pd.read_csv(f"{WK}/extra_scores_full.csv", index_col=0).loc[Ct.index]; qcol = "X6 年齡殘差化 Q GBM 單獨"
        bt = np.clip(np.floor(Ct.age.values / 5), 3, 17); bd = np.clip(np.floor(Cd.age.values / 5), 3, 17)
        zpar = {}
        for b in np.unique(np.r_[bt, bd]):
            ref = (yt == 0) & (bt == b)
            if ref.sum() < 30:
                ref = (yt == 0) & (np.abs(bt - b) <= 1)
            zpar[b] = (np.nanmean(Xt[ref], 0), np.nanstd(Xt[ref], 0) + 1e-6)
        Xt = np.stack([(x - zpar[b][0]) / zpar[b][1] for x, b in zip(Xt, bt)]).astype(np.float32)
        Xd = np.stack([(x - zpar[b][0]) / zpar[b][1] for x, b in zip(Xd, bd)]).astype(np.float32)
    if cfg == "stackQA":       # quant GBM with age + sex as inputs (OOF column "Q GBM＋年齡性別")
        qcol = "Q GBM＋年齡性別"
        Xt = np.c_[Xt, Ct.age.values, Ct.sexM.values].astype(np.float32); Xd = np.c_[Xd, Cd.age.values, Cd.sexM.values].astype(np.float32)
    q = gbm().fit(Xt, yt)
    pq = q.predict_proba(Xd)[:, 1]; qd = np.log(np.clip(pq, 1e-9, 1)) - np.log(np.clip(1 - pq, 1e-9, 1))
    Zt = [Ct.stack_ov.values, oof[qcol].values]; Zd = [Cd.stack_ov.values, qd]
    if cfg == "stackQage":
        Zt.append(Ct.age.values); Zd.append(Cd.age.values)
    stk = lr(C=1.0).fit(np.c_[tuple(Zt)], yt)
    sd = stk.decision_function(np.c_[tuple(Zd)])
    pickle.dump({"quant_gbm": q, "stack_lr": stk, "features": list(Ft.columns), "cfg": cfg, "age_z_params": zpar,
                 "stack_inputs": ["stack_ov = log P明顯 − log P陰性 (fibrosis_mil full_c1 stack)", "quant GBM logit"] + (["age"] if cfg == "stackQage" else [])},
                open(f"{MD}/final_{cfg}.pkl", "wb"))
    B = Booter(Cd, seed=1)
    S = {"現行堆疊（MIL＋R3）": Cd.stack_ov.values, f"定量 GBM 單獨（{qcol}）": qd, f"最終：{cfg}": sd}
    rows = []
    for k, s in S.items():
        r = {"模型": k}; r.update(B.summary(s, None if k.startswith("現行") else Cd.stack_ov.values)); rows.append(r)
    R = pd.DataFrame(rows); R.insert(1, "n 明顯／陰性", f"{int(Cd.y.sum())}／{int((1 - Cd.y).sum())}")
    R.to_csv(f"{TB}/dev_final_{cfg}.csv", index=False)
    pd.DataFrame(S, index=Cd.index).to_csv(f"{WK}/dev_scores_{cfg}.csv")
    open(done, "w").write(pd.Timestamp.now().isoformat() + " " + cfg)
    print(R.round(3).to_string())


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "oof":
        stage_oof(sys.argv[2] if len(sys.argv) > 2 else "full")
    elif st == "final":
        stage_final(sys.argv[2])
