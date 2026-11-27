#!/usr/bin/env python3
"""D3_main — 小葉間隔增厚 三分類（陽性／灰區／陰性）主模型，純 5 mm base 輸入（CPU only）.

stages
  oof  : train 列 5-fold OOF（split.csv fold，patient-grouped），只用 train 標籤選模型。
         arms（全部用 C_features/src/sc_common.load_master 的已核對純 5 mm 輸入）:
           A  = B8：3 OWL5（E0/E2/E3_late）+ 5 RADAR5（lin_gate/mlp_gate/shared_mlp/organ_attn/xgb）小葉間隔 logit，多項式 LR
           B  = B8 + 年齡、性別，多項式 LR
           C  = B8 + 其他 17 類 opt6_5mm final 5 mm 分數 + 年齡、性別，多項式 LR
           Cg = 同 C，HistGradientBoosting 三分類
           Ao = B8 序位（cumulative logit 近似：兩個二元 LR ≥灰區、=陽性；分數取兩者 logit 和）
         比較（二元）：base(OWL)=owl_E2、base(RADAR)=radar_shared_mlp（C_features base_choice）、
                       B8 二元 LR（舊 D0：灰區當陰性訓練）、B8 二元 LR（去灰區訓練）、s5 = opt6_5mm final 現行二元分數。
         選擇：主指標 = 陽性 vs 陰性 AUROC（去灰區）train OOF；同分取較簡單 arm。
  dev  : 只跑一次（work/dev.done）。各 arm 以 OOF 選的 C 在全 train 重訓、存模型，dev 評估全部指標＋病人層 bootstrap CI。
test_locked／官方 valid 從不開啟；guard 擋所有薄切衍生路徑。"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, joblib
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d3_common import install_guard, D, LABELS
install_guard()
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/septal_5mm/C_features/src")
import sc_common as sc  # noqa: E402  (read-only reuse: load_master / wauc / matched_wauc / boot_weights)

W, T, MD, SC = D + "/work", D + "/tables", D + "/models", D + "/scores"
B8 = ["owl_E0", "owl_E2", "owl_E3_late", "radar_lin_gate", "radar_mlp_gate", "radar_shared_mlp", "radar_organ_attn", "radar_xgb"]
CGRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0]
ARMS = ["A", "B", "C", "Cg", "Ao"]
ZHARM = {"A": "三類 softmax｜B8", "B": "三類 softmax｜B8＋年齡性別", "C": "三類 softmax｜B8＋17 類 5 mm 分數＋年齡性別",
         "Cg": "三類 GBM｜B8＋17 類＋年齡性別", "Ao": "三類序位（累積二元）｜B8"}


def load():
    M, S17 = sc.load_master()
    L = pd.read_csv(LABELS, index_col="volume").reindex(M.index)
    assert (L.split == M.split).all() and (L.fold == M.fold).all()
    M["y3"] = L.y3_int.replace(-1, np.nan)
    M["op"] = L.lung_opacity_v6
    assert ((M.y == 1) == (M.y3 == 2)).all()
    X = {"A": M[B8].values, "Ao": M[B8].values}
    sexf = M.sex.fillna(0.5).values
    agef = M.age.fillna(M.age[M.split == "train"].median()).values     # 6 train rows missing age -> train median (feature only)
    X["B"] = np.c_[M[B8].values, agef, sexf]
    X["C"] = np.c_[M[B8].values, S17.values, agef, sexf]
    X["Cg"] = X["C"]
    assert all(np.isfinite(v).all() for v in X.values())
    return M, X


def fit(arm, X, y, C):
    if arm == "Cg":
        return HistGradientBoostingClassifier(max_iter=int(C), learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80,
                                              l2_regularization=1.0, class_weight="balanced", random_state=0).fit(X, y)
    if arm == "Ao":   # two cumulative binary heads
        return [make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(X, (y >= k).astype(int))
                for k in (1, 2)]
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(X, y)


def BINS(yd0, yd2):
    """二元對照：同輸入（B8 或 C 臂輸入）只換標籤定義，用來分離『三分類』與『多加輸入』各自的貢獻。"""
    return [("b8bin_D0", "A", yd0), ("b8bin_D2", "A", yd2), ("Cbin_D0", "C", yd0), ("Cbin_D2", "C", yd2)]


def fit_bin(X, y, C=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X, y)


def predict(arm, m, X):
    if arm == "Ao":
        a = np.clip(m[0].predict_proba(X)[:, 1], 1e-9, 1 - 1e-9); b = np.clip(m[1].predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
        b = np.minimum(a, b)
        return np.c_[1 - a, a - b, b]
    return m.predict_proba(X)


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"pn": lp[:, 2] - lp[:, 0], "pg": lp[:, 2] - lp[:, 1], "pr": lp[:, 2] - np.log(np.clip(1 - P[:, 2], 1e-12, 1)),
            "gn": lp[:, 1] - lp[:, 0]}


def ordinal_scores(P):
    """序位 arm：P 由兩個累積頭推出；pn 用兩個 logit 和（單調）。"""
    return scores3(P)


# metric id, name, score key for 3-class, pos rule, neg rule (on y3 / op)
METRICS = [("M1", "陽性 vs 陰性（去灰區）【主】", "pn", lambda d: d.y3 == 2, lambda d: d.y3 == 0),
           ("M2", "陽性 vs 灰區", "pg", lambda d: d.y3 == 2, lambda d: d.y3 == 1),
           ("M3", "陽性 vs（灰區＋陰性）＝舊 D0", "pr", lambda d: d.y3 == 2, lambda d: d.y3.isin([0, 1])),
           ("M4", "灰區 vs 陰性", "gn", lambda d: d.y3 == 1, lambda d: d.y3 == 0),
           ("M5", "肺浸潤陽性層內：陽性 vs 陰性（去灰區）", "pn", lambda d: (d.y3 == 2) & (d.op == 1), lambda d: (d.y3 == 0) & (d.op == 1))]


def ybin(d, pr, nr):
    y = np.full(len(d), np.nan); y[pr(d).values] = 1; y[nr(d).values] = 0
    return y


def oof_probs(arm, X, y3, trm, fold, C):
    lab = trm & ~np.isnan(y3)
    folds = sorted(set(fold[trm]))
    ms = Parallel(n_jobs=5)(delayed(fit)(arm, X[lab & (fold != k)], y3[lab & (fold != k)].astype(int), C) for k in folds)
    P = np.full((len(y3), 3), np.nan)
    for k, m in zip(folds, ms):
        sel = trm & (fold == k); P[sel] = predict(arm, m, X[sel])
    return P, ms


def oof_bin(X, yb, trm, fold):
    lab = trm & ~np.isnan(yb)
    s = np.full(len(yb), np.nan); ms = []
    for k in sorted(set(fold[trm])):
        m = fit_bin(X[lab & (fold != k)], yb[lab & (fold != k)]); ms.append(m)
        sel = trm & (fold == k); s[sel] = sc.logit(m.predict_proba(X[sel])[:, 1])
    return s, ms


def stage_oof():
    M, X = load()
    trm = (M.split == "train").values; fold = M.fold.values; y3 = M.y3.values
    d = M[trm]
    y1 = ybin(d, METRICS[0][3], METRICS[0][4])
    rows, best = [], {}
    for arm in ARMS:
        grid = [100, 200, 400] if arm == "Cg" else CGRID
        for C in grid:
            t = time.time(); P, _ = oof_probs(arm, X[arm], y3, trm, fold, C); S = scores3(P[trm])
            r = {"arm": arm, "C_or_iter": C, "sec": round(time.time() - t, 1)}
            for mid, name, key, pr, nr in METRICS:
                r[mid] = round(sc.wauc(ybin(d, pr, nr), S[key]), 4)
            r["M1_agem"] = round(sc.matched_wauc(y1, S["pn"], d.age.values), 4)
            rows.append(r); print(r, flush=True)
            if arm not in best or r["M1"] > best[arm]["M1"] + 1e-4:
                best[arm] = {"C": C, "M1": r["M1"]}
    sel = pd.DataFrame(rows); sel.to_csv(T + "/t1_oof_selection.csv", index=False)
    order = {a: i for i, a in enumerate(ARMS)}
    top = max(best.values(), key=lambda v: v["M1"])["M1"]
    final = min([a for a in best if best[a]["M1"] >= top - 0.001], key=lambda a: order[a])   # simplest within 0.001
    json.dump({"best": best, "final_arm": final, "rule": "train OOF M1 max; simplest arm within 0.001"},
              open(W + "/choice.json", "w"), indent=1, ensure_ascii=False)
    print("final arm", final, best, flush=True)
    # OOF scores for every arm at its chosen C + comparators; save fold models
    out = pd.DataFrame(index=M.index[trm]); out["fold"] = fold[trm]; out["y3"] = y3[trm]
    for arm in ARMS:
        P, ms = oof_probs(arm, X[arm], y3, trm, fold, best[arm]["C"])
        joblib.dump(ms, f"{MD}/{arm}_folds.joblib")
        for j, c in enumerate(["neg", "grey", "pos"]):
            out[f"{arm}_p_{c}"] = P[trm, j]
    yd0 = M.y.values.astype(float)
    yd2 = np.where(M.y3.values == 1, np.nan, yd0)
    for nm, xa, yb in BINS(yd0, yd2):
        s_, ms = oof_bin(X[xa], yb, trm, fold); out[nm] = s_[trm]; joblib.dump(ms, f"{MD}/{nm}_folds.joblib")
    for c in ["owl_E2", "radar_shared_mlp", "s5"]:
        out[c] = M.loc[trm, c].values
    out.to_csv(SC + "/oof_scores.csv")


def model_scores(df, arm=None, col=None):
    if arm is not None:
        P = df[[f"{arm}_p_neg", f"{arm}_p_grey", f"{arm}_p_pos"]].values
        return scores3(P)
    s = df[col].values
    return {k: s for k in ("pn", "pg", "pr", "gn")}


def evaluate(d, models, nb, tag, seed=0):
    """models: list of (name, score dict). Patient bootstrap CI + paired Δ vs s5 / B8 二元 D0."""
    Wb = sc.boot_weights(d.patient.values, nb, seed)
    rows = []
    ys = {mid: ybin(d, pr, nr) for mid, _, _, pr, nr in METRICS}
    ref = {n: S for n, S in models}
    for mid, name, key, _, _ in METRICS + [("M1m", "陽性 vs 陰性（去灰區）年齡配對 ±2 歲", "pn", None, None)]:
        y = ys["M1"] if mid == "M1m" else ys[mid]
        f = (lambda yy, ss, w: sc.matched_wauc(yy, ss, d.age.values, 2, w)) if mid == "M1m" else sc.wauc
        bs = {}
        for n, S in models:
            pt = f(y, S[key], None)
            b = np.array(Parallel(n_jobs=4)(delayed(f)(y, S[key], Wb[i].astype(float)) for i in range(nb)))
            bs[n] = b
            r = {"資料": tag, "指標": mid, "指標名稱": name, "模型": n, "AUROC": round(pt, 4),
                 "CI_lo": round(np.nanpercentile(b, 2.5), 4), "CI_hi": round(np.nanpercentile(b, 97.5), 4),
                 "n_pos": int(np.nansum(y == 1)), "n_neg": int(np.nansum(y == 0))}
            for refn in ("s5 現行二元 opt6_5mm", "B8 二元（D0 訓練）"):
                if refn in bs and n != refn:
                    dlt = b - bs[refn]
                    r[f"Δvs{refn.split()[0]}"] = round(pt - f(y, ref[refn][key], None), 4)
                    r[f"Δvs{refn.split()[0]}_CI"] = f"{np.nanpercentile(dlt, 2.5):+.4f}～{np.nanpercentile(dlt, 97.5):+.4f}"
            rows.append(r)
        print(tag, mid, {n: round(f(y, S[key], None), 4) for n, S in models}, flush=True)
    return rows


def model_list(df, final):
    L = [("s5 現行二元 opt6_5mm", model_scores(df, col="s5")), ("B8 二元（D0 訓練）", model_scores(df, col="b8bin_D0")),
         ("base(OWL) owl_E2", model_scores(df, col="owl_E2")), ("base(RADAR) radar_shared_mlp", model_scores(df, col="radar_shared_mlp")),
         ("B8 二元（去灰區訓練）", model_scores(df, col="b8bin_D2")),
         ("C 輸入 二元（D0 訓練）", model_scores(df, col="Cbin_D0")), ("C 輸入 二元（去灰區訓練）", model_scores(df, col="Cbin_D2"))]
    for a in ARMS:
        L.append((("★" if a == final else "") + ZHARM[a], model_scores(df, arm=a)))
    return L


def stage_oofci():
    ch = json.load(open(W + "/choice.json")); M, _ = load()
    o = pd.read_csv(SC + "/oof_scores.csv", index_col="volume")
    d = M.loc[o.index].copy(); df = o
    rows = evaluate(d, model_list(df, ch["final_arm"]), 300, "train OOF")
    pd.DataFrame(rows).to_csv(T + "/t2_oof_metrics_ci.csv", index=False)


def stage_dev():
    done = W + "/dev.done"
    if os.path.exists(done):
        sys.exit("dev already scored once — refusing")
    open(done, "w").write(time.ctime())
    ch = json.load(open(W + "/choice.json")); M, X = load()
    trm = (M.split == "train").values; dvm = (M.split == "dev").values; y3 = M.y3.values
    lab = trm & ~np.isnan(y3)
    out = pd.DataFrame(index=M.index[dvm])
    for arm in ARMS:
        m = fit(arm, X[arm][lab], y3[lab].astype(int), ch["best"][arm]["C"])
        joblib.dump(m, f"{MD}/{arm}_full_train.joblib")
        P = predict(arm, m, X[arm][dvm])
        for j, c in enumerate(["neg", "grey", "pos"]):
            out[f"{arm}_p_{c}"] = P[:, j]
    yd0 = M.y.values.astype(float); yd2 = np.where(y3 == 1, np.nan, yd0)
    for nm, xa, yb in BINS(yd0, yd2):
        k = trm & ~np.isnan(yb); m = fit_bin(X[xa][k], yb[k]); joblib.dump(m, f"{MD}/{nm}_full_train.joblib")
        out[nm] = sc.logit(m.predict_proba(X[xa][dvm])[:, 1])
    for c in ["owl_E2", "radar_shared_mlp", "s5"]:
        out[c] = M.loc[dvm, c].values
    out["y3"] = y3[dvm]
    out.to_csv(SC + "/dev_scores.csv")
    d = M[dvm].copy()
    rows = evaluate(d, model_list(out, ch["final_arm"]), 1000, "dev（只評一次）", seed=1)
    pd.DataFrame(rows).to_csv(T + "/t3_dev_metrics_ci.csv", index=False)
    # confusion (argmax) for final arm, dev
    a = ch["final_arm"]; P = out[[f"{a}_p_neg", f"{a}_p_grey", f"{a}_p_pos"]].values
    k = ~np.isnan(out.y3.values)
    cm = pd.crosstab(pd.Series(out.y3.values[k], name="真實").map({0: "陰性", 1: "灰區", 2: "陽性"}),
                     pd.Series(P[k].argmax(1), name="預測 argmax").map({0: "陰性", 1: "灰區", 2: "陽性"}))
    cm.to_csv(T + "/t4_dev_confusion_final.csv"); print(cm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["oof", "oofci", "dev"])
    a = ap.parse_args()
    {"oof": stage_oof, "oofci": stage_oofci, "dev": stage_dev}[a.stage]()
