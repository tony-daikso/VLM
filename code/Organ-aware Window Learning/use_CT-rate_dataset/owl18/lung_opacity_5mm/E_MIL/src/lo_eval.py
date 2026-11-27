#!/usr/bin/env python3
"""肺浸潤 E_MIL 步驟 3（CPU）：評估。
  oof            : 所有已完成 cv 的 head 設定 → MIL 單獨、MIL＋s5 融合（fold 巢狀 logistic，輸入 logit(s5)、MIL logit）。
                   ΔOOF 病人 bootstrap 95% CI（1000 次）、±2 歲年齡配對。選擇只看 OOF（融合 ΔAUROC）。→ tables/t1_oof_all.csv
  report <TAG>   : 選定設定的完整表：OOF＋dev（dev 融合 = 全 OOF 擬合一次的 stacker），子群（毛玻璃型、1 葉、輕度、
                   陽性 對 合併肋膜積液／小葉間隔增厚／肺塌陷的陰性），各 fold。→ tables/t2_main_<TAG>.csv、t3_sub_<TAG>.csv
基準 s5 = redo5mm/atelectasis/opt6_5mm/final（純 5 mm）。test_locked／官方 valid 從未開啟。"""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lo_common import *  # noqa
install_guard()
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

mode = sys.argv[1]
SC = os.environ.get("LO_SC", SC); T = os.environ.get("LO_T", T)
os.makedirs(T, exist_ok=True)
L = pd.read_csv(LABELS, index_col="volume")
L["ls5"] = logit(L.s5)
tr_all = (L.split == "train").values


def fuse_oof(D):
    """D: rows train with columns y, fold, ls5, m.  Cross-fit stacker by fold -> OOF fused logit; plus full-fit model."""
    X = D[["ls5", "m"]].values; y = D.y.values; f = D.fold.values; ok = ~np.isnan(y)
    P = np.full(len(D), np.nan)
    for k in np.unique(f):
        fi = ok & (f != k); te = f == k
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[fi], y[fi])
        P[te] = m.decision_function(X[te])
    full = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[ok], y[ok])
    return P, full


def delta_ci(y, a, b, W):
    d = boot_auc(y, a, W) - boot_auc(y, b, W)
    return np.nanpercentile(d, [2.5, 97.5])


def cistr(lo, hi):
    return f"[{lo:+.3f}, {hi:+.3f}]"


def load_oof(tag):
    o = pd.read_csv(f"{SC}/oof_{tag}.csv", index_col="volume")
    D = L.loc[o.index].copy(); D["m"] = o.logit
    assert (D.split == "train").all() and (D.fold.values == o.fold.values).all()
    return D[D.y.notna()]


if mode == "oof":
    tags = sorted(os.path.basename(p)[4:-4] for p in glob.glob(f"{SC}/oof_*.csv"))
    rows = []
    for tag in tags:
        D = load_oof(tag)
        y, age = D.y.values, D.age.values
        Pf, _ = fuse_oof(D)
        W = boot_counts(D.patient_id.values, 1000, 0)
        b = D.s5.values
        r = {"設定": tag, "n": len(D), "n_陽": int(y.sum()), "s5 OOF": auroc(y, b), "MIL OOF": auroc(y, D.m.values),
             "融合 OOF": auroc(y, Pf)}
        r["Δ融合"] = r["融合 OOF"] - r["s5 OOF"]; r["Δ融合 CI"] = cistr(*delta_ci(y, Pf, b, W))
        r["s5 年齡配對"] = matched_auc(y, b, age); r["MIL 年齡配對"] = matched_auc(y, D.m.values, age)
        r["融合 年齡配對"] = matched_auc(y, Pf, age); r["Δ年齡配對"] = r["融合 年齡配對"] - r["s5 年齡配對"]
        g = (D.grp == "ggo").values | (y == 0)
        r["毛玻璃型 s5"] = auroc(y[g], b[g]); r["毛玻璃型 融合"] = auroc(y[g], Pf[g]); r["Δ毛玻璃型"] = r["毛玻璃型 融合"] - r["毛玻璃型 s5"]
        g = (D.nlobes == 1).values & (y == 1) | (y == 0)
        r["Δ1 葉"] = auroc(y[g], Pf[g]) - auroc(y[g], b[g])
        r["spearman(MIL,s5)"] = pd.Series(D.m.values).corr(pd.Series(b), method="spearman")
        rows.append(r)
        print(tag, fmt(r["MIL OOF"]), fmt(r["融合 OOF"]), f"{r['Δ融合']:+.4f}", r["Δ融合 CI"], flush=True)
    T1 = pd.DataFrame(rows).sort_values("Δ融合", ascending=False)
    T1.to_csv(f"{T}/t1_oof_all.csv", index=False)
    print(T1.to_string())

elif mode == "report":
    tag = sys.argv[2]
    D = load_oof(tag)
    Pf, full = fuse_oof(D)
    D["fused"] = Pf
    dv = pd.read_csv(f"{SC}/dev_{tag}.csv", index_col="volume") if os.path.exists(f"{SC}/dev_{tag}.csv") else None
    parts = [("OOF", D)]
    if dv is not None:
        V = L.loc[dv.index].copy(); V["m"] = dv.logit; V = V[V.y.notna()]
        assert (V.split == "dev").all()
        V["fused"] = full.decision_function(V[["ls5", "m"]].values)
        parts.append(("dev", V))
    rows, sub = [], []
    for nm, X in parts:
        y, age = X.y.values, X.age.values
        W = boot_counts(X.patient_id.values, 1000, 0 if nm == "OOF" else 1)
        b = X.s5.values
        for arm, s in (("s5 現行 5 mm 最佳（opt6_5mm final）", b), ("MIL 單獨", X.m.values), ("MIL＋s5 融合", X.fused.values)):
            a = boot_auc(y, s, W)
            r = {"資料": nm, "模型": arm, "n 陽／陰": f"{int(y.sum())}／{int((y == 0).sum())}", "AUROC": auroc(y, s),
                 "AUROC CI": cistr(*np.nanpercentile(a, [2.5, 97.5])).replace("+", ""), "年齡配對": matched_auc(y, s, age)}
            if arm != "s5 現行 5 mm 最佳（opt6_5mm final）":
                r["ΔAUROC vs s5"] = r["AUROC"] - auroc(y, b); r["Δ CI"] = cistr(*delta_ci(y, s, b, W))
                r["Δ年齡配對"] = r["年齡配對"] - matched_auc(y, b, age)
            rows.append(r)
        # subgroups
        neg = y == 0; pos = y == 1
        G = [("毛玻璃型（GGO，無實質化字眼）", pos & (X.grp == "ggo").values, neg),
             ("v6 型態＝毛玻璃", pos & (X.pattern == "ground_glass").values if (X.pattern == "ground_glass").any() else pos & X.pattern.astype(str).str.contains("ground").values, neg),
             ("1 葉", pos & (X.nlobes == 1).values, neg),
             ("輕度字眼", pos & (X.sev == "輕度字眼").values, neg),
             ("單側", pos & (X.side2.astype(str).str.contains("單側|left|right|unilat")).values, neg),
             ("全部陽性 對 合併肋膜積液的陰性", pos, neg & (X.y_pleural_effusion == 1).values),
             ("全部陽性 對 合併小葉間隔增厚的陰性", pos, neg & (X.y_interlobular_septal_thickening == 1).values),
             ("全部陽性 對 合併肺塌陷的陰性", pos, neg & (X.y_atelectasis == 1).values),
             ("毛玻璃型 對 合併肋膜積液／間隔增厚的陰性", pos & (X.grp == "ggo").values,
              neg & ((X.y_pleural_effusion == 1) | (X.y_interlobular_septal_thickening == 1)).values),
             ("銳利 kernel（Bl56f/Bl57d/YA 除外之 B 系）陽性 對 同 kernel 陰性", None, None),
             ("全部", pos, neg)]
        for gname, gp, gn in G:
            if gp is None:
                kk = X.kernel.astype(str).isin(["Bl56f", "Bl57d"]).values
                gp, gn = pos & kk, neg & kk; gname = "kernel Bl56f／Bl57d（銳利）"
            sel = gp | gn
            if gp.sum() < 10 or gn.sum() < 10:
                continue
            Ws = boot_counts(X.patient_id.values[sel], 500 if nm == "OOF" else 500, 2)
            r = {"資料": nm, "子群": gname, "n 陽": int(gp.sum()), "n 陰": int(gn.sum()), "s5": auroc(y[sel], b[sel]),
                 "MIL 單獨": auroc(y[sel], X.m.values[sel]), "融合": auroc(y[sel], X.fused.values[sel])}
            r["Δ融合"] = r["融合"] - r["s5"]; r["Δ融合 CI"] = cistr(*delta_ci(y[sel], X.fused.values[sel], b[sel], Ws))
            r["ΔMIL"] = r["MIL 單獨"] - r["s5"]; r["ΔMIL CI"] = cistr(*delta_ci(y[sel], X.m.values[sel], b[sel], Ws))
            sub.append(r)
    T2 = pd.DataFrame(rows); T3 = pd.DataFrame(sub)
    # per fold
    pf = [{"fold": int(k), "s5": auroc(g.y, g.s5), "MIL": auroc(g.y, g.m), "融合": auroc(g.y, g.fused)} for k, g in D.groupby("fold")]
    T2.to_csv(f"{T}/t2_main_{tag}.csv", index=False); T3.to_csv(f"{T}/t3_sub_{tag}.csv", index=False)
    pd.DataFrame(pf).to_csv(f"{T}/t4_folds_{tag}.csv", index=False)
    pd.concat([D[["fold", "y", "s5", "m", "fused"]].assign(split="train"),
               (parts[1][1][["fold", "y", "s5", "m", "fused"]].assign(split="dev") if dv is not None else None)]).to_csv(f"{SC}/fused_{tag}.csv")
    json.dump({"stacker_coef": full[-1].coef_.tolist(), "intercept": full[-1].intercept_.tolist(),
               "scaler_mean": full[0].mean_.tolist(), "scaler_scale": full[0].scale_.tolist()}, open(f"{MD}/{tag}/stacker.json", "w"))
    pd.set_option("display.width", 250)
    print(T2.to_string()); print(T3.to_string()); print(pd.DataFrame(pf).to_string())
