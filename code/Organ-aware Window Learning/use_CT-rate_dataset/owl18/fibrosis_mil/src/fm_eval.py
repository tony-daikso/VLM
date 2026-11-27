#!/usr/bin/env python3
"""fibrosis_mil — step 3 (CT-rate CPU): pre-registered evaluation (prereg.md).

stages
  oof   <cfg> : pilot train cohort, 5-fold OOF.  models: MIL (a), stack MIL+R3+R2 (b, nested by fold), R3 (fibrosis_3class 3-class
                head), R2 (opt6 v6 binary).  metrics M1-M4 (+ M5 supplementary): AUROC, patient-bootstrap CI, age-matched (±2 y) with
                bootstrap CI, 5-y strata; paired Δ (b/a vs R3, vs R2) on the same bootstrap draws.  -> tables/metrics_oof_<cfg>.csv
  attn  <cfg> : attention location table + ~10 PNGs of top-attention patches (OOF TP / FP).
  final <cfg> : ONE dev evaluation (refuses twice: work/final_<cfg>.done).  -> tables/metrics_dev_<cfg>.csv
test_locked / official valid never read."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import auroc, boot_counts, fmt, logit, md_table, strat_auc  # noqa: E402

O = "/media/daikso/Tony/CT-rate/owl18"
FM = O + "/fibrosis_mil"
TB, FG, WK = FM + "/tables", FM + "/figs", FM + "/work"
AGE_TOL = 2.0
COH = os.environ.get("FM_COHORT", "cohort.csv")            # full-train scale-up: cohort_full.csv
IDXF = "train_index.csv" if COH == "cohort.csv" else "train_full_index.csv"
NB = 1000
METRICS = [
    ("M1", "明顯纖維化 對 陰性（去灰區）【主指標】", "ov", lambda L: L.fib3 == 2, lambda L: L.fib3 == 0),
    ("M2", "輕微疤痕或條帶 對 陰性（去灰區）", "mild", lambda L: L.fib3 == 1, lambda L: L.fib3 == 0),
    ("M3", "（明顯＋輕微）對 陰性（去灰區）", "any", lambda L: L.fib3.isin([1, 2]), lambda L: L.fib3 == 0),
    ("M4", "舊 D0：v6 陽性 對 全部陰性（含灰區）", "any", lambda L: L.y_v6 == 1, lambda L: L.y_v6 == 0),
    ("M5", "明顯纖維化 對 輕微（陽性內，補充）", "ov_vs_mild", lambda L: L.fib3 == 2, lambda L: L.fib3 == 1),
]
MODELS = {"MIL": "(a) MIL 單獨", "STACK": "(b) MIL＋現行 堆疊", "R3": "R3 現行三類頭", "R2": "R2 現行二元 opt6 v6"}


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"ov": lp[:, 2] - lp[:, 0], "mild": lp[:, 1] - lp[:, 0],
            "any": np.log(np.clip(1 - P[:, 0], 1e-12, 1.0)) - lp[:, 0], "ov_vs_mild": lp[:, 2] - lp[:, 1]}


def load_frame(split, cfg):
    C = pd.read_csv(WK + "/" + (COH if split == "train" else "cohort.csv"))   # dev rows live in the pilot cohort file
    C = C[C.split == split].set_index("volume")
    M = pd.read_pickle(O + "/fibrosis_analysis/work/master.pkl")
    C["s_r2"] = M.s.reindex(C.index).values
    z = np.load(O + f"/fibrosis_3class/work/{'oof' if split == 'train' else 'dev'}_probs.npz", allow_pickle=True)
    r3 = pd.DataFrame(z["P"], index=z["vol"], columns=["r0", "r1", "r2"])
    C = C.join(r3)
    mil = pd.read_csv(f"{FM}/runs/{cfg}/{'oof' if split == 'train' else 'dev'}.csv").set_index("volume")
    C = C.join(mil[["p0", "p1", "p2"]], how="inner")
    assert C[["s_r2", "r0", "p0"]].notna().all().all(), "missing scores"
    return C


def feats(C):
    a = scores3(C[["p0", "p1", "p2"]].values); r = scores3(C[["r0", "r1", "r2"]].values)
    return np.c_[a["ov"], a["mild"], r["ov"], r["mild"], logit(C.s_r2.values)]


def fit_stack(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)).fit(X, y)


def stack_oof(C):
    X = feats(C); y = C.fib3.values; f = C.fold.values.astype(int)
    P = np.full((len(C), 3), np.nan)
    for k in sorted(set(f)):
        tr = (f != k) & ~np.isnan(y)
        m = fit_stack(X[tr], y[tr].astype(int)); P[f == k] = m.predict_proba(X[f == k])
    return P


def all_scores(C, Pst):
    r2 = logit(C.s_r2.values)
    return {"MIL": scores3(C[["p0", "p1", "p2"]].values), "STACK": scores3(Pst), "R3": scores3(C[["r0", "r1", "r2"]].values),
            "R2": {k: r2 for k in ("ov", "mild", "any", "ov_vs_mild")}}


def pair_mats(sp, sn, ap, an):
    d = sp[:, None] - sn[None]
    G = ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
    near = (np.abs(ap[:, None] - an[None]) <= AGE_TOL).astype(np.float32)
    return G, near


def boot_auc(G, near, WP, WN):
    """returns (auc[B], matched[B]) for bootstrap weights WP [B,P], WN [B,N]."""
    t = WP @ G
    num = (t * WN).sum(1); den = WP.sum(1) * WN.sum(1)
    tm = WP @ (G * near); dm = (WP @ near * WN).sum(1)
    return num / den, (tm * WN).sum(1) / dm


def evaluate(C, S, tag, seed):
    W = boot_counts(C.patient_id.values, NB, seed)
    rows = []
    age = C.age.values.astype(float)
    for mid, nm, key, pf, nf in METRICS:
        P_, N_ = pf(C).values, nf(C).values
        okP = P_ & ~np.isnan(age); okN = N_ & ~np.isnan(age)
        WP, WN = W[:, okP], W[:, okN]
        res = {}
        for mk in MODELS:
            s = S[mk][key]
            G, near = pair_mats(s[okP], s[okN], age[okP], age[okN])
            b_auc, b_m = boot_auc(G, near, WP, WN)
            p_auc = G.mean(); p_m = (G * near).sum() / near.sum()
            y = np.r_[np.ones(okP.sum()), np.zeros(okN.sum())]
            p_strat = strat_auc(y, np.r_[s[okP], s[okN]], np.r_[age[okP], age[okN]])
            res[mk] = (p_auc, b_auc, p_m, b_m, p_strat)
        for mk in MODELS:
            p_auc, b_auc, p_m, b_m, p_strat = res[mk]
            r = {"資料": tag, "指標": mid, "指標名稱": nm, "n 陽": int(okP.sum()), "n 陰": int(okN.sum()), "模型": MODELS[mk],
                 "AUROC": p_auc, "AUROC CI 低": np.percentile(b_auc, 2.5), "AUROC CI 高": np.percentile(b_auc, 97.5),
                 "年齡配對": p_m, "年齡配對 CI 低": np.percentile(b_m, 2.5), "年齡配對 CI 高": np.percentile(b_m, 97.5),
                 "5 歲層加權": p_strat}
            for ref in ("R3", "R2"):
                if mk in ("MIL", "STACK") or (mk == "R3" and ref == "R2"):
                    q_auc, qb_auc, q_m, qb_m, _ = res[ref]
                    r[f"Δ vs {ref}"] = p_auc - q_auc
                    r[f"Δ vs {ref} CI 低"], r[f"Δ vs {ref} CI 高"] = np.percentile(b_auc - qb_auc, [2.5, 97.5])
                    r[f"Δ年齡配對 vs {ref}"] = p_m - q_m
                    r[f"Δ年齡配對 vs {ref} CI 低"], r[f"Δ年齡配對 vs {ref} CI 高"] = np.percentile(b_m - qb_m, [2.5, 97.5])
            rows.append(r)
    return rows


def verdict(R, tag):
    m1 = R[(R["指標"] == "M1") & (R["資料"] == tag)].set_index("模型")
    out = {}
    for mk in ("MIL", "STACK"):
        r = m1.loc[MODELS[mk]]
        out[mk] = dict(d_matched=r["Δ年齡配對 vs R3"], ci=(r["Δ年齡配對 vs R3 CI 低"], r["Δ年齡配對 vs R3 CI 高"]),
                       success=bool(r["Δ年齡配對 vs R3"] >= 0.02 and r["Δ年齡配對 vs R3 CI 低"] > 0))
    return out


def stage_oof(cfg):
    C = load_frame("train", cfg)
    Pst = stack_oof(C)
    np.savez(f"{FM}/runs/{cfg}/stack_oof.npz", vol=np.array(C.index), P=Pst)
    S = all_scores(C, Pst)
    R = pd.DataFrame(evaluate(C, S, "train OOF（先導 cohort）", 0))
    R.to_csv(f"{TB}/metrics_oof_{cfg}.csv", index=False)
    v = verdict(R, "train OOF（先導 cohort）")
    json.dump(v, open(f"{TB}/verdict_oof_{cfg}.json", "w"), ensure_ascii=False, indent=1, default=float)
    show = ["指標", "模型", "n 陽", "n 陰", "AUROC", "年齡配對", "Δ vs R3", "Δ年齡配對 vs R3", "Δ年齡配對 vs R3 CI 低", "Δ年齡配對 vs R3 CI 高"]
    print(md_table(R[show])); print(json.dumps(v, ensure_ascii=False, default=float))
    # per-fold M1 (MIL / R3) for stability
    rows = []
    for k in range(5):
        x = C[C.fold == k]; m = x.fib3.isin([0, 2])
        rows.append({"fold": k, "n 明顯": int((x.fib3 == 2).sum()), "n 陰性": int((x.fib3 == 0).sum()),
                     "MIL M1": auroc((x.fib3[m] == 2).values, scores3(x[["p0", "p1", "p2"]].values[m.values])["ov"]),
                     "R3 M1": auroc((x.fib3[m] == 2).values, scores3(x[["r0", "r1", "r2"]].values[m.values])["ov"])})
    pd.DataFrame(rows).to_csv(f"{TB}/per_fold_m1_{cfg}.csv", index=False); print(pd.DataFrame(rows))
    # MIL vs R3 correlation
    print("spearman MIL ov vs R3 ov:", pd.Series(S["MIL"]["ov"]).corr(pd.Series(S["R3"]["ov"]), method="spearman"),
          "MIL ov vs age:", pd.Series(S["MIL"]["ov"]).corr(C.age.reset_index(drop=True), method="spearman"))


def stage_final(cfg):
    done = f"{WK}/final_{cfg}.done"
    assert not os.path.exists(done), "dev already evaluated"
    Ct = load_frame("train", cfg)
    Cd = load_frame("dev", cfg)
    Xt = feats(Ct); yt = Ct.fib3.values; ok = ~np.isnan(yt)
    m = fit_stack(Xt[ok], yt[ok].astype(int))
    Pst = m.predict_proba(feats(Cd))
    np.savez(f"{FM}/runs/{cfg}/stack_dev.npz", vol=np.array(Cd.index), P=Pst)
    S = all_scores(Cd, Pst)
    R = pd.DataFrame(evaluate(Cd, S, "dev", 1))
    R.to_csv(f"{TB}/metrics_dev_{cfg}.csv", index=False)
    v = verdict(R, "dev")
    json.dump(v, open(f"{TB}/verdict_dev_{cfg}.json", "w"), ensure_ascii=False, indent=1, default=float)
    open(done, "w").write(pd.Timestamp.now().isoformat())
    show = ["指標", "模型", "n 陽", "n 陰", "AUROC", "年齡配對", "Δ vs R3", "Δ年齡配對 vs R3", "Δ年齡配對 vs R3 CI 低", "Δ年齡配對 vs R3 CI 高"]
    print(md_table(R[show])); print(json.dumps(v, ensure_ascii=False, default=float))


LOBE = {10: "左上葉", 11: "左下葉", 12: "右上葉", 13: "右中葉", 14: "右下葉"}


def stage_attn(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
    C = load_frame("train", cfg)
    idx = pd.read_csv(FM + "/shards/" + IDXF)
    att = np.load(f"{FM}/runs/{cfg}/att_oof.npy").astype(np.float32)
    pos = {v: i for i, v in enumerate(idx.volume)}
    ii = np.array([pos[v] for v in C.index])
    A_ = att[ii]
    KS = ("lobe", "apex", "dist_mm", "z_frac"); acc = {k: [] for k in KS}
    for v in C.index:
        with np.load(f"{WK}/meta/{v}.npz") as m:
            for k in KS:
                acc[k].append(m[k])
    lobe, apex, dist, zf = (np.stack(acc[k]) for k in KS)
    groups = [("明顯纖維化", C.fib3.values == 2), ("輕微疤痕或條帶", C.fib3.values == 1), ("陰性", C.fib3.values == 0),
              ("灰區（遮罩）", C.grey_atel.values.astype(bool))]
    rows = []
    for gname, g in groups:
        r = {"組": gname, "n": int(g.sum())}
        for lb, ln in LOBE.items():
            r[f"注意力 {ln}"] = float((A_[g] * (lobe[g] == lb)).sum(1).mean())
            r[f"取樣 {ln}"] = float((lobe[g] == lb).mean())
        r["注意力 肺尖（上 25%）"] = float((A_[g] * apex[g]).sum(1).mean()); r["取樣 肺尖"] = float(apex[g].mean())
        r["注意力 距胸膜 ≤5 mm"] = float((A_[g] * (dist[g] <= 5)).sum(1).mean()); r["取樣 ≤5 mm"] = float((dist[g] <= 5).mean())
        r["注意力加權 z 位置"] = float((A_[g] * zf[g]).sum(1).mean()); r["注意力最大值中位數"] = float(np.median(A_[g].max(1)))
        r["前 10 個 instance 的注意力和（中位數）"] = float(np.median(np.sort(A_[g], 1)[:, -10:].sum(1)))
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{TB}/attention_location_{cfg}.csv", index=False)
    print(pd.DataFrame(rows).T)
    s = scores3(C[["p0", "p1", "p2"]].values)["ov"]
    order = np.argsort(-s)
    tp = [i for i in order if C.fib3.values[i] == 2][:5]
    fp = [i for i in order if C.fib3.values[i] == 0][:5]

    os.makedirs(f"{FG}/attention", exist_ok=True)
    for kind, lst in (("TP", tp), ("FP", fp)):
        for rank, i in enumerate(lst):
            v = C.index[i]; top = np.argsort(-A_[i])[:8]
            x = np.load(f"{WK}/patches/{v}.npy")
            fig, ax = plt.subplots(2, 4, figsize=(12, 7.4), gridspec_kw={"hspace": 0.18})
            for a_, j in zip(ax.flat, top):
                a_.imshow(x[j, 1].T[::-1], cmap="gray", vmin=0, vmax=255)
                a_.set_title(f"att {A_[i, j]:.3f}｜{LOBE.get(int(lobe[i, j]), '?')}｜z {zf[i, j]:.2f}｜{dist[i, j]:.0f} mm", fontsize=9)
                a_.axis("off")
            lab = {0: "陰性", 1: "輕微", 2: "明顯"}[int(C.fib3.values[i])]
            fig.suptitle(f"{'真陽性' if kind == 'TP' else '偽陽性'} #{rank + 1}  {v}  真實={lab}  年齡 {C.age.values[i]:.0f}  "
                         f"MIL log(p明顯/p陰性)={s[i]:.2f}  R3 p明顯={C.r2.values[i]:.2f}\n前 8 個注意力 patch（中央 5 mm 切片，肺窗 -1024..200 HU，67 mm）",
                         fontsize=10)
            plt.tight_layout(); plt.savefig(f"{FG}/attention/{kind}{rank + 1}_{v}.png", dpi=90); plt.close()
    # attention vs sampling summary figure
    D = pd.DataFrame(rows).set_index("組")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.2
    for k, g in enumerate(["明顯纖維化", "陰性"]):
        ax.bar(np.arange(5) + k * w, [D.loc[g, f"注意力 {ln}"] for ln in LOBE.values()], w, label=f"注意力：{g}")
    ax.bar(np.arange(5) + 2 * w, [D.loc["陰性", f"取樣 {ln}"] for ln in LOBE.values()], w, label="取樣比例（陰性）", color="#bbb")
    ax.set_xticks(np.arange(5) + w); ax.set_xticklabels(list(LOBE.values())); ax.set_ylabel("比例"); ax.legend(fontsize=8)
    ax.set_title("注意力在各肺葉的分布 vs 取樣比例（train OOF）")
    plt.tight_layout(); plt.savefig(f"{FG}/attention_by_lobe.png", dpi=110); plt.close()


if __name__ == "__main__":
    st, cfg = sys.argv[1], sys.argv[2]
    {"oof": stage_oof, "final": stage_final, "attn": stage_attn}[st](cfg)
