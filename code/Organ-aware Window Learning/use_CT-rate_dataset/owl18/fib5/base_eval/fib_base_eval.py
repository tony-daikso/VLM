#!/usr/bin/env python3
"""肺纖維化 base（無優化）：既有 5 mm 凍結特徵線性 probe 分數，用 fib5 最終堆疊的同一套 rows / 指標 / bootstrap 重算 AUROC。
不訓練、不推論、不重評 dev（只讀現成分數；不碰任何 dev.done）。
rows    = fib5_stack.load_frame（cohort_full / cohort_dev ∩ r3x R3 ∩ r3x R2 ∩ MIL full_c1_5mm），與 stack/final_5mm 完全相同。
指標    = fib5_stack.METRICS：M1 明顯 vs 陰性【主】、M1abs 明顯 vs 明確否認陰性、M2 輕微 vs 陰性、M3 任一陽性 vs 陰性。
bootstrap = fib5_stack.boot_counts（病人層級 1000 次；OOF seed 0、dev seed 1），±2 歲年齡配對。
核對：同程式重算 STACK（讀 final_5mm/stack_{oof,dev}.npz）、MIL、R3、R2，須與 final_5mm/metrics_{oof,dev}.csv 一致。
base 分數 = pulmonary_fibrotic_sequela 欄（二元 probe，同一分數用於 ov/mild/any）：
  base(RADAR) = all5mm/heads/U3_radar_base/out5mm/lin_gate；base(OWL) = all5mm/heads/U4_owl_probe/out5mm/v6/runs/E0__mean__stdunit
  （E0__sel__stdunit 的纖維化欄與 mean 版逐例相同，也列出供核對）。test_locked / 官方 valid 不讀。"""
import os, sys, types
import numpy as np, pandas as pd
O = "/media/daikso/Tony/CT-rate/owl18"
F5 = O + "/fib5"
sys.path.insert(0, F5 + "/stack")
import fib5_stack as FS  # noqa
OUT = F5 + "/base_eval"
H = O + "/all5mm/heads"
BASE = {"OWL": H + "/U4_owl_probe/out5mm/v6/runs/E0__mean__stdunit",
        "OWL_sel": H + "/U4_owl_probe/out5mm/v6/runs/E0__sel__stdunit",
        "RADAR": H + "/U3_radar_base/out5mm/lin_gate"}
NAMES = {"STACK": "最終堆疊", "MIL": "MIL", "R3": "R3", "R2": "R2",
         "OWL": "base(OWL) E0 mean", "OWL_sel": "base(OWL) E0 sel（核對用）", "RADAR": "base(RADAR) lin_gate"}
FIN = F5 + "/stack/final_5mm"


def base_score(d, split, idx, fold=None):
    p = f"{FS.guard_path(d, 'base dir')}/{'oof' if split == 'train' else 'dev'}_scores.csv"
    x = pd.read_csv(p).set_index("volume")
    FS.guard_ids(x.index, p)
    if fold is not None:
        assert (x["fold"].reindex(idx).values == fold).all(), f"{p}: OOF fold differs from cohort fold"
    s = x[FS.F].reindex(idx).values.astype(float)
    assert np.isfinite(s).all(), p
    return s


def evaluate(C, S, tag, seed):
    W = FS.boot_counts(C.patient_id.values, FS.NB, seed)
    age = C.age.values.astype(float)
    rows = []
    for mid, nm, key, pf, nf in FS.METRICS:
        P_, N_ = pf(C).values & ~np.isnan(age), nf(C).values & ~np.isnan(age)
        WP, WN = W[:, P_], W[:, N_]
        res = {}
        for mk in S:
            s = S[mk][key]
            d = s[P_][:, None] - s[N_][None]
            G = ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
            near = (np.abs(age[P_][:, None] - age[N_][None]) <= FS.AGE_TOL).astype(np.float32)
            b = ((WP @ G) * WN).sum(1) / (WP.sum(1) * WN.sum(1))
            bm = ((WP @ (G * near)) * WN).sum(1) / ((WP @ near) * WN).sum(1)
            res[mk] = (G.mean(), b, (G * near).sum() / near.sum(), bm)
        for mk in S:
            pa, b, pm, bm = res[mk]
            r = {"資料": tag, "指標": mid, "指標名稱": nm, "n 陽": int(P_.sum()), "n 陰": int(N_.sum()), "模型": NAMES[mk], "key": mk,
                 "AUROC": pa, "CI 低": np.percentile(b, 2.5), "CI 高": np.percentile(b, 97.5),
                 "±2歲配對": pm, "±2歲配對 CI 低": np.percentile(bm, 2.5), "±2歲配對 CI 高": np.percentile(bm, 97.5)}
            for ref in ("RADAR", "OWL"):
                if mk != ref:
                    q = res[ref]
                    r[f"Δ 此模型−{ref}"] = pa - q[0]
                    r[f"Δ−{ref} CI 低"], r[f"Δ−{ref} CI 高"] = np.percentile(b - q[1], [2.5, 97.5])
            rows.append(r)
        FS.say(tag, mid, {k: round(float(res[k][0]), 4) for k in S})
    return pd.DataFrame(rows)


def main():
    a = types.SimpleNamespace(r3_dir=F5 + "/r3x/R3", r2_dir=F5 + "/r3x/R2", cohort_train=FS.DEF["cohort_train"], cohort_dev=FS.DEF["cohort_dev"])
    mo = FS.read_mil(F5 + "/runs/full_c1_5mm/oof.csv", ["p0", "p1", "p2", "fold"])
    md = FS.read_mil(F5 + "/runs/full_c1_5mm/dev.csv", ["p0", "p1", "p2"])
    out = []
    for split, mil, tag, seed, npz in (("train", mo, "train OOF", 0, "stack_oof.npz"), ("dev", md, "dev", 1, "stack_dev.npz")):
        C = FS.load_frame(a, split, mil)
        z = np.load(f"{FIN}/{npz}", allow_pickle=True)
        assert (z["vol"].astype(str) == np.array(C.index)).all(), "stack npz rows differ"
        r2 = FS.logit(C.s_r2.values)
        S = {"STACK": FS.scores3(z["P"]), "MIL": FS.scores3(C[["p0", "p1", "p2"]].values), "R3": FS.scores3(C[["r0", "r1", "r2"]].values),
             "R2": {k: r2 for k in ("ov", "mild", "any")}}
        fold = C.fold.values if split == "train" else None
        for k, d in BASE.items():
            s = FS.logit(base_score(d, split, C.index, fold))
            S[k] = {kk: s for kk in ("ov", "mild", "any")}
        out.append(evaluate(C, S, tag, seed))
    R = pd.concat(out)
    R.to_csv(f"{OUT}/fib_base_metrics.csv", index=False)
    # 核對既有結果
    chk = []
    for tag, f in (("train OOF", "metrics_oof.csv"), ("dev", "metrics_dev.csv")):
        E = pd.read_csv(f"{FIN}/{f}").set_index(["指標", "key"])
        for (mid, mk), e in E.iterrows():
            n = R[(R["資料"] == tag) & (R["指標"] == mid) & (R.key == mk)].iloc[0]
            chk.append({"資料": tag, "指標": mid, "key": mk, "既有 AUROC": e.AUROC, "重算 AUROC": n.AUROC, "既有 CI": f"{e['CI 低']:.4f}-{e['CI 高']:.4f}",
                        "重算 CI": f"{n['CI 低']:.4f}-{n['CI 高']:.4f}", "既有 ±2歲": e["±2歲配對"], "重算 ±2歲": n["±2歲配對"],
                        "max|diff|": max(abs(e.AUROC - n.AUROC), abs(e["CI 低"] - n["CI 低"]), abs(e["CI 高"] - n["CI 高"]), abs(e["±2歲配對"] - n["±2歲配對"]))})
    K = pd.DataFrame(chk); K.to_csv(f"{OUT}/check_vs_final_5mm.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 200):
        print(R[["資料", "指標", "key", "n 陽", "n 陰", "AUROC", "CI 低", "CI 高", "±2歲配對"]].round(4).to_string())
        print(K.round(5).to_string())
    print("MAX_CHECK_DIFF", K["max|diff|"].max())


if __name__ == "__main__":
    main()
