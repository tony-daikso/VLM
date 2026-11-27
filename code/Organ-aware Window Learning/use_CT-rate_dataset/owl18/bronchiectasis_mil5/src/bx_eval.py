#!/usr/bin/env python3
"""bronchiectasis_mil5 step 3 (CT-rate CPU): pre-registered evaluation (prereg.md).

stages
  oof   <cfg> <stage=pilot|full> : train OOF of the stage cohort. models (a) MIL alone, (b) stack MIL + B5 (nested by fold),
                                   B5 = 5 mm s0 baseline snapshot.  AUROC + patient-bootstrap CI + age-matched (+-2 y) + CI,
                                   paired delta vs B5 on the same draws; IPW weights (pilot) in every AUROC.
                                   + subgroups, age strata, peribronchial thickening (c1).  -> tables/*_<stage>_<cfg>.csv
  final <cfg> <stage>            : ONE dev evaluation (refuses twice: work/final_dev.done)
test_locked / official valid never read."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

O = "/media/daikso/Tony/CT-rate/owl18"
B = O + "/bronchiectasis_mil5"
TB, WK = B + "/tables", B + "/work"
sys.path.insert(0, O + "/fibrosis_analysis/src")
from fa_common import strat_auc, md_table  # noqa: E402

AGE_TOL, NB = 2.0, 1000
LUNG_OTHER = ["emphysema", "atelectasis", "lung_nodule", "lung_opacity", "pleural_effusion", "mosaic_attenuation_pattern",
              "peribronchial_thickening", "consolidation", "interlobular_septal_thickening", "pulmonary_fibrotic_sequela"]
MODELS = {"MIL": "(a) MIL 單獨", "STACK": "(b) MIL＋B5 堆疊", "B5": "B5 現行 5 mm 基線"}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_frame(split, cfg, stage):
    C = pd.read_csv(f"{WK}/cohort_{stage if split == 'train' else 'dev'}.csv").set_index("volume")
    b = pd.read_csv(B + f"/baseline/{'oof' if split == 'train' else 'dev'}_scores.csv").set_index("volume")
    C["b5_bx"] = logit(b.bronchiectasis.reindex(C.index).values)
    C["b5_pbt"] = logit(b.peribronchial_thickening.reindex(C.index).values)
    run = f"{B}/runs/{cfg}" if stage == "pilot" else f"{B}/runs/full_{cfg}"
    mil = pd.read_csv(f"{run}/{'oof' if split == 'train' else 'dev'}.csv").set_index("volume")
    n0 = len(C)
    C = C.join(mil[[c for c in mil.columns if c.startswith("logit_")]], how="inner")
    if len(C) != n0:
        print(f"WARNING {split}: {n0 - len(C)} cohort rows without MIL prediction (extraction failures) dropped")
    M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
    for c in ["grp", "mild", "severe", "nlobes", "mucus", "neg_type"] + ["y_" + f for f in LUNG_OTHER]:
        C[c] = M[c].reindex(C.index).values
    assert C[["b5_bx", "logit_bx"]].notna().all().all()
    return C, run


def stack_feats(C, task):
    mil = [c for c in ("logit_bx", "logit_pbt") if c in C.columns]
    return np.c_[C[mil].values, C["b5_" + task].values]


def fit_stack(X, y, w):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)).fit(
        X, y, logisticregression__sample_weight=w)


def stack_oof(C, task):
    X = stack_feats(C, task); y = C["y_" + task].values; f = C.fold.values.astype(int); w = C.w_ipw.values
    s = np.full(len(C), np.nan)
    for k in sorted(set(f)):
        tr = (f != k) & ~np.isnan(y)
        m = fit_stack(X[tr], y[tr].astype(int), w[tr]); s[f == k] = m.decision_function(X[f == k])
    return s


def boot_counts(pid, n_boot=NB, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def pair_eval(sp, sn, ap, an, wp, wn, WP, WN):
    """weighted AUROC + age-matched AUROC, point (weights wp/wn) and bootstrap (WP, WN already include ipw)."""
    d = sp[:, None] - sn[None]
    G = ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
    near = (np.abs(ap[:, None] - an[None]) <= AGE_TOL).astype(np.float32)
    p_auc = float(wp @ G @ wn / (wp.sum() * wn.sum()))
    p_m = float(wp @ (G * near) @ wn / (wp @ near @ wn))
    t = WP @ G; tm = WP @ (G * near)
    b_auc = (t * WN).sum(1) / (WP.sum(1) * WN.sum(1))
    b_m = (tm * WN).sum(1) / ((WP @ near) * WN).sum(1)
    return p_auc, b_auc, p_m, b_m


def evaluate(C, S, task, comps, tag, W):
    """comps: list of (name, pos mask, neg mask). S: model -> score array."""
    rows = []
    age = C.age.values.astype(float); w = C.w_ipw.values
    for nm, P_, N_ in comps:
        okP = P_ & ~np.isnan(age); okN = N_ & ~np.isnan(age)
        if okP.sum() < 5 or okN.sum() < 5:
            continue
        WP, WN = W[:, okP] * w[okP], W[:, okN] * w[okN]
        res = {mk: pair_eval(S[mk][okP], S[mk][okN], age[okP], age[okN], w[okP], w[okN], WP, WN) for mk in S}
        for mk in S:
            p_auc, b_auc, p_m, b_m = res[mk]
            y = np.r_[np.ones(okP.sum()), np.zeros(okN.sum())]
            r = {"資料": tag, "任務": task, "比較": nm, "n 陽": int(okP.sum()), "n 陰": int(okN.sum()), "模型": MODELS[mk],
                 "AUROC": p_auc, "AUROC CI 低": np.percentile(b_auc, 2.5), "AUROC CI 高": np.percentile(b_auc, 97.5),
                 "年齡配對": p_m, "年齡配對 CI 低": np.percentile(b_m, 2.5), "年齡配對 CI 高": np.percentile(b_m, 97.5)}
            if C.w_ipw.nunique() == 1:
                r["5 歲層加權"] = strat_auc(y, np.r_[S[mk][okP], S[mk][okN]], np.r_[age[okP], age[okN]])
            if mk != "B5":
                q_auc, qb_auc, q_m, qb_m = res["B5"]
                r["Δ vs B5"] = p_auc - q_auc
                r["Δ vs B5 CI 低"], r["Δ vs B5 CI 高"] = np.percentile(b_auc - qb_auc, [2.5, 97.5])
                r["Δ年齡配對 vs B5"] = p_m - q_m
                r["Δ年齡配對 vs B5 CI 低"], r["Δ年齡配對 vs B5 CI 高"] = np.percentile(b_m - qb_m, [2.5, 97.5])
            rows.append(r)
    return rows


def comps_main(C):
    y = C.y_bx.values
    return [("支擴 D0：全部陽性 對 全部陰性【主】", y == 1, y == 0)]


def comps_sub(C):
    y = C.y_bx.values; P = y == 1; N = y == 0
    oth = (C[["y_" + f for f in LUNG_OTHER]].fillna(0).sum(1) > 0).values
    g = C.grp.fillna("").values
    pbt = C.y_peribronchial_thickening.fillna(0).values == 1
    fib = C.y_pulmonary_fibrotic_sequela.fillna(0).values == 1
    age = C.age.values
    out = [(f"陽性子群：{zh} 對 全部陰性", P & (g == k), N) for k, zh in
           [("cystic", "囊狀／曲張"), ("traction", "牽引性"), ("generic", "泛稱 bronchiectasis"), ("cyl", "圓柱狀"),
            ("ectasia", "ectasia 慣用句"), ("dilat", "支氣管擴大／dilated")]]
    out += [("陽性：輕度字眼 對 全部陰性", P & (C.mild.values == True), N),  # noqa: E712
            ("陽性：≥3 葉 對 全部陰性", P & (C.nlobes.fillna(0).values >= 3), N),
            ("陽性：提黏液栓 對 全部陰性", P & (C.mucus.values == True), N),  # noqa: E712
            ("單純支擴（無其他肺病）對 全部陰性", P & ~oth, N),
            ("單純支擴 對 無其他肺病陰性", P & ~oth, N & ~oth),
            ("全部陽性 對 有支氣管周圍增厚的陰性", P, N & pbt),
            ("全部陽性 對 有纖維化的陰性", P, N & fib),
            ("全部陽性 對 無其他肺病陰性", P, N & ~oth),
            ("全部陽性 對 整體正常句陰性", P, N & (C.neg_type.values == "absent_整體正常句"))]
    for lo, hi, nm in [(0, 40, "<40"), (40, 60, "40–59"), (60, 75, "60–74"), (75, 200, "≥75")]:
        a = (age >= lo) & (age < hi)
        out.append((f"年齡層 {nm}", P & a, N & a))
    return out


def comps_pbt(C):
    y = C.y_pbt.values
    return [("支氣管周圍增厚：全部陽性 對 全部陰性", y == 1, y == 0)]


def run_all(C, tag, seed, stack_fn):
    W = boot_counts(C.patient_id.values, NB, seed)
    C = C.copy()
    C["st_bx"] = stack_fn(C, "bx")
    S = {"MIL": C.logit_bx.values, "STACK": C.st_bx.values, "B5": C.b5_bx.values}
    main = pd.DataFrame(evaluate(C, S, "支氣管擴張", comps_main(C), tag, W))
    sub = pd.DataFrame(evaluate(C, S, "支氣管擴張", comps_sub(C), tag, W))
    # 支氣管周圍增厚 (secondary, descriptive): c1 uses its own pbt output; c2 (bx-only) uses the MIL bx logit as the MIL score
    # and the stack [MIL bx logit, B5 pbt logit] (added 11-23 after the user chose the full run with c2; not a verdict metric)
    C["st_pbt"] = stack_fn(C, "pbt")
    S2 = {"MIL": (C.logit_pbt if "logit_pbt" in C.columns else C.logit_bx).values, "STACK": C.st_pbt.values, "B5": C.b5_pbt.values}
    pbt = pd.DataFrame(evaluate(C, S2, "支氣管周圍增厚", comps_pbt(C), tag, W))
    return C, main, sub, pbt


def verdict(R):
    out = {}
    for mk in ("MIL", "STACK"):
        r = R[R["模型"] == MODELS[mk]].iloc[0]
        out[mk] = dict(d_matched=r["Δ年齡配對 vs B5"], ci=(r["Δ年齡配對 vs B5 CI 低"], r["Δ年齡配對 vs B5 CI 高"]),
                       d_auc=r["Δ vs B5"], ci_auc=(r["Δ vs B5 CI 低"], r["Δ vs B5 CI 高"]),
                       success=bool(r["Δ年齡配對 vs B5"] >= 0.02 and r["Δ年齡配對 vs B5 CI 低"] > 0))
    return out


SHOW = ["比較", "模型", "n 陽", "n 陰", "AUROC", "年齡配對", "Δ vs B5", "Δ年齡配對 vs B5", "Δ年齡配對 vs B5 CI 低", "Δ年齡配對 vs B5 CI 高"]


def save(main, sub, pbt, name):
    main.to_csv(f"{TB}/metrics_{name}.csv", index=False); sub.to_csv(f"{TB}/subgroups_{name}.csv", index=False)
    if pbt is not None:
        pbt.to_csv(f"{TB}/pbt_{name}.csv", index=False)
    v = verdict(main)
    json.dump(v, open(f"{TB}/verdict_{name}.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(md_table(main[SHOW])); print(json.dumps(v, ensure_ascii=False, default=float))
    print(md_table(sub[SHOW]))
    if pbt is not None:
        print(md_table(pbt[SHOW]))


def stage_oof(cfg, stage):
    C, run = load_frame("train", cfg, stage)
    tag = f"train OOF（{stage}）"
    C2, main, sub, pbt = run_all(C, tag, 0, stack_oof)
    np.savez(f"{run}/stack_oof.npz", vol=np.array(C2.index), st_bx=C2.st_bx.values,
             st_pbt=C2.st_pbt.values if "st_pbt" in C2 else np.array([]))
    save(main, sub, pbt, f"oof_{stage}_{cfg}")
    rows = []
    for k in range(5):
        x = C2[C2.fold == k]
        from fa_common import auroc
        rows.append({"fold": k, "n 陽": int((x.y_bx == 1).sum()), "n 陰": int((x.y_bx == 0).sum()),
                     "MIL": auroc(x.y_bx.values, x.logit_bx.values), "B5": auroc(x.y_bx.values, x.b5_bx.values),
                     "堆疊": auroc(x.y_bx.values, x.st_bx.values)})
    pd.DataFrame(rows).to_csv(f"{TB}/per_fold_{stage}_{cfg}.csv", index=False); print(pd.DataFrame(rows))
    print("spearman MIL vs B5:", C2.logit_bx.corr(C2.b5_bx, method="spearman"), " MIL vs age:", C2.logit_bx.corr(C2.age, method="spearman"))


def stage_final(cfg, stage):
    done = f"{WK}/final_dev.done"
    assert not os.path.exists(done), "dev already evaluated"
    Ct, run = load_frame("train", cfg, stage)
    Cd, _ = load_frame("dev", cfg, stage)

    def stack_dev(Cx, task):
        X = stack_feats(Ct, task); y = Ct["y_" + task].values; ok = ~np.isnan(y)
        m = fit_stack(X[ok], y[ok].astype(int), Ct.w_ipw.values[ok])
        return m.decision_function(stack_feats(Cx, task))
    C2, main, sub, pbt = run_all(Cd, "dev", 1, stack_dev)
    np.savez(f"{run}/stack_dev.npz", vol=np.array(C2.index), st_bx=C2.st_bx.values,
             st_pbt=C2.st_pbt.values if "st_pbt" in C2 else np.array([]))
    save(main, sub, pbt, f"dev_{stage}_{cfg}")
    open(done, "w").write(f"{pd.Timestamp.now().isoformat()} {stage} {cfg}")


if __name__ == "__main__":
    st, cfg, stage = sys.argv[1], sys.argv[2], sys.argv[3]
    {"oof": stage_oof, "final": stage_final}[st](cfg, stage)
