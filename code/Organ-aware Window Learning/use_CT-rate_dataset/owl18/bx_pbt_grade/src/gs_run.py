#!/usr/bin/env python3
"""bx_pbt_grade (CT-rate CPU): graded labels v2 (確定／可能／不確定／陰性-明確否認／陰性-沒提到) for 支氣管擴張 /
支氣管周圍增厚; retrain + evaluate the d117_5mm_full final stack (5 mm 基準 s0 ＋ MIL ＋ Dataset117 定量頭 ＋ 嵌入頭).
Pre-registration: ../prereg.md (md5 in ../prereg.md5; oof / dev refuse to run if it is missing or changed).

Inputs (5 mm lineage only, gs_common.PATHS; master.pkl never read):
  B = airway_5mm_restack/s0_5mm logit (v6-trained, fixed)      M = bronchiectasis_mil5 full_c2 logit_bx (v6-trained, fixed)
  q = quant GBM on the 141 frozen D117 features                 e = emb head (median-impute, scale, PCA64 whiten, LR C=.1)
  fold / age / patient_id = owl18/split.csv ; v6 labels = all5mm U5_opt6 labels_traindev.csv ; grades = labels/grade_labels.csv
  「不確定」 is masked (training and evaluation).
Training methods (q / e heads + fuser retrained; B and M fixed; fold, features, hyper-parameters = d117_5mm_full):
  a   current model, v6 binary (= d117_5mm_full 'A＋MIL＋D117（主要）'; OOF from results/repro_oof_pred_<f>.csv, which the repro
      stage reproduced bit-exactly; dev from d117_5mm_full/results/dev_pred_<f>.csv)          score = P(陽性)
  ap  (a′) binary, 陽性 = v2 確定∪可能 ; fuser LR(C=1) on [B, M, L(q), L(e)]                   score = P(陽性)
  b   3-class 陰性/可能/確定 ; GBM multiclass + multinomial emb LR ; multinomial LR(C=1) fuser on
      [B, M, q_ov, q_mild, e_ov, e_mild] (ov = log P確定/P陰性, mild = log P可能/P陰性)          score = P(確定) + 0.5·P(可能)
  c   binary 確定∪可能 with sample weight 0.5 for 可能 (heads and fuser)                       score = P(陽性)
Metrics: M1 確定 vs 全部陰性【主】, M3 確定＋可能 vs 全部陰性, M2 可能 vs 全部陰性, M1abs 確定 vs 明確否認; descriptive:
  支擴 M1 by bx_traction (explicit / context / none).  AUROC, 5-y-bin matched, ±2 y matched; patient bootstrap 1000 (OOF seed 1,
  dev seed 2), same draws for every method -> paired Δ.
Selection (per disease, OOF only): b or c is adopted if Δ M1 AUROC vs a has 95% CI lower bound > 0 and Δ M3 AUROC CI upper bound
  ≥ −.01; if both qualify the higher OOF M1 AUROC wins; otherwise a.  dev: once, a + the selected setting (a only if a selected).
Stages:
  repro      a on v6 binary, all 8 f_eval combos, train OOF only (done 11-25: bit-exact)
  flowcheck  FAKE grades from v6 + fold 4 as pseudo-dev: exercises every code path; writes only timing / shapes
  oof        real grades, train OOF, selection, full-train refit models
  dev        once (refuses twice)
test_locked never read.  usage: python -B gs_run.py {repro|flowcheck|oof|dev} [--nboot N]"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gs_common as C  # noqa: E402
from gs_common import say, rd, L  # noqa: E402

COMBOS = {"A 基線 s0-5mm": ["B"], "A＋D117": ["B", "q", "e"], "A＋MIL": ["B", "M"], "A＋MIL＋D117（主要）": ["B", "M", "q", "e"],
          "D117 定量＋嵌入": ["q", "e"], "D117 定量": ["q"], "D117 嵌入": ["e"], "MIL 單獨": ["M"]}
FINAL = "A＋MIL＋D117（主要）"
METHODS = {"a": "(a) 二元・v6 標籤（現狀）", "ap": "(a′) 二元・v2 確定＋可能", "b": "(b) 三類 multinomial", "c": "(c) 二元・可能權重 0.5"}
METRICS = [("M1", "確定 vs 全部陰性【主】", lambda g, k: g == 2, lambda g, k: g == 0),
           ("M3", "確定＋可能 vs 全部陰性", lambda g, k: g >= 1, lambda g, k: g == 0),
           ("M2", "可能 vs 全部陰性", lambda g, k: g == 1, lambda g, k: g == 0),
           ("M1abs", "確定 vs 明確否認", lambda g, k: g == 2, lambda g, k: (g == 0) & (k == "denied"))]
DPAIRS = [("ap", "a"), ("b", "a"), ("c", "a"), ("b", "ap"), ("c", "ap")]
TRACTION = ["explicit", "context", "none"]
GRADE_MAP = {"確定": (2, None), "可能": (1, None), "不確定": None, "陰性明確否認": (0, "denied"), "陰性沒提到": (0, "unmentioned")}
M3_FLOOR = -0.01


def norm(v):
    s = str(v).strip().lower()
    for ch in " -_／/–—:：":
        s = s.replace(ch, "")
    return s


def parse_grades(series):
    g = np.full(len(series), np.nan); k = np.array([None] * len(series), dtype=object)
    unknown, n_masked, n_missing = set(), 0, 0
    for i, v in enumerate(series.values):
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
            n_missing += 1; continue
        key = norm(v)
        if key not in GRADE_MAP:
            unknown.add(str(v)); continue
        if GRADE_MAP[key] is None:
            n_masked += 1; continue
        g[i], k[i] = GRADE_MAP[key]
    assert not unknown, f"unknown grade values {sorted(unknown)}"
    return g, k, n_masked, n_missing


# ------------------------------------------------------------------ data
def train_frame():
    sp = pd.read_csv(rd(C.PATHS["split"])).set_index("volume")
    v6 = pd.read_csv(rd(C.PATHS["v6"])).set_index("volume")
    s0 = pd.read_csv(rd(C.PATHS["s0_oof"])).set_index("volume")
    mo = pd.read_csv(rd(C.PATHS["mil_oof"])).set_index("volume")
    tr = [i for i in s0.index if i in mo.index]
    assert len(tr) == 21481 and all(i.startswith("train_") for i in tr)
    assert set(sp.loc[tr, "split"]) == {"train"}
    assert (sp.loc[tr, "fold"].values == s0.loc[tr, "fold"].values).all() and (sp.loc[tr, "fold"].values == mo.loc[tr, "fold"].values).all()
    F = pd.DataFrame(index=pd.Index(tr, name="volume"))
    F["fold"] = sp.loc[tr, "fold"].astype(int).values
    F["age"] = sp.loc[tr, "age"].astype(float).values
    F["patient_id"] = sp.loc[tr, "patient_id"].values
    F["M"] = mo.loc[tr, "logit_bx"].values
    for f in C.TARGETS:
        F["v6_" + f] = v6[f].reindex(tr).values
        F["s0_" + f] = s0.loc[tr, f].values
    return F


def dev_frame():
    sp = pd.read_csv(rd(C.PATHS["split"])).set_index("volume")
    v6 = pd.read_csv(rd(C.PATHS["v6"])).set_index("volume")
    s0 = pd.read_csv(rd(C.PATHS["s0_dev"], allow_dev=True)).set_index("volume")
    md = pd.read_csv(rd(C.PATHS["mil_dev"], allow_dev=True)).set_index("volume")
    dv = list(s0.index)
    assert set(dv) == set(md.index) and len(dv) == 2384 and all(i.startswith("train_") for i in dv)
    assert set(sp.loc[dv, "split"]) == {"dev"}
    F = pd.DataFrame(index=pd.Index(dv, name="volume"))
    F["fold"] = -1
    F["age"] = sp.loc[dv, "age"].astype(float).values
    F["patient_id"] = sp.loc[dv, "patient_id"].values
    F["M"] = md.loc[dv, "logit_bx"].values
    for f in C.TARGETS:
        F["v6_" + f] = v6[f].reindex(dv).values
        F["s0_" + f] = s0.loc[dv, f].values
    return F


def grade_labels(F, split):
    G = pd.read_csv(rd(C.PATHS["grade"])).set_index("volume")
    G = G[G["split"] == split]                      # the other split's rows are dropped immediately
    sp = pd.read_csv(rd(C.PATHS["split"])).set_index("volume")
    assert (sp.loc[G.index, "split"] == split).all(), "grade_labels split disagrees with split.csv"
    out, info = {}, {}
    for f, col in C.GRADE_COL.items():
        g, k, nm, nmiss = parse_grades(G[col].reindex(F.index))
        out[f] = (g, k)
        info[f] = {"masked 不確定": nm, "missing (no label row)": nmiss}
    tra = G["bx_traction"].reindex(F.index).astype(object).where(lambda s: s.notna(), None).values
    return out, tra, info


# ------------------------------------------------------------------ heads
def emb_cache(Ev, fo):
    cache = {}
    for k in sorted(np.unique(fo)):
        m = fo == k
        tf = C.emb_tf()
        cache[k] = (tf.fit_transform(Ev[~m]), tf.transform(Ev[m]))
    return cache


def head_oof(Xq, Z, y, fo, sw=None):
    K = len(np.unique(y))
    Pq = np.full((len(y), K), np.nan); Pe = np.full((len(y), K), np.nan)
    for k in sorted(np.unique(fo)):
        m = fo == k
        kw = {} if sw is None else {"sample_weight": sw[~m]}
        Pq[m] = C.gbm().fit(Xq[~m], y[~m], **kw).predict_proba(Xq[m])
        Pe[m] = C.emb_lr().fit(Z[k][0], y[~m], **kw).predict_proba(Z[k][1])
    return Pq, Pe


def fuse_oof(make, Zf, y, fo, sw=None):
    R = None
    for k in sorted(np.unique(fo)):
        m = fo == k
        kw = {} if sw is None else {"sample_weight": sw[~m]}
        r = make().fit(Zf[~m], y[~m], **kw).predict_proba(Zf[m])
        if R is None:
            R = np.full((len(y), r.shape[1]), np.nan)
        R[m] = r
    return R


SPEC = {  # method -> (target, sample weight)
    "ap": (lambda g: (g >= 1).astype(int), lambda g: None),
    "c": (lambda g: (g >= 1).astype(int), lambda g: np.where(g == 1, 0.5, 1.0)),
    "b": (lambda g: g.astype(int), lambda g: None),
}


def fuser_inputs(meth, B, M, Pq, Pe):
    if meth in ("ap", "c"):
        return np.c_[B, M, L(Pq[:, 1]), L(Pe[:, 1])]
    qo, qm, _ = C.lr3(Pq); eo, em, _ = C.lr3(Pe)
    return np.c_[B, M, qo, qm, eo, em]


def score(meth, P):
    return P[:, 2] + 0.5 * P[:, 1] if meth == "b" else P[:, 1]


def all_methods_oof(Xq, Z, g, fo, B, M, full=None):
    S, models = {}, {}
    for meth, (tfn, wfn) in SPEC.items():
        y, sw = tfn(g), wfn(g)
        t = time.time()
        Pq, Pe = head_oof(Xq, Z, y, fo, sw)
        Zf = fuser_inputs(meth, B, M, Pq, Pe)
        S[meth] = score(meth, fuse_oof(C.lrf, Zf, y, fo, sw))
        if full is not None:
            Xa, Za = full
            kw = {} if sw is None else {"sample_weight": sw}
            models[meth] = {"q": C.gbm().fit(Xa, y, **kw), "e": C.emb_lr().fit(Za, y, **kw), "fuser": C.lrf().fit(Zf, y, **kw)}
        say(f"  method {meth}: {time.time() - t:.0f}s")
    return S, models


def apply_models(models, emb_tf, Xq, E, B, M, which):
    Z = emb_tf.transform(E)
    S = {}
    for meth in which:
        md = models[meth]
        Zf = fuser_inputs(meth, B, M, md["q"].predict_proba(Xq), md["e"].predict_proba(Z))
        S[meth] = score(meth, md["fuser"].predict_proba(Zf))
    return S


# ------------------------------------------------------------------ evaluation
def eval_grades(zh, part, g, k, tra, age, pid, S, nboot, seed):
    W = C.boot_counts(pid, nboot, seed)
    ok = ~np.isnan(age)
    comps = [(m, nm, pf(g, k), nf(g, k)) for m, nm, pf, nf in METRICS]
    if tra is not None:
        for t in TRACTION:
            comps.append((f"M1・牽引 {t}", f"確定且 bx_traction={t} vs 全部陰性（描述）", (g == 2) & (tra == t), g == 0))
    rows, drows, R = [], [], {}
    for mid, mnm, P_, N_ in comps:
        P_, N_ = P_ & ok, N_ & ok
        if P_.sum() < 5 or N_.sum() < 5:
            say(f"  {mid}: too few rows ({P_.sum()}, {N_.sum()}), skipped"); continue
        WP, WN = W[:, P_], W[:, N_]
        res = {mk: C.evaluate(S[mk][P_], S[mk][N_], age[P_], age[N_], WP, WN) for mk in METHODS if mk in S}
        R[mid] = res
        for mk, r in res.items():
            rows.append({"疾病": zh, "資料": part, "指標": mid, "指標定義": mnm, "方法": METHODS[mk], "key": mk,
                         "n 陽": int(P_.sum()), "n 陰": int(N_.sum()), **C.metric_row(r)})
        for a_, b_ in DPAIRS:
            if a_ in res and b_ in res:
                drows.append({"疾病": zh, "資料": part, "指標": mid, "方法": METHODS[a_], "對照": METHODS[b_], "key": f"{a_}-{b_}",
                              **C.delta_row(res[a_], res[b_])})
        say(f"  {zh} {part} {mid}: " + ", ".join(f"{m}={res[m]['auc']:.4f}" for m in res))
    return pd.DataFrame(rows), pd.DataFrame(drows)


def select(D):
    """D: deltas of one disease (OOF).  returns (selected key, reasons)."""
    q = lambda key, mid, col: float(D[(D.key == key) & (D["指標"] == mid)][col].iloc[0])
    why, ok = {}, []
    for m in ("b", "c"):
        lo1 = q(f"{m}-a", "M1", "Δ AUROC CI 低"); hi3 = q(f"{m}-a", "M3", "Δ AUROC CI 高")
        passed = lo1 > 0 and hi3 >= M3_FLOOR
        why[m] = {"Δ M1 AUROC": q(f"{m}-a", "M1", "Δ AUROC"), "Δ M1 CI 低": lo1, "Δ M3 AUROC": q(f"{m}-a", "M3", "Δ AUROC"),
                  "Δ M3 CI 高": hi3, "採用": passed}
        if passed:
            ok.append(m)
    if not ok:
        return "a", why
    return max(ok, key=lambda m: why[m]["Δ M1 AUROC"]), why


# ------------------------------------------------------------------ stages
def stage_repro(a):
    os.makedirs(C.RES, exist_ok=True)
    F = train_frame()
    Xq, E = C.features(list(F.index))
    say("features", Xq.shape, E.shape, "all-missing rows quant/emb", int(Xq.isna().all(1).sum()), int(E.isna().all(1).sum()))
    lad = pd.read_csv(rd(C.PATHS["ref_ladder"]))
    lad = lad[lad["資料"] == "oof"]
    checks, rows = {}, []
    for f, zh in C.TARGETS.items():
        t = F[F["v6_" + f].notna()]
        y = t["v6_" + f].values.astype(int); fo = t.fold.values
        if f == "bronchiectasis":
            assert int(y.sum()) == 2279
        Xv, Ev = Xq.loc[t.index].values, E.loc[t.index].values
        tt = time.time()
        Z = emb_cache(Ev, fo)
        Pq, Pe = head_oof(Xv, Z, y, fo)
        base = {"B": L(t["s0_" + f].values), "M": t.M.values, "q": L(Pq[:, 1]), "e": L(Pe[:, 1])}
        S = {}
        for nm, cols in COMBOS.items():
            Zc = np.c_[tuple(base[c] for c in cols)]
            S[nm] = Zc[:, 0] if len(cols) == 1 else fuse_oof(C.lrf, Zc, y, fo)[:, 1]
        say(f"{zh}: heads + fusion {time.time() - tt:.0f}s")
        ref = pd.read_csv(rd(C.PATHS["ref_oof_pred"].format(f=f))).set_index("volume")
        assert list(ref.index) == list(t.index), "row order differs from d117_5mm_full"
        checks[f"{f}: y == ref y"] = bool((ref.y.values == y).all())
        checks[f"{f}: fold == ref fold"] = bool((ref.fold.values == fo).all())
        for c in ["B", "M", "q", "e"]:
            checks[f"{f}: max|{c} - ref|"] = float(np.abs(base[c] - ref[c].values).max())
        for nm in COMBOS:
            checks[f"{f}: max|{nm} - ref|"] = float(np.abs(S[nm] - ref[nm].values).max())
        pd.DataFrame({"y": y, "fold": fo, **base, **S}, index=t.index).to_csv(C.RES + f"repro_oof_pred_{f}.csv")
        age = t.age.values; ok = ~np.isnan(age)
        Pm, Nm = (y == 1) & ok, (y == 0) & ok
        W = C.boot_counts(t.patient_id.values, a.nboot, 1)
        for nm in ["A 基線 s0-5mm", "A＋MIL", "A＋D117", FINAL, "MIL 單獨", "D117 定量＋嵌入"]:
            r = C.evaluate(S[nm][Pm], S[nm][Nm], age[Pm], age[Nm], W[:, Pm], W[:, Nm])
            row = {"疾病": zh, "資料": "train OOF", "模型": nm, "n 陽": int(Pm.sum()), "n 陰": int(Nm.sum()), **C.metric_row(r)}
            ref_r = lad[(lad["疾病"] == zh) & (lad["來源欄"] == nm)]
            if len(ref_r):
                rr = ref_r.iloc[0]
                for kk in ("AUROC", "AUROC CI 低", "AUROC CI 高", "5歲層配對", "5歲層 CI 低", "5歲層 CI 高", "±2歲配對", "±2歲 CI 低", "±2歲 CI 高"):
                    row["ladder " + kk] = float(rr[kk])
                    row["差 " + kk] = row[kk] - float(rr[kk])
            rows.append(row)
            say(f"  {zh} {nm}: AUROC {row['AUROC']:.4f}  5y {row['5歲層配對']:.4f}  ±2 {row['±2歲配對']:.4f}")
    T = pd.DataFrame(rows)
    T.to_csv(C.RES + "repro_oof_metrics.csv", index=False)
    json.dump({"checks": checks, "nboot": a.nboot, "reads": sorted(set(C.READ_LOG)), "time": time.strftime("%F %T")},
              open(C.RES + "repro_checks.json", "w"), ensure_ascii=False, indent=1)
    with open(C.RES + "repro_oof.md", "w") as fh:
        fh.write("# (a) 二元重現（v6 標籤＋split.csv fold／年齡／病人，train OOF；不讀 master.pkl、不碰 dev）\n\n")
        fh.write(C.md_table(T[["疾病", "模型", "n 陽", "n 陰", "AUROC", "AUROC CI 低", "AUROC CI 高", "5歲層配對", "±2歲配對"]
                              + [c for c in T.columns if c.startswith("差 ")]], 5) + "\n\n")
        fh.write("```\n" + json.dumps(checks, ensure_ascii=False, indent=1) + "\n```\n")


def run_disease(f, F, Xq, E, g, k, tra, a_score, nboot, seed, fit_full=True, part="train OOF"):
    """train on grade-labelled rows; evaluate on rows that also have the (a) score."""
    keep = ~np.isnan(g)
    t = F[keep]; gk, kk = g[keep], k[keep]
    fo = t.fold.values
    Xv, Ev = Xq.loc[t.index].values, E.loc[t.index].values
    tt = time.time()
    Z = emb_cache(Ev, fo)
    full, tf = None, None
    if fit_full:
        tf = C.emb_tf(); full = (Xv, tf.fit_transform(Ev))
    say(f"  emb PCA folds {time.time() - tt:.0f}s")
    S, models = all_methods_oof(Xv, Z, gk, fo, L(t["s0_" + f].values), t.M.values, full)
    S["a"] = a_score.reindex(t.index).values
    ev = ~np.isnan(S["a"])
    Se = {m: v[ev] for m, v in S.items()}
    T, D = eval_grades(C.TARGETS[f], part, gk[ev], kk[ev], None if tra is None else tra[keep][ev], t.age.values[ev],
                       t.patient_id.values[ev], Se, nboot, seed)
    sc = pd.DataFrame({"grade": gk, "neg_kind": kk, "v6": t["v6_" + f].values, "fold": fo, **S}, index=t.index)
    info = {"train rows": int(keep.sum()), "eval rows (with a score)": int(ev.sum())}
    return T, D, sc, models, tf, info


def fake_grades(v6, seed):
    rng = np.random.default_rng(seed)
    g = np.where(v6 == 1, np.where(rng.random(len(v6)) < 0.5, 2, 1), 0).astype(float)
    g[np.isnan(v6)] = np.nan
    k = np.where(g == 0, np.where(rng.random(len(v6)) < 0.13, "denied", "unmentioned"), None).astype(object)
    tra = np.where(g >= 1, rng.choice(TRACTION, len(v6), p=[.1, .15, .75]), None).astype(object)
    return g, k, tra


def stage_flowcheck(a):
    F = train_frame()
    Xq, E = C.features(list(F.index))
    info = {"NOTE": "fake labels: no metric from this run is meaningful or reported", "nboot": a.nboot}
    for f in C.TARGETS:
        t0 = time.time()
        g, k, tra = fake_grades(F["v6_" + f].values, 7)
        a_fake = pd.Series(np.random.default_rng(1).random(len(F)), index=F.index)
        tr = F.fold.values != 4
        T, D, sc, models, tf, inf = run_disease(f, F[tr], Xq, E, g[tr], k[tr], tra[tr] if f == "bronchiectasis" else None,
                                                a_fake, a.nboot, 1)
        sel, why = select(D)
        info[f] = {"oof_seconds": time.time() - t0, **inf, "metric rows": len(T), "delta rows": len(D), "selected(fake)": sel,
                   "any NaN score": bool(sc[list(SPEC) + ["a"]].isna().any().any())}
        t1 = time.time()
        Fd = F[~tr]; keep = ~np.isnan(g[~tr]); Fd = Fd[keep]
        Sd = apply_models(models, tf, Xq.loc[Fd.index].values, E.loc[Fd.index].values, L(Fd["s0_" + f].values), Fd.M.values, ["b", "c"])
        Sd["a"] = a_fake.reindex(Fd.index).values
        Td, Dd = eval_grades(C.TARGETS[f], "pseudo-dev", g[~tr][keep], k[~tr][keep],
                             tra[~tr][keep] if f == "bronchiectasis" else None, Fd.age.values, Fd.patient_id.values, Sd, a.nboot, 2)
        info[f].update({"dev_seconds": time.time() - t1, "dev metric rows": len(Td), "dev delta rows": len(Dd)})
    info["reads"] = sorted(set(C.READ_LOG))
    json.dump(info, open(C.RES + "flowcheck_info.json", "w"), ensure_ascii=False, indent=1)
    say(json.dumps(info, ensure_ascii=False, indent=1))


def check_prereg():
    p, p5 = C.G + "/prereg.md", C.G + "/prereg.md5"
    assert os.path.exists(p) and os.path.exists(p5), "prereg.md (+ .md5) missing"
    assert C.md5(p) == open(p5).read().split()[0], "prereg.md changed after md5"
    return C.md5(p)


def stage_oof(a):
    pr = check_prereg()
    assert os.path.exists(C.G + "/labels/LABELS_V2_DONE"), "labels v2 not finished"
    os.makedirs(C.RES + "models", exist_ok=True)
    F = train_frame()
    GL, tra, linfo = grade_labels(F, "train")
    Xq, E = C.features(list(F.index))
    allT, allD, sel, runinfo = [], [], {}, {}
    for f, zh in C.TARGETS.items():
        g, k = GL[f]
        a_score = pd.read_csv(C.RES + f"repro_oof_pred_{f}.csv").set_index("volume")[FINAL]
        say(f"{zh}: grade rows {int((~np.isnan(g)).sum())}")
        T, D, sc, models, tf, inf = run_disease(f, F, Xq, E, g, k, tra if f == "bronchiectasis" else None, a_score, a.nboot, 1)
        pickle.dump({"methods": models, "emb_tf": tf, "note": "heads + fuser refit on all labelled train rows (grade v2)"},
                    open(C.RES + f"models/{f}_full_train.pkl", "wb"))
        sc.to_csv(C.RES + f"grade_oof_scores_{f}.csv.gz")
        s, why = select(D)
        sel[f] = {"selected": s, "rule": why}
        runinfo[f] = {**inf, **linfo[f]}
        say(f"{zh}: selected {s} {why}")
        allT.append(T); allD.append(D)
    T, D = pd.concat(allT), pd.concat(allD)
    T.to_csv(C.RES + "grade_oof_metrics.csv", index=False); D.to_csv(C.RES + "grade_oof_deltas.csv", index=False)
    write_md(C.RES + "grade_oof.md", "分級標籤 v2・train OOF", T, D, sel)
    json.dump({"grade_md5": C.md5(C.PATHS["grade"]), "prereg_md5": pr, "selection": sel, "rows": runinfo, "methods": METHODS,
               "nboot": a.nboot, "reads": sorted(set(C.READ_LOG)), "time": time.strftime("%F %T")},
              open(C.RES + "frozen_grade.json", "w"), ensure_ascii=False, indent=1)


def write_md(path, title, T, D, sel=None):
    with open(path, "w") as fh:
        fh.write(f"# {title}\n\n")
        if sel:
            fh.write("```\n" + json.dumps(sel, ensure_ascii=False, indent=1) + "\n```\n\n")
        fh.write(C.md_table(T[["疾病", "指標", "方法", "n 陽", "n 陰", "AUROC", "AUROC CI 低", "AUROC CI 高", "5歲層配對", "5歲層 CI 低",
                               "5歲層 CI 高", "±2歲配對", "±2歲 CI 低", "±2歲 CI 高"]]) + "\n\n")
        if len(D):
            fh.write(C.md_table(D[["疾病", "指標", "方法", "對照", "Δ AUROC", "Δ AUROC CI 低", "Δ AUROC CI 高", "Δ 5歲層配對",
                                   "Δ 5歲層配對 CI 低", "Δ 5歲層配對 CI 高", "Δ ±2歲配對", "Δ ±2歲配對 CI 低", "Δ ±2歲配對 CI 高"]]) + "\n")


def stage_dev(a):
    pr = check_prereg()
    fzp = C.RES + "frozen_grade.json"
    assert os.path.exists(fzp), "run the oof stage first"
    flag = C.RES + "dev_done.flag"
    assert not os.path.exists(flag), "dev already evaluated once"
    fz = json.load(open(fzp))
    assert fz["prereg_md5"] == pr and fz["grade_md5"] == C.md5(C.PATHS["grade"]), "prereg or grade labels changed since oof"
    Fd = dev_frame()
    GL, tra, linfo = grade_labels(Fd, "dev")
    Xq, E = C.features(list(Fd.index))
    prep = {}
    for f, zh in C.TARGETS.items():                 # all scores first; the flag is written before any metric is computed
        g, k = GL[f]
        s = fz["selection"][f]["selected"]
        keep = ~np.isnan(g)
        t = Fd[keep]
        S = {"a": pd.read_csv(rd(C.PATHS["ref_dev_pred"].format(f=f), allow_dev=True)).set_index("volume")[FINAL].reindex(t.index).values}
        if s != "a":
            mdl = pickle.load(open(C.RES + f"models/{f}_full_train.pkl", "rb"))
            S.update(apply_models(mdl["methods"], mdl["emb_tf"], Xq.loc[t.index].values, E.loc[t.index].values,
                                  L(t["s0_" + f].values), t.M.values, [s]))
        prep[f] = (g, k, keep, t, S)
    open(flag, "w").write(time.strftime("%F %T") + " started")
    allT, allD = [], []
    for f, zh in C.TARGETS.items():
        g, k, keep, t, S = prep[f]
        ev = ~np.isnan(S["a"])
        say(f"{zh}: dev rows graded {int(keep.sum())}, with a score {int(ev.sum())}; evaluating {list(S)}")
        T, D = eval_grades(zh, "dev（一次）", g[keep][ev], k[keep][ev], tra[keep][ev] if f == "bronchiectasis" else None,
                           t.age.values[ev], t.patient_id.values[ev], {m: v[ev] for m, v in S.items()}, a.nboot, 2)
        pd.DataFrame({"grade": g[keep], "neg_kind": k[keep], **S}, index=t.index).to_csv(C.RES + f"grade_dev_scores_{f}.csv.gz")
        allT.append(T); allD.append(D)
    T, D = pd.concat(allT), pd.concat(allD)
    T.to_csv(C.RES + "grade_dev_metrics.csv", index=False); D.to_csv(C.RES + "grade_dev_deltas.csv", index=False)
    write_md(C.RES + "grade_dev.md", "分級標籤 v2・dev（一次）", T, D, {f: fz["selection"][f]["selected"] for f in C.TARGETS})
    open(flag, "w").write(time.strftime("%F %T") + " done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["repro", "flowcheck", "oof", "dev"])
    ap.add_argument("--nboot", type=int, default=C.NB)
    a = ap.parse_args()
    {"repro": stage_repro, "flowcheck": stage_flowcheck, "oof": stage_oof, "dev": stage_dev}[a.stage](a)
    say("done")


if __name__ == "__main__":
    main()
