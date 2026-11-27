#!/usr/bin/env python3
"""肺結節三類 — stacking layer.

Inputs (logits; OOF on train, full-train refit on dev): lung_nodule column of
  base8   the 8 bases of owl_probe/full/runs/stack_radar5_owl3 (5 RADAR + 3 OWL)
  opt6    every opt6/runs/<run> whose tasks contain lung_nodule
  cross   mean base8 logit of each of the other 17 findings (as opt6 `cross`)
  emb     nodule3/emb/runs/<run> heads (n3_emb.py; columns A, B or p0,p1,p2 -> logits)
  nodfeat --nodfeat CSV (nodule-detector features; hook for the full extraction, ETA 11-19)
Feature sets are cumulative: F1 base8 | F2 +opt6 | F3 +cross | F4 +emb | F5 +nodfeat.
Models per feature set (all nested by fold exactly like owl_probe.run_stack: fold-k stacker fitted on the other folds'
OOF rows; C chosen on the nested OOF; dev scored by the stacker refitted on all train OOF):
  cum   two binary LR heads: A = any nodule (可能+確定) vs 陰性, B = 確定 vs (可能+陰性); 3-class probs derived
  soft  multinomial LR on cls3 (3-class softmax), C chosen on OOF one-vs-rest macro AUROC
Uncertain rows (cls3 NaN) are excluded from fitting and scoring. test_locked is never loaded.

U6 copy (all5mm/heads/U6_stacks/src): stacking logic, C grid, folds, nesting, outputs unchanged. Only the input roots are
configurable (u6_cfg presets orig | 5mm, or --radar-root / --owl-root / --opt6-runs / --emb-runs / --out):
  base8 dirs = stack_radar5_owl3 meta order re-rooted; OWL bases are only read when a requested set needs them
  (R4 = base_radar + opt6_radar + emb_radar needs RADAR only); opt6 = every run under --opt6-runs whose meta tasks
  contain lung_nodule (same scan as the original); nr5 / no blocks (nodule3/root, 1 mm) only with --preset orig.
Default: --sets R4, output <out>/R4/{oof_scores.csv,dev_scores.csv,models.pkl,meta.json} (columns volume,
[fold,] A, B, cum_p0..2, soft_p0..2 -> det5mm s7_cls.py R4A = A, R4B = B).
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import n3_common as C3
import u6_cfg as UC
from n3_common import B, O3, auroc, logit

FINDINGS = None
SRC_HEAD = {"rflat": "radar", "mean_r": "mix", "mean": "owl", "mt": "owl", "max": "owl", "lse": "owl", "milasym": "owl"}
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
R4_OPT6 = ["nod_rflat2_age", "nod_rflat2_kg_age", "nod_rflat2_nodmass_weak", "nod_rflat2_nodsmall_dw", "nod_rflat2_nodsmall_dw_nodmass_weak",
           "nod_rflat2_unm05", "nod_rflat2_w0", "nod_rflat_lb_kg", "nod_rflat_lb_w0"]      # = nodule3/stack/R4/meta.json features 6-14


def bases(D, use_emb, nodfeat, a, need_owl_bases=True):
    import json
    global FINDINGS
    names, dirs, FINDINGS = UC.base8(a)
    vo, vd = D.vol[D.tr], D.vol[D.dv]
    blocks = {}
    if not need_owl_bases:      # RADAR-only sets: the OWL base dirs are not opened (base8 / base_owl / cross unavailable)
        keep = [i for i, n in enumerate(names) if n.startswith("radar:")]
        names, dirs = [names[i] for i in keep], [dirs[i] for i in keep]
    full = [(C3.read_scores(p, vo, None), C3.read_scores(p, vd, None)) for p in dirs]
    blocks["base8"] = (np.stack([logit(o[C3.FIN].values) for o, _ in full], 1), np.stack([logit(d[C3.FIN].values) for _, d in full], 1), names)
    rd = a.opt6_runs
    def meta_of(n):   # U6: a re-run head without its own meta.json uses the original run's meta (tasks / head are invariant)
        for mp in (os.path.join(rd, n, "meta.json"), os.path.join(UC.BK, "opt6", "runs", n, "meta.json")):
            if os.path.exists(mp):
                return json.load(open(mp))
        return None
    runs = []
    for n in sorted(os.listdir(rd)):
        m_ = meta_of(n)
        if m_ is not None and C3.FIN in m_.get("tasks", []) and os.path.exists(os.path.join(rd, n, "dev_scores.csv")):
            runs.append(n)
    blocks["opt6"] = (np.stack([logit(C3.read_scores(os.path.join(rd, n), vo)) for n in runs], 1),
                      np.stack([logit(C3.read_scores(os.path.join(rd, n), vd)) for n in runs], 1), runs)
    src = {n: SRC_HEAD.get(meta_of(n).get("head"), "owl") for n in runs}   # ens* = mt ensembles -> owl
    X8o, X8d, _ = blocks["base8"]
    isr = np.array([b.startswith("radar:") for b in names])
    blocks["base_radar"] = (X8o[:, isr], X8d[:, isr], [b for b, r in zip(names, isr) if r])
    blocks["base_owl"] = (X8o[:, ~isr], X8d[:, ~isr], [b for b, r in zip(names, isr) if not r])
    Oo, Od, _ = blocks["opt6"]
    for g in ("radar", "owl", "mix"):
        m = np.array([src[n] == g for n in runs])
        if m.any():
            blocks["opt6_" + g] = (Oo[:, m], Od[:, m], [n for n in runs if src[n] == g])
    others = [f for f in FINDINGS if f != C3.FIN]
    co = np.mean([np.stack([logit(o[f].values) for f in others], 1) for o, _ in full], 0)
    cd = np.mean([np.stack([logit(d[f].values) for f in others], 1) for _, d in full], 0)
    blocks["cross"] = (co, cd, ["cross:" + f for f in others])
    if not need_owl_bases:
        for k in ("base8", "base_owl", "cross"):
            blocks.pop(k, None)
    if use_emb:
        er = a.emb_runs
        Xo, Xd, nm = [], [], []
        for n in sorted(os.listdir(er)) if os.path.isdir(er) else []:
            if not os.path.exists(os.path.join(er, n, "meta.json")):
                continue
            o = C3.read_scores(os.path.join(er, n), vo, None); d = C3.read_scores(os.path.join(er, n), vd, None)
            for c in [c for c in o.columns if c in ("A", "B")]:
                Xo.append(logit(o[c].values)); Xd.append(logit(d[c].values)); nm.append(f"{n}:{c}")
            if "p0" in o.columns:     # softmax heads: log-odds of the two cumulative splits
                for nmc, f in (("ge1", lambda x: x["p1"] + x["p2"]), ("ge2", lambda x: x["p2"])):
                    Xo.append(logit(f(o).values)); Xd.append(logit(f(d).values)); nm.append(f"{n}:{nmc}")
        if nm:
            blocks["emb"] = (np.stack(Xo, 1), np.stack(Xd, 1), nm)
            for g, pre in (("radar", ("lin_r_",)), ("owl", ("lin_m_", "mt_")), ("mix", ("lin_mr_",))):
                m = np.array([x.startswith(pre) for x in nm])
                if m.any():
                    blocks["emb_" + g] = (blocks["emb"][0][:, m], blocks["emb"][1][:, m], [x for x, k in zip(nm, m) if k])
    # new cumulative-head bases re-trained with the existing code on nod_any / nod_def (n3_setup_root.py root)
    R3 = os.path.join(O3, "root")
    nr = [n for n in ("lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb")
          if a.preset == "orig" and os.path.exists(os.path.join(R3, "radar_models", n, "meta.json"))]
    if nr:
        blocks["nr5"] = (np.concatenate([logit(C3.read_scores(os.path.join(R3, "radar_models", n), vo, None)[["nod_any", "nod_def"]].values) for n in nr], 1),
                         np.concatenate([logit(C3.read_scores(os.path.join(R3, "radar_models", n), vd, None)[["nod_any", "nod_def"]].values) for n in nr], 1),
                         [f"new_radar:{n}:{c}" for n in nr for c in ("A", "B")])
    od = os.path.join(R3, "owl_probe", "full", "runs", "E2__sel__stdunit")
    if a.preset == "orig" and os.path.exists(os.path.join(od, "meta.json")):
        blocks["no"] = (logit(C3.read_scores(od, vo, None)[["nod_any", "nod_def"]].values),
                        logit(C3.read_scores(od, vd, None)[["nod_any", "nod_def"]].values), ["new_owl:E2sel:A", "new_owl:E2sel:B"])
    if nodfeat:
        Xo = C3.extra_features(nodfeat, vo); Xd = C3.extra_features(nodfeat, vd)
        med = Xo.median()
        blocks["nodfeat"] = (Xo.fillna(med).values, Xd.fillna(med).values, list(Xo.columns))
    return blocks


def fit_bin(X, y, C):
    ok = ~np.isnan(y)
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X[ok], y[ok])


def fit_mn(X, y, C):
    ok = ~np.isnan(y)
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X[ok], y[ok].astype(int))


def nested(fit, Xo, Xd, y, fold, folds, score, n_jobs, k_out=1):
    best = None
    for C in CS:
        ms = Parallel(n_jobs=n_jobs)(delayed(fit)(Xo[fold != k], y[fold != k], C) for k in folds)
        P = np.full((len(y), k_out), np.nan)
        for k, m in zip(folds, ms):
            pr = m.predict_proba(Xo[fold == k])
            P[fold == k] = pr[:, 1:] if k_out == 1 else pr
        sc = score(y, P)
        if best is None or sc > best[0]:
            best = (sc, C, P, ms)
    sc, Cb, P, ms = best
    full = fit(Xo, y, Cb)
    pd_ = full.predict_proba(Xd)
    return {"oof_score": sc, "C": Cb, "p_oof": P, "p_dev": pd_[:, 1:] if k_out == 1 else pd_,
            "fold_models": dict(zip(folds, ms)), "full_model": full}


def ovr_macro(y, P):
    ok = ~np.isnan(y)
    return float(np.mean([auroc((y[ok] == c).astype(float), P[ok, c]) for c in range(3)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="R4")
    ap.add_argument("--nodfeat", default=None, help="CSV of nodule-detector features indexed by volume (hook; not used 11-16)")
    ap.add_argument("--n-jobs", type=int, default=5)
    UC.add_args(ap)
    a = ap.parse_args()
    UC.resolve(a)
    assert os.path.realpath(a.out).startswith(os.path.realpath(UC.U6)), "U6 writes only under U6_stacks/"
    os.makedirs(a.out, exist_ok=True)
    print("cfg", UC.describe(a), flush=True)
    t0 = time.time()
    D = C3.load_rows()
    sets = a.sets.split(",")
    radar_only = all(s in ("R2", "R4", "Re", "NR", "NRe") for s in sets)
    blocks = bases(D, any(s in ("F4", "F5", "F4e", "F2e", "R4", "O4", "Re", "Oe", "Me", "NROe", "NRe", "NOe") for s in sets), a.nodfeat if "F5" in sets else None,
                   a, need_owl_bases=not radar_only)
    C3.json_dump({**UC.describe(a), "sets": sets, "opt6_runs_used": {k: v[2] for k, v in blocks.items() if k.startswith("opt6")}},
                 os.path.join(a.out, "u6_cfg.json"))
    SETS = {"F1": ["base8"], "F2": ["base8", "opt6"], "F3": ["base8", "opt6", "cross"], "F4": ["base8", "opt6", "cross", "emb"],
            "F5": ["base8", "opt6", "cross", "emb", "nodfeat"], "F4e": ["emb"], "F2e": ["base8", "opt6", "emb"],
            # source controls: RADAR only / OWL only (base + opt6 [+ emb] of that source)
            "R2": ["base_radar", "opt6_radar"], "R4": ["base_radar", "opt6_radar", "emb_radar"],
            "O2": ["base_owl", "opt6_owl"], "O4": ["base_owl", "opt6_owl", "emb_owl"],
            "Re": ["emb_radar"], "Oe": ["emb_owl"], "Me": ["emb_mix"],
            # new bases trained on the two cumulative heads with the existing radar_models / owl_probe code
            "NR": ["nr5"], "NO": ["no"], "NRO": ["nr5", "no"], "NROb": ["nr5", "no", "base8", "opt6"],
            "NROe": ["nr5", "no", "base8", "opt6", "emb"], "NRe": ["nr5", "base_radar", "opt6_radar", "emb_radar"],
            "NOe": ["no", "base_owl", "opt6_owl", "emb_owl"]}
    tr, dv, fold = D.tr, D.dv, D.fold[D.tr]
    ya, yb, yc = D.y_any[tr], D.y_def[tr], D.cls[tr]
    rows = []
    for s in sets:
        if s == "R4" and "opt6_radar" in blocks and blocks["opt6_radar"][2] != R4_OPT6:
            raise SystemExit(f"R4 opt6_radar runs {blocks['opt6_radar'][2]} != original {R4_OPT6}")
        parts = [b for b in SETS[s] if b in blocks]
        if parts != SETS[s]:
            print("skip", s, "missing blocks", set(SETS[s]) - set(parts)); continue
        Xo = np.concatenate([blocks[b][0] for b in parts], 1); Xd = np.concatenate([blocks[b][1] for b in parts], 1)
        names = sum([list(blocks[b][2]) for b in parts], [])
        od = os.path.join(a.out, s); os.makedirs(od, exist_ok=True)
        sc_bin = lambda y, P: auroc(y, P[:, 0])
        rA = nested(fit_bin, Xo, Xd, ya, fold, D.folds, sc_bin, a.n_jobs)
        rB = nested(fit_bin, Xo, Xd, yb, fold, D.folds, sc_bin, a.n_jobs)
        rM = nested(fit_mn, Xo, Xd, yc, fold, D.folds, ovr_macro, a.n_jobs, k_out=3)
        pa_o, pb_o, pa_d, pb_d = rA["p_oof"][:, 0], rB["p_oof"][:, 0], rA["p_dev"][:, 0], rB["p_dev"][:, 0]
        P3o, P3d = C3.cum_to3(pa_o, pb_o), C3.cum_to3(pa_d, pb_d)
        for nm, rr, P in (("oof_scores.csv", tr, np.column_stack([pa_o, pb_o, P3o, rM["p_oof"]])),
                          ("dev_scores.csv", dv, np.column_stack([pa_d, pb_d, P3d, rM["p_dev"]]))):
            d = pd.DataFrame(P, columns=["A", "B", "cum_p0", "cum_p1", "cum_p2", "soft_p0", "soft_p1", "soft_p2"])
            d.insert(0, "volume", D.vol[rr])
            if nm.startswith("oof"):
                d.insert(1, "fold", fold)
            d.to_csv(os.path.join(od, nm), index=False, float_format="%.6f")
        pickle.dump({"features": names, "blocks": parts, "A": {k: rA[k] for k in ("C", "fold_models", "full_model")},
                     "B": {k: rB[k] for k in ("C", "fold_models", "full_model")}, "soft": {k: rM[k] for k in ("C", "fold_models", "full_model")}},
                    open(os.path.join(od, "models.pkl"), "wb"))
        r = {"set": s, "blocks": "+".join(parts), "n_feat": len(names), "C_A": rA["C"], "C_B": rB["C"], "C_soft": rM["C"],
             "oof_A": rA["oof_score"], "oof_B": rB["oof_score"], "oof_cum_ovr": ovr_macro(yc, P3o), "oof_soft_ovr": rM["oof_score"],
             "oof_soft_A": auroc(ya, 1 - rM["p_oof"][:, 0]), "oof_soft_B": auroc(yb, rM["p_oof"][:, 2]), "sec": round(time.time() - t0)}
        rows.append(r)
        C3.json_dump({**r, "features": names}, os.path.join(od, "meta.json"))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    G = pd.DataFrame(rows)
    p = os.path.join(a.out, "summary_oof.csv")
    if os.path.exists(p):
        G = pd.concat([pd.read_csv(p), G]).drop_duplicates("set", keep="last")
    G.to_csv(p, index=False)
    print(G.to_string(), flush=True)


if __name__ == "__main__":
    main()
