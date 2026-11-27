"""airway_5mm_restack step 1 (CT-rate CPU): the 18-class "current best" s0 rebuilt on the 5 mm-sim base layer.

Lineage (verified, see README): raw CT-RATE -> a5_prep 5 mm boxcar slab volume (whole volume, no crop) -> TotalSegmentator
total-fast run ON the 5 mm volume -> RADAR+ (frozen external ckpt) / OWL18 (frozen external TS297 encoder) features with those
5 mm masks -> U3/U4/U5 heads trained on the 5 mm features -> this stacker.  No thin-slice derived input anywhere.
Recipe code = opt6 final (owl_probe.run_stack + opt6.run_greedy + opt6.run_final), every selection redone on 5 mm OOF:
  base stack  = owl_probe.run_stack: 8 bases (RADAR lin_gate / mlp_gate / shared_mlp / organ_attn / xgb + OWL E2 / E3_late / E0
                __sel__stdunit), logit inputs, StandardScaler + balanced L2 LR, setting (same|all x C .01/.1/1) chosen on the
                nested-by-fold train OOF macro AUROC, dev = stacker fitted on all train OOF.
  6 re-stacks = opt6.run_greedy (forward selection of extra 5 mm heads, max 3, min gain .0005, with/without cross17; cross
                kept only if > plain + .0005) on the 5 mm nested train OOF, then opt6.run_final. Candidate pool = 5 mm heads only
                (all5mm U5 out5mm 20 runs + heads5mm/ 2 LBFGS refits + seed ensembles ens5_mt6_age / ens3_mt11_age).
Rows: train 21,484 (5-fold OOF, split folds) + dev 2,384 (refit).  test_locked never read.
usage: python -B s0_build.py"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

O = "/media/daikso/Tony/CT-rate/owl18"
R = O + "/airway_5mm_restack"
sys.path.insert(0, O + "/bronchiectasis_analysis/src")
from ba_common import FINDINGS, ZH, auroc, matched_auc, boot_counts  # noqa: E402

FI = {f: i for i, f in enumerate(FINDINGS)}
NF = len(FINDINGS)
STACK_GRID = [dict(kind=k, C=c) for k in ("same", "all") for c in (0.01, 0.1, 1.0)]
T6 = ["lung_nodule", "pulmonary_fibrotic_sequela", "atelectasis", "bronchiectasis", "peribronchial_thickening", "emphysema"]
MAX_EXTRA, MIN_GAIN = 3, 0.0005
U = O + "/all5mm/heads"
BASES = {
    "5mm": [U + "/U3_radar_base/out5mm/" + e for e in ("lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb")]
           + [U + "/U4_owl_probe/out5mm/v6/runs/" + e for e in ("E2__sel__stdunit", "E3_late__sel__stdunit", "E0__sel__stdunit")],
}
RUNDIRS = {"5mm": [U + "/U5_opt6/out5mm", R + "/heads5mm"]}
ENS = {"ens5_mt6_age": ["mt6_age", "mt6_age_s1", "mt6_age_s2", "mt6_age_s3", "mt6_age_s4"],
       "ens3_mt11_age": ["mt11_age", "mt11_age_s1", "mt11_age_s2"]}


def candidates(f, variant, vtr, vdv):
    """{name: (p_oof, p_dev)} of every 5 mm head that predicts f."""
    out = {}
    for d in RUNDIRS[variant]:
        if not os.path.isdir(d):
            continue
        for n in sorted(os.listdir(d)):
            mp = os.path.join(d, n, "meta.json")
            if os.path.exists(mp) and f in json.load(open(mp)).get("tasks", []) and n not in out:
                r = extra_scores(n, f, variant, vtr, vdv)
                if r is not None:
                    out[n] = r[:2]
    for n in ENS:
        r = extra_scores(n, f, variant, vtr, vdv)
        if r is not None and n not in out:
            out[n] = r[:2]
    return out


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def read_any(od, vols, cols=FINDINGS):
    d = pd.concat([pd.read_csv(os.path.join(od, "oof_scores.csv")).drop(columns=["fold"]),
                   pd.read_csv(os.path.join(od, "dev_scores.csv"))]).drop_duplicates("volume").set_index("volume")
    return d.loc[vols, cols].values.astype(np.float64)


def find_run(name, variant):
    for d in RUNDIRS[variant]:
        p = os.path.join(d, name)
        if os.path.exists(os.path.join(p, "oof_scores.csv")) and os.path.exists(os.path.join(p, "dev_scores.csv")):
            return p
    return None


def extra_scores(name, f, variant, vtr, vdv):
    """probabilities of one extra head (OOF rows, dev rows) or None if unavailable at this resolution."""
    p = find_run(name, variant)
    if p is not None:
        return read_any(p, vtr, [f])[:, 0], read_any(p, vdv, [f])[:, 0], p
    if name in ENS:
        ps = [find_run(m, variant) for m in ENS[name]]
        if all(ps):
            return (np.mean([read_any(q, vtr, [f])[:, 0] for q in ps], 0), np.mean([read_any(q, vdv, [f])[:, 0] for q in ps], 0),
                    "mean(" + ",".join(ps) + ")")
    return None


def fit_lr(X, y, C):
    ok = ~np.isnan(y)
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[ok], y[ok])


def macro(Y, P):
    return float(np.nanmean([auroc(Y[:, j], P[:, j]) for j in range(Y.shape[1])]))


def base_stack(Zo, Zd, Y, fold, folds):
    feats = lambda Z, f, kind: Z[:, :, f] if kind == "same" else Z.reshape(len(Z), -1)
    res = []
    for c in STACK_GRID:
        jobs = [(k, f) for k in folds for f in range(NF)]
        ms = Parallel(n_jobs=8)(delayed(fit_lr)(feats(Zo, f, c["kind"])[fold != k], Y[fold != k, f], c["C"]) for k, f in jobs)
        P = np.full(Y.shape, np.nan)
        for (k, f), m in zip(jobs, ms):
            P[fold == k, f] = m.predict_proba(feats(Zo, f, c["kind"])[fold == k])[:, 1]
        res.append((macro(Y, P), c, P))
        say(f"base stack {c} nested OOF macro {res[-1][0]:.4f}")
    sc, c, P = max(res, key=lambda r: r[0])
    full = Parallel(n_jobs=8)(delayed(fit_lr)(feats(Zo, f, c["kind"]), Y[:, f], c["C"]) for f in range(NF))
    Pd = np.stack([m.predict_proba(feats(Zd, f, c["kind"]))[:, 1] for f, m in enumerate(full)], 1)
    return P, Pd, c, [r[:2] for r in res], full


def stack_one(Xo, Xd, y, fold, folds, Cs, oof_only=False):
    best = None
    for C in Cs:
        ms = Parallel(n_jobs=5)(delayed(fit_lr)(Xo[fold != k], y[fold != k], C) for k in folds)
        P = np.full(len(y), np.nan)
        for k, m in zip(folds, ms):
            P[fold == k] = m.predict_proba(Xo[fold == k])[:, 1]
        sc = auroc(y, P)
        if best is None or sc > best[0]:
            best = (sc, C, P, ms)
    sc, C, P, ms = best
    if oof_only or Xd is None:
        return sc, C, P, None, None
    full = fit_lr(Xo, y, C)
    return sc, C, P, full.predict_proba(Xd)[:, 1], full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["5mm"], default="5mm")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    v = a.variant
    od = f"{R}/s0_5mm"
    os.makedirs(od, exist_ok=True)
    sp = pd.read_csv(U + "/U5_opt6/data5mm/split_used.csv").set_index("volume")
    assert set(sp.split) == {"train", "dev"}, "only train/dev rows allowed"
    lab = pd.read_csv(U + "/U5_opt6/data5mm/labels_traindev.csv").set_index("volume").loc[sp.index, FINDINGS]
    vtr, vdv = sp.index[sp.split == "train"].values, sp.index[sp.split == "dev"].values
    Yo, Yd = lab.loc[vtr].values.astype(float), lab.loc[vdv].values.astype(float)
    fold = sp.loc[vtr, "fold"].values.astype(int)
    folds = sorted(set(fold))
    say(f"{v}: train {len(vtr)} dev {len(vdv)} folds {folds}")
    for p in BASES[v]:
        m = json.load(open(p + "/meta.json"))
        say(f"base {p}: h5/matrix = {m.get('h5', m.get('u4', {}).get('matrix') if isinstance(m.get('u4'), dict) else m.get('u4', '-'))}")
    Zo = np.stack([logit(read_any(p, vtr)) for p in BASES[v]], 1)
    Zd = np.stack([logit(read_any(p, vdv)) for p in BASES[v]], 1)
    Po, Pd, cfg, grid, full = base_stack(Zo, Zd, Yo, fold, folds)
    say(f"base stack chosen {cfg}: OOF macro {macro(Yo, Po):.4f} dev macro {macro(Yd, Pd):.4f}")
    new_o, new_d = Po.copy(), Pd.copy()
    cross_o, cross_d = Zo.mean(1), Zd.mean(1)
    info, stackers = {}, {"base": {"cfg": cfg, "models": full, "bases": BASES[v]}}
    CHOICE, greedy_log = {}, {}
    for f in T6:
        fi = FI[f]; y = Yo[:, fi]
        cand = candidates(f, v, vtr, vdv)
        best = None
        for use_cross in (False, True):
            X0 = [Zo[:, :, fi]] + ([np.delete(cross_o, fi, 1)] if use_cross else [])
            Cs = (0.003, 0.01, 0.1, 1.0) if use_cross else (0.01, 0.1, 1.0)
            cur = stack_one(np.concatenate(X0, 1), None, y, fold, folds, Cs, oof_only=True)[0]
            path, chosen = [("start", cur)], []
            while len(chosen) < MAX_EXTRA:
                sc = {n: stack_one(np.concatenate(X0 + [logit(cand[c][0])[:, None] for c in chosen] + [logit(z[0])[:, None]], 1),
                                   None, y, fold, folds, Cs, oof_only=True)[0] for n, z in cand.items() if n not in chosen}
                if not sc:
                    break
                nb = max(sc, key=sc.get)
                if sc[nb] - cur < MIN_GAIN:
                    break
                chosen.append(nb); cur = sc[nb]; path.append((nb, cur))
            cfg_ = {"extras": chosen, "cross": use_cross, "oof": cur, "path": path}
            greedy_log.setdefault(f, []).append(cfg_)
            if best is None or cur > best["oof"] + (MIN_GAIN if use_cross else 0):
                best = cfg_
        CHOICE[f] = {"extras": best["extras"], "cross": best["cross"]}
        say(f"{ZH[f]} greedy (5 mm OOF, {len(cand)} candidates): {best['path']} cross={best['cross']}")
    json.dump(greedy_log, open(os.path.join(od, "greedy_5mm.json"), "w"), indent=1, default=float)
    for f, c in CHOICE.items():
        fi = FI[f]
        Xo, Xd, used, missing = [Zo[:, :, fi]], [Zd[:, :, fi]], [], []
        cand = candidates(f, v, vtr, vdv)
        for n in c.get("extras", []):
            Xo.append(logit(cand[n][0])[:, None]); Xd.append(logit(cand[n][1])[:, None]); used.append((n, n))
        if c.get("cross"):
            Xo.append(np.delete(cross_o, fi, 1)); Xd.append(np.delete(cross_d, fi, 1))
        sc, C, p_o, p_d, m = stack_one(np.concatenate(Xo, 1), np.concatenate(Xd, 1), Yo[:, fi], fold, folds,
                                       (0.003, 0.01, 0.1, 1.0) if c.get("cross") else (0.01, 0.1, 1.0))
        new_o[:, fi], new_d[:, fi] = p_o, p_d
        info[f] = {"C": C, "extras": [u[0] for u in used], "cross": bool(c.get("cross")), "oof": sc}
        stackers[f] = m
        say(f"{ZH[f]} re-stack: OOF {sc:.4f} (base {auroc(Yo[:, fi], Po[:, fi]):.4f}); extras {[u[0] for u in used]} cross {bool(c.get('cross'))}")
    for nm, P, rows in (("oof_scores.csv", new_o, vtr), ("dev_scores.csv", new_d, vdv)):
        d = pd.DataFrame(P, columns=FINDINGS); d.insert(0, "volume", rows)
        if nm.startswith("oof"):
            d.insert(1, "fold", fold)
        d.to_csv(os.path.join(od, nm), index=False, float_format="%.6f")
    pickle.dump(stackers, open(os.path.join(od, "stackers.pkl"), "wb"))
    # metrics: AUROC, age-matched (±2 y), patient bootstrap CI
    age_o, age_d = sp.loc[vtr, "age"].values, sp.loc[vdv, "age"].values
    Bo = boot_counts(sp.loc[vtr, "patient_id"].values, a.nboot, 0)
    Bd = boot_counts(sp.loc[vdv, "patient_id"].values, a.nboot, 1)
    rows = []
    for f in FINDINGS:
        fi = FI[f]
        r = {"finding": f, "zh": ZH[f], "changed": f in CHOICE}
        for s_, Y, P, age, B in (("oof", Yo, new_o, age_o, Bo), ("dev", Yd, new_d, age_d, Bd)):
            y, p = Y[:, fi], P[:, fi]
            bs = np.array([auroc(y, p, w) for w in B])
            r.update({s_: auroc(y, p), f"{s_}_lo": np.nanpercentile(bs, 2.5), f"{s_}_hi": np.nanpercentile(bs, 97.5),
                      f"{s_}_agem": matched_auc(y, p, age), f"{s_}_npos": int(np.nansum(y)), f"{s_}_base_stack": auroc(y, (Po if s_ == "oof" else Pd)[:, fi])})
        rows.append(r)
        say(f"{ZH[f]}: OOF {r['oof']:.4f} [{r['oof_lo']:.3f},{r['oof_hi']:.3f}] agem {r['oof_agem']:.4f} | dev {r['dev']:.4f} agem {r['dev_agem']:.4f}")
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(od, "per_finding.csv"), index=False)
    meta = {"variant": v, "bases": BASES[v], "base_stack_cfg": cfg, "base_stack_grid": [(s, c) for s, c in grid], "choice_5mm_greedy": CHOICE, "info": info,
            "oof_macro": macro(Yo, new_o), "dev_macro": macro(Yd, new_d), "n_train": len(vtr), "n_dev": len(vdv),
            "labels": U + "/U5_opt6/data5mm/labels_traindev.csv (v6 binary, NaN masked)", "split": U + "/U5_opt6/data5mm/split_used.csv",
            "protocol": "train 5-fold OOF (nested stackers) + dev refit; all settings / extras selected on 5 mm train OOF only; dev never used for selection; test_locked never read",
            "time": time.strftime("%F %T")}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1, ensure_ascii=False, default=str)
    say(f"DONE {v}: OOF macro {meta['oof_macro']:.4f} dev macro {meta['dev_macro']:.4f}")


if __name__ == "__main__":
    main()
