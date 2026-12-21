#!/usr/bin/env python3
"""Method 2 (no RADAR) refit + save for lab26_5mm.  Recipe copied verbatim from lab26_heads.py (run_cand / Head / HGB / blend z) and lab26_post.py
(Platt on train OOF, F1 / Youden threshold over 197 train-OOF quantiles).  Selected model per arm = val_metrics26.csv norad_selected.
For every sub-model: 5-fold train OOF (folds = oof5/folds.csv) + full-train fit (saved).  Blend mu/sd = train OOF stats (same z() as lab26_heads).
Labels: identical to lab26_heads.load_labels (Qwen3-32B labels25; osteo_hu = L1 HU<=110).  Test split never opened.  Writes only to lab26_5mm/models_m2/<arm>/."""
import argparse, json, re, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, joblib, sklearn
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); OUT = M5 / "lab26_5mm"; sys.path.insert(0, str(OUT / "code"))
import lab26_heads as LH  # noqa  (read-only import; main() not executed)
from lab26_heads import BL, SPEC, SRC, KEYS, OLD14, HGB, load_labels, get_s5, get_q, auc  # noqa
from s5b_heads import Head  # noqa
from s5_common import whitelist  # noqa
from sklearn.linear_model import LogisticRegression
MD = OUT / "models_m2"
PARTS = {"blend_A_Qhgb": ("A_lr", "Q_hgb"), "blend_B_Qhgb": ("B_lr", "Q_hgb"), "blend_T1_Qhgb": ("T1_lr", "Q_hgb"), "Q_hgb": ("Q_hgb",), "B_lr": ("B_lr",)}
INPUTS = {"A_lr": ("S5", None), "B_lr": ("S5", "Q"), "T1_lr": ("S5", "MEAS"), "Q_hgb": (None, "Q")}


def get_meas_df(ids, spec):
    """identical to lab26_heads.get_meas but keeps column names."""
    ms = []
    for fn, c in spec.get("measure", []):
        df = pd.read_csv(M5 / "feat5" / fn).drop_duplicates("study_id").set_index("study_id")
        sel = [x for x in df.columns if x != "study_id" and (re.search(c, x) if isinstance(c, str) else x in c)]
        ms.append(df.reindex(ids)[sel].apply(pd.to_numeric, errors="coerce"))
    if not ms: return None
    Mx = pd.concat(ms, axis=1)
    for a_, b_ in spec.get("diff", []):
        if a_ in Mx and b_ in Mx: Mx[f"{a_}-{b_}"] = Mx[a_] - Mx[b_]
    Mx = Mx.loc[:, ~Mx.columns.duplicated()].replace([np.inf, -np.inf], np.nan)
    return Mx if Mx.shape[1] else None


def met(y, p, t):
    pr = p >= t; tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = (~pr & (y == 1)).sum(); tn = (~pr & (y == 0)).sum()
    return dict(sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); a = ap.parse_args(); d = a.arm; LH.T0 = T0 = time.time()
    assert d in KEYS + ["osteo_hu"] and not d.startswith("fracture")
    vm = pd.read_csv(OUT / "out/val_metrics26.csv").set_index("arm"); sel = vm.loc[d, "norad_selected"]; parts = PARTS[sel]
    od = MD / d; od.mkdir(parents=True, exist_ok=True)
    ids, _ = whitelist(M5); ids = np.array(ids)
    fo = pd.read_csv(M5 / "oof5/folds.csv").set_index("study_id").reindex(ids); fold = fo.fold.values.astype(int); split = fo.split.values
    assert set(split) <= {"train", "val"}
    y, status = load_labels(d, ids); q = get_q(ids); scope = np.ones(len(ids), bool); q_base_cols = list(q.columns); extra = []
    if d == "prostate_enlargement":
        md = pd.read_csv(M5 / "m4_5mm/inputs/metadata.csv").drop_duplicates("study id").set_index("study id").Gender.reindex(ids)
        scope = np.where(md == "Male", True, np.where(md == "Female", False, q["prostate_vol"].values > 0)); y = np.where(scope, y, np.nan)
    if d == "generalized_edema":
        for nm, f, col in (("stack_ascites_s5", "ascites", "logit"), ("stack_pleural_oof", "pleural_effusion", "logit")):
            q[nm] = pd.read_csv(OUT / "scores" / f"{f}.csv").set_index("study_id").reindex(ids)[col].values; extra.append(dict(col=nm, file=f"lab26_5mm/scores/{f}.csv", field=col))
    need_s5 = any(INPUTS[p][0] == "S5" for p in parts); spec = SPEC.get(SRC[d], {})
    X_A = get_s5(ids, BL[d]) if need_s5 else None; Qm = q.values.astype(np.float32)
    Mdf = get_meas_df(ids, spec) if (SRC[d] in OLD14 and "T1_lr" in parts) else None; Mt = Mdf.values.astype(np.float32) if Mdf is not None else None
    Z = np.zeros((len(ids), 1), np.float32)
    mk = {"A_lr": (lambda: Head(0.01, "balanced"), X_A, None), "B_lr": (lambda: Head(0.01, "balanced"), X_A, Qm),
          "T1_lr": (lambda: Head(0.01, "balanced"), X_A, Mt), "Q_hgb": (HGB, Z, Qm)}
    trl = (split == "train") & ~np.isnan(y) & scope
    S, pinfo = {}, {}
    for p in parts:
        f, X, M = mk[p]; s = np.full(len(ids), np.nan); t1 = time.time()
        for k in range(5):   # identical to run_cand fold jobs
            fr = np.where(trl & (fold != k))[0]; ev = np.where((split == "train") & (fold == k) & scope)[0]; s[ev] = f().fit(X, M, y, fr).score(X, M, ev)
        full = f().fit(X, M, y, np.where(trl)[0]); ev = np.where((split == "val") & scope)[0]; s[ev] = full.score(X, M, ev); S[p] = s
        t = (split == "train") & ~np.isnan(s); mu, sd = float(s[t].mean()), float(s[t].std())
        if p == "Q_hgb":
            joblib.dump(full.m, od / "Q_hgb.joblib"); kind = "hgb"
        else:
            h = full; np.savez(od / f"{p}.npz", coef=h.lr.coef_.astype(np.float64), intercept=h.lr.intercept_.astype(np.float64), mu=h.mu, sd=h.sd,
                                **({"mm": h.mm, "msd": h.msd} if M is not None else {}))
            kind = "head_lr"
        pinfo[p] = dict(kind=kind, X=INPUTS[p][0], M=INPUTS[p][1], train_oof_mean=mu, train_oof_std=sd, z_eps=1e-9, train_oof_auc=auc(y[(split == "train") & ~np.isnan(y)], s[(split == "train") & ~np.isnan(y)]),
                        n_fit=int(trl.sum()), sec=round(time.time() - t1))
        print(f"[{time.time()-T0:6.0f}s]", d, p, pinfo[p], flush=True)
    if len(parts) > 1: fin = np.mean([(S[p] - pinfo[p]["train_oof_mean"]) / (pinfo[p]["train_oof_std"] + 1e-9) for p in parts], 0)
    else: fin = S[parts[0]]
    # Platt + thresholds: identical to lab26_post (train OOF, labels as trained)
    tr = (split == "train") & ~np.isnan(y) & ~np.isnan(fin)
    pl = LogisticRegression(C=1e6, max_iter=1000).fit(fin[tr][:, None], y[tr].astype(int)); pa, pb = float(pl.coef_[0, 0]), float(pl.intercept_[0])
    ptr = 1 / (1 + np.exp(-(pa * fin[tr] + pb))); ytr = y[tr]; best = (-1, 0); yj = (-1, 0)
    for t in np.quantile(ptr, np.linspace(0.01, 0.99, 197)):
        m = met(ytr, ptr, t)
        if m["f1"] > best[0]: best = (m["f1"], t)
        if m["sens"] + m["spec"] - 1 > yj[0]: yj = (m["sens"] + m["spec"] - 1, t)
    va = (split == "val") & ~np.isnan(y) & ~np.isnan(fin)
    np.savez_compressed(od / "refit_scores_trval.npz", ids=ids, split=split, fin=fin.astype(np.float64), **{f"s_{p}": S[p] for p in parts})   # stays on taipei1
    feat = dict(S5=dict(dir="oof5/s5feat", parts_glob="part_*of*.npz", blocks=BL[d], layout={b: json.load(open(M5 / "oof5/s5feat/blocks.json"))["blocks"][b] for b in BL[d]},
                        rule="X[:, start:start+n] per block (448-d slots) flattened in block order; slot absent (present==False) -> NaN; Head: z by mu/sd, clip +-8, NaN->0") if need_s5 else None,
                Q=dict(source="oof5_25/qfeat/part_*of40.csv", columns=q_base_cols + [e["col"] for e in extra], extra_columns=extra,
                       log_rule="sign*log1p(|x|) for columns containing any of _vol,_ml,_zext,_xext,_yext,_area,ccal,avc_,kid_,_vox (applied to base columns only)",
                       hgb="NaN handled natively"),
                MEAS=dict(spec=spec.get("measure", []), diff=spec.get("diff", []), columns=list(Mdf.columns)) if Mdf is not None else None,
                scope=("Male only (metadata.csv Gender; unknown -> prostate_vol>0)" if d == "prostate_enlargement" else "all"))
    man = dict(arm=d, method="method2 (no RADAR)", selected=sel, parts=pinfo, blend=("mean of z-scored parts, z=(s-train_oof_mean)/(train_oof_std+1e-9)" if len(parts) > 1 else "raw decision_function"),
               platt=dict(a=pa, b=pb, prob="1/(1+exp(-(a*logit+b)))", fit="train OOF logit, C=1e6"), threshold=dict(t_f1=float(best[1]), t_youden=float(yj[1]), train_f1=float(best[0]), space="Platt prob"),
               labels=("Qwen3-32B labels25 present=1, absent/not_mentioned=0, uncertain=NaN" if d in KEYS else "osteoporosis_5mm/labels_5mm_trval.csv y110"),
               features=feat, train_oof_auc=auc(y[tr], fin[tr]), val_auc_32b=auc(y[va], fin[va]), n_train_fit=int(trl.sum()),
               hyper=dict(head_lr="Head(C=0.01, class_weight=balanced) LogisticRegression(max_iter=300, tol=1e-3)",
                          hgb="HistGradientBoostingClassifier(max_iter=250, lr=0.05, max_leaf_nodes=15, l2=1.0, min_samples_leaf=40, class_weight=balanced, random_state=0)"),
               sklearn=sklearn.__version__, numpy=np.__version__, recipe_md5=hashlib.md5(open(OUT / "code/lab26_heads.py", "rb").read()).hexdigest(),
               note=("generalized_edema Q includes stack_ascites_s5 / stack_pleural_oof = lab26_5mm/scores/{ascites,pleural_effusion}.csv logits, which are the METHOD-1 (R_lr, RADAR) "
                     "selected scores; copied as in original recipe" if d == "generalized_edema" else ""))
    json.dump(man, open(od / "manifest.json", "w"), indent=1, default=float)
    print(d, sel, "oof", man["train_oof_auc"], "val32", man["val_auc_32b"], f"total {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
