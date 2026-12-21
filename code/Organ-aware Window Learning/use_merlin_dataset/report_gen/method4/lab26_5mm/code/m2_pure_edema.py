#!/usr/bin/env python3
"""generalized_edema method 2 PURE (no RADAR, no method-1 stack columns): selected = best train-OOF among pure candidates
from cand/generalized_edema_allscores.npz (only A_lr qualifies: S5 OWL token blocks o_liver/u_ascites/r_all, no Q, no RADAR).
Steps: (1) metrics from stored scores (lab26_post recipe: Platt + F1/Youden thr on train OOF, val AUC + bootstrap CI 2000, RandomState(0));
(2) refit = m2_refit_save recipe (5-fold OOF + full-train Head(0.01,balanced)) -> models_m2/generalized_edema_pure/ (m2_infer-compatible manifest);
(3) verify: m2_infer.infer from saved weights on val vs stored A_lr scores.  Test split never opened.  Writes only models_m2/generalized_edema_pure/."""
import json, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, sklearn
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); OUT = M5 / "lab26_5mm"; sys.path.insert(0, str(OUT / "code"))
import lab26_heads as LH  # noqa
from lab26_heads import BL, load_labels, get_s5, auc  # noqa
from s5b_heads import Head  # noqa
from s5_common import whitelist  # noqa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
D = "generalized_edema"; SEL = "A_lr"; od = OUT / "models_m2" / f"{D}_pure"
PURE = ["A_lr"]   # Q_lr/Q_hgb/B_lr: Q has stack_* (method-1 RADAR scores); C_lr/R_lr: RADAR; all blends contain Q_hgb or R_lr; no T1 (new-12)


def met(y, p, t):
    pr = p >= t; tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = (~pr & (y == 1)).sum(); tn = (~pr & (y == 0)).sum()
    return dict(sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), ppv=tp / max(tp + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def platt_thr(s, y, tr):
    pl = LogisticRegression(C=1e6, max_iter=1000).fit(s[tr][:, None], y[tr].astype(int)); a_, b_ = float(pl.coef_[0, 0]), float(pl.intercept_[0])
    prob = lambda x: 1 / (1 + np.exp(-(a_ * x + b_))); ptr = prob(s[tr]); ytr = y[tr]; best = (-1, 0); yj = (-1, 0)
    for t in np.quantile(ptr, np.linspace(0.01, 0.99, 197)):
        m = met(ytr, ptr, t)
        if m["f1"] > best[0]: best = (m["f1"], t)
        if m["sens"] + m["spec"] - 1 > yj[0]: yj = (m["sens"] + m["spec"] - 1, t)
    return a_, b_, prob, best, yj


def main():
    T0 = time.time(); LH.T0 = T0
    ids, _ = whitelist(M5); ids = np.array(ids)
    fo = pd.read_csv(M5 / "oof5/folds.csv").set_index("study_id").reindex(ids); fold = fo.fold.values.astype(int); split = fo.split.values
    assert set(split) <= {"train", "val"}
    y, status = load_labels(D, ids)
    z = np.load(OUT / "cand" / f"{D}_allscores.npz"); tr0 = (split == "train") & ~np.isnan(y); va0 = (split == "val") & ~np.isnan(y)
    cand = {k: dict(train_oof=auc(y[tr0], z[k][tr0].astype(float)), val=auc(y[va0], z[k][va0].astype(float)), pure=k in PURE) for k in z.files}
    print(json.dumps(cand, indent=1))
    sel = max(PURE, key=lambda k: cand[k]["train_oof"]); assert sel == SEL
    s = z[sel].astype(float); tr = tr0 & ~np.isnan(s); va = va0 & ~np.isnan(s)
    a_, b_, prob, best, yj = platt_thr(s, y, tr)
    rng = np.random.RandomState(0); r = []
    yv, sv = y[va], s[va]
    for _ in range(2000):
        i = rng.randint(0, len(yv), len(yv))
        if yv[i].min() != yv[i].max(): r.append(roc_auc_score(yv[i], sv[i]))
    lo, hi = np.percentile(r, [2.5, 97.5])
    rs = np.random.RandomState(20261217); P_, N_ = sv[yv == 1], sv[yv == 0]; rr = np.empty(1000)   # lab26_method2/m2_metrics stratified CI (Notion page)
    for b in range(1000):
        p_ = P_[rs.randint(0, len(P_), len(P_))]; q_ = N_[rs.randint(0, len(N_), len(N_))]; rr[b] = roc_auc_score(np.r_[np.ones(len(p_)), np.zeros(len(q_))], np.r_[p_, q_])
    slo, shi = np.percentile(rr, [2.5, 97.5]); mf = met(yv, prob(sv), best[1]); my = met(yv, prob(sv), yj[1])
    stored = dict(selected=sel, train_oof_auc=cand[sel]["train_oof"], val_auc=auc(yv, sv), ci=[float(lo), float(hi)], ci_strat1000=[float(slo), float(shi)], val_n=int(len(yv)), val_pos=int(yv.sum()),
                  platt=[a_, b_], t_f1=float(best[1]), t_youden=float(yj[1]), f1_thr=mf, youden_thr=my)
    print("STORED", json.dumps(stored, default=float))
    # ---- refit (m2_refit_save recipe)
    od.mkdir(parents=True, exist_ok=True)
    X_A = get_s5(ids, BL[D]); trl = (split == "train") & ~np.isnan(y); sc = np.full(len(ids), np.nan); t1 = time.time()
    for k in range(5):
        fr = np.where(trl & (fold != k))[0]; ev = np.where((split == "train") & (fold == k))[0]; sc[ev] = Head(0.01, "balanced").fit(X_A, None, y, fr).score(X_A, None, ev)
    full = Head(0.01, "balanced").fit(X_A, None, y, np.where(trl)[0]); ev = np.where(split == "val")[0]; sc[ev] = full.score(X_A, None, ev)
    np.savez(od / "A_lr.npz", coef=full.lr.coef_.astype(np.float64), intercept=full.lr.intercept_.astype(np.float64), mu=full.mu, sd=full.sd)
    t = (split == "train") & ~np.isnan(sc); mu, sd = float(sc[t].mean()), float(sc[t].std())
    trr = trl & ~np.isnan(sc); pa, pb, _, bst, yjj = platt_thr(sc, y, trr); var = va0 & ~np.isnan(sc)
    np.savez_compressed(od / "refit_scores_trval.npz", ids=ids, split=split, fin=sc.astype(np.float64), s_A_lr=sc)
    refit_diff = float(np.nanmax(np.abs(sc - s)))
    man = dict(arm=D, method="method2 PURE (no RADAR, no method-1 stack columns)", selected=sel,
               parts={"A_lr": dict(kind="head_lr", X="S5", M=None, train_oof_mean=mu, train_oof_std=sd, z_eps=1e-9, train_oof_auc=auc(y[trr], sc[trr]), n_fit=int(trl.sum()), sec=round(time.time() - t1))},
               blend="raw decision_function", platt=dict(a=pa, b=pb, prob="1/(1+exp(-(a*logit+b)))", fit="train OOF logit, C=1e6"),
               threshold=dict(t_f1=float(bst[1]), t_youden=float(yjj[1]), train_f1=float(bst[0]), space="Platt prob"),
               labels="Qwen3-32B labels25 present=1, absent/not_mentioned=0, uncertain=NaN",
               features=dict(S5=dict(dir="oof5/s5feat", parts_glob="part_*of*.npz", blocks=BL[D], layout={b: json.load(open(M5 / "oof5/s5feat/blocks.json"))["blocks"][b] for b in BL[D]},
                                     rule="X[:, start:start+n] per block (448-d slots) flattened in block order; slot absent (present==False) -> NaN; Head: z by mu/sd, clip +-8, NaN->0"),
                             Q=None, MEAS=None, scope="all"),
               train_oof_auc=auc(y[trr], sc[trr]), val_auc_32b=auc(y[var], sc[var]), n_train_fit=int(trl.sum()),
               hyper=dict(head_lr="Head(C=0.01, class_weight=balanced) LogisticRegression(max_iter=300, tol=1e-3)"),
               sklearn=sklearn.__version__, numpy=np.__version__, recipe_md5=hashlib.md5(open(OUT / "code/lab26_heads.py", "rb").read()).hexdigest(),
               refit_max_abs_diff_vs_stored_trval=refit_diff, stored_metrics=stored,
               note="inputs = OWL 5 mm S5 token blocks only (feat5/main masked-mean); no RADAR, no Q, no stack_ascites_s5/stack_pleural_oof")
    json.dump(man, open(od / "manifest.json", "w"), indent=1, default=float)
    print("REFIT", dict(oof=man["train_oof_auc"], val=man["val_auc_32b"], max_diff=refit_diff))
    # ---- verify via m2_infer (weights only)
    import m2_infer as MI
    vids = ids[split == "val"]; df, _ = MI.infer(f"{D}_pure", vids); df.to_csv(od / "infer_val.csv", index=False, float_format="%.6f")
    new = df.logit.values; old = s[split == "val"]; yvv = y[split == "val"]; k = ~np.isnan(yvv)
    assert (np.isnan(old) == np.isnan(new)).all()
    vr = dict(n=int(len(new)), max_abs_diff=float(np.nanmax(np.abs(new - old))), auc_new=auc(yvv[k], new[k]), auc_stored=auc(yvv[k], old[k]),
              n_pred_pos_f1=int(df.pred_f1.sum()))
    vr["auc_gap"] = abs(vr["auc_new"] - vr["auc_stored"]); json.dump(vr, open(od / "verify_val.json", "w"), indent=1); print("VERIFY", json.dumps(vr))
    print(f"total {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
