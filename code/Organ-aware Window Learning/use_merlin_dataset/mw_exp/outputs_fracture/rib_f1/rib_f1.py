"""rib_f1: case-level rib fracture F1 / micro-F1 on VAL from existing scores (no training).
Thresholds chosen on TRAIN OOF only (max-F1, 90% specificity, Youden). Labels: rib_v3/labels.csv (train/val only,
asserted; test rows never present). Bootstrap 1000 by case on val.
Populations:
  A (all): every train/val case; positive = rib_any (t_rib==1), negative = everything else incl. non-rib fractures.
  B (t_rib defined): probe training target; positive t_rib==1 vs fracture-free (t_rib==0); non-rib fractures (t_rib NaN) dropped.
Scores:
  RVRS  = push90b/cand/mix3_a6x10w2 (zmix rib_v3 lev28 + rib_straight rs15 + combine3 a6x10w2 ft_side) -- rib input of a6x10w2_tv7
  S2rib = sitewise/scores.npz S2_rib (older site-wise stack rib-site output; train part = outer-CV OOF) -- reference only
usage: rib_f1.py OUT_DIR"""
import sys, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
F = os.path.expanduser("~/Desktop/Tony/VLM/OWL/mw_exp/outputs_fracture")
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
lab = pd.read_csv(f"{F}/rib_v3/labels.csv")
assert set(lab.split.unique()) <= {"train", "val"}, "unexpected split"
lab = lab[lab.split.isin(["train", "val"])].set_index("study_id")
lab["rib_pos"] = (lab.t_rib == 1).astype(int)
assert (lab.rib_pos == lab.rib_any.astype(int)).all()

scores = {}
c = f"{F}/push90b/cand/mix3_a6x10w2"
scores["RVRS"] = (pd.read_csv(f"{c}/oof_train.csv").set_index("study_id").ft, pd.read_csv(f"{c}/val_scores.csv").set_index("study_id").ft)
z = np.load(f"{F}/sitewise/scores.npz", allow_pickle=True)
s = pd.Series(z["S2_rib"], index=z["ids"]); sp = pd.Series(z["split"], index=z["ids"])
scores["S2rib"] = (s[sp == "train"], s[sp == "val"])


def conf(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum()); return tp, fp, fn, tn


def metrics(y, sc, thr):
    p = (sc >= thr).astype(int); tp, fp, fn, tn = conf(y, p)
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1n = 2 * tn / (2 * tn + fn + fp) if tn + fn + fp else 0.0
    acc = (tp + tn) / len(y)
    return dict(f1=f1, precision=prec, recall=rec, specificity=spec, micro_f1_2class=acc, accuracy=acc,
                macro_f1_2class=(f1 + f1n) / 2, tp=tp, fp=fp, fn=fn, tn=tn)


def thresholds(y, sc):
    o = np.argsort(-sc); s_ = sc[o]; y_ = y[o]
    tp = np.cumsum(y_); fp = np.cumsum(1 - y_); P = y.sum(); N = len(y) - P
    last = np.r_[s_[1:] != s_[:-1], True]  # cut after each distinct score
    tp, fp, s_ = tp[last], fp[last], s_[last]
    f1 = 2 * tp / (2 * tp + (fp) + (P - tp)); tpr = tp / P; fpr = fp / N
    t = {}
    t["maxF1"] = float(s_[np.argmax(f1)])
    ok = np.where(1 - fpr >= 0.90)[0]; t["spec90"] = float(s_[ok[-1]])  # lowest threshold keeping train spec >= 90%
    t["youden"] = float(s_[np.argmax(tpr - fpr)])
    return t


rng = np.random.default_rng(0); B = 1000
res = {"rule": "thresholds from TRAIN OOF only; metrics on VAL; test never read; bootstrap 1000 by case (seed 0)", "results": []}
for name, (tr_s, va_s) in scores.items():
    for pop in ("A_all", "B_trib_defined"):
        L = lab if pop == "A_all" else lab[lab.t_rib.notna()]
        Ltr = L[L.split == "train"]; Lva = L[L.split == "val"]
        itr = Ltr.index.intersection(tr_s.index); iva = Lva.index.intersection(va_s.index)
        ytr = Ltr.loc[itr, "rib_pos"].values; str_ = tr_s.loc[itr].values.astype(float)
        yva = Lva.loc[iva, "rib_pos"].values; sva = va_s.loc[iva].values.astype(float)
        th = thresholds(ytr, str_)
        auc_tr = float(roc_auc_score(ytr, str_)); auc_va = float(roc_auc_score(yva, sva))
        idx = [rng.integers(0, len(yva), len(yva)) for _ in range(B)]
        aucs = np.array([roc_auc_score(yva[i], sva[i]) for i in idx])
        base = dict(score=name, population=pop, n_train=int(len(itr)), pos_train=int(ytr.sum()),
                    n_val=int(len(iva)), pos_val=int(yva.sum()), val_missing_score=int(len(Lva) - len(iva)),
                    auroc_train_oof=auc_tr, auroc_val=auc_va, auroc_val_ci=[float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))])
        for tm, t in th.items():
            m = metrics(yva, sva, t); mtr = metrics(ytr, str_, t)
            bs = {k: [] for k in ("f1", "micro_f1_2class", "macro_f1_2class", "precision", "recall", "specificity")}
            for i in idx:
                mb = metrics(yva[i], sva[i], t)
                for k in bs: bs[k].append(mb[k])
            ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
            res["results"].append(dict(base, thr_method=tm, thr=t, train_at_thr={k: mtr[k] for k in ("f1", "precision", "recall", "specificity")},
                                       val=m, val_ci=ci))
            print(name, pop, tm, f"thr={t:.3f}", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}, flush=True)
        print(name, pop, "AUROC val", round(auc_va, 4), base["auroc_val_ci"], "n", len(iva), "pos", int(yva.sum()), "miss", base["val_missing_score"], flush=True)

# side / level label availability (train only exists by construction of rib_side_labels.py)
rs = pd.read_csv(f"{F}/rib_v3/rib_side.csv"); rs = rs[rs.study_id.isin(lab.index[lab.split == "train"])]
p = rs[rs.t_rib == 1]
res["side_level_availability"] = {
    "side_labels_split": "train only (rib_v3/scripts/rib_side_labels.py drops val/test reports)",
    "train_rib_pos": int(len(p)), "train_side_known": int(p.sideL.notna().sum()),
    "L_only": int(((p.sideL == 1) & (p.sideR == 0)).sum()), "R_only": int(((p.sideL == 0) & (p.sideR == 1)).sum()),
    "both": int(((p.sideL == 1) & (p.sideR == 1)).sum()),
    "with_levels": int(((p.levL.fillna("") != "") | (p.levR.fillna("") != "")).sum()),
    "per_side_scores_saved": False, "per_rib_instance_scores_saved": False,
    "note": "rib_probe3/rs_probe3 compute sl/sr (left/right bag logits) and per-instance logits in memory but only write ft_head, ft_side=logaddexp(sl,sr), ft_mix; no model weights saved; final stack scores.npz keeps only overall 'selected'/'ref'"}
print(res["side_level_availability"])
json.dump(res, open(f"{out}/results.json", "w"), indent=1, ensure_ascii=False)
