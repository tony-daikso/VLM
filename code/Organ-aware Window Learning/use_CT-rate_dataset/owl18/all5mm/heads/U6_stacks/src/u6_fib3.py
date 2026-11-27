#!/usr/bin/env python3
"""fib3 — 纖維化後遺症 三類標籤 + 單一 softmax 頭 + 年齡分層評估（CPU only）.

stages
  labels : rule-based 3-class label from the existing v6 quotes / detail (fibrosis_analysis/work/master.pkl; no LLM rerun)
           -> labels_fib3_v1.csv   fib3: 0 陰性 / 1 輕微疤痕或條帶 / 2 明顯纖維化 / NaN 遮罩
           明顯纖維化 = v6 陽性 且 (間質性子群 | 架構扭曲／容積減少子群 | 重度字眼 | ≥3 葉)   (report D5/D11: train 1,502 / dev 164)
           遮罩 = v6 uncertain，或 陰性但報告寫 linear／plate／discoid／subsegmental／band atelectasis（灰區，fa_supp.py 同一 regex）
  oof    : current-best fibrosis stacker inputs (opt6 final v6 choice for pulmonary_fibrotic_sequela:
           8 stack_radar5_owl3 base logits + ens8_mt_age + mt6_rules + fs_meanr2_w0 + cross17), ONE multinomial
           logistic head (StandardScaler, class_weight balanced), nested by split.csv fold (train 5-fold, patient-grouped).
           arms: A = stacker inputs (28); B = A + frozen OWL 5-lobe PCA (640, as fibrosis_analysis Q8).
           arm & C chosen on train OOF primary metric (明顯 vs 陰性, grey removed). Youden thresholds on train OOF.
           Only train rows are used in this stage (dev labels not touched).
  final  : ONE dev evaluation of the selected head vs the reference binary model (opt6 v6 calibrated, current labels):
           patient bootstrap 95% CI, paired Δ, age-matched AUROC, age bands, confusion matrix, age-band thresholds.
           Refuses to run twice (work/final.done).
Base runs: only oof_scores.csv / dev_scores.csv are read; test_locked / official valid never opened.

U6 copy (all5mm/heads/U6_stacks/src) = fibrosis_3class "R3": model, arms, C grids, folds, selection rule, thresholds,
metrics and output files unchanged. Changes are paths only:
  inputs : 8 base dirs / opt6 extras re-rooted by u6_cfg (--preset orig | 5mm, --radar-root, --owl-root, --opt6-runs);
           labels = the original fibrosis_3class/labels_fib3_v1.csv (read only; stage `labels` is not part of the copy)
  ref    : R2 = master.pkl `s` (opt6 v6 calibrated, original) or --r2-dir <U6 R2 out>/calibrated/scores_*_prob.csv
  arm B  : OWL PCA cache --pca-cache (orig: fibrosis_3class/work/owl_pca640.npy, read only); default arms A,B for orig, A for 5mm
  ref    : --r2-dir = U6 R2 dir (u6_fib_r2.py; oof_scores.csv / dev_scores.csv are the calibrated R2 probabilities)
  output : <out>/R3/{oof_probs.npz,dev_probs.npz,selection.json,models.pkl,meta.json}, <out>/R3/tables/*.csv
           (oof_probs.npz / dev_probs.npz: vol, P [n,3] 陰性/輕微/明顯 = what fibrosis_mil fm_eval / fmts_eval read as R3)
  stages : oof (unchanged) | predict (U6 addition: full-train refit -> dev_probs.npz + models.pkl, NO dev metric; used for 5 mm)
           | final (original: predict + the one dev evaluation; used only for the 1 mm validation gate)"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import u6_cfg as UC  # noqa: E402
from fa_common import (AGE_BINS, AGE_LAB, BK, F, FA, FINDINGS, O, auroc, boot_counts, fmt, logit,  # noqa: E402
                       matched_auc, md_table, strat_auc)

OUTD = None                                      # set in __main__: <out>/fib_R3
WK = TB = None
LABF = O + "/fibrosis_3class/labels_fib3_v1.csv"   # original labels, read only
CFG = None                                       # u6_cfg namespace (input roots)
CLS = ["陰性", "輕微疤痕或條帶", "明顯纖維化"]
A6 = "/home/advantech/Desktop/Tony/VLM/ctrate_owl18"
EXTRAS = ["ens8_mt_age", "mt6_rules", "fs_meanr2_w0"]
CS = {"A": (0.003, 0.01, 0.1, 1.0), "B": (0.0003, 0.001, 0.003, 0.01)}
FI = FINDINGS.index(F)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------ labels
def stage_labels():
    M = pd.read_pickle(FA + "/work/master.pkl")
    txt = (M.findings + " " + M.impression).str.lower()
    band_at = txt.str.contains(r"band[- ]?(like )?atelecta|atelecta\w* (in the form of|as) (a )?(thick |thin |linear )?bands?|band atelecta|"
                               r"bands? of atelecta|linear[- ]band atelecta|band-linear atelecta|linear-band")
    lin_at = txt.str.contains(r"linear atelecta|plate[- ]like atelecta|discoid atelecta|subsegmental atelecta")
    grey = (band_at | lin_at) & (M.y == 0)
    pos = M.y == 1
    r_ild, r_dis = pos & (M.grp == "ild"), pos & (M.grp == "distort")
    r_sev, r_lob = pos & (M.sev == "重度字眼"), pos & (M.nlobes >= 3)
    overt = r_ild | r_dis | r_sev | r_lob
    fib3 = pd.Series(np.nan, index=M.index)
    fib3[M.y == 0] = 0.0
    fib3[grey] = np.nan
    fib3[pos] = 1.0
    fib3[overt] = 2.0
    reason = np.select([M.y.isna() & (M.status == "uncertain"), M.y.isna(), grey],
                       ["v6 uncertain", "v6 無標籤", "灰區：只寫線狀／板狀／亞節段／帶狀肺塌陷"], "")
    L = pd.DataFrame({"volume": M.index, "split": M.split.values, "fold": M.fold.values, "patient_id": M.patient_id.values,
                      "age": M.age.values, "sex": M.sex.values, "y_v6": M.y.values, "status_v6": M.status.values,
                      "fib3": fib3.values,
                      "fib3_name": [CLS[int(v)] if v == v else "遮罩" for v in fib3.values], "mask_reason": reason,
                      "overt_ild": r_ild.values, "overt_distort": r_dis.values, "overt_severe_word": r_sev.values,
                      "overt_ge3lobes": r_lob.values, "pos_subgroup": M.grp.values, "neg_type": M.neg_type.values,
                      "grey_atel": grey.values, "v6_missing": M.v6_missing.values})
    L.to_csv(LABF, index=False)
    rows = []
    for sp in ["train", "dev"]:
        x = L[L.split == sp]
        r = {"資料": sp, "總數": len(x)}
        for k, c in enumerate(CLS):
            r[c] = int((x.fib3 == k).sum())
        r["遮罩：灰區肺塌陷字眼"] = int(x.grey_atel.sum())
        r["遮罩：v6 uncertain／無標籤"] = int(x.y_v6.isna().sum())
        r["v6 陽性（舊）"] = int((x.y_v6 == 1).sum()); r["v6 陰性（舊）"] = int((x.y_v6 == 0).sum())
        for k, c in enumerate(CLS):
            r[c + " 年齡中位數"] = float(x.age[x.fib3 == k].median())
        r["灰區 年齡中位數"] = float(x.age[x.grey_atel].median())
        for nm, col in [("明顯：間質性", "overt_ild"), ("明顯：扭曲／容積減少", "overt_distort"), ("明顯：重度字眼", "overt_severe_word"),
                        ("明顯：≥3 葉", "overt_ge3lobes")]:
            r[nm + "（可重疊）"] = int(x[col].sum())
        r["輕微中 v6 原始輸出缺"] = int(((x.fib3 == 1) & x.v6_missing).sum())
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(TB + "/label_counts.csv", index=False)
    # age-band composition per class (train)
    x = L[L.split == "train"].copy()
    x["band"] = pd.cut(x.age, AGE_BINS, right=False, labels=AGE_LAB)
    x["cls"] = np.where(x.grey_atel, "灰區（遮罩）", x.fib3_name)
    ct = pd.crosstab(x.cls, x.band)
    ct.to_csv(TB + "/label_counts_by_age_train.csv")
    print(md_table(R.T.reset_index().rename(columns={"index": "項目"})))
    print(ct)


# ------------------------------------------------------------------------------------------------ features
def load_stack_feats(vols):
    bnames, dirs, _ = UC.base8(CFG)

    def rd(od, cols):   # same as owl_probe.read_any: OOF rows (train) + dev rows (full refit); nothing else is read
        o = pd.read_csv(os.path.join(od, "oof_scores.csv")).drop(columns=["fold"], errors="ignore")
        d = pd.read_csv(os.path.join(od, "dev_scores.csv"))
        x = pd.concat([o, d]).drop_duplicates("volume").set_index("volume")
        return x.reindex(vols)[cols].values.astype(np.float64)

    Z = np.stack([logit(rd(od, FINDINGS)) for od in dirs], 1)         # n, 8, 18
    ex = np.stack([logit(rd(os.path.join(CFG.opt6_runs, e), [F])[:, 0]) for e in EXTRAS], 1)
    cross = np.delete(Z.mean(1), FI, 1)
    X = np.c_[Z[:, :, FI], ex, cross]
    assert np.isfinite(X).all(), "missing base scores"
    names = list(bnames) + EXTRAS + ["cross17:" + f for f in FINDINGS if f != F]
    return X, names


def load_owl_pca(vols, trm):
    cache = CFG.pca_cache or (WK + "/owl_pca640.npy")
    if os.path.exists(cache):
        return np.load(cache)
    z = np.load(BK + "/owl_probe/full/cache/emb_matrix.npz")
    pos_of = {v: i for i, v in enumerate(z["vol"])}
    idx = np.array([pos_of[v] for v in vols])
    E = z["E"][idx][:, :5].astype(np.float32)
    del z
    n = len(vols); E = E.reshape(n, 5, -1)
    mu = E[trm].reshape(-1, E.shape[2]).mean(0); sd = E[trm].reshape(-1, E.shape[2]).std(0) + 1e-6
    E = (E - mu) / sd
    pca = PCA(128, random_state=0).fit(E[trm][::3].reshape(-1, E.shape[2]))       # unsupervised, train rows only
    Zp = pca.transform(E.reshape(-1, E.shape[2])).reshape(n, -1).astype(np.float32)
    np.save(cache, Zp)
    return Zp


def features(arm, vols, trm):
    X, names = load_stack_feats(vols)
    if arm == "B":
        Zp = load_owl_pca(vols, trm)
        X = np.c_[X, Zp]; names = names + [f"owl_pca{i}" for i in range(Zp.shape[1])]
    return X, names


# ------------------------------------------------------------------------------------------------ model
def fit_mn(X, y, C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(X, y)


def oof_probs(X, y3, trm, fold, C, n_jobs=5):
    lab = trm & ~np.isnan(y3)
    folds = sorted(set(fold[trm].astype(int)))
    ms = Parallel(n_jobs=n_jobs)(delayed(fit_mn)(X[lab & (fold != k)], y3[lab & (fold != k)].astype(int), C) for k in folds)
    P = np.full((len(y3), 3), np.nan)
    for k, m in zip(folds, ms):
        sel = trm & (fold == k)
        P[sel] = m.predict_proba(X[sel])
    return P


def ref_scores(s):
    z = logit(s)
    return {k: z for k in ("ov", "mild", "any", "ov_vs_mild")}      # binary reference: one score for every metric


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"ov": lp[:, 2] - lp[:, 0], "mild": lp[:, 1] - lp[:, 0],
            "any": np.log(np.clip(1 - P[:, 0], 1e-12, 1.0)) - lp[:, 0], "ov_vs_mild": lp[:, 2] - lp[:, 1]}


# metric id, name, new-model score key, positive rule, negative rule (on the label frame)
METRICS = [
    ("M1", "明顯纖維化 對 陰性（去灰區）【主指標】", "ov", lambda L: L.fib3 == 2, lambda L: L.fib3 == 0),
    ("M2", "輕微疤痕或條帶 對 陰性（去灰區）", "mild", lambda L: L.fib3 == 1, lambda L: L.fib3 == 0),
    ("M3", "（明顯＋輕微）對 陰性（去灰區）", "any", lambda L: L.fib3.isin([1, 2]), lambda L: L.fib3 == 0),
    ("M4", "舊 D0：v6 陽性 對 全部陰性（含灰區）", "any", lambda L: L.y_v6 == 1, lambda L: L.y_v6 == 0),
    ("M5", "明顯纖維化 對 輕微（陽性內，補充）", "ov_vs_mild", lambda L: L.fib3 == 2, lambda L: L.fib3 == 1),
]


def youden(y, s):
    o = np.argsort(-s, kind="mergesort"); ys = y[o]; ss = s[o]
    tp = np.cumsum(ys) / ys.sum(); fp = np.cumsum(1 - ys) / (1 - ys).sum()
    last = np.r_[ss[1:] != ss[:-1], True]                  # only cut between distinct scores
    j = np.where(last, tp - fp, -np.inf)
    return float(ss[int(np.argmax(j))])


def band_of(age):
    b = np.full(len(age), -1)
    for i, (lo, hi) in enumerate(zip(AGE_BINS[:-1], AGE_BINS[1:])):
        b[(age >= lo) & (age < hi)] = i
    return b


def pn(L, pf, nf):
    P_, N_ = pf(L).values, nf(L).values
    return P_, N_, P_ | N_


# threshold rows: (id, model, metric)
THR = [("ref_M4", "ref", "M4"), ("ref_M3", "ref", "M3"), ("new_M3", "new", "M3"), ("ref_M1", "ref", "M1"), ("new_M1", "new", "M1")]


def derive_thresholds(L, S):
    """Youden thresholds on train OOF: global + per age band, for each THR row; and the confusion-matrix rule."""
    out = {}
    mdef = {m[0]: m for m in METRICS}
    b = band_of(L.age.values)
    for tid, model, mid in THR:
        _, _, key, pf, nf = mdef[mid]
        s = S[model][key]
        P_, N_, m = pn(L, pf, nf)
        y = P_.astype(float)
        out[tid] = {"global": youden(y[m], s[m]), "band": {}}
        for i, lab in enumerate(AGE_LAB):
            mm = m & (b == i)
            out[tid]["band"][lab] = youden(y[mm], s[mm]) if (P_ & mm).sum() >= 5 and (N_ & mm).sum() >= 5 else out[tid]["global"]
    # confusion rule: positive if any >= t_any (Youden M3), then 明顯 if ov_vs_mild >= t_ovm (Youden among true positives)
    sn = S["new"]
    _, _, m3 = pn(L, mdef["M3"][3], mdef["M3"][4])
    out["cm_t_any"] = youden(L.fib3.isin([1, 2]).values[m3].astype(float), sn["any"][m3])
    pp = L.fib3.isin([1, 2]).values
    out["cm_t_ovm"] = youden((L.fib3.values[pp] == 2).astype(float), sn["ov_vs_mild"][pp])
    return out


def predict_cls(sn, thr):
    return np.where(sn["any"] >= thr["cm_t_any"], np.where(sn["ov_vs_mild"] >= thr["cm_t_ovm"], 2, 1), 0)


def confusion(L, sn, thr, tag):
    pred = predict_cls(sn, thr)
    rows = []
    groups = [(CLS[k], L.fib3.values == k) for k in range(3)] + [("灰區（遮罩，原 v6 陰性）", L.grey_atel.values),
                                                                ("v6 uncertain（遮罩）", L.y_v6.isna().values)]
    for nm, g in groups:
        r = {"資料": tag, "真實類別": nm, "n": int(g.sum())}
        for k in range(3):
            r["預測 " + CLS[k]] = int((g & (pred == k)).sum())
        for k in range(3):
            r["預測 " + CLS[k] + " %"] = 100 * (g & (pred == k)).sum() / max(g.sum(), 1)
        rows.append(r)
    return rows


def eval_all(L, S, Wb, tag, with_ci=True):
    """metric table rows + age band AUROC rows for one split."""
    rows, brows = [], []
    b = band_of(L.age.values)
    pct = lambda v: np.nanpercentile(v, [2.5, 97.5])
    for mid, name, key, pf, nf in METRICS:
        P_, N_, m = pn(L, pf, nf)
        y = P_[m].astype(float); a = L.age.values[m]
        r = {"資料": tag, "指標": mid, "定義": name, "n 陽／陰": f"{int(P_.sum())}/{int(N_.sum())}"}
        bs = {}
        for model in ("new", "ref"):
            s = S[model][key][m]
            r[f"{model} AUROC"] = auroc(y, s)
            if with_ci:
                bs[model] = np.array([auroc(y, s, w) for w in Wb[:, m]])
                lo, hi = pct(bs[model]); r[f"{model} CI"] = f"[{fmt(lo)}, {fmt(hi)}]"
            r[f"{model} 年齡配對"] = matched_auc(y, s, a)
            r[f"{model} 5歲層加權"] = strat_auc(y, s, a)
            for i, lab in enumerate(AGE_LAB):
                mm = b[m] == i
                ok = (y[mm] == 1).sum() >= 5 and (y[mm] == 0).sum() >= 5
                brows.append({"資料": tag, "指標": mid, "模型": "三類 softmax" if model == "new" else "參照（二元現行）", "年齡層": lab,
                              "n 陽": int((y[mm] == 1).sum()), "n 陰": int((y[mm] == 0).sum()),
                              "AUROC": auroc(y[mm], s[mm]) if ok else np.nan,
                              "年齡配對": matched_auc(y[mm], s[mm], a[mm]) if ok else np.nan})
        r["Δ（新−參照）"] = r["new AUROC"] - r["ref AUROC"]
        if with_ci:
            lo, hi = pct(bs["new"] - bs["ref"]); r["Δ CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
        r["Δ 年齡配對"] = r["new 年齡配對"] - r["ref 年齡配對"]
        rows.append(r)
    return rows, brows


def thr_eval(L, S, thr, tag):
    mdef = {m[0]: m for m in METRICS}
    b = band_of(L.age.values)
    rows = []
    for tid, model, mid in THR:
        _, _, key, pf, nf = mdef[mid]
        s = S[model][key]
        P_, N_, m = pn(L, pf, nf)
        tg = thr[tid]["global"]
        tb = np.array([thr[tid]["band"][AGE_LAB[i]] if i >= 0 else tg for i in b])
        for i, lab in enumerate(AGE_LAB + ["全部"]):
            mm = m & ((b == i) if lab != "全部" else (b >= -1))
            p, n_ = P_ & mm, N_ & mm
            rows.append({"資料": tag, "模型／指標": f"{'三類 softmax' if model == 'new' else '參照（二元現行）'}｜{mid}", "年齡層": lab,
                         "n 陽": int(p.sum()), "n 陰": int(n_.sum()),
                         "全域門檻": tg, "年齡層門檻": thr[tid]["band"].get(lab, np.nan) if lab != "全部" else np.nan,
                         "召回 全域": (s[p] >= tg).mean() if p.sum() else np.nan,
                         "特異度 全域": (s[n_] < tg).mean() if n_.sum() else np.nan,
                         "召回 分層": (s[p] >= tb[p]).mean() if p.sum() else np.nan,
                         "特異度 分層": (s[n_] < tb[n_]).mean() if n_.sum() else np.nan})
    return rows


# ------------------------------------------------------------------------------------------------ stages
def load_base():
    L = pd.read_csv(LABF).set_index("volume")
    if CFG.r2_dir:      # U6 R2 (u6_fib_r2.py) calibrated probabilities, train OOF + dev
        c = CFG.r2_dir
        s = pd.concat([pd.read_csv(c + "/oof_scores.csv").drop(columns=["fold"]), pd.read_csv(c + "/dev_scores.csv")]).set_index("volume")[F]
        L["s_ref"] = s.reindex(L.index).values
    else:
        M = pd.read_pickle(FA + "/work/master.pkl").reindex(L.index)
        L["s_ref"] = M.s.values
    return L


def stage_oof():
    L = load_base()
    trm = (L.split == "train").values
    fold = L.fold.values.astype(float)
    y3 = np.where(trm, L.fib3.values, np.nan)             # dev labels not used in this stage
    Lt = L[trm]
    res, probs = [], {}
    # sanity: binary stacker with the recipe reproduces opt6 v6 OOF (.7146)
    Xa, names = features("A", L.index, trm)
    yb = np.where(trm, L.y_v6.values, np.nan)
    lab = trm & ~np.isnan(yb)
    pb = np.full(len(L), np.nan)
    for k in sorted(set(fold[trm].astype(int))):
        mm = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)).fit(
            Xa[lab & (fold != k)], yb[lab & (fold != k)])
        sel = trm & (fold == k); pb[sel] = mm.predict_proba(Xa[sel])[:, 1]
    sanity = {"binary_recipe_oof_D0": auroc(yb[lab], pb[lab]), "opt6_v6_file_oof_D0": auroc(yb[lab], L.s_ref.values[lab]),
              "spearman_vs_file": float(pd.Series(pb[lab]).corr(pd.Series(L.s_ref.values[lab]), method="spearman")),
              "n_features_A": int(Xa.shape[1]), "feature_names_A": names}
    log("sanity", {k: v for k, v in sanity.items() if k != "feature_names_A"})
    ref = ref_scores(Lt.s_ref.values)
    for arm in CFG.arms.split(","):
        X, _ = features(arm, L.index, trm)
        for C in CS[arm]:
            P = oof_probs(X, y3, trm, fold, C)
            S = {"new": scores3(P[trm]), "ref": ref}
            rows, _ = eval_all(Lt, S, None, "OOF", with_ci=False)
            r = {"arm": arm, "C": C, "n_feat": X.shape[1]}
            for x in rows:
                r[x["指標"] + " AUROC"] = x["new AUROC"]; r[x["指標"] + " 年齡配對"] = x["new 年齡配對"]
            res.append(r); probs[f"{arm}_{C}"] = P[trm]
            log(arm, C, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})
    R = pd.DataFrame(res)
    best = R.sort_values("M1 AUROC", ascending=False).iloc[0]
    sel = {"arm": best.arm, "C": float(best.C), "rule": "max train-OOF M1 AUROC (明顯 vs 陰性, grey removed)"}
    P = probs[f"{best.arm}_{best.C}"]
    S = {"new": scores3(P), "ref": ref}
    thr = derive_thresholds(Lt, S)
    R.to_csv(TB + "/candidates_oof.csv", index=False)
    np.savez(WK + "/oof_probs.npz", vol=np.array(Lt.index), P=P, **{"cand_" + k: v for k, v in probs.items()})
    json.dump({"selection": sel, "thresholds": thr, "sanity": sanity}, open(WK + "/selection.json", "w"), ensure_ascii=False, indent=1,
              default=float)
    print(md_table(R)); print(json.dumps(sel, ensure_ascii=False)); print(json.dumps(thr, ensure_ascii=False, default=float, indent=1))


def stage_predict():
    """U6: = the model part of stage_final (same full-train refit) without any dev metric."""
    J = json.load(open(WK + "/selection.json"))
    sel = J["selection"]
    L = load_base()
    trm = (L.split == "train").values; dvm = (L.split == "dev").values
    fold = L.fold.values.astype(float)
    X, fnames = features(sel["arm"], L.index, trm)
    lab = trm & ~np.isnan(L.fib3.values)
    m = fit_mn(X[lab], L.fib3.values[lab].astype(int), sel["C"])
    Pd = m.predict_proba(X[dvm])
    np.savez(WK + "/dev_probs.npz", vol=np.array(L.index[dvm]), P=Pd)
    import pickle
    fm_ = {k: fit_mn(X[lab & (fold != k)], L.fib3.values[lab & (fold != k)].astype(int), sel["C"]) for k in sorted(set(fold[trm].astype(int)))}
    pickle.dump({"full_model": m, "fold_models": fm_, "selection": sel, "features": fnames, "classes": CLS}, open(WK + "/models.pkl", "wb"))
    log("predict done (dev predictions only, no dev metric)")


def stage_final(force=False):
    done = WK + "/final.done"
    assert force or not os.path.exists(done), "dev already evaluated once (work/final.done)"
    J = json.load(open(WK + "/selection.json"))
    sel, thr = J["selection"], J["thresholds"]
    L = load_base()
    trm = (L.split == "train").values; dvm = (L.split == "dev").values
    fold = L.fold.values.astype(float)
    X, fnames = features(sel["arm"], L.index, trm)
    lab = trm & ~np.isnan(L.fib3.values)
    m = fit_mn(X[lab], L.fib3.values[lab].astype(int), sel["C"])
    Pd = m.predict_proba(X[dvm])
    # U6: save the fitted models (full-train refit + the 5 fold models that produced oof_probs.npz; same fits as stage oof)
    import pickle
    fm_ = {k: fit_mn(X[lab & (fold != k)], L.fib3.values[lab & (fold != k)].astype(int), sel["C"]) for k in sorted(set(fold[trm].astype(int)))}
    pickle.dump({"full_model": m, "fold_models": fm_, "selection": sel, "features": fnames, "classes": CLS}, open(WK + "/models.pkl", "wb"))
    z = np.load(WK + "/oof_probs.npz", allow_pickle=True)
    assert (z["vol"] == np.array(L.index[trm])).all()
    Po = z["P"]
    np.savez(WK + "/dev_probs.npz", vol=np.array(L.index[dvm]), P=Pd)
    Lt, Ld = L[trm], L[dvm]
    So = {"new": scores3(Po), "ref": ref_scores(Lt.s_ref.values)}
    Sd = {"new": scores3(Pd), "ref": ref_scores(Ld.s_ref.values)}
    Wo = boot_counts(Lt.patient_id.values, 1000, 0); Wd = boot_counts(Ld.patient_id.values, 1000, 1)
    ro, bo = eval_all(Lt, So, Wo, "train OOF"); log("oof metrics")
    rd, bd = eval_all(Ld, Sd, Wd, "dev"); log("dev metrics")
    pd.DataFrame(ro + rd).to_csv(TB + "/metrics.csv", index=False)
    pd.DataFrame(bo + bd).to_csv(TB + "/age_band_auroc.csv", index=False)
    pd.DataFrame(confusion(Lt, So["new"], thr, "train OOF") + confusion(Ld, Sd["new"], thr, "dev")).to_csv(TB + "/confusion_3x3.csv", index=False)
    pd.DataFrame(thr_eval(Lt, So, thr, "train OOF") + thr_eval(Ld, Sd, thr, "dev")).to_csv(TB + "/age_band_thresholds.csv", index=False)
    rows = [{"門檻": tid, "全域": thr[tid]["global"], **{lab: thr[tid]["band"][lab] for lab in AGE_LAB}} for tid, _, _ in THR]
    rows += [{"門檻": "cm_t_any（任一陽性 Youden，M3）", "全域": thr["cm_t_any"]}, {"門檻": "cm_t_ovm（明顯 對 輕微 Youden，陽性內）", "全域": thr["cm_t_ovm"]}]
    pd.DataFrame(rows).to_csv(TB + "/thresholds.csv", index=False)
    open(done, "w").write(time.strftime("%F %T") + f" selection={sel}\n")
    for nm in ["metrics", "age_band_auroc", "confusion_3x3", "age_band_thresholds", "thresholds"]:
        print("\n##", nm); print(md_table(pd.read_csv(TB + f"/{nm}.csv")))
    log("final done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["oof", "predict", "final"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--arms", default=None, help="default A,B (orig preset) / A (5mm)")
    ap.add_argument("--pca-cache", default=None)
    ap.add_argument("--r2-dir", default=None, help="U6 R2 output dir used as the binary reference (default: master.pkl s)")
    UC.add_args(ap)
    a = ap.parse_args()
    UC.resolve(a)
    if a.arms is None:
        a.arms = "A,B" if a.preset == "orig" else "A"
    if a.pca_cache is None and a.preset == "orig":
        a.pca_cache = O + "/fibrosis_3class/work/owl_pca640.npy"
    CFG = a
    OUTD = os.path.join(a.out, "R3")
    WK, TB = OUTD, OUTD + "/tables"
    assert os.path.realpath(OUTD).startswith(os.path.realpath(UC.U6)), "U6 writes only under U6_stacks/"
    os.makedirs(WK, exist_ok=True); os.makedirs(TB, exist_ok=True)
    json.dump({**UC.describe(a), "arms": a.arms, "pca_cache": a.pca_cache, "r2_dir": a.r2_dir}, open(OUTD + f"/u6_cfg_{a.stage}.json", "w"), indent=1)
    {"oof": stage_oof, "predict": stage_predict, "final": lambda: stage_final(a.force)}[a.stage]()
    if os.path.exists(WK + "/selection.json"):     # U6 meta.json: selected hyper-parameters + train-OOF metrics of the selection
        J = json.load(open(WK + "/selection.json")); R_ = pd.read_csv(TB + "/candidates_oof.csv")
        b = R_[(R_.arm == J["selection"]["arm"]) & (np.isclose(R_.C, J["selection"]["C"]))].iloc[0].to_dict()
        json.dump({"model": "R3 fibrosis 3-class softmax head (fib3.py)", "selection": J["selection"], "oof_selected": b,
                   "sanity": {k: v for k, v in J["sanity"].items() if k != "feature_names_A"}, "features": J["sanity"]["feature_names_A"],
                   "files": sorted(os.listdir(WK)), "cfg": {**UC.describe(a), "arms": a.arms, "r2_dir": a.r2_dir}},
                  open(WK + "/meta.json", "w"), indent=1, ensure_ascii=False, default=float)
