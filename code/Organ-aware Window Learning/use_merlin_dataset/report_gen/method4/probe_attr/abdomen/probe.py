#!/usr/bin/env python3
"""Agent B (11-23), probe_attr/abdomen: do frozen OWL (TS-fast) unit embeddings carry report-attribute information
beyond disease presence? CPU only, aggregates only (no ids, no report text in any output).

labels   labels_disease14_all.jsonl answer.<disease>.detail.<field> (the reference Qwen extraction that evaluate.py's
         21-attribute table compares against), train + val rows only; disease positive = category yes / probably_yes
         (evaluate.POS); not_stated -> excluded.
           ascites.amount         ordinal small(+trace) / moderate / large
           ascites.hemorrhagic    yes vs no
           bowel_obstruction.type LBO vs SBO ("both" excluded)
           free_air.postoperative yes vs no
           appendicitis.perforated, appendicitis.appendicolith  yes vs no
features cache_units.py cache, attribute-specific units only (masked tokens = 0), flattened:
           ascites.*  : ru_ascites (120 tok) + organ3 liver, spleen (10)
           bowel type : ru_bowel (60) + organ3 stomach, small_bowel, colon (15)
           free air   : ru_free_air (96)
           appendicitis.* : ru_rlq (40) + organ3 small_bowel, colon (10)
model    StandardScaler -> PCA(k) -> L2 logistic (binary: class_weight balanced; ordinal: multinomial, unweighted).
         k in {8, 16, 32, 64, 128, 256} (capped at n_train - 1) and C in 1e-4..10 chosen by 5-fold stratified CV on TRAIN (scaler + PCA refit in every
         fold; CV metric AUROC / macro OvR AUROC). Refit on all train rows, scored once on val.
baselines (i) prior: AUROC .5, balanced acc .5, ordinal = always the train-majority class.
          (ii) OWL disease probability only: logit(p) of m4/inputs/scores_trval_prob.csv (the method-4 prompt scores:
               train = 5-fold OOF, val = full-train model) -> the same LR (C = 1).
          (iii, info) embedding + logit(p): PCA comps + standardised logit(p), same CV.
metrics  val, 2,000 case bootstrap 95% CI. binary: AUROC, balanced accuracy (threshold .5 of the balanced LR).
         ordinal: macro OvR AUROC, accuracy, within-one-grade accuracy; also moderate+ vs small AUROC (P(mod)+P(large)).
         paired difference embedding - prob on the main AUROC.
verdict  (rule fixed before val is scored) 樣本不足: smaller val class < 20.
         有資訊: embedding AUROC CI low > .5 and paired diff CI low > 0. 弱: embedding AUROC CI low > .5 but the diff CI
         includes 0 (or < 0), or point AUROC > .55 with CI touching .5. 無: otherwise.
usage (CT-rate, radar env): OMP_NUM_THREADS=4 nice -n 10 python probe.py --cache cache --out .
"""
import argparse
import csv
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
BK = Path("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL")
FEAT = BK / "report_gen/m4/features"
LABELS = BK / "data/labels_disease14_all.jsonl"
SCORES = BK / "report_gen/m4/inputs/scores_trval_prob.csv"
POS = {"yes", "probably_yes"}
KS = [int(k) for k in os.environ.get("PROBE_KS", "8,16,32,64,128,256").split(",")]  # run 1 used 8..64 (all picked 64 = grid edge)
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
NB = 2000
ATTRS = [  # name, zh, disease, field, kind, mapping value -> class, units (group, unit set or None)
    ("ascites_amount", "腹水量", "ascites", "amount", "ord", {"trace": 0, "small": 0, "moderate": 1, "large": 2},
     [("ru_ascites", None), ("organ3", {"liver", "spleen"})]),
    ("ascites_hemorrhagic", "腹水出血性", "ascites", "hemorrhagic", "bin", {"no": 0, "yes": 1},
     [("ru_ascites", None), ("organ3", {"liver", "spleen"})]),
    ("bowel_obstruction_type", "腸阻塞類型（LBO vs SBO）", "bowel_obstruction", "type", "bin", {"SBO": 0, "LBO": 1},
     [("ru_bowel", None), ("organ3", {"stomach", "small_bowel", "colon"})]),
    ("free_air_postoperative", "腹腔游離氣體術後", "free_air", "postoperative", "bin", {"no": 0, "yes": 1},
     [("ru_free_air", None)]),
    ("appendicitis_perforated", "闌尾炎穿孔", "appendicitis", "perforated", "bin", {"no": 0, "yes": 1},
     [("ru_rlq", None), ("organ3", {"small_bowel", "colon"})]),
    ("appendicitis_appendicolith", "闌尾炎糞石", "appendicitis", "appendicolith", "bin", {"no": 0, "yes": 1},
     [("ru_rlq", None), ("organ3", {"small_bowel", "colon"})]),
]


def log(msg, f):
    print(msg, flush=True)
    f.write(msg + "\n")
    f.flush()


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def macro_auc(y, P):
    return float(np.mean([roc_auc_score(y == c, P[:, c]) for c in range(P.shape[1])]))


def main_auc(kind, y, S):
    return roc_auc_score(y, S) if kind == "bin" else macro_auc(y, S)


def fit_lr(kind, C):
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced" if kind == "bin" else None)


def scores_of(kind, lr, Z):
    return lr.decision_function(Z) if kind == "bin" else lr.predict_proba(Z)


def project(Xtr, Xte, kmax, extra_tr=None, extra_te=None):
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr), sc.transform(Xte)
    k = min(kmax, a.shape[0] - 1, a.shape[1])
    p = PCA(k, svd_solver="randomized", random_state=0).fit(a)
    za, zb = p.transform(a), p.transform(b)
    s = za[:, :1].std() + 1e-8  # put PCA comps on a common scale (comps are already centred)
    za, zb = za / s, zb / s
    if extra_tr is not None:
        m, sd = extra_tr.mean(), extra_tr.std() + 1e-8
        za = np.c_[za, (extra_tr - m) / sd]
        zb = np.c_[zb, (extra_te - m) / sd]
    return za, zb


def cv_select(kind, X, y, extra=None):
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    res = {(k, C): [] for k in KS for C in CS}
    for tr, te in skf.split(X, y):
        za, zb = project(X[tr], X[te], max(KS), None if extra is None else extra[tr],
                         None if extra is None else extra[te])
        kk = za.shape[1] - (0 if extra is None else 1)
        for k in KS:
            cols = list(range(min(k, kk))) + ([kk] if extra is not None else [])
            for C in CS:
                lr = fit_lr(kind, C).fit(za[:, cols], y[tr])
                res[(k, C)].append(main_auc(kind, y[te], scores_of(kind, lr, zb[:, cols])))
    mean = {key: float(np.mean(v)) for key, v in res.items()}
    best = max(mean, key=mean.get)
    return best, mean[best]


def fit_eval(kind, X, y, Xv, best, extra=None, extra_v=None):
    k, C = best
    za, zb = project(X, Xv, max(KS), extra, extra_v)
    kk = za.shape[1] - (0 if extra is None else 1)
    cols = list(range(min(k, kk))) + ([kk] if extra is not None else [])
    lr = fit_lr(kind, C).fit(za[:, cols], y)
    return scores_of(kind, lr, zb[:, cols]), lr.predict(zb[:, cols])


def metrics(kind, y, S, pred):
    if kind == "bin":
        tpr = np.mean(pred[y == 1] == 1)
        tnr = np.mean(pred[y == 0] == 0)
        return {"auroc": roc_auc_score(y, S), "bal_acc": (tpr + tnr) / 2}
    return {"auroc": macro_auc(y, S), "acc": float(np.mean(pred == y)), "within1": float(np.mean(np.abs(pred - y) <= 1)),
            "auroc_modplus": roc_auc_score(y >= 1, S[:, 1] + S[:, 2])}


def boot(kind, y, models, seed=7):
    """models {name: (S, pred)} -> {name: {metric: [lo, hi]}}, plus paired diff emb - prob on auroc."""
    rng = np.random.default_rng(seed)
    n = len(y)
    acc = {m: {} for m in models}
    diff = []
    for _ in range(NB):
        i = rng.integers(0, n, n)
        yy = y[i]
        if len(np.unique(yy)) < (2 if kind == "bin" else 3):
            continue
        cur = {}
        for m, (S, pred) in models.items():
            if S is None:
                continue
            r = metrics(kind, yy, S[i], pred[i])
            cur[m] = r
            for key, v in r.items():
                acc[m].setdefault(key, []).append(v)
        diff.append(cur["emb"]["auroc"] - cur["prob"]["auroc"])
    ci = {m: {key: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for key, v in d.items()}
          for m, d in acc.items()}
    return ci, [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))], float(np.mean(diff))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cache, out = Path(a.cache), Path(a.out)
    flog = open(out / "probe.log", "w")
    t0 = time.time()
    man = list(csv.DictReader(open(FEAT / "manifest.csv")))
    rows = np.load(cache / "cache_rows.npy")
    tidx = np.load(cache / "cache_tokidx.npy")
    TOK = np.load(cache / "cache_tok.npy", mmap_mode="r")
    ids = [man[r]["study_id"] for r in rows]
    split = np.array([man[r]["split"] for r in rows])
    pos_in = {c: i for i, c in enumerate(ids)}
    lab = {}
    for line in open(LABELS):
        r = json.loads(line)
        if r.get("split") not in ("train", "val"):
            continue
        if r["study_id"] in pos_in and isinstance(r["answer"], dict):
            assert r["split"] == split[pos_in[r["study_id"]]]
            lab[r["study_id"]] = r["answer"]
    sc = {}
    for r in csv.DictReader(open(SCORES)):
        if r["study_id"] in pos_in:
            assert r["split"] == split[pos_in[r["study_id"]]]
            sc[r["study_id"]] = r
    meta = list(csv.DictReader(open(FEAT / "token_meta.csv")))
    pos_of_tok = {t: j for j, t in enumerate(tidx)}
    results = []
    for name, zh, dis, field, kind, mp, units in ATTRS:
        toks = [pos_of_tok[int(m["tok"])] for m in meta
                if any(m["group"] == g and (us is None or m["unit"] in us) for g, us in units)]
        sel, y, p = [], [], []
        for i, c in enumerate(ids):
            an = lab.get(c)
            if an is None or an[dis]["category"] not in POS:
                continue
            v = an[dis]["detail"].get(field)
            if v not in mp:
                continue
            s = sc.get(c, {}).get(dis, "")
            sel.append(i)
            y.append(mp[v])
            p.append(float(s) if s not in ("", None) else np.nan)
        sel, y, p = np.array(sel), np.array(y), np.array(p)
        sp = split[sel]
        nan_p = int(np.isnan(p).sum())
        p = np.where(np.isnan(p), np.nanmedian(p[sp == "train"]), p)
        X = np.asarray(TOK[np.sort(sel)][:, toks], np.float32)  # sel is ascending already
        X = X.reshape(len(sel), -1)
        tr, va = sp == "train", sp == "val"
        ncls = 3 if kind == "ord" else 2
        n_tr = [int((y[tr] == c).sum()) for c in range(ncls)]
        n_va = [int((y[va] == c).sum()) for c in range(ncls)]
        log(f"[{name}] tokens {len(toks)} dims {X.shape[1]} n_train {n_tr} n_val {n_va} prob_missing {nan_p}", flog)
        Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
        lp_tr, lp_va = logit(p[tr]), logit(p[va])
        best, cvs = cv_select(kind, Xtr, ytr)
        S_e, pr_e = fit_eval(kind, Xtr, ytr, Xva, best)
        best_c, cvs_c = cv_select(kind, Xtr, ytr, extra=lp_tr)
        S_c, pr_c = fit_eval(kind, Xtr, ytr, Xva, best_c, lp_tr, lp_va)
        lrp = fit_lr(kind, 1.0).fit(lp_tr[:, None], ytr)
        S_p, pr_p = scores_of(kind, lrp, lp_va[:, None]), lrp.predict(lp_va[:, None])
        maj = int(np.bincount(ytr).argmax())
        pr_m = np.full(len(yva), maj)
        prior = ({"auroc": .5, "bal_acc": .5} if kind == "bin" else
                 {"auroc": .5, "acc": float(np.mean(yva == maj)), "within1": float(np.mean(np.abs(yva - maj) <= 1)),
                  "auroc_modplus": .5})
        models = {"emb": (S_e, pr_e), "prob": (S_p, pr_p), "emb+prob": (S_c, pr_c)}
        point = {m: metrics(kind, yva, S, pr) for m, (S, pr) in models.items()}
        point["prior"] = prior
        ci, dci, _ = boot(kind, yva, models)
        d_pt = point["emb"]["auroc"] - point["prob"]["auroc"]
        lo = ci["emb"]["auroc"][0]
        if min(n_va) < 20:
            verdict = "樣本不足"
        elif lo > .5 and dci[0] > 0:
            verdict = "有資訊"
        elif lo > .5 or point["emb"]["auroc"] > .55:
            verdict = "弱"
        else:
            verdict = "無"
        r = dict(attr=name, zh=zh, kind=kind, units=[g + ("" if us is None else ":" + "+".join(sorted(us)))
                                                    for g, us in units],
                 n_tokens=len(toks), n_train=n_tr, n_val=n_va, prob_missing=nan_p,
                 cv={"emb": {"k": best[0], "C": best[1], "cv_auroc": cvs},
                     "emb+prob": {"k": best_c[0], "C": best_c[1], "cv_auroc": cvs_c}},
                 val=point, ci=ci, diff_emb_minus_prob={"point": d_pt, "ci": dci}, verdict=verdict)
        results.append(r)
        log(json.dumps(r, ensure_ascii=False), flog)
        json.dump(results, open(out / "results.json", "w"), ensure_ascii=False, indent=1)
    log(f"done {time.time() - t0:.0f}s", flog)
    write_md(results, out / "RESULTS.md")


def f3(x):
    return f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else f"-{-x:.3f}".replace("0.", ".", 1)


def ci3(v, c):
    return f"{f3(v)} [{f3(c[0])}, {f3(c[1])}]"


def write_md(results, path):
    L = ["# probe_attr/abdomen：OWL 單元 embedding 的腹部屬性 probe（val，2,000 次 case bootstrap 95% CI）", "",
         "標籤：labels_disease14_all.jsonl 的 detail 欄位（train／val 都有；evaluate.py 21 屬性表的同一個來源）。"
         "只含彙總數字，沒有病例 id 和報告文字。test 沒有讀取。", "",
         "| 屬性 | n train | n val | embedding | 疾病機率 | embedding＋機率 | 先驗 | emb − 機率 | 判定 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        v, c = r["val"], r["ci"]
        if r["kind"] == "bin":
            cell = lambda m: f"AUROC {ci3(v[m]['auroc'], c[m]['auroc'])}；BA {ci3(v[m]['bal_acc'], c[m]['bal_acc'])}"
            pri = "AUROC .500；BA .500"
        else:
            cell = lambda m: (f"macro AUROC {ci3(v[m]['auroc'], c[m]['auroc'])}；acc {ci3(v[m]['acc'], c[m]['acc'])}；"
                              f"差一級內 {ci3(v[m]['within1'], c[m]['within1'])}；中量以上 AUROC "
                              f"{ci3(v[m]['auroc_modplus'], c[m]['auroc_modplus'])}")
            pri = f"acc {f3(v['prior']['acc'])}；差一級內 {f3(v['prior']['within1'])}"
        d = r["diff_emb_minus_prob"]
        L.append(f"| {r['zh']} | {'/'.join(map(str, r['n_train']))} | {'/'.join(map(str, r['n_val']))} | {cell('emb')} | "
                 f"{cell('prob')} | {cell('emb+prob')} | {pri} | {ci3(d['point'], d['ci'])} | {r['verdict']} |")
    L += ["", "n 的順序：二元＝無/有（腸阻塞類型＝SBO/LBO）；腹水量＝少量（含微量）/中量/大量。",
          "判定規則（看 val 前寫在 probe.py）：val 較少一類 < 20 → 樣本不足；embedding AUROC CI 下界 > .5 且 "
          "emb − 機率 CI 下界 > 0 → 有資訊；embedding CI 下界 > .5（或點估計 > .55）但沒有勝過機率 → 弱；其他 → 無。"]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
