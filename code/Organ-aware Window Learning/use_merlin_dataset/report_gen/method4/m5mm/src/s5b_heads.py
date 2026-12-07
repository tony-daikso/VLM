#!/usr/bin/env python3
"""S5b (CPU): T1 unified head.  Per disease: LR on pooled block features (+ optional S3 measurements), 5-fold OOF on TRAIN,
refit on full TRAIN -> VAL scores.  Val labels are used only for the AUROC report, never for fitting/choosing.
Writes (default <root>/oof5):
  folds.csv                 study_id, split, fold (train: 0..K-1 random by study id, seed; val: -1)
  labels14_trval.csv        study_id, split, <14 diseases> = definition A binary (yes/probably_yes=1; no/probably_no/not_mentioned=0; unclear=NaN)
  scores_trval.csv          study_id, split, <14> = decision_function logit (train = OOF, val = full-train model)
  check.csv                 AUROC train-OOF / val, n, pos
  sources.json              what each disease head is (blocks, measures, C, n_dims)
  s5_scores/<d>.csv         per-disease resumable cache
switches: --C, --c-grid (C chosen by TRAIN OOF AUROC only), --class-weight, --no-measure, --spec JSON, --diseases, --n-folds, --seed
"""
import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s5_common import D, D14, M5, OWL_NEG, OWL_POS, SPEC, whitelist  # noqa: E402


def load_labels(path, keep):
    rows = {}
    for line in open(path):
        sp = line[line.index('"split": "') + 10:].split('"', 1)[0] if '"split": "' in line else None
        if sp not in ("train", "val"):
            continue                                              # other splits skipped before json parsing
        r = json.loads(line)
        if r["study_id"] not in keep:
            continue
        ans = r["answer"] if isinstance(r["answer"], dict) else json.loads(r["answer"])
        rows[r["study_id"]] = {d: (1.0 if (ans.get(d) or {}).get("category") in OWL_POS else
                                   0.0 if (ans.get(d) or {}).get("category", "not_mentioned") in OWL_NEG else np.nan) for d in D14}
    return pd.DataFrame.from_dict(rows, orient="index")


def make_X(d, spec, F, lay, present, meas_df, ids, use_measure):
    cols, pres, names = [], [], []
    for b in spec["blocks"]:
        s0, n = lay[b]["start"], lay[b]["n"]
        x = F[:, s0:s0 + n].astype(np.float32); pb = present[:, s0:s0 + n]
        x[~pb] = np.nan                                           # absent slot -> NaN -> mean-imputed (0 after scaling)
        cols.append(x.reshape(len(ids), -1)); pres.append(pb.any(1)); names.append(b)
    X = np.concatenate(cols, 1)
    blockpres = np.stack(pres, 1)
    segs = [(0, X.shape[1], "emb")]
    M = None
    if use_measure and spec.get("measure"):
        ms = []
        for fn, c in spec["measure"]:
            df = meas_df(fn)
            sel = [x for x in df.columns if x != "study_id" and (re.search(c, x) if isinstance(c, str) else x in c)]
            ms.append(df.reindex(ids)[sel].apply(pd.to_numeric, errors="coerce"))
        M = pd.concat(ms, axis=1)
        for a_, b_ in spec.get("diff", []):
            if a_ in M and b_ in M:
                M[f"{a_}-{b_}"] = M[a_] - M[b_]
        M = M.loc[:, ~M.columns.duplicated()].replace([np.inf, -np.inf], np.nan)
    if M is not None:
        meas_cols = list(M.columns); M = M.values.astype(np.float32)
        if M.shape[1] == 0:
            M = None
    return X, blockpres, M


class Head:
    """standardise (stats on fit rows; absent slots NaN -> 0; missing measurements -> median + indicator) + L2 logistic regression."""
    def __init__(self, C, cw):
        self.C, self.cw = C, cw

    def _stats(self, X, M, rows):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.mu = np.nan_to_num(np.nanmean(X[rows], 0)); self.sd = np.nan_to_num(np.nanstd(X[rows], 0), nan=1.0) + 1e-6
            if M is not None:
                self.mm = np.nan_to_num(np.nanmedian(M[rows], 0)); self.msd = np.nan_to_num(np.nanstd(M[rows], 0), nan=1.0) + 1e-6

    def _tf(self, X, M):
        Z = np.nan_to_num(np.clip((X - self.mu) / self.sd, -8, 8), nan=0.0).astype(np.float32)
        if M is not None:
            miss = np.isnan(M)
            Mz = np.clip((np.where(miss, self.mm, M) - self.mm) / self.msd, -8, 8)
            Z = np.concatenate([Z, Mz.astype(np.float32), miss.any(1, keepdims=True).astype(np.float32)], 1)
        return Z

    def fit(self, X, M, y, rows):
        self._stats(X, M, rows)
        self.lr = LogisticRegression(C=self.C, max_iter=300, class_weight=self.cw, tol=1e-3).fit(
            self._tf(X[rows], None if M is None else M[rows]), y[rows].astype(int))
        return self

    def score(self, X, M, rows):
        return self.lr.decision_function(self._tf(X[rows], None if M is None else M[rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(M5)); ap.add_argument("--feat-dir", default=None, help="s5a output dir (default <root>/oof5/s5feat)")
    ap.add_argument("--out", default=None); ap.add_argument("--labels", default=str(M5 / "token_route/data_Z/labels_d14_trval.jsonl"))
    ap.add_argument("--n-folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--C", type=float, default=0.01); ap.add_argument("--c-grid", default=None, help="e.g. 0.003,0.01,0.03: pick C by train-OOF AUROC (val never used)")
    ap.add_argument("--class-weight", default="balanced", choices=["balanced", "none"])
    ap.add_argument("--no-measure", action="store_true"); ap.add_argument("--spec", default=None)
    ap.add_argument("--diseases", default=",".join(D14)); ap.add_argument("--min-pos", type=int, default=5)
    a = ap.parse_args()
    root = Path(a.root); out = Path(a.out or root / "oof5"); (out / "s5_scores").mkdir(parents=True, exist_ok=True)
    fd = Path(a.feat_dir or out / "s5feat")
    spec_all = json.load(open(a.spec)) if a.spec else SPEC
    parts = sorted(fd.glob("part_*of*.npz")); parts = [p for p in parts if ".tmp" not in p.name]
    assert parts, f"no s5a parts in {fd}"
    ids, Fs, Ps = [], [], []
    for p in parts:
        z = np.load(p); ids += list(z["ids"]); Fs.append(z["X"]); Ps.append(z["present"])
    F = np.concatenate(Fs); present = np.concatenate(Ps); del Fs
    ids = np.array(ids); lay = json.load(open(fd / "blocks.json"))["blocks"]
    _, sp = whitelist(root)
    split = np.array([sp[i] for i in ids]); assert set(split) <= {"train", "val"}
    lab = load_labels(a.labels, set(ids)).reindex(ids)
    print(f"cases {len(ids)} train {int((split == 'train').sum())} val {int((split == 'val').sum())}; labels found {int(lab.notna().any(axis=1).sum())}", flush=True)
    # folds (fixed once; reused if exists and ids agree)
    ff = out / "folds.csv"
    rng = np.random.RandomState(a.seed); fold = np.full(len(ids), -1)
    tr = np.where(split == "train")[0]; fold[tr] = rng.permutation(len(tr)) % a.n_folds
    if ff.exists():
        old = pd.read_csv(ff).set_index("study_id")["fold"]
        assert set(ids) <= set(old.index), "folds.csv exists but does not cover these ids (use a separate --out)"
        fold = old.reindex(ids).values.astype(int)
    else:
        pd.DataFrame({"study_id": ids, "split": split, "fold": fold}).to_csv(ff, index=False)
    lab.assign(split=split).rename_axis("study_id").reset_index().to_csv(out / "labels14_trval.csv", index=False)
    _mc = {}
    def meas_df(fn):
        if fn not in _mc:
            _mc[fn] = pd.read_csv(root / "feat5" / fn).drop_duplicates("study_id").set_index("study_id")
        return _mc[fn]
    cw = None if a.class_weight == "none" else "balanced"
    grid = [float(x) for x in a.c_grid.split(",")] if a.c_grid else [a.C]
    src, rows = {}, []
    for d in a.diseases.split(","):
        cache = out / "s5_scores" / f"{d}.csv"
        spec = spec_all[d]
        X, bp, M = make_X(d, spec, F, lay, present, meas_df, ids, not a.no_measure)
        y = lab[d].values
        trl = (split == "train") & ~np.isnan(y)
        if trl.sum() == 0 or np.nansum(y[trl]) < a.min_pos:
            print(f"{d}: skipped (positives < {a.min_pos})"); continue
        t0 = time.time(); best = None
        for C in grid:
            oof = np.full(len(ids), np.nan)
            for k in range(a.n_folds):
                fit = trl & (fold != k); ev = (split == "train") & (fold == k)
                h = Head(C, cw).fit(X, M, y, np.where(fit)[0]); oof[ev] = h.score(X, M, np.where(ev)[0])
            k_ = trl & ~np.isnan(oof)
            au = roc_auc_score(y[k_], oof[k_])
            print(f"  {d} C={C}: train OOF AUROC {au:.4f}", flush=True)
            if best is None or au > best[0]:
                best = (au, C, oof)
        au, C, oof = best
        h = Head(C, cw).fit(X, M, y, np.where(trl)[0]); vm = np.where(split == "val")[0]
        s = oof.copy(); s[vm] = h.score(X, M, vm)
        pd.DataFrame({"study_id": ids, "s": s}).to_csv(cache, index=False, float_format="%.6f")
        vk = (split == "val") & ~np.isnan(y)
        vau = roc_auc_score(y[vk], s[vk]) if np.nansum(y[vk]) > 0 and (y[vk] == 0).any() else float("nan")
        src[d] = {"blocks": spec["blocks"], "measure": [] if a.no_measure else [m[0] for m in spec.get("measure", [])],
                  "n_dims": int(X.shape[1] + (0 if M is None else M.shape[1] + 1)), "C": C, "class_weight": a.class_weight,
                  "head": "T1 unified: standardise + L2 logistic regression on masked-mean block features"}
        for nm, mk in (("train", split == "train"), ("val", split == "val")):
            kk = mk & ~np.isnan(y) & ~np.isnan(s)
            rows.append(dict(disease=d, split=nm, n=int(mk.sum()), n_labeled=int(kk.sum()), pos=int(np.nansum(y[mk])),
                             auroc=float(roc_auc_score(y[kk], s[kk])) if kk.sum() and np.nansum(y[kk]) > 0 and (y[kk] == 0).any() else float("nan")))
        print(f"{d}: train OOF {au:.4f}  val {vau:.4f}  dims {src[d]['n_dims']}  {time.time() - t0:.0f}s", flush=True)
    # assemble from caches
    sc = pd.DataFrame({"study_id": ids, "split": split})
    for d in D14:
        c = out / "s5_scores" / f"{d}.csv"
        sc[d] = pd.read_csv(c).set_index("study_id").reindex(ids)["s"].values if c.exists() else np.nan
    sc.to_csv(out / "scores_trval.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(out / "check.csv", index=False)
    old = json.load(open(out / "sources.json")) if (out / "sources.json").exists() else {}
    old.update(src); json.dump(old, open(out / "sources.json", "w"), indent=1, ensure_ascii=False)
    print("done", sc.shape)


if __name__ == "__main__":
    main()
