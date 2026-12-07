#!/usr/bin/env python3
"""影像骨質疏鬆 5 mm: 以 oof5/s5feat 池化特徵 (osteopenia head 的 blocks: o_lumbar_spine + b_lum) 與 oof5/folds.csv 同一組 5 折評估.
Head = standardise + balanced LR C=0.01 (二元); 迴歸 = 同樣標準化 + Ridge. train = 5 折 OOF, val = 全 train refit. 95% CI 分層 bootstrap 2000 次.
只寫 osteoporosis_5mm/eval/, 只含 train/val."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4")
sys.path.insert(0, str(M5 / "code/m5mm"))
from s5_common import SPEC, whitelist
from s5b_heads import make_X, Head
OUT = M5 / "osteoporosis_5mm"; (OUT / "eval").mkdir(exist_ok=True)


def boot_auc(y, s, n=2000, seed=0):
    rng = np.random.RandomState(seed); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]; v = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); v.append(roc_auc_score(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


def auc_ci(y, s):
    k = ~np.isnan(y) & ~np.isnan(s); y, s = y[k], s[k]
    return roc_auc_score(y, s), *boot_auc(y, s), int(y.sum()), int(len(y))


def icc21(a, b):   # ICC(2,1) absolute agreement
    X = np.c_[a, b]; n, k = X.shape; gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def main():
    fd = M5 / "oof5/s5feat"
    parts = [p for p in sorted(fd.glob("part_*of*.npz")) if ".tmp" not in p.name]
    ids, Fs, Ps = [], [], []
    for p in parts:
        z = np.load(p); ids += list(z["ids"]); Fs.append(z["X"]); Ps.append(z["present"])
    F = np.concatenate(Fs); present = np.concatenate(Ps); ids = np.array(ids); lay = json.load(open(fd / "blocks.json"))["blocks"]
    _, sp = whitelist(M5); split = np.array([sp[i] for i in ids]); assert set(split) <= {"train", "val"}
    fo = pd.read_csv(M5 / "oof5/folds.csv").set_index("study_id")["fold"].reindex(ids).values.astype(int)
    lab = pd.read_csv(OUT / "labels_5mm_trval.csv").set_index("study_id").reindex(ids)
    assert (lab.split.values == split).all()
    X, _, M = make_X("osteopenia", SPEC["osteopenia"], F, lay, present, lambda f: None, ids, False)
    rows, sc = [], pd.DataFrame({"study_id": ids, "split": split})
    vm = np.where(split == "val")[0]
    for name, col in (("hu_le110", "y110"), ("hu_le160", "y160")):
        y = lab[col].values.astype(float); trl = (split == "train") & ~np.isnan(y)
        oof = np.full(len(ids), np.nan)
        for k in range(5):
            fit = trl & (fo != k); ev = (split == "train") & (fo == k)
            oof[ev] = Head(0.01, "balanced").fit(X, M, y, np.where(fit)[0]).score(X, M, np.where(ev)[0])
        s = oof.copy(); s[vm] = Head(0.01, "balanced").fit(X, M, y, np.where(trl)[0]).score(X, M, vm); sc[name] = s
        for nm, mk in (("train_OOF", split == "train"), ("val", split == "val")):
            a, lo, hi, npos, n = auc_ci(np.where(mk, y, np.nan), s)
            rows.append(dict(target=name, split=nm, n=n, pos=npos, auroc=a, ci_lo=lo, ci_hi=hi))
        print(name, rows[-2:], flush=True)
    # regression
    y = lab["hu"].values.astype(float); trl = (split == "train") & ~np.isnan(y)
    class R(Head):
        def fit(self, X, M, y, rows):
            self._stats(X, M, rows); self.mu_y = y[rows].mean()
            self.lr = Ridge(alpha=self.C).fit(self._tf(X[rows], None if M is None else M[rows]), y[rows] - self.mu_y); return self
        def score(self, X, M, rows): return self.lr.predict(self._tf(X[rows], None if M is None else M[rows])) + self.mu_y
    reg = []
    for alpha in (1000.0, 3000.0, 10000.0, 30000.0):
        oof = np.full(len(ids), np.nan)
        for k in range(5):
            fit = trl & (fo != k); ev = (split == "train") & (fo == k)
            oof[ev] = R(alpha, None).fit(X, M, y, np.where(fit)[0]).score(X, M, np.where(ev)[0])
        k_ = (split == "train") & ~np.isnan(y)
        reg.append((alpha, np.abs(oof[k_] - y[k_]).mean(), oof))
    alpha, _, oof = min(reg, key=lambda r: r[1])      # alpha chosen by TRAIN OOF MAE only
    print("alpha(train-OOF MAE):", {r[0]: round(r[1], 2) for r in reg}, "->", alpha)
    s = oof.copy(); s[vm] = R(alpha, None).fit(X, M, y, np.where(trl)[0]).score(X, M, vm); sc["hu_pred"] = s
    rng = np.random.RandomState(0)
    for nm, mk in (("train_OOF", split == "train"), ("val", split == "val")):
        k = mk & ~np.isnan(y); yt, yp = y[k], s[k]
        def stat(i): return np.abs(yp[i] - yt[i]).mean(), pearsonr(yt[i], yp[i])[0], icc21(yt[i], yp[i])
        base = stat(np.arange(len(yt))); bs = np.array([stat(rng.randint(0, len(yt), len(yt))) for _ in range(2000)])
        ci = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append(dict(target="hu_regression", split=nm, n=int(k.sum()), alpha=alpha, mae=base[0], mae_lo=ci[0, 0], mae_hi=ci[1, 0],
                         pearson=base[1], r_lo=ci[0, 1], r_hi=ci[1, 1], icc=base[2], icc_lo=ci[0, 2], icc_hi=ci[1, 2],
                         mae_predict_mean=np.abs(yt - y[(split == 'train') & ~np.isnan(y)].mean()).mean()))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "eval/eval_5mm.csv", index=False, float_format="%.4f")
    sc.to_csv(OUT / "eval/scores_5mm_trval.csv", index=False, float_format="%.5f")
    # combined 骨質減少 head on the same labelled cases (reference; different definition)
    comb = pd.read_csv(M5 / "oof5/scores_trval.csv").set_index("study_id").reindex(ids)["osteopenia"].values
    cr = []
    for t, col in (("hu_le110", "y110"), ("hu_le160", "y160")):
        yy = lab[col].values.astype(float)
        for nm, mk in (("train_OOF", split == "train"), ("val", split == "val")):
            a, lo, hi, npos, n = auc_ci(np.where(mk, yy, np.nan), comb); cr.append(dict(target=t, split=nm, combined_osteopenia_head_auroc=a, lo=lo, hi=hi))
    pd.DataFrame(cr).to_csv(OUT / "eval/combined_head_on_hu_labels.csv", index=False, float_format="%.4f"); print(pd.DataFrame(cr))
    # phase analysis (descriptive; no threshold change)
    meta = pd.read_csv(M5 / "m4_5mm/inputs/metadata.csv").rename(columns={"study id": "study_id"}).drop_duplicates("study_id").set_index("study_id").reindex(ids)
    d = pd.DataFrame({"split": split, "hu": y, "y110": lab.y110.values, "y160": lab.y160.values, "phase": meta.phase.fillna("unknown").values,
                      "contrast": meta.contrast.astype(str).values, "kvp": meta.kvp.values, "level": lab.status5.values}, index=ids)
    d = d[~np.isnan(d.hu)]
    g = d.groupby("phase").agg(n=("hu", "size"), hu_mean=("hu", "mean"), hu_sd=("hu", "std"), hu_median=("hu", "median"),
                               y110_rate=("y110", "mean"), y160_rate=("y160", "mean"))
    g["diff_vs_all_mean"] = g.hu_mean - d.hu.mean()
    g.to_csv(OUT / "eval/phase_analysis.csv", float_format="%.3f"); print(g)
    g2 = d.groupby("contrast").agg(n=("hu", "size"), hu_mean=("hu", "mean"), y110_rate=("y110", "mean"), y160_rate=("y160", "mean")); g2.to_csv(OUT / "eval/contrast_analysis.csv", float_format="%.3f"); print(g2)
    g3 = d.groupby("kvp").agg(n=("hu", "size"), hu_mean=("hu", "mean")); g3.to_csv(OUT / "eval/kvp_analysis.csv", float_format="%.3f"); print(g3)
    # phase-wise AUROC of the 110/160 heads
    pr = []
    for t, col in (("hu_le110", "y110"), ("hu_le160", "y160")):
        dd = pd.DataFrame({"y": lab[col].values, "s": sc[t].values, "phase": meta.phase.fillna("unknown").values, "split": split}).dropna()
        for ph, q in dd.groupby("phase"):
            if q.y.nunique() == 2 and q.y.sum() >= 20 and len(q) >= 200: pr.append(dict(target=t, phase=ph, n=len(q), pos=int(q.y.sum()), auroc_trval_oof_val=roc_auc_score(q.y, q.s)))
    pd.DataFrame(pr).to_csv(OUT / "eval/phase_auroc.csv", index=False, float_format="%.4f"); print(pd.DataFrame(pr))


main()
