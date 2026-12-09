#!/usr/bin/env python
"""CT-RATE 18 疾病多標籤線性探針：預訓練 vs 隨機初始化 x 訓練樣本數 x 種子。只用 train 擬合、val 評估。

  python scripts/eval_ctrate_probe.py --feat-dir <dir> --pretrained NAME --random rand0 rand1 rand2 [--sizes 1000 5000 0] [--n-jobs 16]
sizes 中 0 = 全量。種子 s：預訓練用 s 以 patient 為單位抽訓練子集；隨機初始化用「第 s 個隨機編碼器 + 同一子集種子」配對。
全量時子集固定：預訓練只跑一次（sd=0 是確定性，不是 3 個獨立樣本）；隨機初始化仍用 3 個不同編碼器。
輸出 <feat-dir>/probe_<NAME>.csv（逐疾病逐設定 AUC）。主特徵 L12 mean+max（1,536 維）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.eval.ctrate_data import DISEASES  # noqa: E402
from fm.eval.ml_probe import fit_multilabel, per_disease_auc, predict_multilabel  # noqa: E402
from fm.eval.probe import sample_subset  # noqa: E402


def load(feat_dir, name, uids):
    z = np.load(os.path.join(feat_dir, f"feat_{name}.npz"), allow_pickle=True)
    assert list(z["uid"]) == list(uids), "uid 順序與 table 不一致"
    return z["feats"][:, 2, :, :].reshape(len(uids), -1)   # L12 mean+max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--random", nargs="+", required=True)
    ap.add_argument("--sizes", nargs="+", type=int, default=[1000, 5000, 0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--cv-max", type=int, default=4000)
    a = ap.parse_args()
    t = pd.read_csv(os.path.join(a.feat_dir, "ctrate_table.csv"), dtype={"patient_id": str})
    assert set(t.split) <= {"train", "val"}
    tr, va = (t.split == "train").values, (t.split == "val").values
    Y, pid = t[DISEASES].values.astype(float), t.patient_id.values
    encs = [("pretrained", a.pretrained)] + [("random", r) for r in a.random]
    X = {n: load(a.feat_dir, n, t.uid.values) for _, n in encs}
    rows = []
    for size in a.sizes:
        for s in range(a.seeds):
            idx_tr = np.nonzero(tr)[0]
            sub = idx_tr[sample_subset(pid[idx_tr], size if size > 0 else len(idx_tr), seed=s)]
            for kind, name in encs:
                if kind == "random" and name != a.random[s % len(a.random)]:
                    continue
                if kind == "pretrained" and size == 0 and s > 0:
                    continue   # 全量：子集固定，確定性，只跑一次
                t0 = time.time()
                m = fit_multilabel(X[name][sub], Y[sub], seed=s, cv_max=a.cv_max, n_jobs=a.n_jobs)
                auc = per_disease_auc(Y[va], predict_multilabel(m, X[name][va]))
                for k, d in enumerate(DISEASES):
                    rows.append(dict(size=int(len(sub)), seed=s, kind=kind, enc=name, disease=d, auc=auc[k], C=m["Cs"][k],
                                     n_pos_train=int(np.nansum(Y[sub, k])), n_val_pos=int(np.nansum(Y[va, k]))))
                print(json.dumps(dict(size=int(len(sub)), seed=s, kind=kind, enc=name, mean_auc=round(float(np.nanmean(auc)), 4),
                                      sec=round(time.time() - t0))), flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(a.feat_dir, f"probe_{a.pretrained}.csv"), index=False)
    print(pd.DataFrame(rows).groupby(["size", "kind"]).auc.mean().to_string())


if __name__ == "__main__":
    main()
