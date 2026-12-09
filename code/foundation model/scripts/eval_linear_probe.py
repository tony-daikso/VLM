#!/usr/bin/env python
"""讀 eval_extract_features.py 的特徵，做線性探針比較（預訓練 vs 隨機初始化 x 訓練樣本數 x 種子）。只用 train 擬合、val 評估。

  python scripts/eval_linear_probe.py --feat-dir <dir> --pretrained NAME --random rand0 rand1 rand2 [--sizes 1000 3000 0]
sizes 中 0 = 全量。種子 s：預訓練用 s 抽訓練子集；隨機初始化用「第 s 個隨機編碼器 + 同一子集種子」配對。
輸出 <feat-dir>/probe_<NAME>.json 與 probe_<NAME>.md（表格）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.eval.probe import auc_ci, fit_probe, predict, sample_subset  # noqa: E402

LAYER_NAMES = {0: "L6", 1: "L9", 2: "L12"}


def load(feat_dir, name, uids):
    z = np.load(os.path.join(feat_dir, f"feat_{name}.npz"), allow_pickle=True)
    assert list(z["uid"]) == list(uids), "uid 順序與 table 不一致"
    return z["feats"]


def select(F, sel):
    """F [N,L,2,D]；sel: 'L12' | 'L12max' | 'cat' ..."""
    if sel == "L12":
        return F[:, 2, :, :].reshape(len(F), -1)           # mean+max of final
    if sel == "L12mean":
        return F[:, 2, 0, :]
    if sel == "L9":
        return F[:, 1, :, :].reshape(len(F), -1)
    if sel == "L6":
        return F[:, 0, :, :].reshape(len(F), -1)
    if sel == "cat":
        return F.reshape(len(F), -1)
    raise ValueError(sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--random", nargs="+", required=True)
    ap.add_argument("--sizes", nargs="+", type=int, default=[1000, 3000, 0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sel", default="L12")
    ap.add_argument("--layer-ablation", action="store_true")
    a = ap.parse_args()
    t = pd.read_csv(os.path.join(a.feat_dir, "inspect_table.csv"), dtype={"patient_id": str})
    tr, va = (t.split == "train").values, (t.split == "val").values
    y, pid = t.y.values, t.patient_id.values
    rows = []
    sels = [a.sel] + (["L6", "L9", "L12mean", "cat"] if a.layer_ablation else [])
    encs = [("pretrained", a.pretrained)] + [("random", r) for r in a.random]
    F = {n: load(a.feat_dir, n, t.uid.values) for _, n in encs}
    for sel in sels:
        X = {n: select(F[n], sel) for n in F}
        for size in a.sizes:
            for s in range(a.seeds):
                idx_tr = np.nonzero(tr)[0]
                sub = idx_tr[sample_subset(pid[idx_tr], size if size > 0 else len(idx_tr), seed=s)]
                for kind, name in encs:
                    if kind == "random" and name != a.random[s % len(a.random)]:
                        continue
                    m = fit_probe(X[name][sub], y[sub], seed=s)
                    sc = predict(m, X[name][va])
                    auc, lo, hi = auc_ci(y[va], sc, seed=s)
                    rows.append(dict(sel=sel, size=int(len(sub)), n_pos=int(y[sub].sum()), seed=s, kind=kind, enc=name,
                                     C=m["C"], val_auc=auc, ci_lo=lo, ci_hi=hi, n_val=int(va.sum()), val_pos=int(y[va].sum())))
                    print(json.dumps(rows[-1]), flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(a.feat_dir, f"probe_{a.pretrained}")
    df.to_csv(out + ".csv", index=False)
    g = df.groupby(["sel", "size", "kind"]).val_auc.agg(["mean", "std", "count"]).round(4)
    try:
        open(out + ".md", "w").write(g.to_markdown() + "\n")
    except ImportError:   # 沒有 tabulate
        open(out + ".md", "w").write(g.to_string() + "\n")
    print(g.to_string())


if __name__ == "__main__":
    main()
