#!/usr/bin/env python
"""彙整 CT-RATE 多標籤探針結果為 markdown。 python scripts/eval_ctrate_report.py --name pilot_vitb_20k [--feat-dir ...]"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.eval.ctrate_data import DISEASES, DISEASES_ZH  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--feat-dir", default="/mnt/shared/p01/Tony/foundation_model/_runs/eval_ctrate")
a = ap.parse_args()
d = pd.read_csv(os.path.join(a.feat_dir, f"probe_{a.name}.csv"))
mean = d.groupby(["size", "kind", "seed"]).auc.mean().reset_index()   # 每個設定的 18 疾病 mean AUC
out = [f"### CT-RATE 18 疾病多標籤線性探針（編碼器 {a.name}；val AUC；L12 mean+max）\n",
       "| 訓練樣本數 | 預訓練 mean AUC（mean±sd，n 種子） | 隨機初始化 mean AUC | 差 | 預訓練逐種子 | 隨機逐種子 |", "|---|---|---|---|---|---|"]
for size, g in mean.groupby("size"):
    p, r = g[g.kind == "pretrained"].auc, g[g.kind == "random"].auc
    out.append(f"| {size} | {p.mean():.3f}±{p.std(ddof=0):.3f} ({len(p)}) | {r.mean():.3f}±{r.std(ddof=0):.3f} ({len(r)}) | "
               f"{p.mean() - r.mean():+.3f} | {', '.join(f'{x:.3f}' for x in p)} | {', '.join(f'{x:.3f}' for x in r)} |")
for size in sorted(d["size"].unique()):
    g = d[d["size"] == size]
    out.append(f"\n逐疾病 val AUC（訓練樣本數 {size}；種子平均）：\n")
    out.append("| 疾病 | 預訓練 | 隨機初始化 | 差 | 訓練陽性 | val 陽性 |\n|---|---|---|---|---|---|")
    for k in DISEASES:
        e = g[g.disease == k]
        p, r = e[e.kind == "pretrained"].auc.mean(), e[e.kind == "random"].auc.mean()
        out.append(f"| {DISEASES_ZH[k]} | {p:.3f} | {r:.3f} | {p - r:+.3f} | {int(e.n_pos_train.mean())} | {int(e.n_val_pos.iloc[0])} |")
print("\n".join(out))
