#!/usr/bin/env python
"""彙整下游驗證結果為 markdown（貼進 docs/downstream_eval.md）。
  python scripts/eval_report.py --name pilot_vitb_20k [--root /mnt/shared/p01/Tony/foundation_model/_runs]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--root", default="/mnt/shared/p01/Tony/foundation_model/_runs")
a = ap.parse_args()
out = []
pc = os.path.join(a.root, "eval_inspect_pe", f"probe_{a.name}.csv")
if os.path.exists(pc):
    d = pd.read_csv(pc)
    m = d[d.sel == "L12"]
    out.append(f"### INSPECT pe_positive 線性探針（編碼器 {a.name}；val AUC；L12 mean+max）\n")
    out.append("| 訓練樣本數 | 陽性數 | 預訓練 AUC（mean±sd，n 種子） | 隨機初始化 AUC | 差 | 預訓練逐種子 |")
    out.append("|---|---|---|---|---|---|")
    for size, g in m.groupby("size"):
        p, r = g[g.kind == "pretrained"], g[g.kind == "random"]
        out.append(f"| {size} | {int(g.n_pos.mean())} | {p.val_auc.mean():.3f}±{p.val_auc.std(ddof=0):.3f} ({len(p)}) | "
                   f"{r.val_auc.mean():.3f}±{r.val_auc.std(ddof=0):.3f} ({len(r)}) | {p.val_auc.mean() - r.val_auc.mean():+.3f} | "
                   f"{', '.join(f'{x:.3f}' for x in p.val_auc)} |")
    out.append(f"\nval：{int(m.n_val.iloc[0])} 例、陽性 {int(m.val_pos.iloc[0])}；單次 AUC 的 bootstrap 95% CI 寬度約 {np.mean(m.ci_hi - m.ci_lo):.3f}。\n")
    abl = d[d["size"] == d["size"].max()]
    if abl.sel.nunique() > 1:
        out.append("層／特徵消融（全量訓練，mean±sd）：\n")
        out.append("| 特徵 | 預訓練 | 隨機初始化 |\n|---|---|---|")
        for s, g in abl.groupby("sel"):
            p, r = g[g.kind == "pretrained"].val_auc, g[g.kind == "random"].val_auc
            out.append(f"| {s} | {p.mean():.3f}±{p.std(ddof=0):.3f} | {r.mean():.3f}±{r.std(ddof=0):.3f} |")
rs = []
for f in glob.glob(os.path.join(a.root, "eval_amos_seg", "result_*.json")):
    r = json.load(open(f))
    if r["encoder"] in (a.name, "rand"):
        rs.append(r)
if rs:
    out.append(f"\n### AMOS22 分割探針（編碼器 {a.name}；val {rs[0]['n_val']} 例 Dice；train {rs[0]['n_train']} 例）\n")
    out.append("| 模式 | 編碼器 | 種子數 | mean Dice（mean±sd） | " + " | ".join(rs[0]["val_dice_per_organ"]) + " | 逐種子 mean Dice |")
    out.append("|---|---|---|---|" + "---|" * len(rs[0]["val_dice_per_organ"]) + "---|")
    for mode in ("frozen", "ft"):
        for enc in (a.name, "rand"):
            g = [r for r in rs if r["mode"] == mode and r["encoder"] == enc]
            if not g:
                continue
            v = np.array([r["val_dice_mean"] for r in g])
            per = " | ".join(f"{np.mean([r['val_dice_per_organ'][o] for r in g]):.3f}" for o in g[0]["val_dice_per_organ"])
            out.append(f"| {mode} | {'預訓練 ' + enc if enc != 'rand' else '隨機初始化'} | {len(g)} | {v.mean():.3f}±{v.std():.3f} | {per} | "
                       f"{', '.join(f'{x:.3f}' for x in sorted(v))} |")
print("\n".join(out))
