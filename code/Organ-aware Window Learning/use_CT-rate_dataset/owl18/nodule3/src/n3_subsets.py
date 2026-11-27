#!/usr/bin/env python3
"""肺結節三類 — subset AUROCs requested 11-16 (OOF + dev, patient bootstrap 95% CI) for every existing model:
  確定 vs 陰性 (score P_B and P_A) | 確定 vs absent | 確定 vs unmentioned (P_B and P_A) | 可能 vs 陰性 (P_A)
Models: stack sets (n3_stack.py; cumulative heads A/B), embedding probes lin_mr_cum / lin_r_cum, and the old binary
references (stack_radar5_owl3, opt6 final v6) whose single lung-nodule score is used as both P_A and P_B.
test_locked never loaded."""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import n3_common as C3
from n3_common import B, O3, auroc, fm

NB = 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="F2,F3,R2,O2,R4,O4,F4,Re,Oe,Me")
    ap.add_argument("--emb", default="lin_mr_cum,lin_r_cum")
    ap.add_argument("--extra-stack", default="", help="more stack sets (e.g. NR,NO,NRO when available)")
    ap.add_argument("--out", default=os.path.join(O3, "report", "subset_auroc.md"))
    a = ap.parse_args()
    D = C3.load_rows()
    st = pd.read_csv(C3.LAB).set_index("volume").loc[D.vol, "status"].values
    models = {}
    for s in [x for x in (a.sets + "," + a.extra_stack).split(",") if x]:
        models[f"堆疊 {s}"] = (os.path.join(O3, "stack", s), "A", "B")
    for e in a.emb.split(","):
        models[f"特徵層 {e}"] = (os.path.join(O3, "emb", "runs", e), "A", "B")
    models["舊二元 stack_radar5_owl3"] = (os.path.join(B, "owl_probe", "full", "runs", "stack_radar5_owl3"), "lung_nodule", "lung_nodule")
    models["舊二元最佳 opt6 final v6"] = (os.path.join(B, "opt6", "final", "v6"), "lung_nodule", "lung_nodule")
    cpu = torch.device("cpu")
    parts = {"OOF": (D.tr, C3.RM.boot_weights(D.pid[D.tr], NB, 0, cpu)), "dev": (D.dv, C3.RM.boot_weights(D.pid[D.dv], NB, 1, cpu))}
    T = [("確定 vs 陰性｜P_B", lambda c, s: (c == 2) | (c == 0), "B"),
         ("確定 vs 陰性｜P_A", lambda c, s: (c == 2) | (c == 0), "A"),
         ("確定 vs absent｜P_B", lambda c, s: (c == 2) | (s == "absent"), "B"),
         ("確定 vs absent｜P_A", lambda c, s: (c == 2) | (s == "absent"), "A"),
         ("確定 vs unmentioned｜P_B", lambda c, s: (c == 2) | (s == "unmentioned"), "B"),
         ("確定 vs unmentioned｜P_A", lambda c, s: (c == 2) | (s == "unmentioned"), "A"),
         ("可能 vs 陰性｜P_A", lambda c, s: (c == 1) | (c == 0), "A")]
    rows = []
    for mn, (path, ca, cb) in models.items():
        if not os.path.exists(os.path.join(path, "oof_scores.csv")):
            print("missing", mn); continue
        for pn, (idx, Wb) in parts.items():
            x = C3.read_scores(path, D.vol[idx], None)
            sc = {"A": x[ca].values.astype(float), "B": x[cb].values.astype(float)}
            c, s = D.cls[idx], st[idx]
            for tn, sel, key in T:
                r = np.where(sel(c, s) & ~np.isnan(c))[0]
                y = (c[r] == 2).astype(float) if tn.startswith("確定") else (c[r] == 1).astype(float)
                pt = auroc(y, sc[key][r])
                b = C3.RM.wauc_boot(y, sc[key][r], Wb[:, torch.from_numpy(r)])
                lo, hi = np.nanpercentile(b, [2.5, 97.5])
                rows.append({"model": mn, "part": pn, "task": tn, "auroc": pt, "lo": lo, "hi": hi,
                             "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum())})
        print(mn, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(a.out.replace(".md", ".csv"), index=False)
    L = ["# 肺結節子集 AUROC（病人層級 bootstrap 1000 次 95% CI）\n",
         "P_B＝頭 B（確定 vs 其他）分數；P_A＝頭 A（任何 vs 陰性）分數；舊二元模型只有一個肺結節分數，P_A＝P_B＝該分數。"
         "陰性＝absent＋unmentioned；uncertain 排除。dev 每個模型只評這一次。test_locked 未讀。\n"]
    ns = R.drop_duplicates(["part", "task"]).set_index(["part", "task"])
    L.append("例數（陽性／陰性）：" + "；".join(f"{p} {t}：{ns.loc[(p, t), 'n_pos']}／{ns.loc[(p, t), 'n_neg']}"
                                       for p in ("OOF", "dev") for t in [x[0] for x in T] if t.endswith("P_B") or t.startswith("可能")) + "\n")
    for pn in ("OOF", "dev"):
        L += [f"\n## {pn}\n", "| 模型 | " + " | ".join(x[0] for x in T) + " |", "|---" * (len(T) + 1) + "|"]
        for mn in models:
            d = R[(R.model == mn) & (R.part == pn)].set_index("task")
            if not len(d):
                continue
            L.append(f"| {mn} | " + " | ".join(f"{fm(d.loc[t, 'auroc'])} [{fm(d.loc[t, 'lo'])}, {fm(d.loc[t, 'hi'])}]" for t in [x[0] for x in T]) + " |")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
