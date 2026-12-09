#!/usr/bin/env python
"""train/val loss 曲線：vitb_100k 與先導 pilot_vitb_20k 疊圖。用法：python scripts/plot_loss_vitb_100k.py LOG_100K LOG_PILOT OUT.png"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(p):
    tr, va = [], []
    for l in open(p):
        try: d = json.loads(l)
        except Exception: continue
        if d.get("event") == "val": va.append((d["step"], d["val_loss"]))
        elif "loss" in d and "step" in d and "event" not in d: tr.append((d["step"], d["loss"]))
    return np.array(tr), np.array(va)

def smooth(y, k=25):
    if len(y) < k: return y
    c = np.convolve(y, np.ones(k) / k, mode="valid"); return np.concatenate([y[:k - 1] * np.nan, c])

main, pil = read(sys.argv[1]), read(sys.argv[2])
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, logy in zip(axs, (False, True)):
    for (tr, va), nm, c in ((pil, "pilot 20k", "tab:orange"), (main, "vitb_100k", "tab:blue")):
        ax.plot(tr[:, 0], smooth(tr[:, 1]), c=c, alpha=.5, lw=1, label=f"{nm} train (moving avg)")
        ax.plot(va[:, 0], va[:, 1], c=c, marker="o", ms=3, lw=1.5, label=f"{nm} val")
    ax.set_xlabel("step"); ax.set_ylabel("MAE loss (masked-patch MSE)"); ax.grid(alpha=.3)
    if logy: ax.set_yscale("log"); ax.set_ylim(0.007, 0.05); ax.set_title("log scale")
    else: ax.set_ylim(0, 0.05); ax.set_title(f"vitb_100k up to step {int(main[0][-1,0])}; val every 2000 steps")
axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(sys.argv[3], dpi=110)
print("last val", main[1][-1])
