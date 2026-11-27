#!/usr/bin/env python3
"""fibrosis_mil supplementary (train OOF only): where does the MIL / stack gain come from?
age bands (M1, M2) and positive subgroups (each subgroup vs all 陰性). Point AUROC + age-matched; no dev."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_mil/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import auroc, matched_auc  # noqa
import fm_eval as E  # noqa

cfg = sys.argv[1]
C = E.load_frame("train", cfg)
z = np.load(f"{E.FM}/runs/{cfg}/stack_oof.npz", allow_pickle=True)
assert (z["vol"] == np.array(C.index)).all()
S = E.all_scores(C, z["P"])
L = pd.read_csv(E.O + "/fibrosis_3class/labels_fib3_v1.csv").set_index("volume").reindex(C.index)
grp_zh = {"ild": "間質性纖維化", "distort": "架構扭曲／容積減少", "pleuropar": "胸膜實質", "sequela": "sequela 泛稱", "band": "條帶／線狀",
          "fibroatel": "纖維性肺塌陷", "postinf": "感染／結核／放射後", "scar": "疤痕", "fibrosis": "fibrotic change 泛稱", "other": "其他"}
rows = []
age = C.age.values
neg = C.fib3.values == 0
def add(name, pos, key, sub=None):
    m = pos | neg
    if sub is not None:
        m = m & sub
    y = pos[m].astype(float)
    if y.sum() < 20:
        return
    r = {"切片": name, "n 陽": int(y.sum()), "n 陰": int((1 - y).sum())}
    for mk in ("MIL", "STACK", "R3"):
        r[f"{mk} AUROC"] = auroc(y, S[mk][key][m]); r[f"{mk} 年齡配對"] = matched_auc(y, S[mk][key][m], age[m])
    r["Δ堆疊−R3 年齡配對"] = r["STACK 年齡配對"] - r["R3 年齡配對"]; r["ΔMIL−R3 年齡配對"] = r["MIL 年齡配對"] - r["R3 年齡配對"]
    rows.append(r)
for lo, hi, lab in [(0, 40, "<40"), (40, 60, "40–59"), (60, 75, "60–74"), (75, 200, "≥75")]:
    b = (age >= lo) & (age < hi)
    add(f"M1 明顯 對 陰性｜{lab} 歲", C.fib3.values == 2, "ov", b)
    add(f"M2 輕微 對 陰性｜{lab} 歲", C.fib3.values == 1, "mild", b)
for g in L.pos_subgroup.dropna().unique():
    add(f"子群「{grp_zh.get(g, g)}」對 陰性（任一陽性分數）", (L.pos_subgroup.values == g) & C.fib3.isin([1, 2]).values, "any")
R = pd.DataFrame(rows)
R.to_csv(f"{E.TB}/supp_slices_oof_{cfg}.csv", index=False)
print(R.round(3).to_string())
