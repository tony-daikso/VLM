#!/usr/bin/env python3
"""collect the anti-shortcut metrics (eval_existing definitions) of every retrained variant into
tables/anti_shortcut_summary.csv (+ .md).  L1 definition (and L3 main contrast for reference)."""
import os

import numpy as np
import pandas as pd

T3 = "/media/daikso/Tony/CT-rate/owl18/pbt3/train3"
A = T3 + "/anti_shortcut"
IDS = ["ref", "S_L0_p", "H_L0_p", "S_A_p2", "S_A_p2h", "H_A_p2", "H_A_p2h", "S_B_p", "H_B_p", "S_C_p2", "S_C_p2h", "H_C_p2", "H_C_p2h",
       "S_D_p2", "S_D_p2h", "H_D_p2", "H_D_p2h", "X_A_p", "X_B_p"]
LV = {"ref": "只改標籤（現行，不重訓）", "S": "只重訓stacker", "H": "重訓OWL head＋stacker", "X": "現行最佳＋"}
SC = {"p": "", "p2": "・P(確定)", "p2h": "・P(確定)+.5P(可能)"}
MAIN = "主：確定 vs 陰性"; OTHN = "防捷徑：確定 vs 有其他肺病的陰性"; ISO = "防捷徑：確定（單純，無其他肺病）vs 陰性"


def name(i):
    if i == "ref":
        return LV["ref"]
    lv, v, s = i.split("_")
    return f"{LV[lv]}{'・' if lv != 'X' else ''}{v}{SC[s]}" + (" stack" if lv == "X" else "")


rows = []
for i in IDS:
    td = os.path.join(A, i, "tables")
    if not os.path.exists(td + "/t5_proxy_shortcut.csv"):
        continue
    t1 = pd.read_csv(td + "/t1_contrasts.csv"); t3 = pd.read_csv(td + "/t3_spec80.csv"); t5 = pd.read_csv(td + "/t5_proxy_shortcut.csv")
    for st in ("OOF", "dev"):
        g = t1[(t1.set == st) & (t1.label == "L1")].set_index("比較")
        g3 = t1[(t1.set == st) & (t1.label == "L3")].set_index("比較")
        s3 = t3[(t3.set == st) & (t3.label == "L1") & t3["門檻來源"].str.startswith("L1")].iloc[0]
        r = {"score_id": i, "模型": name(i), "set": st,
             "確定vs陰性 AUROC": g.loc[MAIN, "AUROC"], "年齡配對": g.loc[MAIN, "年齡配對"], "kernel層內": g.loc[MAIN, "kernel層內"],
             "肺病數配對": g.loc[MAIN, "肺病數配對"], "年齡+肺病數配對": g.loc[MAIN, "年齡+肺病數配對"],
             "確定vs有他肺病陰性": g.loc[OTHN, "AUROC"], "單純確定vs陰性": g.loc[ISO, "AUROC"],
             "單純確定 n": int(g.loc[ISO, "n陽性"]),
             "spec.80 敏感度_確定": s3["敏感度_確定"], "spec.80 敏感度_單純確定": s3["敏感度_確定單純"],
             "spec.80 誤判率_有他肺病陰性": s3["誤判率_有其他肺病陰性"], "spec.80 誤判率_無他肺病陰性": s3["誤判率_無其他肺病陰性"],
             "L3 確定vs陰性": g3.loc[MAIN, "AUROC"], "L3 肺病數配對": g3.loc[MAIN, "肺病數配對"]}
        if st == "OOF":
            p = t5[t5.label == "L1"].iloc[0]
            r["proxy十分位層內"] = p["本類分數_在proxy十分位層內"]; r["肺病組合層內"] = p["本類分數_其他肺病標籤組合相同層內"]
            r["proxy(17真實標籤)"] = p["proxy_其他17類真實標籤(不看影像)"]
        rows.append(r)
R = pd.DataFrame(rows)
num = [c for c in R.columns if R[c].dtype.kind == "f"]
for st in ("OOF", "dev"):
    m = R.set == st
    ref = R[m & (R.score_id == "ref")].iloc[0]
    for c in ["確定vs陰性 AUROC", "年齡+肺病數配對", "肺病數配對", "proxy十分位層內", "spec.80 敏感度_單純確定"]:
        if c in R:
            R.loc[m, "Δ" + c] = R.loc[m, c] - ref[c]
R.to_csv(T3 + "/tables/anti_shortcut_summary.csv", index=False)


def f(x):
    return "–" if pd.isna(x) else (f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}")


cols = ["模型", "確定vs陰性 AUROC", "年齡配對", "kernel層內", "肺病數配對", "年齡+肺病數配對", "proxy十分位層內", "肺病組合層內",
        "確定vs有他肺病陰性", "單純確定vs陰性", "spec.80 敏感度_單純確定", "spec.80 敏感度_確定", "spec.80 誤判率_有他肺病陰性", "L3 確定vs陰性"]
L = []
for st in ("OOF", "dev"):
    d = R[R.set == st]
    cc = [c for c in cols if c in d and d[c].notna().any()]
    L += [f"\n## {st}（L1 定義；指標定義同 eval_existing/src/pbt3_eval.py）", "", "| " + " | ".join(cc) + " |", "|" + "---|" * len(cc)]
    for _, r in d.iterrows():
        L.append("| " + " | ".join(str(r[c]) if c == "模型" else f(r[c]) for c in cc) + " |")
open(T3 + "/tables/anti_shortcut_summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
