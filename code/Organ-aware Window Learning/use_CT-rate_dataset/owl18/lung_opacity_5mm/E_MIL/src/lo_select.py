#!/usr/bin/env python3
"""selection helper (OOF only). partial: evaluate Spark-half OOF of all configs -> print full-grid tag list (top-2 encoders x att +
best-flag combos). full: read tables/t1_oof_all.csv -> print best tag by fused ΔAUROC."""
import os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lo_common as c
import pandas as pd
mode = sys.argv[1]
if mode == "partial":
    os.makedirs(c.W + "/partial/tables", exist_ok=True)
    env = dict(os.environ, LO_SC=c.W + "/partial", LO_T=c.W + "/partial/tables")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "lo_eval.py"), "oof"], env=env, check=True)
    t = pd.read_csv(c.W + "/partial/tables/t1_oof_all.csv").sort_values("Δ融合", ascending=False)
    print(t[["設定", "MIL OOF", "融合 OOF", "Δ融合", "Δ融合 CI", "Δ毛玻璃型"]].to_string())
    tags = list(t.設定.head(4))
    att = t[t.設定.str.endswith("_att")].設定.head(2).tolist()
    for a in att:
        if a not in tags:
            tags.append(a)
    print(" ".join(tags))
else:
    t = pd.read_csv(c.T + "/t1_oof_all.csv").sort_values("Δ融合", ascending=False)
    print(t[["設定", "MIL OOF", "融合 OOF", "Δ融合", "Δ融合 CI"]].to_string())
    print(t.設定.iloc[0])
