"""E_R4 彙整表：t2（train OOF）＋t3（dev 一次）→ tables/t5_summary_<標籤>.csv（每指標一列區塊，簡短格式）。"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import er4_common as R
R.install_guard()

SHORT = {"arm C（D3_main，B8＋17 類＋年齡性別 softmax）": "arm C", "D3_fusion final（e1_int_a_ALL）": "D3_fusion final",
         "base(RADAR) radar_shared_mlp（二元）": "base(RADAR) shared_mlp"}
KEEP = list(SHORT) + ["R2|cum", "Re|cum", "R4|cum", "R4|soft", "R4x|cum", "R4x|soft", "O4|cum", "F4|cum", "F4|soft",
                      "C_only|cum", "C_only|soft", "C+R4|cum", "C+R4|soft", "C+R4x|cum", "C+F4|cum", "C+F4|soft",
                      "Fu_only|cum", "Fu_only|soft", "Fu+R4|cum", "Fu+R4|soft", "Fu+R4x|soft", "Fu+F4|cum", "Fu+F4|soft"]
f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1) if pd.notna(x) else "–"
T = pd.concat([pd.read_csv(R.T + "/t2_oof_metrics_ci.csv"), pd.read_csv(R.T + "/t3_dev_metrics_ci.csv")])
T["cell"] = T.AUROC.map(f3) + " [" + T.CI_lo.map(f3) + "," + T.CI_hi.map(f3) + "]"
T["dC"] = T["ΔvsarmC"].map(lambda x: f"{x:+.4f}" if pd.notna(x) else "") + " " + T["ΔvsarmC_CI"].fillna("").map(lambda s: f"[{s}]" if s else "")
T["dF"] = T["Δvsfusion"].map(lambda x: f"{x:+.4f}" if pd.notna(x) else "") + " " + T["Δvsfusion_CI"].fillna("").map(lambda s: f"[{s}]" if s else "")
for lab, tag in (("標準 y3（G_full）", "std"), ("G_noCOVID", "noCOVID")):
    out = []
    for m in ("M1", "M1m", "M5", "M2", "M4", "M3"):
        S = T[(T.標籤 == lab) & (T.指標 == m)]
        for n in KEEP:
            r = {"指標": m, "模型": SHORT.get(n, n)}
            for split, s in (("OOF", "train OOF"), ("dev", "dev（只評一次）")):
                x = S[(S.模型 == n) & (S.資料 == s)]
                if len(x):
                    r[f"{split} AUROC [CI]"] = x.cell.iloc[0]; r[f"{split} Δ vs arm C"] = x.dC.iloc[0]; r[f"{split} Δ vs fusion"] = x.dF.iloc[0]
            out.append(r)
    pd.DataFrame(out).to_csv(R.T + f"/t5_summary_{tag}.csv", index=False)
print("ok")
