#!/usr/bin/env python3
"""fibrosis_greyzone_exp — compact markdown tables for report.md from tables/*.csv (no new computation)."""
import pandas as pd

GZ = "/media/daikso/Tony/CT-rate/owl18/fibrosis_greyzone_exp"


def f(x):
    if pd.isna(x):
        return "–"
    s = f"{x:.3f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def g(x):
    if pd.isna(x):
        return "–"
    return f"{x:+.3f}".replace("0.", ".", 1)


R = pd.read_csv(GZ + "/tables/metrics_oof_variants.csv")
out = []
for model in R["模型"].unique():
    out.append(f"\n#### {model}\n")
    out.append("| 指標 | n 陽／陰 | variant | AUROC [95% CI] | 年齡配對 [95% CI] | Δ AUROC vs A [95% CI] | Δ 年齡配對 vs A [95% CI] |")
    out.append("|---|---|---|---|---|---|---|")
    for _, r in R[R["模型"] == model].iterrows():
        da = "–" if pd.isna(r.get("Δ AUROC vs A")) else f"{g(r['Δ AUROC vs A'])} [{g(r['Δ AUROC CI 低'])}, {g(r['Δ AUROC CI 高'])}]"
        dm = "–" if pd.isna(r.get("Δ 年齡配對 vs A")) else f"{g(r['Δ 年齡配對 vs A'])} [{g(r['Δ 年齡配對 CI 低'])}, {g(r['Δ 年齡配對 CI 高'])}]"
        out.append(f"| {r['指標']} | {r['n 陽']:,}／{r['n 陰']:,} | {r['variant']} | {f(r['AUROC'])} [{f(r['AUROC CI 低'])}, {f(r['AUROC CI 高'])}] | "
                   f"{f(r['年齡配對（5 歲層加權）'])} [{f(r['年齡配對 CI 低'])}, {f(r['年齡配對 CI 高'])}] | {da} | {dm} |")
G = pd.read_csv(GZ + "/tables/greyzone_scoring_oof.csv")
out.append("\n#### 灰區病例的 OOF 評分（n = 2,136）\n")
out.append("| variant | 模型 | argmax 陰性 | argmax 輕微 | argmax 明顯 | p(陰性) 中位數 | p(輕微) 中位數 | p(明顯) 中位數 | 輕微分數在非灰區陰性中的百分位 | 在輕微中的百分位 |")
out.append("|---|---|---|---|---|---|---|---|---|---|")
for _, r in G.iterrows():
    out.append(f"| {r['variant']} | {r['模型']} | {r['argmax 陰性 %']:.1f}% | {r['argmax 輕微疤痕或條帶 %']:.1f}% | {r['argmax 明顯纖維化 %']:.1f}% | "
               f"{f(r['p(陰性) 中位數'])} | {f(r['p(輕微疤痕或條帶) 中位數'])} | {f(r['p(明顯纖維化) 中位數'])} | "
               f"{r['灰區 輕微分數 在非灰區陰性中的百分位（中位數）']:.0f} | {r['灰區 輕微分數 在輕微中的百分位（中位數）']:.0f} |")
F = pd.read_csv(GZ + "/tables/per_fold_stack_oof.csv")
P = F.pivot_table(index=["指標", "fold"], columns="variant", values="堆疊 年齡配對")
out.append("\n#### 各 fold 堆疊 年齡配對 AUROC\n")
out.append("| 指標 | fold | " + " | ".join(P.columns) + " |")
out.append("|---|---|" + "---|" * len(P.columns))
for (m, k), r in P.iterrows():
    out.append(f"| {m} | {k} | " + " | ".join(f(v) for v in r.values) + " |")
open(GZ + "/tables/report_tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
