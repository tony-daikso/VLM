#!/usr/bin/env python3
"""pbt_wall S0: render tables/summary.md from s0_metrics_dev.csv / s0_paired_delta_dev.csv / s0_gates.json."""
import json
import pandas as pd

R = "/media/daikso/Tony/CT-rate/owl18/pbt_wall/s0_eval/tables/"
T = pd.read_csv(R + "s0_metrics_dev.csv"); D = pd.read_csv(R + "s0_paired_delta_dev.csv"); G = json.load(open(R + "s0_gates.json"))


def f(x):
    if pd.isna(x):
        return "–"
    s = f"{x:.3f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def sg(x):
    return f"{x:+.3f}".replace("0.", ".", 1)


HDR = ["| 疾病 | 模型 | n陽/陰 | AUROC | 年齡配對 | kernel層內 | 肺病數配對 | 年齡+肺病數 | proxy十分位層內 | spec.80 單純確定命中 | 對方陰性內 AUROC |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
L = ["# pbt_wall S0：凍結 Dataset117 氣道嵌入 × pbt3 v3 L1＋防捷徑指標（3,567 例 pilot 子集）", "",
     "預登錄：主 head = PCA64 whiten + LR C=.1（= ae_eval PRIMARY）；次要 = PCA64 + MLP(32)×3 seeds。stack = LR[logit 基準, logit 嵌入]，"
     "nested cross-fit，pbt3 fold（split.csv）。配對病人 bootstrap 1,000 次。dev 只評一次（work/dev.done）；test_locked 未讀。"
     "增厚的基準 = H·B（pbt3/train3 final）；支擴的基準 = 現行最佳 opt6 s_bronchiectasis（v6 標籤）。", ""]
for set_ in ["train OOF（子集）", "train OOF（全量參考）", "dev（子集，一次）"]:
    L += [f"## {set_}", ""] + HDR
    for _, r in T[T.set == set_].iterrows():
        L.append(f"| {r['疾病']} | {r['模型']} | {r['n陽']}/{r['n陰']} | {f(r['AUROC'])} | {f(r['年齡配對'])} | {f(r['kernel層內'])} | "
                 f"{f(r['肺病數配對'])} | {f(r['年齡+肺病數配對'])} | {f(r['proxy十分位層內'])} | {r['spec80_單純確定命中']} | {f(r['對方陰性內AUROC'])} |")
    L.append("")
L += ["## 配對 Δ（stack − 基準）[95% CI]", "", "| 疾病 | 比較 | ΔAUROC | Δ年齡配對 | Δproxy十分位層內 | Δ肺病數配對 | Δkernel層內 |",
      "|---|---|---|---|---|---|---|"]
for _, r in D.iterrows():
    c = lambda k: f"{sg(r['Δ' + k])} [{sg(r['Δ' + k + '_lo'])}, {sg(r['Δ' + k + '_hi'])}]"
    L.append(f"| {r['疾病']} | {r['比較']} | {c('AUROC')} | {c('年齡配對')} | {c('proxy十分位層內')} | {c('肺病數配對')} | {c('kernel層內')} |")
L += ["", "## 閘門（PLAN §5 門檻套在凍結嵌入上；主 head LR；train OOF）", "", "```", json.dumps(G, ensure_ascii=False, indent=1, default=float), "```", "",
      "注意：子集是富集樣本（quant 7.4k 子集），基準在子集上的分數和全量不同（支擴 .733 vs 全量 .771）；所有比較都是同一批例子上的配對比較。"
      "單純確定 train n=22、dev n=1，只報告。dev 的 proxy 十分位層內只有 105 個陽性（每層至少 10 陽 10 陰），涵蓋率有限，只看方向。"
      "「對方陰性內」：增厚在支擴陰性例內評估、支擴在增厚 L1 陰性例內評估（PLAN §6 風險 4）。"]
open(R + "summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
