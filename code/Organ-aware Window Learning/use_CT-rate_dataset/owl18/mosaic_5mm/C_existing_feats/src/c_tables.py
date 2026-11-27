"""C 組：metrics_all.csv → 報告用 markdown 表（tables/tables.md）＋ 精簡 csv（tables/gain_summary.csv）。"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_common import *

ZH = {"s5": "現行 5 mm 分數 s5（opt6 final 5 mm）", "dens": "肺密度定量（LAA／HU 分佈／LAA 叢集）", "lobe5": "肺葉定量（逐葉 HU 分佈、實質比例）",
      "disp": "肺葉間／區域間離散度", "d117q": "5 mm 微調 D117 氣道＋密度定量", "s17": "其他 17 類 5 mm 分數",
      "mil": "5 mm MIL 分數（支擴 MIL＋纖維化 fib5）", "owl": "OWL 5 mm 逐肺葉 embedding", "radar": "RADAR 5 mm 肺／氣管／肺動脈 embedding",
      "d117e": "D117 5 mm 嵌入 emb5（全域＋肺葉）", "d117x": "D117 5 mm 嵌入 emb5x（中央/周邊、左右、肺葉）",
      "combo": "全部合格集合"}
KIND = {"f": "單獨", "fusA": "＋s5 融合 A（2 特徵 LR）", "fusB": "＋s5 融合 B（s5 當輸入）", "ALL": "ALL（固定 LR，全部集合）",
        "NEST": "NEST（巢狀前向挑選）"}
R = pd.read_csv(T + "/metrics_all.csv")
meta = json.load(open(T + "/eval_meta.json"))


def c(v, lo, hi, sign=False):
    return fmt(v, lo, hi, sign)


lines = []
for part in ("OOF", "dev"):
    D = R[R.part == part]
    b = D[D.score == "s5"].iloc[0]
    lines.append(f"\n### {part}（陽 {b.n_pos}／陰 {b.n_neg}；年齡配對 pair {b.pairs_age:,}；肺容積配對 pair {b.pairs_vol:,}）\n")
    lines.append("| 特徵集 | 模型 | AUROC [CI] | Δ AUROC [CI] | 年齡配對 [CI] | Δ 年齡配對 [CI] | 肺容積配對 [CI] | Δ 肺容積配對 [CI] |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in D.iterrows():
        st, kd = (r.score.split(":") + [""])[:2] if ":" in r.score else (r.score, "")
        name = ZH.get(st, st); kind = KIND.get(kd, kd) if kd else "—"
        if r.score == "s5":
            dd = ("—", "—", "—")
        else:
            dd = (c(r.d_auc, r.d_auc_lo, r.d_auc_hi, True), c(r.d_age, r.d_age_lo, r.d_age_hi, True), c(r.d_vol, r.d_vol_lo, r.d_vol_hi, True))
        lines.append(f"| {name} | {kind} | {c(r.auc, r.auc_lo, r.auc_hi)} | {dd[0]} | {c(r.age, r.age_lo, r.age_hi)} | {dd[1]} | "
                     f"{c(r.vol, r.vol_lo, r.vol_hi)} | {dd[2]} |")
lines.append(f"\n肺容積來源：{meta['lung_volume_source']}；bootstrap {meta['n_boot']} 次（病人層級）。")
lines.append(f"年齡配對核對：radar_probe.matched_auc(s5, OOF) = {meta.get('radar_probe_matched_auc_s5_oof')}，本表 = {meta['ours_age_s5_oof']:.6f}")
open(T + "/tables.md", "w").write("\n".join(lines) + "\n")
G = R[R.score.str.contains("fusA|combo|s5")][["part", "score", "auc", "d_auc", "d_auc_lo", "d_auc_hi", "age", "d_age", "d_age_lo", "d_age_hi",
                                              "vol", "d_vol", "d_vol_lo", "d_vol_hi"]]
G.to_csv(T + "/gain_summary.csv", index=False, float_format="%.4f")
print("\n".join(lines))
