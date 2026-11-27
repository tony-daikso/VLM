#!/usr/bin/env python3
"""Collect pbt_wall5/s0_eval tables into summary.md (中文).  Missing parts are listed as 尚未完成."""
import json
import os

import numpy as np
import pandas as pd

R = "/media/daikso/Tony/CT-rate/owl18/pbt_wall5/s0_eval/"
THIN = "/media/daikso/Tony/CT-rate/owl18/pbt_wall/s0_eval/tables/"
ZH = {"支氣管周圍增厚（pbt3 L1 確定 vs 陰性）": "支氣管周圍增厚", "支氣管擴張（v6 標籤）": "支氣管擴張"}


def f3(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}".replace("0.", ".", 1)


def ci(r, k):
    v = r.get("Δ" + k)
    if v is None or pd.isna(v):
        return "–"
    return f"{v:+.3f} [{r['Δ' + k + '_lo']:+.3f}, {r['Δ' + k + '_hi']:+.3f}]"


def rd(p):
    return pd.read_csv(p) if os.path.exists(p) else None


def delta_rows(label, D, prim):
    out = []
    if D is None:
        return out
    for _, r in D.iterrows():
        if prim not in r["比較"]:
            continue
        st = "dev" if r["比較"].startswith("[dev]") else "OOF"
        out.append(f"| {label} | {ZH.get(r['疾病'], r['疾病'])} | {st} | {ci(r, 'AUROC')} | {ci(r, '年齡配對')} | {ci(r, 'proxy十分位層內')} | "
                   f"{ci(r, '肺病數配對')} | {ci(r, 'kernel層內')} |")
    return out


def metric_rows(label, T):
    out = []
    if T is None:
        return out
    for _, r in T.iterrows():
        out.append(f"| {label} | {ZH.get(r['疾病'], r['疾病'])} | {'dev' if 'dev' in r['set'] else 'OOF'} | {r['模型']} | {r['n陽']}/{r['n陰']} | "
                   f"{f3(r['AUROC'])} | {f3(r['年齡配對'])} | {f3(r['kernel層內'])} | {f3(r['肺病數配對'])} | {f3(r['proxy十分位層內'])} | "
                   f"{r['spec80_單純確定命中']} | {f3(r['對方陰性內AUROC'])} |")
    return out


def gates_line(label, tag):
    p = R + f"tables/{tag}/s0_gates_dev.json"
    if not os.path.exists(p):
        return None
    g = json.load(open(p))["gates"]
    g1, g3 = g.get("G1", {}), g.get("G3", {})
    return (f"| {label} | {g1.get('dAUROC', np.nan):+.3f} [{g1['dAUROC_CI'][0]:+.3f}, {g1['dAUROC_CI'][1]:+.3f}] | "
            f"{g1['dProxy']:+.3f} [{g1['dProxy_CI'][0]:+.3f}, {g1['dProxy_CI'][1]:+.3f}] | {'過' if g1['pass_'] else '不過'} | "
            f"{g3['dAUROC']:+.3f} [{g3['dAUROC_CI'][0]:+.3f}, {g3['dAUROC_CI'][1]:+.3f}] | {g3['dAgeMatched']:+.3f} | {'過' if g3['pass_'] else '不過'} |")


def cmp_section(tag, title):
    d = R + f"tables/{tag}/"
    if not os.path.exists(d + "delta_vs_HB.csv"):
        return [f"### {title}", "", f"尚未完成（tables/{tag}/）", ""]
    DL = pd.read_csv(d + "delta_vs_HB.csv")
    meta = json.load(open(d + "gates.json"))
    L = [f"### {title}", "", f"compare.py（pbt_wall/compare 原程式，輸出導向 tables/{tag}/）；基準 = `{meta['baseline']}`；"
         f"bootstrap {meta['nboot']}；完整表見 tables/{tag}/summary.md", "",
         "| 路線 | set | n確定 | ΔAUROC | Δ年齡配對 | Δkernel層內 | Δ肺病數配對 | Δproxy十分位層內 | Δ支擴AUROC | Δ支擴年齡配對 | G1 | G3 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in DL.iterrows():
        if r.role == "upper" or str(r.role).endswith("_raw"):
            continue
        g1 = (r["ΔAUROC"] >= .010 and r["ΔAUROC_lo"] > 0 and r["Δproxy十分位層內"] >= .015 and r["Δproxy十分位層內_lo"] > 0)
        g3 = None if pd.isna(r.get("Δ支擴AUROC")) else (r["Δ支擴AUROC"] >= .02 and r["Δ支擴AUROC_lo"] > 0 and r["Δ支擴年齡配對"] > 0)
        gs = lambda x: "–" if x is None else ("過" if x else "不過")
        L.append(f"| {r.route} | {r.set} | {r.n確定} | {ci(r, 'AUROC')} | {ci(r, '年齡配對')} | {ci(r, 'kernel層內')} | {ci(r, '肺病數配對')} | "
                 f"{ci(r, 'proxy十分位層內')} | {ci(r, '支擴AUROC')} | {ci(r, '支擴年齡配對')} | {gs(g1) if r.set == 'OOF' else '（只看方向）'} | "
                 f"{gs(g3) if r.set == 'OOF' else '（只看方向）'} |")
    L += ["", "閘門判定（compare.py gates.json，主設定）：", "", "```", json.dumps(meta["verdict"].get("s0"), ensure_ascii=False, default=str), "```", ""]
    return L


def vs_section(ta, tb, title):
    V = rd(R + f"tables/vs_{ta}__{tb}.csv")
    if V is None:
        return [f"### {title}", "", "尚未完成", ""]
    L = [f"### {title}", "", f"| 疾病 | set | 模型 | {ta} AUROC | {tb} AUROC | Δ(5mm−薄切) AUROC | Δ年齡配對 | Δproxy十分位層內 | Δkernel層內 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in V.iterrows():
        L.append(f"| {ZH.get(r['疾病'], r['疾病'])} | {r.set} | {r['模型']} | {f3(r[f'{ta} AUROC'])} | {f3(r[f'{tb} AUROC'])} | {ci(r, 'AUROC')} | "
                 f"{ci(r, '年齡配對')} | {ci(r, 'proxy十分位層內')} | {ci(r, 'kernel層內')} |")
    return L + [""]


def main():
    tt = "embthin_all3567_hb" if os.path.exists(R + "tables/embthin_all3567_hb/s0_paired_delta_dev.csv") else "embthin_emb5ids_hb"
    L = ["# pbt_wall5 S0：凍結 Dataset117 氣道嵌入＋明確氣道定量，在模擬 5 mm 上重做（pbt3 v3 L1 標籤）", "",
         "- 5 mm 輸入 = airway_emb_5mm（det5mm thick_slab boxcar 5 mm 模擬 → Dataset117 seg5 → emb5 / quant5mm），本工作只讀不寫。",
         "- 協定與薄切 S0（pbt_wall/s0_eval）逐字相同：主 head PCA64 whiten＋LR C=.1，次要 MLP(32)×3；stack = LR C=1 [logit 基準, logit head]，"
         "nested cross-fit，pbt3 fold；配對病人 bootstrap 1,000；dev 一次；test_locked 未讀。標籤 = pbt3 v3 y3_L1（確定 vs 陰性，可能遮掉）；支擴 = v6 y_bronchiectasis。",
         "- 基準：增厚 = H·B（pbt3/train3，**薄切特徵**）；支擴 = 現行最佳 opt6（薄切）。所以「H·B＋5 mm 嵌入」是混合（薄切基準＋5 mm 氣道），"
         "純 5 mm 基準的結果見「5 mm 基準」一節（pbt_wall5/baseline 產出後）。",
         "- 定量 head = ae_eval GBM（同 ae5_eval 的衍生特徵，5 mm 與薄切取欄位交集）。", ""]
    # ---- QC
    if os.path.exists(R + "tables/qc_emb.md"):
        L += ["## 0. 嵌入一致性 QC", "", open(R + "tables/qc_emb.md").read(), ""]
    # ---- emb
    L += ["## 1. 凍結嵌入 S0：5 mm vs 薄切（同一批病例）", "", "### 主 Δ（stack − 基準）[95% CI]", "",
          "| 版本 | 疾病 | set | ΔAUROC | Δ年齡配對 | Δproxy十分位層內 | Δ肺病數配對 | Δkernel層內 |", "|---|---|---|---|---|---|---|---|"]
    L += delta_rows("薄切 S0 原結果（pbt_wall/s0_eval）", rd(THIN + "s0_paired_delta_dev.csv"), "LR")
    L += delta_rows("薄切（本次重跑，同病例）", rd(R + f"tables/{tt}/s0_paired_delta_dev.csv"), "LR")
    L += delta_rows("**5 mm**", rd(R + "tables/emb5_hb/s0_paired_delta_dev.csv"), "LR")
    L += delta_rows("5 mm（MLP 次要）", rd(R + "tables/emb5_hb/s0_paired_delta_dev.csv"), "MLP")
    L += ["", "### 閘門（主 head，train OOF）", "", "| 版本 | G1 ΔAUROC | G1 Δproxy | G1 | G3 Δ支擴AUROC | G3 Δ年齡配對 | G3 |", "|---|---|---|---|---|---|---|"]
    for lab, tg in (("薄切（同病例）", tt), ("5 mm", "emb5_hb")):
        x = gates_line(lab, tg)
        L += [x] if x else [f"| {lab} | 尚未完成 |||||| "]
    L += [""] + vs_section("emb5_hb", tt, "5 mm − 薄切 退化（同一 head、同病例配對）")
    L += ["### 各模型絕對值", "", "| 版本 | 疾病 | set | 模型 | n陽/陰 | AUROC | 年齡配對 | kernel層內 | 肺病數配對 | proxy十分位層內 | spec.80 單純確定命中 | 對方陰性內 AUROC |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L += metric_rows("薄切", rd(R + f"tables/{tt}/s0_metrics_dev.csv"))
    L += metric_rows("5 mm", rd(R + "tables/emb5_hb/s0_metrics_dev.csv"))
    L += ["", "## 2. compare 框架（同閘門）", ""] + cmp_section("cmp_emb_final", "凍結嵌入")
    # ---- quant
    L += ["## 3. 明確氣道定量（quant5mm）", "", "| 版本 | 疾病 | set | ΔAUROC | Δ年齡配對 | Δproxy十分位層內 | Δ肺病數配對 | Δkernel層內 |",
          "|---|---|---|---|---|---|---|---|"]
    L += delta_rows("薄切定量 GBM（同病例）", rd(R + "tables/quantthin_hb/s0_paired_delta_dev.csv"), "GBM")
    L += delta_rows("**5 mm 定量 GBM**", rd(R + "tables/quant5_hb/s0_paired_delta_dev.csv"), "GBM")
    L += ["", "| 版本 | G1 ΔAUROC | G1 Δproxy | G1 | G3 Δ支擴AUROC | G3 Δ年齡配對 | G3 |", "|---|---|---|---|---|---|---|"]
    for lab, tg in (("薄切定量（同病例）", "quantthin_hb"), ("5 mm 定量", "quant5_hb")):
        x = gates_line(lab, tg)
        L += [x] if x else [f"| {lab} | 尚未完成 |||||| "]
    L += [""] + vs_section("quant5_hb", "quantthin_hb", "定量 5 mm − 薄切")
    L += cmp_section("cmp_quant_final", "定量（compare 框架；含特徵路線 LR＋內層 C）")
    # ---- hb5
    L += ["## 4. 5 mm 基準（pbt_wall5/baseline）上的堆疊", ""]
    L += delta_rows("5 mm 基準＋5 mm 嵌入", rd(R + "tables/emb5_hb5/s0_paired_delta_dev.csv"), "LR") and \
        ["| 版本 | 疾病 | set | ΔAUROC | Δ年齡配對 | Δproxy十分位層內 | Δ肺病數配對 | Δkernel層內 |", "|---|---|---|---|---|---|---|---|"] + \
        delta_rows("5 mm 基準＋5 mm 嵌入", rd(R + "tables/emb5_hb5/s0_paired_delta_dev.csv"), "LR") + \
        delta_rows("5 mm 基準＋薄切嵌入", rd(R + "tables/embthin_hb5/s0_paired_delta_dev.csv"), "LR") + \
        delta_rows("5 mm 基準＋5 mm 定量", rd(R + "tables/quant5_hb5/s0_paired_delta_dev.csv"), "GBM") + [""] + \
        cmp_section("cmp_hb5_final", "compare 框架（5 mm 基準）") or ["尚未完成（5 mm 基準分數尚未產出）", ""]
    open(R + "summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
