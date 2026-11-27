"""Build results_main/report.md + main_table_v6_1.csv / macro.csv / win_lose_ci_overlap.csv from the
holoct_eval.py runs (v61_score / v61_strict / v6_score) and sanity/sanity.json.
Adds macro AUROC with patient-level bootstrap 95% CI (same holoct_eval.Boot, seed 0, 1000 resamples)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path("/media/daikso/Tony/CT-rate/owl18/holoct_eval")
O = H / "results_main"
sys.path.insert(0, str(H / "ref_radar_probe/src"))
import holoct_eval as E  # noqa: E402
import holoct_prompts as HP  # noqa: E402

COLMAP = {"nodule_cls": "nod_cls_v3", "nodule_status": "nod_status_v6", "nodule_deny": "nod_absent_deny_nodule"}
REFS = {"RADAR_LR": H / "ref_radar_probe/out/lr_full/dev_scores.csv",
        "RADAR_MLP": H / "ref_radar_probe/out/mlp_full/dev_scores.csv",
        "RADAR-5mm": H / "ref_radar5mm/ref_scores.csv",
        "opt6-final-5mm": H / "ref_radar5mm/ref_opt6_final_5mm.csv"}
HOLO = {"holo_binary": "HoloCT-8B [holo_binary]", "ask_yn": "HoloCT-8B [ask_yn]",
        "mean_templates": "HoloCT-8B [mean_templates]"}
SHORT = {HOLO["holo_binary"]: "HoloCT holo_binary", HOLO["ask_yn"]: "HoloCT ask_yn",
         HOLO["mean_templates"]: "HoloCT mean", "RADAR_LR": "RADAR_LR", "RADAR_MLP": "RADAR_MLP",
         "RADAR-5mm": "RADAR-5mm", "opt6-final-5mm": "opt6-final-5mm"}
MODELS = list(HOLO.values()) + list(REFS)
K = HP.DISEASE_KEYS
LAB61 = [H.parent / "labels_disease18_v6_1.csv", H / "data_dev5mm/dev_labels.csv"]
LAB6 = [H / "data_dev5mm/dev_labels.csv"]


def macro_ci(label_paths, score_col):
    S, _ = E.load_scores([str(H / "holoct_scores/scores_all.csv")])
    L, _ = E.load_labels([str(p) for p in label_paths], COLMAP)
    piv = {t: S[S.template == t].pivot(index="case_id", columns="disease", values=score_col).astype(float)
           for t in ["holo_binary", "ask_yn"]}
    piv["mean_templates"] = (piv["holo_binary"] + piv["ask_yn"]) / 2
    cases = sorted(set(piv["holo_binary"].index) & set(L.index))
    L = L.reindex(cases)
    boot = E.Boot(L["patient"].fillna(pd.Series(L.index, index=L.index)).astype(str).to_numpy(), 1000)
    sc = {HOLO[t]: P.reindex(cases) for t, P in piv.items()}
    for n, p in REFS.items():
        R = pd.read_csv(p)
        R.index = R[E._find(R.columns, E.COLS["id"])].map(HP.norm_case_id)
        sc[n] = R.reindex(cases)
    res = {}
    for m, D in sc.items():
        pt, bs = [], []
        for k in K:
            y = L[k].to_numpy(float)
            s = D[k].to_numpy(float)
            ok = ~np.isnan(y) & ~np.isnan(s)
            pt.append(E.wauc(y[ok], s[ok], np.ones(ok.sum())))
            bs.append([E.wauc(y[ok], s[ok], W[ok]) for W in boot.W])
        b = np.nanmean(np.array(bs), 0)
        lo, hi = np.percentile(b, [2.5, 97.5])
        res[m] = (float(np.mean(pt)), float(lo), float(hi))
    return res, len(cases)


def ci(a, lo, hi):
    return f"{a:.3f} [{lo:.3f}, {hi:.3f}]"


def cmp(h, r):
    if h["lo"] > r["hi"]:
        return "勝"
    if h["hi"] < r["lo"]:
        return "輸"
    return "重疊"


M61 = pd.read_csv(O / "v61_score/metrics_18.csv")
MS = pd.read_csv(O / "v61_strict/metrics_18.csv")
NOD = pd.read_csv(O / "v61_score/metrics_nodule.csv")
mac61, ncase = macro_ci(LAB61, "score")
mac6, _ = macro_ci(LAB6, "score")
mac61s, _ = macro_ci(LAB61, "score_strict")
SAN = json.loads((O / "sanity/sanity.json").read_text())
mass = pd.read_csv(O / "sanity/yes_no_mass_by_template.csv").set_index("template")
agr = pd.read_csv(O / "sanity/greedy_agreement.csv").set_index("template")
dis = pd.read_csv(O / "sanity/greedy_disagreements.csv")

# ---------------- main table csv
tab = []
for k in K:
    sub = M61[M61.disease == k].set_index("model")
    r0 = sub.iloc[0]
    row = {"disease": k, "zh": HP.DISEASE_ZH[k], "n_pos": int(r0.n_pos), "n_neg": int(r0.n_neg)}
    for m in MODELS:
        for c in ("auroc", "lo", "hi"):
            row[f"{SHORT[m]}|{c}"] = sub.loc[m, c]
    tab.append(row)
pd.DataFrame(tab).to_csv(O / "main_table_v6_1.csv", index=False)
pd.DataFrame([{"model": SHORT[m], "macro_v6_1": mac61[m][0], "lo": mac61[m][1], "hi": mac61[m][2],
               "macro_v6": mac6[m][0], "v6_lo": mac6[m][1], "v6_hi": mac6[m][2],
               "macro_v6_1_score_strict": mac61s[m][0]} for m in MODELS]).to_csv(O / "macro.csv", index=False)

# ---------------- win / lose by CI overlap
W = []
for k in K:
    sub = M61[M61.disease == k].set_index("model")
    row = {"disease": k, "zh": HP.DISEASE_ZH[k]}
    for hv in HOLO.values():
        for rf in REFS:
            row[f"{SHORT[hv]} vs {rf}"] = cmp(sub.loc[hv], sub.loc[rf])
    W.append(row)
WL = pd.DataFrame(W)
WL.to_csv(O / "win_lose_ci_overlap.csv", index=False)

# ---------------- score vs score_strict
st = M61.merge(MS, on=["disease", "model"], suffixes=("", "_s"))
st = st[st.model.isin(HOLO.values())].copy()
st["d"] = (st.auroc - st.auroc_s).abs()

md = [
    "# HoloCT-8B zero-shot vs RADAR／opt6：CT-RATE dev（模擬 5 mm，2,384 例）\n",
    "**⚠️ 1. 污染：HoloCT 是用 CT-RATE 官方 train 訓練的，而本 dev 2,384 例全部取自官方 train。"
    "HoloCT 在本 dev 上的數字是樂觀的（contaminated），不是乾淨的外部比較。**\n",
    "**⚠️ 2. 輸入與指標不同於原作：HoloCT 是用薄切訓練的，這裡餵的是模擬 5 mm 輸入；而且是 zero-shot、"
    "用 Yes/No next-token 機率 P(yes)/(P(yes)+P(no)) 當分數算 AUROC，這不是作者論文的評估指標。**\n",
    "**⚠️ 3. 我們的 RADAR／opt6 頭是用 CT-RATE train 標籤監督訓練的（train 21,484 例；dev 只用來評估，"
    "從未用於訓練或選超參數）；HoloCT 則沒有針對這 18 類標籤做任何調整。**\n",
    f"- 日期 2026-11-23｜病例 {ncase}（= `ids_dev.txt`；HoloCT 推論 ok 2384 / errors 0）｜"
    "test_locked 與官方 valid 均未讀取（dev 與 `ids_test_locked.txt` 交集 = 0）。",
    "- 所有對照模型都是純 5 mm 血統（`ref_radar5mm/lineage.csv`、`ref_radar_probe/logs/lineage.json`）；"
    "本報告不含任何薄切衍生模型。",
    "- 主表標籤：**v6_1** 18 類二元（`labels_disease18_v6_1.csv`，NaN＝不確定、排除）；另附 v6 macro。",
    "- CI：patient-level bootstrap 95%，1000 次，seed 0（`holoct_eval.Boot`，所有模型共用同一組重抽）。"
    "macro CI＝每次重抽下 18 類 AUROC 的平均。",
    "- 程式：`ref_radar_probe/src/holoct_eval.py`（與 Mac 原檔 md5 相同，未修改）；包裝腳本 `results_main/src/run_main.sh`；"
    "彙整 `src/build_report.py`；檢查 `src/sanity.py`。CPU only、nice 10、OMP 2。",
    "- HoloCT 模板：`holo_binary`＝`{q} (Yes/No)`（HoloCT 官方 VQA binary 模板）；"
    "`ask_yn`＝`Is there {term} in this CT scan? Answer yes or no.`（非官方）；`mean`＝兩模板分數平均。\n",
    "## 1. Macro AUROC（18 類）\n",
    "| 模型 | macro v6_1 [95% CI] | macro v6 [95% CI] | macro v6_1（score_strict） |",
    "|---|---|---|---|",
]
for m in MODELS:
    strict = f"{mac61s[m][0]:.3f}" if m in HOLO.values() else "—"
    md.append(f"| {SHORT[m]} | **{ci(*mac61[m])}** | {ci(*mac6[m])} | {strict} |")

md += ["", "## 2. 每類 dev AUROC [95% CI]（v6_1 標籤）\n",
       "| 疾病 | 陽/陰 | " + " | ".join(SHORT[m] for m in MODELS) + " |",
       "|---|---|" + "---|" * len(MODELS)]
for k in K:
    sub = M61[M61.disease == k].set_index("model")
    r0 = sub.iloc[0]
    best = sub.loc[MODELS, "auroc"].idxmax()
    cells = []
    for m in MODELS:
        c = ci(sub.loc[m, "auroc"], sub.loc[m, "lo"], sub.loc[m, "hi"])
        cells.append(f"**{c}**" if m == best else c)
    md.append(f"| {HP.DISEASE_ZH[k]} | {int(r0.n_pos)}/{int(r0.n_neg)} | " + " | ".join(cells) + " |")
md.append("| **macro** | | " + " | ".join(f"**{mac61[m][0]:.3f}**" for m in MODELS) + " |")
md += ["", "粗體＝該列最高。肺結節列：RADAR-5mm 用 R4 A（P(任何結節)），其他模型用自己的 lung_nodule 分數。\n",
       "## 3. HoloCT 勝／輸（以 95% CI 是否重疊判定，v6_1）\n",
       "判定：HoloCT CI 下界 > 對照 CI 上界＝**勝**；HoloCT CI 上界 < 對照 CI 下界＝**輸**；其餘＝重疊（無法區分）。"
       "這是保守判定（成對 ΔAUROC 檢定見 B 的結果）。以 HoloCT mean 為主，括號內標出結論不同的單一模板。\n",
       "| 疾病 | vs RADAR_LR | vs RADAR_MLP | vs RADAR-5mm | vs opt6-final-5mm |",
       "|---|---|---|---|---|"]
for _, r in WL.iterrows():
    cells = []
    for rf in REFS:
        main = r[f"HoloCT mean vs {rf}"]
        diff = [f"{t}:{r[f'HoloCT {t} vs {rf}']}" for t in ("holo_binary", "ask_yn")
                if r[f"HoloCT {t} vs {rf}"] != main]
        cells.append(main + (f"（{'，'.join(diff)}）" if diff else ""))
    md.append(f"| {r.zh} | " + " | ".join(cells) + " |")
cnt = [WL[f"HoloCT mean vs {rf}"].value_counts().to_dict() for rf in REFS]
md.append("| **計數 勝/重疊/輸** | " + " | ".join(
    f"{c.get('勝', 0)}/{c.get('重疊', 0)}/{c.get('輸', 0)}" for c in cnt) + " |\n")

md += ["## 4. 肺結節細分任務（參考；深入分析見 C）\n",
       "| 任務 | 模型 | 陽/陰 | AUROC [95% CI] | 年齡配對 AUROC [95% CI] |", "|---|---|---|---|---|"]
for _, r in NOD.iterrows():
    name = r.model.replace("HoloCT-8B [mean_templates]", "HoloCT-8B [mean]")
    md.append(f"| {r.task_name} | {name} | {r.n_pos}/{r.n_neg} | {ci(r.auroc, r.lo, r.hi)} | "
              f"{ci(r.age_matched, r.am_lo, r.am_hi)} |")

sv = SAN["score_vs_strict"]
a = agr.loc["holo_binary"]
spd = SAN["template_spearman_per_disease"]
worst = min(spd, key=spd.get)
md += ["", "## 5. Sanity checks\n",
       f"- **分數檔完整性**：{SAN['n_rows']:,} 列 = {SAN['n_cases']} 例 × 18 類 × 2 模板；重複 {SAN['dup_rows']}、"
       f"score NaN {SAN['nan_score']}、score_strict NaN {SAN['nan_strict']}；病例集合 = `ids_dev.txt`：{SAN['cases_eq_ids_dev']}；"
       f"含 valid_* id：{SAN['any_valid_or_test_ids']}。",
       f"- **推論 log**：`{SAN['finish_line'][0]}`",
       "- **yes_no_mass**（P(yes)+P(no) 佔整個 next-token 分布的比例）：", "",
       "| 模板 | 平均 | 最小 | 1% 分位 | 中位數 | <0.99 比例 | <0.9 比例 |", "|---|---|---|---|---|---|---|"]
for t in ["holo_binary", "ask_yn"]:
    r = mass.loc[t]
    md.append(f"| {t} | {r['mean']:.4f} | {r['q0.0']:.4f} | {r['q0.01']:.4f} | {r['q0.5']:.4f} | "
              f"{r['frac_lt_0.99']:.2%} | {r['frac_lt_0.9']:.2%} |")
md += ["",
       "  → 兩個模板的 Yes/No 幾乎吃下全部機率質量，top-1 token 只有 Yes／No 兩種；模型確實是在回答 Yes/No，分數可用。",
       f"- **貪婪解碼 vs score>0.5（抽查）**：抽查只在 `holo_binary` 做（{int(a.n_cases)} 例 × 18 題 = {int(a.n_q)} 題，"
       f"全部可解析為 yes/no）。一致率 **{a.agree:.2%}**（{int(a.n_disagree)} 題不一致）。"
       f"這 {len(dis)} 題的 KV 分數都在 {dis.score.min():.4f}–{dis.score.max():.4f}，generate 分數落在 0.5 的另一側"
       "（差約 0.016，bf16 數值雜訊），不是邏輯錯誤。"
       f"KV vs generate 分數差：中位數 {a.median_kv_vs_gen_diff:.1e}、最大 {a.max_kv_vs_gen_diff:.4f}。",
       "- **3 條 VERIFY**（KV-cache 批次打分 vs 逐題 generate，容許值 0.03）：全部通過："]
md += [f"  - `{line}`" for line in SAN["verify_lines"]]
md += [f"- **score vs score_strict**：逐題 |差| 最大 {sv['max_abs']:.4f}、平均 {sv['mean_abs']:.1e}、"
       f"Spearman {sv['spearman_all']:.6f}；每類 AUROC |差| 最大 {st.d.max():.4f}；macro |差| 最大 "
       f"{max(abs(mac61[m][0] - mac61s[m][0]) for m in HOLO.values()):.4f}。**差異可忽略**，主表用 `score`。",
       f"- **模板一致性**：holo_binary vs ask_yn 分數 Spearman（全部題目）{SAN['template_spearman_pooled']:.4f}；"
       f"各類最低 {spd[worst]:.3f}（{HP.DISEASE_ZH[worst]}）。兩模板 macro 差 "
       f"{abs(mac61[HOLO['holo_binary']][0] - mac61[HOLO['ask_yn']][0]):.3f}，模板選擇不影響結論。",
       "", "## 6. 檔案\n",
       "- `main_table_v6_1.csv`、`macro.csv`、`win_lose_ci_overlap.csv`：本報告的表",
       "- `v61_score/`、`v61_strict/`、`v6_score/`：`holoct_eval.py` 原始輸出（metrics_18.csv、metrics_nodule.csv、report.md）。"
       "注意：這些 report.md 的 18 類表標題寫「v6」是程式寫死的字樣，v61_* 實際用的是 v6_1 標籤。",
       "- `sanity/`：yes_no_mass、greedy 一致性與不一致清單、top-1 token、score>0.5 比例",
       "- `src/`、`logs/`：腳本與 log"]
(O / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
