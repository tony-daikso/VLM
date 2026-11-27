#!/usr/bin/env python3
"""Write results_stats/report.md from the CSVs of holoct_stats.py."""
import pandas as pd, numpy as np
OUT = "/media/daikso/Tony/CT-rate/owl18/holoct_eval/results_stats"
D = pd.read_csv(OUT + "/delta_auroc.csv"); DA = pd.read_csv(OUT + "/delta_agematched_auroc.csv")
A = pd.read_csv(OUT + "/auroc_and_agematched_with_ci.csv")
REFS = ["RADAR_LR", "RADAR-5mm", "opt6"]
ORDER = list(D[(D.A == "HoloCT") & (D.B == "opt6")].zh)


def f3(x): return f"{x:.3f}"
def fs(x): return f"{x:+.3f}"
def pf(p): return "<0.001" if p <= 0.0011 else f"{p:.3f}"


def cell(r):
    s = f"{fs(r.delta)} [{fs(r.ci_lo)}, {fs(r.ci_hi)}]"
    sig = r.sig_holm if r.disease != "MACRO" else r.p < .05
    if sig:
        s = f"**{s} {'勝' if r.delta > 0 else '負'}**"
    return s


def dtable(T, a, refs, title_b=None):
    L = ["| 疾病 | 陽性數 | " + a + " | " + " | ".join(f"Δ vs {b}（95% CI）| p / Holm p" for b in refs) + " |",
         "|---|---:|---:|" + "---|---|" * len(refs)]
    for z in ORDER:
        g = T[(T.A == a) & (T.zh == z)].set_index("B")
        r0 = g.loc[refs[0]]
        np_ = "" if pd.isna(r0.n_pos) else str(int(r0.n_pos))
        row = f"| {z} | {np_} | {f3(r0.auc_A)} | "
        for b in refs:
            r = g.loc[b]
            row += f"{cell(r)} | {pf(r.p)} / " + ("—" if pd.isna(r.p_holm) else pf(r.p_holm)) + " | "
        L.append(row)
    return "\n".join(L)


def wins(T, a, b):
    g = T[(T.A == a) & (T.B == b) & (T.disease != "MACRO") & T.sig_holm]
    w = [f"{r.zh}（{fs(r.delta)}）" for r in g[g.delta > 0].itertuples()]
    l = [f"{r.zh}（{fs(r.delta)}）" for r in g[g.delta < 0].itertuples()]
    return w, l


md = []
md.append("# HoloCT-8B 零樣本 vs 本專案模型：CT-RATE dev（2,384 例，模擬 5 mm）統計比較\n")
md.append("> **污染警告：HoloCT-8B 是用 CT-RATE 官方 train 訓練的，而我們的 dev（2,384 例）全部來自官方 train，所以 HoloCT 很可能看過這些病例（含報告）。"
          "另外，HoloCT 是用薄切訓練的，這裡是在模擬 5 mm 輸入上零樣本評估。因此 HoloCT 的數字不是乾淨的外部對照，"
          "它在 dev 上的優勢可能被高估，劣勢則可能部分來自 5 mm 的領域落差。**\n")
md.append("- 只用 dev。test_locked 與官方 valid 都沒有讀取。CPU、nice 10、OMP 2。程式在 `results_stats/src/`，執行紀錄在 `run.log`。")
md.append("- HoloCT 分數 = `holo_binary` 與 `ask_yn` 兩個模板分數的平均（主要結果）。`HoloCT_bin` = 只用 `holo_binary`。")
md.append("- 參考模型：RADAR_LR（`ref_radar_probe/out/lr_full/dev_scores.csv`）、RADAR-5mm（`ref_radar5mm/ref_scores.csv`，肺結節用 `R4_A`）、opt6（`ref_radar5mm/ref_opt6_final_5mm.csv`）。")
md.append("- 標籤：`labels_disease18_v6_1.csv`，空白＝不確定，每個疾病各自遮罩。年齡來自 `split.csv`，和 `dev_labels.csv` 完全一致。病人 id 從 case id 推導（`train_<pid>`），共 1,980 位病人。")
md.append("- 統計方法：病人層級成對 bootstrap，重抽 2,000 次（seed 20261123）。所有模型共用同一組重抽（以每列權重實作，和 `at_common.boot_counts` 相同）。"
          "Δ 的 95% CI 取百分位數。雙尾 p = min(1, 2·(min(#Δ*≤0, #Δ*≥0)+1)/(B+1))，所以最小值約 0.001。"
          "Holm 校正在每一組比較內，對 18 個疾病分別做。巨集平均是單一檢定，不做校正。"
          "表中粗體加「勝 / 負」代表 Holm p < 0.05（巨集則是 p < 0.05）。")
md.append("- 年齡配對 AUROC（AgeM）：每個陽性只和年齡差 ≤ 2 歲的陰性比較，同分算 0.5，定義與 `redo5mm/atelectasis/src/atel5_pure.py` 的 `AgeM` 相同。"
          "未加權時已和 `at_common.auroc` / `matched_auc` 逐位比對一致。\n")

for a, lab in (("HoloCT", "HoloCT（兩模板平均，主要）"), ("HoloCT_bin", "HoloCT_bin（只用 holo_binary）")):
    md.append(f"## 1{'a' if a == 'HoloCT' else 'b'}. ΔAUROC：{lab} − 本專案模型\n")
    md.append(dtable(D, a, REFS) + "\n")
    for b in REFS:
        w, l = wins(D, a, b)
        m = D[(D.A == a) & (D.B == b) & (D.disease == "MACRO")].iloc[0]
        md.append(f"- vs {b}：巨集 Δ {fs(m.delta)} [{fs(m.ci_lo)}, {fs(m.ci_hi)}]，p {pf(m.p)}。"
                  f"HoloCT 顯著勝（{len(w)}）：{'、'.join(w) or '無'}。顯著負（{len(l)}）：{'、'.join(l) or '無'}。")
    md.append("")

md.append("## 2. 年齡配對 AUROC（AgeM，±2 歲）與 95% CI\n")
MS = ["HoloCT", "HoloCT_bin", "RADAR_LR", "RADAR-5mm", "opt6"]
AG = A[A.metric == "AgeM"]; AU = A[A.metric == "AUROC"]
md.append("| 疾病 | 陽性數 | " + " | ".join(MS) + " |\n|---|---:|" + "---|" * len(MS))
for z in ORDER:
    g = AG[AG.zh == z].set_index("model")
    np_ = "" if pd.isna(g.iloc[0].n_pos) else str(int(g.iloc[0].n_pos))
    md.append(f"| {z} | {np_} | " + " | ".join(f"{f3(g.loc[m].value)} [{f3(g.loc[m].ci_lo)}, {f3(g.loc[m].ci_hi)}]" for m in MS) + " |")
md.append("")
md.append("對照：一般 AUROC 的巨集平均（95% CI）：" + "；".join(
    f"{m} {f3(r.value)} [{f3(r.ci_lo)}, {f3(r.ci_hi)}]" for m in MS for r in [AU[(AU.model == m) & (AU.disease == 'MACRO')].iloc[0]]) + "。\n")
md.append("年齡配對下的 Δ（HoloCT − 參考模型，巨集）：" + "；".join(
    f"vs {b} {fs(r.delta)} [{fs(r.ci_lo)}, {fs(r.ci_hi)}]，p {pf(r.p)}" for b in REFS
    for r in [DA[(DA.A == 'HoloCT') & (DA.B == b) & (DA.disease == 'MACRO')].iloc[0]]) + "。")
for b in REFS:
    w, l = wins(DA, "HoloCT", b)
    md.append(f"- AgeM vs {b}：HoloCT 顯著勝：{'、'.join(w) or '無'}；顯著負：{'、'.join(l) or '無'}。")
md.append("")

md.append("## 3. 晚期融合檢查（探索性，僅供參考）\n")
md.append("> 探索性：融合方式是固定的 50/50 rank average（每個疾病在 dev 內把 HoloCT 和 opt6 的分數各自轉成 rank/n 再平均），"
          "沒有在 dev 上擬合任何權重，也沒有挑選疾病。但這是在 dev 上看的結果，而且 HoloCT 有污染疑慮，所以不能當正式結果。"
          "如果之後要依疾病決定要不要融合，必須在 train OOF 上決定，再到獨立資料上驗證。\n")
F = D[(D.A.str.startswith("Fusion")) & (D.B == "opt6")]; FH = D[(D.A == "Fusion(HoloCT+opt6)") & (D.B == "HoloCT")].set_index("zh")
FA_ = DA[(DA.A == "Fusion(HoloCT+opt6)") & (DA.B == "opt6")].set_index("zh")
md.append("| 疾病 | opt6 | 融合 | Δ 融合 − opt6（95% CI） | Holm p | Δ 融合 − HoloCT | AgeM Δ 融合 − opt6 |\n|---|---:|---:|---|---|---|---|")
for z in ORDER:
    r = F[(F.A == "Fusion(HoloCT+opt6)") & (F.zh == z)].iloc[0]
    hp = "—" if pd.isna(r.p_holm) else pf(r.p_holm)
    md.append(f"| {z} | {f3(r.auc_B)} | {f3(r.auc_A)} | {cell(r)} | {hp} | {fs(FH.loc[z].delta)} | {fs(FA_.loc[z].delta)} [{fs(FA_.loc[z].ci_lo)}, {fs(FA_.loc[z].ci_hi)}] |")
rb = F[(F.A == "Fusion(HoloCT_bin+opt6)") & (F.disease == "MACRO")].iloc[0]
md.append(f"\n用 HoloCT_bin 融合時，巨集 Δ 融合 − opt6 = {fs(rb.delta)} [{fs(rb.ci_lo)}, {fs(rb.ci_hi)}]，結果幾乎相同。")
w, l = wins(D, "Fusion(HoloCT+opt6)", "opt6")
md.append(f"- 融合後顯著提升（Holm）：{'、'.join(w) or '無'}。顯著下降：{'、'.join(l) or '無'}。")
md.append("- 解讀：不分疾病一律 50/50 融合，巨集平均反而下降，因為 HoloCT 在多數疾病明顯較弱（例如食道裂孔疝氣接近隨機）。"
          "只有 HoloCT 本身就不輸 opt6 的肺實質類疾病（肺塌陷、肺結節、肺浸潤、實質化）融合後有增益，代表 HoloCT 在這幾類帶有和 opt6 互補的資訊。"
          "不過 HoloCT 可能在 train 看過這些 dev 病例，這些增益可能被高估，要謹慎看待。\n")

md.append("## 檔案\n")
md.append("- `delta_auroc.csv`：所有成對 ΔAUROC（A − B）、CI、p、Holm p、勝負旗標；包含 HoloCT / HoloCT_bin 對三個參考模型，以及融合的比較。")
md.append("- `delta_agematched_auroc.csv`：同上，指標為 AgeM。")
md.append("- `auroc_and_agematched_with_ci.csv`：每個模型、每個疾病與巨集的 AUROC 和 AgeM（含 bootstrap CI）。")
md.append("- `boot_arrays.npz`：bootstrap 分布 [2000, 18]，鍵為 `auc|模型`、`agem|模型`。")
md.append("- `src/holoct_stats.py`、`src/make_report.py`、`run.log`。")
open(OUT + "/report.md", "w").write("\n".join(md) + "\n")
print("report written")
