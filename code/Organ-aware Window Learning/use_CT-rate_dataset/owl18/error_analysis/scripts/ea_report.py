"""Render owl18/error_analysis/report.md (one section per class, ordered by dev AUROC ascending) + per_class_metrics.csv."""
import json, os, sys
import pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from narratives import N
LOC = sys.argv[1]; OUT = os.path.join(LOC, "error_analysis")
F = list(N.keys())
R = {f: json.load(open(os.path.join(OUT, "tables", f + ".json"))) for f in F}
NQ = pd.read_csv(os.path.join(OUT, "tables", "negatives_quality.csv"))
MT = pd.read_csv(os.path.join(OUT, "tables", "mt_negation_suspects.csv"))
order = sorted(F, key=lambda f: R[f]["dev"]["auc"])

def r3(x):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "–"
    return f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}"
def pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100*x:.0f}%"

ST = {"present": "present", "probable": "probable", "absent": "absent", "unmentioned": "unmentioned", "uncertain(遮罩)": "uncertain（遮罩，不計入）"}
L = []
w = L.append
w("# CT-RATE 18 類：stack_radar5_owl3 逐疾病錯誤分析")
w("")
w("模型：OWL＋RADAR 堆疊（`stack_radar5_owl3`，Platt 校正後的分數），OOF macro AUROC .852、dev .850。")
w("協定：所有錯誤分析、抽樣、分層都以 **train 5-fold OOF（21,484 例）** 為主；dev（2,384 例）只用來確認彙總數字（同一個 OOF 門檻、同樣的分層），沒有逐例檢視或挑選；test_locked 完全沒讀。")
w("門檻 t_f1＝在 OOF 上讓 F1 最大的門檻，dev 直接沿用。AUROC 的子群算法＝該子群的陽性對全部陰性。年齡配對 AUROC＝依 5 歲分組，在組內計算 AUROC 後加權平均。")
w("抽查：每類取 OOF 分數最高的陰性 30 例（FP）與分數最低的陽性 30 例（FN），讀 v6 引句與原始報告中含關鍵字的句子，人工判斷屬於標籤錯誤、無法判定或模型錯誤（csv 在 `samples/`）。")
w("")
w("## 全域發現（18 類共通）")
w("")
w("1. **校正良好，換門檻不會提高 AUROC**：OOF ECE 都在 ≤.01，校正斜率約 1.00。t_f1 只是在敏感度與特異度之間取捨。肺結節的盛行率約 50%，t_f1 落在敏感度 .92、特異度 .24，不適合作為操作點。")
w("2. **年齡捷徑普遍存在**：17／18 類的 FP 平均年齡比 TN 高 10–25 歲；在陰性例中，分數與年齡的 Spearman 為 .48–.79（肺結節 .20 除外）。動脈壁鈣化與冠狀動脈鈣化只用年齡的 AUROC 就有 .92／.89，年齡配對後模型只剩 .786／.765。高信心 FN 幾乎都是 20–40 歲、寫著 minimal／mild 的輕微病灶。")
w("3. **unmentioned 弱陰性的影響有一部分其實是年齡混淆**：肺部 10 類的 absent 幾乎都來自「雙肺正常」這類整體陰性句（病人年輕、健康）。原始 AUROC 中，陽性對 absent 明顯高於對 unmentioned，但年齡配對後，肺氣腫、纖維化後遺症、支氣管擴張的差距大多消失；支氣管周圍增厚（.827 對 .716）、小葉間隔增厚（.959 對 .808）、實質化（.923 對 .807）、肺塌陷（.731 對 .693）仍有明顯差距，這些類的 unmentioned 中確實混有未報告的陽性（詳見 `tables/negatives_quality.csv`）。")
w("4. **LLM（v6）標籤本身的錯誤率很低**：抽查 FN 中，引句明確且標籤正確的占大多數。系統性錯誤集中在 3 處：(a) 機器翻譯丟失否定，例如「Active infiltration or mass lesion is detected」「Contusion, pleural effusion or pneumothorax is observed」，全樣本中疑似例約 50 例，集中在肺浸潤、實質化、肋膜積液的 FN 尾端；(b) review_flags 標記的肺浸潤陽性 1,959 例（AUROC .851，未標記 .870）與實質化陽性 117 例（.790 對 .898）；(c) 鈣化類的 uncertain（只寫 atherosclerosis 或 plaque）其實多數是鈣化（平均分數接近陽性）。")
w("5. **只寫在 Impression** 的陽性很少（每類 ≤345 例），敏感度與 Findings 有寫的相近，沒有系統性問題。probable 的例數很少（醫療器材 166 例、肺氣腫 86 例、肺塌陷 73 例），其中肺氣腫的 probable（只寫 bulla）AUROC .689，比 present 低。")
w("6. **影像條件沒有一致的掉分**：切片厚度、廠牌、顯影都沒有。例外是肺結節在 Philips A／B 平滑 kernel 的 AUROC 為 .63–.64（dev 也低），以及支氣管周圍增厚在 Siemens 與 0.8–1.25mm 切片的 AUROC 為 .72（dev 也低）。")
w("7. **基底模型資訊高度重疊**：8 個基底中，留一移除任何一個後重新堆疊，AUROC 只降 ≤.003。肺浸潤、實質化、小葉間隔、鈣化兩類、肺結節以 RADAR 為主；心臟、心包膜、裂孔疝氣、馬賽克以 OWL 為主。E1 單一窗位都不比多窗好，縱膈窗在肺部類別最差。結論：再加同類特徵的基底不會有幫助，要補的是新的資訊（定量 HU、局部高解析度、覆蓋缺口）。")
w("")
w("## 每類結果（依 dev AUROC 由低到高）")
w("")
rows_csv = []
for i, f in enumerate(order, 1):
    x = R[f]; n = N[f]; d = x["dev"]; c = x["conf"]; dc = d["conf"]
    nq = NQ[(NQ.split == "oof") & (NQ.f == f)].iloc[0]; nqd = NQ[(NQ.split == "dev") & (NQ.f == f)].iloc[0]
    w(f"### {i}. {x['zh']}（`{f}`）")
    w("")
    w(f"**一句話**：{n['tag']}")
    w("")
    w("**1. 混淆與門檻**")
    w("")
    w("| | n | 陽性 | AUROC | PR-AUC | t_f1 | 敏感度 | 特異度 | PPV | ECE | 年齡配對 AUROC | 只用年齡 AUROC |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    w(f"| OOF | {x['n']} | {x['npos']} | {r3(x['auc'])} | {r3(x['prauc'])} | {r3(x['t_f1'])} | {r3(c['sens'])} | {r3(c['spec'])} | {r3(c['ppv'])} | {r3(x['calib']['ece'])} | {r3(x['age_matched_auc'])} | {r3(x['age_auc'])} |")
    w(f"| dev | {d['n']} | {d['npos']} | {r3(d['auc'])} | {r3(d['prauc'])} | 沿用 OOF | {r3(dc['sens'])} | {r3(dc['spec'])} | {r3(dc['ppv'])} | {r3(d['calib']['ece'])} | – | – |")
    w("")
    w(f"校正斜率 {x['calib']['slope']:.2f}、截距 {x['calib']['intercept']:+.3f}（沒有偏差）。dev 自己的最佳 F1 門檻為 {r3(d['t_f1_dev_own'])}，和 OOF 門檻 {r3(x['t_f1'])} 相近。遮罩（uncertain）{x['masked']} 例。")
    w("")
    w("**2. 標籤品質**")
    w("")
    w("| v6 狀態 | 例數 | 平均分數 | ≥t_f1 比例 |")
    w("|---|---|---|---|")
    for s in x["status_rows"]:
        w(f"| {ST.get(s['status'], s['status'])} | {s['n']} | {r3(s['mean'])} | {pct(s['above_t'])} |")
    w("")
    def g(row, k): return row.get(k) if k in row and not pd.isna(row.get(k)) else None
    w("| 陽性對比的陰性組 | 陰性例數 | AUROC（OOF） | 年齡配對（OOF） | AUROC（dev） | 年齡配對（dev） |")
    w("|---|---|---|---|---|---|")
    for k, nm in [("absent_specific", "明確否認本病（引句含本病關鍵字）"), ("absent_blanket", "整體陰性句（如「雙肺正常」）"), ("unmentioned", "unmentioned（弱陰性）")]:
        w(f"| {nm} | {int(nq['n_' + k])} | {r3(g(nq, 'auc_' + k))} | {r3(g(nq, 'amauc_' + k))} | {r3(g(nqd, 'auc_' + k))} | {r3(g(nqd, 'amauc_' + k))} |")
    w("")
    w("| 陽性子群 | 例數 | 敏感度@t_f1 | AUROC（對全部陰性） |")
    w("|---|---|---|---|")
    for s in x["sub_label"]:
        if s["npos"]:
            w(f"| {s['group']} | {s['npos']} | {r3(s.get('sens'))} | {r3(s.get('auc'))} |")
    mt = MT[(MT.split == "oof") & (MT.zh == x["zh"])]
    mtn = int(mt.n_sus.iloc[0]) if len(mt) else 0
    w("")
    w(f"dev 確認：輕度字眼陽性 {d['sens_mild'][0]} 例，敏感度 {r3(d['sens_mild'][1])}；其餘陽性 {d['sens_nonmild'][0]} 例，敏感度 {r3(d['sens_nonmild'][1])}。只寫在 Impression 的陽性 {d['sens_imp_only'][0]} 例，敏感度 {r3(d['sens_imp_only'][1])}。疑似機器翻譯丟失否定的陽性（OOF，規則偵測）：{mtn} 例。")
    w("")
    w(f"**抽查（FP 前 30、FN 後 30）**：{n['review']}")
    w("")
    w("**3. 依疾病 detail 分層（陽性子型對全部陰性）**")
    w("")
    for k, rows in x["detail"].items():
        w(f"- {k}：" + "；".join(f"{r_['group']}（n={r_['npos']}，敏感度 {r3(r_.get('sens'))}，AUROC {r3(r_.get('auc'))}）" for r_ in rows[:8] if r_["npos"] >= 10))
    w(f"- dev 確認（{list(x['detail'].keys())[0]}，敏感度@OOF 門檻）：" + "；".join(f"{k}（n={v[0]}，{r3(v[1])}）" for k, v in d["detail0"].items() if v[0] >= 10))
    w("")
    w("**4. 影像條件與人口分層**（AUROC；陽性 ≥30 才計算；括號內為 dev AUROC，dev 陽性 ≥15 才計算）")
    w("")
    for k in ["切片厚度(ZSpacing mm)", "平面解析度(mm)", "kernel 分組", "kernel", "廠牌", "年齡", "性別", "顯影劑(報告 Technique)"]:
        rr = [r_ for r_ in x["strata"][k] if r_["npos"] >= 30]
        if not rr: continue
        w(f"- {k}：" + "；".join(f"{r_['group']} {r3(r_['auc'])}（{r3(r_.get('dev_auc'))}）敏感度 {r3(r_['sens'])}" for r_ in rr))
    w("")
    w("**5. 共病混淆與年齡**")
    w("")
    w(f"- FP 平均年齡 {x['age_fp_tn'][0]:.1f}、TN 平均年齡 {x['age_fp_tn'][1]:.1f}；在陰性例中分數與年齡的 Spearman 為 {r3(x['sp_age_neg'])}。")
    w("- FP 相對 TN 盛行比最高的其他疾病：" + "；".join(f"{c_['other']} {c_['p_fp']:.2f} 對 {c_['p_tn']:.2f}（{c_['lift']:.1f} 倍，分數 Spearman {r3(c_['score_rho'])}）" for c_ in x["comorb"][:4]))
    w(f"- FP 中至少有一個上述前 3 名疾病為陽性的比例 {pct(x['fp_with_top3_comorb'])}（TN 為 {pct(x['tn_with_top3_comorb'])}）；每例其他陽性疾病數 FP {x['other_cnt_fp_tn'][0]:.1f}、TN {x['other_cnt_fp_tn'][1]:.1f}。")
    w(f"- FP 的 v6 狀態：" + "、".join(f"{k} {pct(v)}" for k, v in x["fp_status"].items()) + f"；FP 報告中有未被否定的本病關鍵字句的比例 {pct(x['fp_kw_rate'])}（TN 抽樣為 {pct(x['tn_kw_rate'])}）。")
    w("")
    w("**6. 基底模型貢獻**（重新做巢狀 5-fold 堆疊；留一移除＝拿掉該基底後 AUROC 下降多少；係數＝全 train 堆疊器的標準化係數）")
    w("")
    w(f"堆疊重算 OOF {r3(x['stack_recv_auc'])}；只用 RADAR 5 個 {r3(x['radar_only_auc'])}；只用 OWL 3 個 {r3(x['owl_only_auc'])}。")
    w("")
    w("| 基底 | OOF AUROC | dev AUROC | 留一移除後下降 | 堆疊係數 |")
    w("|---|---|---|---|---|")
    for b in x["bases"]:
        w(f"| {b['base']} | {r3(b['oof_auc'])} | {r3(b.get('dev_auc'))} | {r3(b.get('loo_drop'))} | {r3(b.get('coef_std'))} |")
    w("")
    w(f"**主要失分原因**：{n['cause']}")
    w("")
    w("**優化建議（依優先順序）**")
    w("")
    w("| # | 建議 | 預期增益（本類 AUROC，推估） | 成本 |")
    w("|---|---|---|---|")
    for j, (a, b, c_) in enumerate(n["recs"], 1):
        w(f"| {j} | {a} | {b} | {c_} |")
    w("")
    rows_csv.append(dict(finding=f, zh=x["zh"], oof_auc=x["auc"], dev_auc=d["auc"], oof_prauc=x["prauc"], dev_prauc=d["prauc"], t_f1=x["t_f1"],
                         oof_sens=c["sens"], oof_spec=c["spec"], dev_sens=dc["sens"], dev_spec=dc["spec"], ece=x["calib"]["ece"],
                         age_matched=x["age_matched_auc"], age_only=x["age_auc"], sp_age_neg=x["sp_age_neg"],
                         am_pos_vs_blanket_absent=g(nq, "amauc_absent_blanket"), am_pos_vs_unmentioned=g(nq, "amauc_unmentioned"),
                         radar_only=x["radar_only_auc"], owl_only=x["owl_only_auc"]))
w("## 檔案")
w("")
w("- `tables/<finding>.json`：每類完整數字（含 dev 確認值）；`tables/negatives_quality.csv`：陰性分組與年齡配對；`tables/mt_negation_suspects.csv`：疑似機器翻譯丟失否定的陽性數；`tables/oof_score_spearman.csv`、`tables/oof_label_corr.csv`：分數與標籤的相關矩陣；`tables/per_class_metrics.csv`：總表數字。")
w("- `samples/<finding>_fp_fn.csv`：train OOF 中 FP 前 30 與 FN 後 30（只有 train，沒有 dev 或 test）。")
w("- 程式：`scripts/`（ea_compute.py、ea_negatives.py、ea_report.py、narratives.py）。")
open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n")
pd.DataFrame(rows_csv).to_csv(os.path.join(OUT, "tables", "per_class_metrics.csv"), index=False)
print("ok", order)
