"""Render owl18/error_analysis/summary.md: one 18-row table + cross-class prioritised action plan."""
import os, sys, json
import pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from narratives import N
LOC = sys.argv[1]; OUT = os.path.join(LOC, "error_analysis")
M = pd.read_csv(os.path.join(OUT, "tables", "per_class_metrics.csv")).set_index("finding")
def r3(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}".replace("0.", ".", 1)

# primary ● / secondary ○ : 標籤雜訊, 小病灶, 影像條件, 共病混淆/年齡, 特徵不足
C = {
 "lung_nodule":                     ("○", "●", "○", "", "●"),
 "pulmonary_fibrotic_sequela":      ("○", "●", "", "●", "○"),
 "atelectasis":                     ("○", "●", "", "●", ""),
 "bronchiectasis":                  ("○", "○", "", "○", "●"),
 "peribronchial_thickening":        ("●", "○", "○", "○", "●"),
 "emphysema":                       ("", "●", "", "○", "●"),
 "hiatal_hernia":                   ("●", "○", "", "○", "○"),
 "mosaic_attenuation_pattern":      ("○", "○", "", "○", "●"),
 "interlobular_septal_thickening":  ("●", "○", "", "○", ""),
 "lung_opacity":                    ("●", "●", "", "", "○"),
 "pericardial_effusion":            ("○", "●", "", "●", "○"),
 "lymphadenopathy":                 ("○", "○", "", "○", "●"),
 "consolidation":                   ("●", "○", "", "○", ""),
 "coronary_artery_wall_calcification": ("○", "●", "", "●", "●"),
 "medical_material":                ("○", "○", "", "", "●"),
 "arterial_wall_calcification":     ("○", "●", "", "●", "●"),
 "cardiomegaly":                    ("", "●", "", "○", "○"),
 "pleural_effusion":                ("○", "○", "", "○", ""),
}
order = M.sort_values("dev_auc").index.tolist()
L = []; w = L.append
w("# CT-RATE 18 類錯誤分析：總表與優化優先順序")
w("")
w("模型 `stack_radar5_owl3`（OOF .852／dev .850）。分析以 train OOF（21,484 例）為主，dev 只確認彙總數字，test_locked 沒碰。逐類細節請見 `report.md`。")
w("● 表示主因，○ 表示次因。「共病／年齡」包含共病混淆與年齡捷徑。預期增益是依子群差距與文獻經驗推估的本類 AUROC 增量，還沒有實測。")
w("")
w("## 18 類總表（依 dev AUROC 由低到高）")
w("")
w("| # | 疾病 | OOF | dev | 年齡配對 | t_f1 敏感度／特異度 | 標籤雜訊 | 小病灶 | 影像條件 | 共病／年齡 | 特徵不足 | 一句話 | 首要建議（預期增益；成本） | 次要建議（預期增益；成本） |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for i, f in enumerate(order, 1):
    m = M.loc[f]; n = N[f]; c = C[f]
    r1 = n["recs"][0]; r2 = n["recs"][1] if len(n["recs"]) > 1 else None
    w(f"| {i} | {m.zh} | {r3(m.oof_auc)} | {r3(m.dev_auc)} | {r3(m.age_matched)} | {r3(m.oof_sens)}／{r3(m.oof_spec)} | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[4]} | {n['tag']} | {r1[0]}（{r1[1]}；{r1[2]}） | " + (f"{r2[0]}（{r2[1]}；{r2[2]}）" if r2 else "–") + " |")
w("")
w("## 跨類優化計畫（依 CP 值排序）")
w("")
w("很多建議其實是同一個工作包，可以一次改善多類。macro 增益＝各類推估增益加總後除以 18。")
w("")
w("| 優先 | 工作包 | 受益類別（本類推估增益） | 預期 macro 增益 | 成本 | 備註 |")
w("|---|---|---|---|---|---|")
P = [
 ("1", "**HU 定量特徵包**（只需 CPU，用現有 TS 遮罩）：肺葉 LAA%-950／-910、Perc15、HU 直方圖（毛玻璃帶、實質化帶、標準差與四分位距）；主動脈與冠狀動脈 HU≥130 鈣化體素與 Agatston 近似；心包膜殼層與肋膜腔 0–30 HU 液體厚度；HU>2,000 的金屬與乳房矽膠；心胸比與心臟體積",
  "肺氣腫 +.03–.06、心包膜積液 +.02–.04、醫療器材 +.02–.03、馬賽克 +.02–.03、動脈與冠狀動脈鈣化各 +.01–.02（年齡配對 +.05 以上）、實質化與肺浸潤各 +.01–.02、心臟肥大 +.005–.01",
  "+.008–.013", "低（24k 例約半天 CPU；遮罩在 CT-rate `/media/daikso/Tony/CT-rate/owl18/masks`）", "與年齡無關的物理量，最直接對抗年齡捷徑；test_locked 也要用同一支程式抽"),
 ("2", "**標籤清理包**（只用文字規則或 LLM 重判，不用模型分數）：機器翻譯否定丟失（約 50 例）；肺浸潤 review_flags 1,959 例與實質化 117 例、肺結節 114 例重判；鈣化類 uncertain（1,214／1,049 例）改軟標籤 0.7；肺塌陷在合併中量以上積液時遮罩；「interlobar fissure」與「suspicious」修正；冠狀動脈有支架或 CABG 時遮罩",
  "肺浸潤 +.01–.015、實質化 +.01–.02、肺塌陷 +.01–.02、鈣化兩類各 +.005–.01、肋膜積液 +.002–.004",
  "+.003–.004", "極低（規則加上約 3k 例 LLM 重判）", "規則必須只看文字，並在碰 test_locked 前定案；評估時新舊標籤都要報告"),
 ("3", "**unmentioned 弱陰性降權或 PU learning**（針對常漏報的類別）",
  "支氣管周圍增厚 +.01–.02、小葉間隔增厚 +.01–.02、食道裂孔疝氣 +.005–.01、支氣管擴張 +.01、肺塌陷（併入 2）",
  "+.002–.003", "低（改損失函數權重後重訓分類頭）", "另外報告「陽性對明確陰性」與年齡配對 AUROC 作為次要指標"),
 ("4", "**結節偵測特徵**（TS lung_nodules 已在 3080 上跑）：各肺葉的顆數、最大徑、體積、最大機率",
  "肺結節 +.03–.06（≥5mm 為主）", "+.002–.003", "中（GPU 已在跑，之後只需 CPU）", "最差類別最直接的解法；≤4mm 部分受標籤上限限制"),
 ("5", "**逐肺葉輸出與左右不對稱頭＋年齡平衡取樣**（用現有 OWL 單元特徵）",
  "纖維化後遺症 +.02–.03、肺塌陷 +.01–.02、肺結節與肺氣腫 +.005–.01；<40 歲敏感度明顯上升",
  "+.003–.004", "低", "對整體 AUROC 增益有限，但能修正「年輕加輕微病灶就漏判」這個系統性失誤"),
 ("6", "**氣道分割特徵**（TS lung_vessels 的支氣管樹）：支氣管與伴行動脈比值、周邊氣道數、管壁厚度",
  "支氣管擴張 +.04–.07、支氣管周圍增厚 +.04–.06、纖維化後遺症 +.005",
  "+.005–.007", "中偏高（24k 例 GPU 分割約 2–3 天）", "A6000 GPU 目前有其他工作，可排在 3080 的 TS 結節之後"),
 ("7", "**補覆蓋缺口的新單元**：腋下、鎖骨上、上腹部（腹腔動脈旁），以及食道裂孔區幾何量（胃食道交界相對裂孔的高度）",
  "淋巴結腫大 +.02–.03、食道裂孔疝氣 +.03–.05、醫療器材（與 1 的金屬特徵部分重疊）",
  "+.003–.004", "中（要重抽部分單元的 OWL 特徵）", ""),
 ("8", "**高解析度肺葉 patch MIL**（1–1.5mm、64³ patch、top-k 池化）",
  "肺結節 +.02–.04、肺浸潤 +.01–.02、肺氣腫與 paraseptal +.01–.02",
  "+.003", "高（重抽特徵加重訓）", "建議等 1–4 做完、確認剩餘差距後再決定"),
 ("9", "**kernel 條件化標準化**（per-kernel z-score 或把 kernel 當條件輸入）",
  "支氣管周圍增厚（Siemens／1mm 子群 +.03）、肺結節（平滑 kernel 子群）", "+.001", "低", ""),
 ("–", "**換門檻**", "所有類別的 AUROC 都不變", "0", "極低", "18 類校正良好（ECE ≤.01）；依用途改用固定特異度或 Youden，肺結節不要用 t_f1"),
]
for p in P:
    w("| " + " | ".join(p) + " |")
w("")
w("如果 1–5（低成本工作包）全部做完，推估 macro 增益約 +.015–.025（各包之間有重疊，所以不是直接相加），也就是 OOF 從 .852 提高到約 .87。最差 6 類中，肺氣腫、支氣管擴張、支氣管周圍增厚預期改善最多；肺結節要等 4 和 8；纖維化後遺症天花板最低（主要是標籤與年齡問題，即使改善也可能只到約 .74）。")
w("")
w("## 方法學提醒")
w("")
w("- 年齡捷徑：模型在高齡族群會過度預測、在年輕族群漏判。整體 AUROC 會掩蓋這一點，建議之後每次實驗都另外報告年齡配對 AUROC（本分析的 `age_matched`）。")
w("- 標籤清理會同時改變評估標籤。清理規則只看文字，必須在 test_locked 評估前定案，並同時報告舊標籤上的數字，避免高估。")
w("- 推估增益沒有實測；我沒有訓練任何新模型（只在 CPU 上重做堆疊器的留一移除分析，沒有產生新的預測模型）。")
w("- dev 確認：所有主要發現（子型掉分、輕度敏感度、陽性對 absent 與 unmentioned 的差距、平滑 kernel 與 Siemens 掉分、各類 AUROC）在 dev 上方向一致，詳見 `report.md` 各節的 dev 欄位。")
open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
print("ok")
