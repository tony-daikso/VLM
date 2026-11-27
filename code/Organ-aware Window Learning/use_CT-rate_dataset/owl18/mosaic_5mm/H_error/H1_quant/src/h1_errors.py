"""Q1: thresholds (train OOF; Youden + sens 80%) and FP/FN/TP/TN lists for D_best, s5 (and MIL where available).
Writes shared/errors/errors_D_best_{oof,dev}.csv, thresholds.json, README.md; H1 work/master_h1.pkl."""
import json, sys
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/H_error/H1_quant/src")
from h1_common import *
guard()

M = load()
M.to_pickle(H1 + "/work/master_h1.pkl")
tr = M[(M.split == "train") & M.y.notna()]
TH = {}
for m in ("D", "s5", "MIL"):
    t = tr[tr[m].notna()]
    TH[m] = thresholds(t.y.values, t[m].values)
    TH[m]["n_pos"] = int(t.y.sum()); TH[m]["n_neg"] = int((t.y == 0).sum()); TH[m]["auroc"] = auroc(t.y, t[m])
TH["MIL"]["source"] = M.attrs["mil_src"]
for m in TH:
    t = tr[tr[m].notna()]
    for k in ("youden", "sens80"):
        c = cat(t.y.values, t[m].values, TH[m][k])
        TH[m][k + "_sens"] = float((c == "TP").sum() / ((c == "TP").sum() + (c == "FN").sum()))
        TH[m][k + "_spec"] = float((c == "TN").sum() / ((c == "TN").sum() + (c == "FP").sum()))
        TH[m][k + "_counts"] = {z: int((c == z).sum()) for z in ("TP", "FN", "FP", "TN")}
json.dump(TH, open(ERR + "/thresholds.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(TH, indent=1, ensure_ascii=False))

trall = M.split == "train"
for sp, fn in (("train", "errors_D_best_oof.csv"), ("dev", "errors_D_best_dev.csv")):
    X = M[M.split == sp].copy()
    y = X.y.fillna(-1).values
    out = pd.DataFrame(index=X.index)
    out["split"] = X.split; out["fold"] = X.fold; out["patient_id"] = X.patient_id
    out["label"] = X.y; out["status"] = X.status; out["neg_type"] = X.neg_type
    for m, nm in (("D", "D_best"), ("s5", "s5"), ("MIL", "MIL")):
        s = X[m].values
        out[f"score_{nm}"] = s
        # rank among train OOF labelled rows (1 = highest); dev ranked against the train OOF distribution
        ref = np.sort(tr[m].dropna().values)
        out[f"rank_{nm}"] = np.where(np.isnan(s), np.nan, len(ref) - np.searchsorted(ref, s, "right") + 1)
        out[f"pct_{nm}"] = np.where(np.isnan(s), np.nan, np.searchsorted(ref, s, "right") / len(ref))
        for k in ("youden", "sens80"):
            c = np.where(np.isnan(s), "", cat(y, np.nan_to_num(s, nan=-1e9), TH[m][k]))
            c = np.where((y == -1) & ~np.isnan(s), "excluded", c)
            out[f"cat_{nm}_{k}"] = c
    out["age"] = X.age; out["sex"] = X.sex; out["lung_ml_5mm"] = X.lung_raw_ml.round(1)
    out["whole_p50_hu"] = X.whole_p50; out["laa950"] = X.whole_laa950; out["R_sd"] = X.h_R_sd; out["res_mad"] = X.h_res_mad
    out["manufacturer"] = X.manufacturer; out["kernel"] = X.kernel
    out["template"] = X.template; out["sev"] = X.sev; out["rep_kw_strong"] = X.rep_kw_strong; out["rep_covid"] = X.rep_covid
    for f in ("lung_opacity", "emphysema", "interlobular_septal_thickening", "peribronchial_thickening", "consolidation"):
        out["y_" + f] = X["y_" + f]
    out["n_lung_other"] = X.n_lung_other
    out.index.name = "volume_name"
    out.to_csv(ERR + "/" + fn, float_format="%.6g")
    print(fn, len(out), out[[c for c in out.columns if c.startswith("cat_D_best")]].apply(pd.Series.value_counts).to_dict())

c = TH["D"]
README = f"""# shared/errors（H1 組產出；H2 讀報告文字、H3 看影像時共用）

只用 5 mm 產物和文字／中繼資料。test_locked 與官方 valid 都沒有讀。

## 檔案
- `errors_D_best_oof.csv`：train 全部 21,484 例（5-fold OOF，主證據）。
- `errors_D_best_dev.csv`：dev 2,384 例（只看方向；門檻沿用 train OOF 的門檻，不在 dev 上重新決定）。
- `thresholds.json`：各模型的門檻、敏感度、特異度、四類個數。

## 門檻（都在 train OOF 上決定，label 非空的 21,432 例）
| 模型 | AUROC | Youden 門檻 | 敏感度／特異度 | 敏感度 80% 門檻 | 敏感度／特異度 |
|---|---|---|---|---|---|
""" + "\n".join(
    f"| {nm} | {TH[m]['auroc']:.3f} | {TH[m]['youden']:.5g} | {TH[m]['youden_sens']:.3f}／{TH[m]['youden_spec']:.3f} | "
    f"{TH[m]['sens80']:.5g} | {TH[m]['sens80_sens']:.3f}／{TH[m]['sens80_spec']:.3f} |"
    for m, nm in (("D", "D_best"), ("s5", "s5"), ("MIL", "MIL（" + TH["MIL"]["source"] + "）"))) + f"""

- 判定規則：分數 ≥ 門檻判陽性。TP／FN／FP／TN 依 v6 標籤（label＝1：present／probable；0：absent／unmentioned）。
- label 空值（uncertain，只寫 air trapping）類別為 `excluded`。
- D_best 四類個數：Youden {c['youden_counts']}；敏感度 80% {c['sens80_counts']}。

## 欄位
- `volume_name, split, fold, patient_id`：fold 依 split.csv，dev＝-1。
- `label, status, neg_type`：v6 標籤、v6 原文狀態（present／probable／absent／unmentioned／uncertain）、A 組陰性類型（整體正常句／未提及／明確否認）。
- `score_D_best`：D_best 校準分數（s5＋肺密度＋異質性＋年齡性別，stacker 機率）。`score_s5`：opt6 final 5 mm 校準分數（對照）。`score_MIL`：F_MIL 的 logit。
  - MIL 來源見 thresholds.json 的 `MIL.source`：`full`＝shared/scores/F_MIL_oof.csv（全 train 5-fold OOF）；dev 欄在 F_MIL_dev.csv 出現前為空值。
- `rank_*`：在 train OOF（label 非空）中的名次，1＝最高分。dev 列是放進 train OOF 分布中的名次。`pct_*`：分位（0–1，越大越像陽性）。
- `cat_{{模型}}_{{youden|sens80}}`：TP／FN／FP／TN／excluded。
- 協變項：`age, sex, lung_ml_5mm`（5 mm TS mask 肺葉 10–14 體積，mL）、`whole_p50_hu`（全肺 HU 中位數）、`laa950`、`R_sd`（D 組 mh5 殘差離散度）、`res_mad`、`manufacturer, kernel`（CTDATA train_metadata 文字欄）。
- 報告旗標：`template`（陽性制式句）、`sev`（陽性程度字眼）、`rep_kw_strong`（陰性報告有 mosaic／air trapping 字眼）、`rep_covid`（報告有 COVID／病毒性肺炎字眼）。
- 伴隨 v6 標籤：`y_lung_opacity`（肺浸潤）、`y_emphysema`（肺氣腫）、`y_interlobular_septal_thickening`（小葉間隔增厚）、`y_peribronchial_thickening`（支氣管周圍增厚）、`y_consolidation`（實質化）；`n_lung_other`：其他肺部 v6 陽性數。

## 建議用法
- 「硬 FP」：`cat_D_best_sens80=='FP'` 且 `rank_D_best` 小（高分陰性）。「硬 FN」：`cat_D_best_youden=='FN'` 且 `rank_D_best` 大。
- 比較 D_best 與 s5：兩者同為 FP／FN 的是穩定錯誤；只有 s5 錯、D_best 對的，是密度／異質性／年齡性別修正掉的部分。
"""
open(ERR + "/README.md", "w").write(README)
print("done")
