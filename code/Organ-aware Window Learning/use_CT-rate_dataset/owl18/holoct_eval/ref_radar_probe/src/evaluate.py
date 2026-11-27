#!/usr/bin/env python3
"""ref_radar_probe: dev metrics for the raw RADAR probes (+ existing U3 5 mm RADAR heads for context).

Per class: AUROC (ties 0.5), patient-level bootstrap 95% CI (1000), age-matched AUROC (positives vs negatives with
|age diff| <= 2 y, ties 0.5) with CI (200) -- the functions are imported verbatim from holoct_eval.py (copied into src/).
Macro = mean over the 18 classes; its CI = percentile of the per-replicate macro (same bootstrap weights).
Labels: v6_1 (owl18/labels_disease18_v6_1.csv, primary, = training labels); v6 (holoct_eval/data_dev5mm/dev_labels.csv, what
the HoloCT run is scored on) reported as point AUROC for cross-check.  Dev only.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import holoct_eval as HE  # noqa: E402
import holoct_prompts as HP  # noqa: E402

O = "/media/daikso/Tony/CT-rate/owl18"
R = f"{O}/holoct_eval/ref_radar_probe"
F = HP.DISEASE_KEYS
MODELS = {
    "RADAR-LR（全特徵）": f"{R}/out/lr_full/dev_scores.csv",
    "RADAR-MLP（全特徵）": f"{R}/out/mlp_full/dev_scores.csv",
    "RADAR-LR（whole_emb）": f"{R}/out/lr_whole/dev_scores.csv",
    "RADAR-MLP（whole_emb）": f"{R}/out/mlp_whole/dev_scores.csv",
    "U3 lin_gate（既有）": f"{O}/all5mm/heads/U3_radar_base/out5mm/lin_gate/dev_scores.csv",
    "U3 mlp_gate（既有）": f"{O}/all5mm/heads/U3_radar_base/out5mm/mlp_gate/dev_scores.csv",
}
NB, NB_AGE = 1000, 200

sp = pd.read_csv(f"{O}/split.csv")
dev = sp[sp.split == "dev"].set_index("volume")
ids = dev.index.to_numpy()
age = dev.age.to_numpy(float)
L61 = pd.read_csv(f"{O}/labels_disease18_v6_1.csv").set_index("volume").loc[ids, F]
L6 = pd.read_csv(f"{O}/holoct_eval/data_dev5mm/dev_labels.csv").set_index("case_id").reindex(ids)[F]
boot = HE.Boot(dev.patient_id.astype(str).to_numpy(), NB, seed=0)
one = np.ones(len(ids))

rows, macro = [], []
for name, path in MODELS.items():
    if not os.path.exists(path):
        print("skip (missing)", name, path)
        continue
    S = pd.read_csv(path).set_index("volume").reindex(ids)
    assert S[F].notna().all().all(), f"{name}: missing dev scores"
    bs_cls, am_cls, am_bs_cls = [], [], []
    for k in F:
        y = L61[k].to_numpy(float)
        s = S[k].to_numpy(float)
        r = HE.metric(y, s, age, boot, NB_AGE)
        m = ~np.isnan(y)
        bs_cls.append([HE.wauc(y[m], s[m], W[m]) for W in boot.W])
        am_bs_cls.append([HE.age_matched_auc(y[m], s[m], age[m], W[m]) for W in boot.W[:NB_AGE]])
        y6 = L6[k].to_numpy(float)
        m6 = ~np.isnan(y6)
        r["auroc_v6"] = HE.wauc(y6[m6], s[m6], one[m6])
        rows.append({"model": name, "disease": k, "zh": HP.DISEASE_ZH[k], **r})
    bs_cls, am_bs_cls = np.array(bs_cls), np.array(am_bs_cls)
    M = pd.DataFrame([x for x in rows if x["model"] == name])
    mb, mab = bs_cls.mean(0), am_bs_cls.mean(0)
    macro.append({"model": name, "macro": M.auroc.mean(), "lo": np.percentile(mb, 2.5), "hi": np.percentile(mb, 97.5),
                  "macro_age_matched": M.age_matched.mean(), "am_lo": np.percentile(mab, 2.5), "am_hi": np.percentile(mab, 97.5),
                  "macro_v6": M.auroc_v6.mean()})
    print(macro[-1], flush=True)

M = pd.DataFrame(rows)
M.to_csv(f"{R}/metrics_dev.csv", index=False)
MA = pd.DataFrame(macro)
MA.to_csv(f"{R}/macro_dev.csv", index=False)


def ci(a, lo, hi):
    return f"{a:.3f} [{lo:.3f}–{hi:.3f}]"


meta = {n: json.load(open(os.path.join(os.path.dirname(p), "meta.json"))) for n, p in MODELS.items() if os.path.exists(p)}
main = [n for n in MODELS if n in meta and not n.startswith("U3")]
L = ["# RADAR encoder 原始分類能力（CT-RATE 模擬 5 mm，dev 2,384 例）", "",
     "- 特徵：`all5mm/features/radar5.h5`（RADAR+ Merlin ckpt 凍結，輸入 a5_prep 5 mm vol5 + 5 mm TS-fast mask；lineage 見 `logs/lineage.json`）",
     "- 訓練：只用 train 21,484 例；超參數 5-fold patient-level CV（split.csv fold）；refit 全 train → dev。test_locked / 官方 valid 從未讀取。",
     "- 標籤：v6_1 18 類二元（NaN=不確定，排除）。CI = patient-level bootstrap 95%（1000 次；age-matched 200 次）。",
     "- age-matched：陽性只和 |年齡差| ≤ 2 歲的陰性比，ties 0.5（同 holoct_eval.py）。",
     "- 全特徵 = whole_emb 256 + 36 器官 organ_emb 256（缺器官補 0）+ 36 個 presence bit = 9,508 維；whole_emb = 只用 256 維全體積向量。",
     "- U3 lin_gate / mlp_gate = 既有 all5mm 5 mm RADAR 單一基礎頭（器官門控、v6 標籤訓練、Spark GPU），僅供對照。", ""]
L += ["## Macro（18 類）", "", "| 模型 | macro AUROC [95% CI] | age-matched macro [95% CI] | macro（v6 標籤） | 選擇 |", "|---|---|---|---|---|"]
for _, r in MA.iterrows():
    mt = meta.get(r.model, {})
    sel = mt.get("chosen") or ("per-class λ" if "chosen_lam" in mt else mt.get("chosen", ""))
    if r.model.startswith("U3"):
        sel = "既有（U3）"
    L.append(f"| {r.model} | {ci(r.macro, r.lo, r.hi)} | {ci(r.macro_age_matched, r.am_lo, r.am_hi)} | {r.macro_v6:.3f} | {sel} |")
L += ["", "## 每類 dev AUROC（v6_1）", ""]
hdr = "| 疾病 | 陽/陰 | " + " | ".join(f"{n} AUROC [CI] | {n} age-matched [CI]" for n in main[:2]) + " | " + \
      " | ".join(n for n in main[2:]) + " | U3 lin_gate | U3 mlp_gate |"
L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
for k in F:
    sub = M[M.disease == k].set_index("model")
    r0 = sub.loc[main[0]]
    cells = [f"{HP.DISEASE_ZH[k]}", f"{r0.n_pos}/{r0.n_neg}"]
    for n in main[:2]:
        r = sub.loc[n]
        cells += [ci(r.auroc, r.lo, r.hi), ci(r.age_matched, r.am_lo, r.am_hi)]
    for n in main[2:] + [x for x in MODELS if x.startswith("U3")]:
        cells.append(f"{sub.loc[n].auroc:.3f}" if n in sub.index else "–")
    L.append("| " + " | ".join(cells) + " |")
L += ["", "## 選到的超參數", ""]
for n in main:
    mt = meta[n]
    if "chosen_lam" in mt:
        L.append(f"- {n}：per-class λ（sklearn C = 1/(λ·n_class)）= " +
                 ", ".join(f"{HP.DISEASE_ZH[k]} {v:g}" for k, v in mt["chosen_lam"].items()) + f"；OOF macro {mt['oof_macro']:.4f}")
    else:
        L.append(f"- {n}：{mt['chosen']}；OOF macro {mt['oof_macro']:.4f}")
open(f"{R}/table.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
