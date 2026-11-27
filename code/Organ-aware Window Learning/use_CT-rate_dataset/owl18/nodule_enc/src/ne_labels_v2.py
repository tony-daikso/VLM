#!/usr/bin/env python3
"""肺結節標籤整理 v2（2026-11-16，使用者決定；只看報告文字）— post-processes nodule3/src/n3_labels.py output.

Input: nodule3/labels/labels_nodule3_<splits>.csv (n3_labels.py; report / v6-quote based). For test_locked later:
  run n3_labels.py --splits test_locked --allow-test-locked first, then this script with --splits test_locked
  --allow-test-locked (NOT run on 11-16).
Rules
  R1 確定 upgrade: positive (present / probable), no size written (size_mm NaN), and a non-negated sentence of the v6
     lung-nodule quotes mentions mass / tumour / metastasis (n3_labels.mass_q) -> cls_v2 = 2 (was 1).
  R2 head-B training target y_def_v2: 1 = cls_v2 == 2; 0 = cls_v2 == 0 or 可能 with size < 5 mm or millimetric /
     tiny wording (subtype "<5 mm（≤4 mm）" / "未寫大小·微小字眼"); NaN (masked, not a negative) = 可能·未寫大小·其他
     (not upgraded by R1) and uncertain.
  y_any (head A) unchanged.  y_dva = 確定 vs absent dedicated target: 1 = cls_v2 == 2, 0 = status absent, else NaN.
Evaluation subsets (fixed): main = 確定 vs absent (v6 status absent);
  secondary: 確定 vs 明確否認結節 (D7b: absent and the v6 lung-nodule quotes contain "nodul" — the quote explicitly
  denies a nodule / nodular lesion; absent quotes that only deny a mass are excluded) and 確定 vs all 陰性 (cls 0).
  (nodule_analysis 11-16 reported D7b n=423 negatives in pilot train because its master table lacked quotes for 91 absent
  rows; with complete quotes the same rule gives 502.)
Outputs: nodule_enc/labels/labels_nodule_v2_<splits>.csv, upgraded_mass_<splits>.csv (per-case list), stats md.
"""
import argparse
import os

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
IN = os.path.join(O, "nodule3", "labels")
OUT = os.path.join(O, "nodule_enc", "labels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--allow-test-locked", action="store_true")
    a = ap.parse_args()
    sp = a.splits.split(",")
    if "test_locked" in sp and not a.allow_test_locked:
        raise SystemExit("test_locked requested without --allow-test-locked")
    tag = "_".join(sp)
    os.makedirs(OUT, exist_ok=True)
    L = pd.read_csv(os.path.join(IN, f"labels_nodule3_{tag}.csv"))
    assert set(L.split) <= set(sp)
    pos = L.status.isin(["present", "probable"])
    nos = pos & L.size_mm.isna()
    up = nos & (L.mass_q == True)  # noqa: E712
    cls = L.cls3.copy()
    cls[up] = 2
    L["cls_v2"] = cls
    L["upgraded_mass"] = up
    L["y_any"] = np.where(L.cls3.isna(), np.nan, (L.cls3 >= 1).astype(float))
    neg_poss = L.subtype.isin(["<5 mm（≤4 mm）", "未寫大小·微小字眼"]) & ~up
    mask_poss = (L.subtype == "未寫大小·其他") & ~up
    yb = np.full(len(L), np.nan)
    yb[(cls == 2).values] = 1
    yb[((cls == 0) | neg_poss).values] = 0
    yb[mask_poss.values] = np.nan
    L["y_def_v2"] = yb
    L["y_dva"] = np.where(cls == 2, 1.0, np.where(L.status == "absent", 0.0, np.nan))
    q = L.quotes.fillna("").str.lower()
    L["absent_deny_nodule"] = (L.status == "absent") & q.str.contains("nodul")
    keep = ["volume", "patient_id", "text_id", "split", "fold", "age", "sex", "status", "cls3", "cls_v2", "upgraded_mass", "subtype",
            "size_mm", "y_any", "y_def_v2", "y_dva", "absent_deny_nodule", "quotes"]
    L[keep].to_csv(os.path.join(OUT, f"labels_nodule_v2_{tag}.csv"), index=False)
    L.loc[up, ["volume", "split", "status", "subtype", "quotes"]].to_csv(os.path.join(OUT, f"upgraded_mass_{tag}.csv"), index=False)
    S = ["# 肺結節標籤 v2 統計\n", "規則見 src/ne_labels_v2.py 開頭說明。\n", "| 項目 | " + " | ".join(sp) + " |", "|---" * (len(sp) + 1) + "|"]
    rows = [("R1 未寫大小＋mass/腫瘤/轉移 → 確定", lambda d: d.upgraded_mass.sum()),
            ("確定（v1）", lambda d: (d.cls3 == 2).sum()), ("確定（v2）", lambda d: (d.cls_v2 == 2).sum()),
            ("頭B 負例（陰性＋≤4 mm＋微小字眼）", lambda d: (d.y_def_v2 == 0).sum()),
            ("頭B 遮罩：可能·未寫大小·其他", lambda d: ((d.subtype == "未寫大小·其他") & ~d.upgraded_mass).sum()),
            ("頭B 遮罩：uncertain", lambda d: d.cls3.isna().sum()),
            ("absent", lambda d: (d.status == "absent").sum()),
            ("absent·明確否認結節（D7b 負例）", lambda d: d.absent_deny_nodule.sum()),
            ("陰性（absent＋unmentioned）", lambda d: (d.cls_v2 == 0).sum())]
    for nm, f in rows:
        S.append(f"| {nm} | " + " | ".join(str(int(f(L[L.split == s]))) for s in sp) + " |")
    open(os.path.join(OUT, f"label_v2_stats_{tag}.md"), "w", encoding="utf-8").write("\n".join(S) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    main()
