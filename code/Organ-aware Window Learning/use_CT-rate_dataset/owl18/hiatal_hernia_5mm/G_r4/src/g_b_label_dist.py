#!/usr/bin/env python3
"""G_r4 heads_b (a): label distribution -> heads_b/label_dist.txt (train / dev; test_locked never opened)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g_b_common as GC  # noqa: E402

D = GC.load_rows()
os.makedirs(GC.OUT, exist_ok=True)
L = []
p = L.append
p("食道裂孔疝氣 (hiatal_hernia) 標籤分布 — G_r4 heads_b (a)")
p("來源：A_baseline/baseline_scores.csv（label、split、fold）、U5 data5mm/opt6_aux_traindev.csv 的 st_hiatal_hernia（v6 狀態，"
  "肺結節 R4 head 讀的同一份）、A_baseline/work/strata_cols.csv（大小／型別，報告文字規則）。test_locked 未開啟。")
p("")
p("1. v6 狀態 × split（present、probable 為 label=1）")
t = pd.crosstab(pd.Series(D.status, name="v6 狀態"), pd.Series(D.S, name="split"), margins=True)
p(t.to_string())
for s in ("train", "dev"):
    m = D.S == s
    p(f"   {s}: n={m.sum()}, 陽性 label=1 {int(D.y[m].sum())}（present + probable），陰性 {int((D.y[m] == 0).sum())}")
p("   label 規則（v6，沒改）：present / probable -> 1；absent / unmentioned -> 0；uncertain -> NaN 遮掉。")
p(f"   probable：train {int(((D.status == 'probable') & (D.S == 'train')).sum())}、dev {int(((D.status == 'probable') & (D.S == 'dev')).sum())}（算陽性，沒有遮掉）")
p(f"   uncertain：train {int(((D.status == 'uncertain') & (D.S == 'train')).sum())}、dev {int(((D.status == 'uncertain') & (D.S == 'dev')).sum())}"
  "（本病沒有 uncertain，因此訓練時沒有任何列被遮掉）")
p(f"   absent（明確否認）只有 train {int(((D.status == 'absent') & (D.S == 'train')).sum())} 例，陰性 99.95% 是 unmentioned。")
p("")
pos = D.y == 1
for s in ("train", "dev"):
    m = pos & (D.S == s)
    p(f"2{'a' if s == 'train' else 'b'}. 陽性 大小 × 型別（{s}，n={m.sum()}）")
    t = pd.crosstab(pd.Series(D.sizeg[m], name="大小"), pd.Series(D.typeg[m], name="型別"), margins=True)
    p(t.to_string())
    p("")
p("   大小：small＝small/mild/minimal/slight；large＝large/prominent/significant；nosize＝未寫；型別：sliding 滑動；parae＝混合/食道旁；notype＝未寫。")
p("")
p("3. 三層 tier（A 的分層；先符合者優先）")
t = pd.crosstab(pd.Series(D.tier[pos], name="tier"), pd.Series(D.S[pos], name="split"), margins=True)
p(t.to_string())
p("")
p("4. 加權頭要動到的陽性子群（train）")
tr = D.S == "train"
for nm, c in (("small_up：小型／輕度陽性 (sizeg=small)", pos & (D.sizeg == "small")),
              ("slide_up：滑動型陽性 (typeg=sliding)", pos & (D.typeg == "sliding")),
              ("large_dw：大型或混合／食道旁 (tier T1)", pos & (D.tier == "T1_大型或混合／食道旁")),
              ("  其中 sizeg=large", pos & (D.sizeg == "large")),
              ("weak（陰性，報告完全沒提食道）", (~pos) & (~D.eso))):
    p(f"   {nm}: train {int((c & tr).sum())}、dev {int((c & ~tr).sum())}")
p("")
p("5. 多分類頭可行性")
p("   * 以 v6 probable 當中間類：train 只有 2 例 -> 不可行。uncertain 0 例。")
p("   * 以「小型／輕度（+ probable）」當中間類（對應肺結節 R4 的「可能有結節」＝小或未寫大小）：")
for s in ("train", "dev"):
    m = D.S == s
    p(f"       {s}: 0 陰性 {int((D.cls[m] == 0).sum())}、1 小型/輕度/probable {int((D.cls[m] == 1).sum())}、2 其餘陽性 {int((D.cls[m] == 2).sum())}")
p("     train 中間類 >= 200 -> 可行，做 lin_r_cum / lin_r_soft。")
p("   * 與肺結節 R4 的差別：結節把「未寫大小」併入中間類；本病未寫大小佔陽性 74%，併入後第 2 類只剩 22 例大型（不可行），"
  "所以本病把未寫大小放在第 2 類（確定／非小型）。")
txt = "\n".join(L) + "\n"
open(os.path.join(GC.OUT, "label_dist.txt"), "w").write(txt)
print(txt)
