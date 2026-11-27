#!/usr/bin/env python3
"""肺結節三類標籤（report-based, v6 LLM extraction）: 0 = 陰性, 1 = 可能有結節, 2 = 確定有結節, NaN = uncertain (masked).

Definition (user, 2026-11-16; literal):
  確定  v6 status present / probable AND reported largest diameter >= 5 mm
  可能  v6 status present / probable AND (largest diameter < 5 mm [i.e. <= 4 mm], or millimetric / tiny / micronodule
        wording, or no size written)
  陰性  v6 status absent / unmentioned
  uncertain -> NaN (masked from loss and evaluation)
  Several nodules -> the largest decides.  A written range -> its upper bound.

Size source (as owl18/nodule_analysis/src/na_build.py): v6 detail.largest_mm of the lung_nodule answer.
Range rule: the v6 quotes are parsed for "a-b mm" / "a to b mm" / "a x b mm" / cm; when a parsed range upper bound /
largest dimension exceeds largest_mm, the parsed value is used (size_src = quote_range). When largest_mm is null but the
quotes do contain an explicit mm / cm size of a nodule-like lesion, the parsed value is used (size_src = quote_fill) and
counted in the report. Millimetric wording: na_build.py regex. mass / tumour / metastasis wording among size-unstated
positives is only COUNTED (cls3 stays 1, the user decides).

v6 source: disease18/full_v6/full_v6_merged.jsonl (all train/dev text_ids; v6_train_compact.jsonl lacks the texts shared
with official valid). Lines are filtered by text_id BEFORE json parsing: only the requested splits' text_ids are parsed.

Splits: default train,dev. test_locked only with --allow-test-locked (NOT used in the 2026-11-16 run).
Reports (mass wording in the full report): official TRAIN reports only, and only for train/dev rows.
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
V6 = "/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl"
REP_TRAIN = "/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv"
CLS_ZH = {0: "陰性", 1: "可能有結節", 2: "確定有結節"}

MILLI = re.compile(r"millimetric|millimeter|millimetr|mm-sized|mm sized|tiny|micronodul|punctate|small nodul")  # na_build.py
MASSW = re.compile(r"\bmass|tumou?r|metasta|neoplas|malignan|carcinom|cancer")
NUM = r"(\d+(?:[.,]\d+)?)"
UNIT = r"\s*(mm|cm|millimet(?:er|re)s?|centimet(?:er|re)s?)\b"
# a-b mm, a to b mm, a x b (x c) mm, a mm
RX_RANGE = re.compile(NUM + r"\s*(?:-|–|to)\s*" + NUM + UNIT, re.I)
RX_DIMS = re.compile(NUM + r"\s*[x×*]\s*" + NUM + r"(?:\s*[x×*]\s*" + NUM + r")?" + UNIT, re.I)
RX_ONE = re.compile(NUM + UNIT, re.I)
NONNOD = re.compile(r"lymph|node|section thickness|slice|thickness|aort|diameter of the (?:aorta|pulmonary)|effusion|cyst|"
                    r"hernia|kidney|renal|liver|hepat|adrenal|thyroid|gallbladder|spleen", re.I)


SKIPQ = re.compile(r"previous|prior|earlier|less than|smaller than|lower than|below|under \d|<|regress|decreas|increas|progress", re.I)
NEG = re.compile(r"\b(no|not|without|negative|free of|absence|absent|rule out|ruled out|exclude|neither|nor)\b|mass effect", re.I)


def mass_sentence(txt):
    """True when a sentence mentions mass / tumour / metastasis and is not negated (simple sentence-level rule)."""
    for snt in re.split(r"(?<=[.;])\s+", txt):
        if MASSW.search(snt.lower()) and not NEG.search(snt):
            return True
    return False


def f2(x):
    return float(x.replace(",", "."))


def to_mm(v, unit):
    return v * 10 if unit.lower().startswith(("cm", "centi")) else v


def parse_sizes(quotes):
    """returns (max mm over all explicit sizes in nodule-context quotes, has_range_or_dims flag). Quotes that look like
    another structure's measurement (lymph node, aorta, cyst, ...) and do not mention a nodule are skipped."""
    best, rng = np.nan, False
    for q in quotes:
        if NONNOD.search(q) and not re.search(r"nodul|lesion|opacit|mass", q, re.I):
            continue
        if SKIPQ.search(q):          # prior-exam sizes, upper limits ("smaller than 5 mm"), size changes: not a current size
            continue
        vals = []
        spans = []
        for m in RX_RANGE.finditer(q):
            vals.append(to_mm(max(f2(m.group(1)), f2(m.group(2))), m.group(3))); spans.append(m.span()); rng = True
        for m in RX_DIMS.finditer(q):
            nums = [f2(g) for g in m.groups()[:3] if g]
            vals.append(to_mm(max(nums), m.group(4))); spans.append(m.span()); rng = True
        for m in RX_ONE.finditer(q):
            if any(a <= m.start() < b for a, b in spans):
                continue
            vals.append(to_mm(f2(m.group(1)), m.group(2)))
        vals = [v for v in vals if 0 < v < 200]
        if vals:
            best = np.nanmax([best, max(vals)])
    return best, rng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--allow-test-locked", action="store_true")
    ap.add_argument("--out", default=os.path.join(O, "nodule3", "labels"))
    ap.add_argument("--no-range-rule", action="store_true", help="use v6 largest_mm only")
    a = ap.parse_args()
    splits = a.splits.split(",")
    if "test_locked" in splits and not a.allow_test_locked:
        raise SystemExit("test_locked requested without --allow-test-locked")
    os.makedirs(a.out, exist_ok=True)

    sp = pd.read_csv(os.path.join(O, "split.csv"), usecols=["volume", "patient_id", "text_id", "official_split", "split", "fold", "age", "sex"])
    sp = sp[sp["split"].isin(splits)].reset_index(drop=True)
    keepv = set(sp["volume"])
    lp = os.path.join(O, "labels_disease18.csv")
    vcol = pd.read_csv(lp, usecols=["volume"])["volume"]
    skip = [i + 1 for i, v in enumerate(vcol) if v not in keepv]
    yb = pd.read_csv(lp, skiprows=skip, usecols=["volume", "lung_nodule"]).set_index("volume")["lung_nodule"]
    sp_ = os.path.join(O, "labels_disease18_status.csv")
    vcol2 = pd.read_csv(sp_, usecols=["volume"])["volume"]
    st_csv = pd.read_csv(sp_, skiprows=[i + 1 for i, v in enumerate(vcol2) if v not in keepv],
                         usecols=["volume", "lung_nodule"]).set_index("volume")["lung_nodule"]
    assert set(yb.index) == keepv and set(st_csv.index) == keepv

    need = set(sp["text_id"])
    rx = re.compile(r'"text_id":\s*"([0-9a-f]+)"')
    v6 = {}
    for line in open(V6):
        m = rx.search(line[:300])
        if not m or m.group(1) not in need:
            continue
        r = json.loads(line)
        x = r["answer"]["lung_nodule"]
        v6[r["text_id"]] = dict(st=x["status"], q=x.get("quotes") or [], d=x.get("detail") or {}, flag="lung_nodule" in (r.get("review_flags") or []))

    M = sp.copy()
    M["y_bin_v6"] = yb.loc[M.volume].values
    M["status_csv"] = st_csv.loc[M.volume].values
    M["v6_missing"] = ~M.text_id.isin(v6)
    M["status"] = [v6[t]["st"] if t in v6 else s for t, s in zip(M.text_id, M.status_csv)]
    M["quotes"] = [" || ".join(v6[t]["q"]) if t in v6 else "" for t in M.text_id]
    M["largest_mm"] = [v6[t]["d"].get("largest_mm") if t in v6 else None for t in M.text_id]
    M["largest_mm"] = pd.to_numeric(M["largest_mm"], errors="coerce")
    M["attenuation"] = [v6[t]["d"].get("attenuation", "not_stated") if t in v6 else "" for t in M.text_id]
    M["review_flag"] = [v6[t]["flag"] if t in v6 else False for t in M.text_id]
    ps = [parse_sizes(v6[t]["q"]) if t in v6 else (np.nan, False) for t in M.text_id]
    M["quote_mm"] = [p[0] for p in ps]
    M["quote_range"] = [p[1] for p in ps]
    ql = M.quotes.str.lower()
    M["millimetric"] = ql.str.contains(MILLI)
    M["mass_q"] = [any(mass_sentence(x) for x in v6[t]["q"]) if t in v6 else False for t in M.text_id]

    pos = M.status.isin(["present", "probable"])
    neg = M.status.isin(["absent", "unmentioned"])
    unc = M.status.eq("uncertain")
    assert (pos | neg | unc).all(), M.status.value_counts()
    size = M.largest_mm.copy()
    src = np.where(size.notna(), "v6_largest_mm", "none").astype(object)
    if not a.no_range_rule:
        up = pos & size.notna() & M.quote_mm.notna() & M.quote_range & (M.quote_mm > size)
        size[up] = M.quote_mm[up]; src[up.values] = "quote_range"
        fill = pos & size.isna() & M.quote_mm.notna()
        size[fill] = M.quote_mm[fill]; src[fill.values] = "quote_fill"
    M["size_mm"] = size
    M["size_src"] = np.where(pos, src, "")
    cls = np.full(len(M), np.nan)
    cls[neg.values] = 0
    cls[(pos & (M.size_mm >= 5)).values] = 2
    cls[(pos & ~(M.size_mm >= 5)).values] = 1
    M["cls3"] = cls
    M["y_any"] = np.where(unc, np.nan, (cls >= 1).astype(float))
    M["y_def"] = np.where(unc, np.nan, (cls == 2).astype(float))
    sub = np.full(len(M), "", dtype=object)
    sub[(pos & (M.size_mm >= 5)).values] = "≥5 mm"
    sub[(pos & (M.size_mm < 5)).values] = "<5 mm（≤4 mm）"
    nos = pos & M.size_mm.isna()
    sub[(nos & M.millimetric).values] = "未寫大小·微小字眼"
    sub[(nos & ~M.millimetric).values] = "未寫大小·其他"
    M["subtype"] = sub

    # ---- report-wide mass wording (official TRAIN reports only; train / dev rows only)
    M["mass_report"] = np.nan
    if set(M["official_split"]) == {"train"}:
        rep = pd.read_csv(REP_TRAIN, usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
        rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
        rep = rep[rep.volume.isin(keepv)].set_index("volume")
        txt = (rep.Findings_EN.fillna("") + " " + rep.Impressions_EN.fillna("")).str.lower().reindex(M.volume)
        M["mass_report"] = txt.map(mass_sentence).values

    cols = ["volume", "patient_id", "text_id", "split", "fold", "age", "sex", "status", "y_bin_v6", "cls3", "y_any", "y_def", "subtype",
            "largest_mm", "quote_mm", "quote_range", "size_mm", "size_src", "millimetric", "mass_q", "mass_report", "attenuation",
            "review_flag", "v6_missing", "quotes"]
    M[cols].to_csv(os.path.join(a.out, f"labels_nodule3_{'_'.join(splits)}.csv"), index=False)

    # ---- stats
    L = [f"# 肺結節三類標籤統計（{', '.join(splits)}）\n"]
    chk = pd.crosstab(M.status, M.y_bin_v6.fillna(-1))
    L += ["## 檢查\n", f"- v6 原始輸出找不到的 text_id：{int(M.v6_missing.sum())} 例（{M[M.v6_missing].text_id.nunique()} 個 text_id）",
          f"- jsonl status 與 labels_disease18_status.csv 不一致：{int((M.status != M.status_csv).sum())} 例",
          "- status × 二元標籤（-1＝遮罩）：\n", "\n".join(["| status | " + " | ".join(map(str, chk.columns)) + " |", "|---" * (len(chk.columns) + 1) + "|"] + [f"| {i} | " + " | ".join(str(v) for v in r) + " |" for i, r in chk.iterrows()]), ""]
    L += ["## 三類分布\n", "| 類別 | " + " | ".join(f"{s} 例數 | {s} 比例" for s in splits) + " |", "|---" * (1 + 2 * len(splits)) + "|"]
    for c in (0, 1, 2):
        row = [CLS_ZH[c]]
        for s in splits:
            x = M.cls3[M.split == s]
            row += [str(int((x == c).sum())), f"{(x == c).sum() / x.notna().sum():.3f}"]
        L.append("| " + " | ".join(row) + " |")
    row = ["uncertain（遮罩）"]
    for s in splits:
        x = M.cls3[M.split == s]
        row += [str(int(x.isna().sum())), f"{x.isna().mean():.3f}（佔全部列）"]
    L.append("| " + " | ".join(row) + " |")
    L += ["\n## 陽性細分（可能／確定的來源）\n", "| 細分 | " + " | ".join(splits) + " |", "|---" * (1 + len(splits)) + "|"]
    for t in ["≥5 mm", "<5 mm（≤4 mm）", "未寫大小·微小字眼", "未寫大小·其他"]:
        L.append(f"| {t} | " + " | ".join(str(int(((M.split == s) & (M.subtype == t)).sum())) for s in splits) + " |")
    p = M[M.status.isin(["present", "probable"])]
    L += ["\n## 大小來源與邊界\n",
          f"- 陽性 {len(p)} 例；大小來源：" + ", ".join(f"{k} {v}" for k, v in p.size_src.value_counts().items()),
          f"- 4 < 大小 < 5 mm（歸「可能」）：{int(((p.size_mm > 4) & (p.size_mm < 5)).sum())} 例",
          f"- v6 largest_mm 有值但引句解析值不同（不含範圍規則改動）：{int((p.largest_mm.notna() & p.quote_mm.notna() & ~np.isclose(p.largest_mm, p.quote_mm) & (p.size_src != 'quote_range')).sum())} 例",
          f"- 範圍規則（取上限）改變類別的例數：{int(((p.size_src == 'quote_range') & (p.largest_mm < 5) & (p.size_mm >= 5)).sum())}",
          f"- 引句補大小（largest_mm 為空）：{int((p.size_src == 'quote_fill').sum())} 例，其中 ≥5 mm：{int(((p.size_src == 'quote_fill') & (p.size_mm >= 5)).sum())}",
          f"- 有大小 ≥5 mm 但引句含微小字眼（依最大顆→確定）：{int(((p.size_mm >= 5) & p.millimetric).sum())} 例",
          f"- status probable：{int((p.status == 'probable').sum())} 例（確定 {int(((p.status == 'probable') & (p.size_mm >= 5)).sum())}）"]
    ns = p[p.size_mm.isna()]
    L += ["\n## 沒寫大小、但寫 mass／腫瘤／轉移（維持「可能」，待使用者決定）\n",
          "| 範圍 | " + " | ".join(splits) + " | 合計 |", "|---|" + "---|" * (len(splits) + 1)]
    for nm, col in (("結節引句內", "mass_q"), ("整份報告（findings＋impression，未被否定的句子）", "mass_report")):
        v = [int(((ns.split == s) & (ns[col] == True)).sum()) for s in splits]  # noqa: E712
        L.append(f"| {nm} | " + " | ".join(map(str, v)) + f" | {sum(v)} |")
    v = [int(((ns.split == s) & ((ns.mass_q == True) | (ns.mass_report == True))).sum()) for s in splits]  # noqa: E712
    L.append("| 任一 | " + " | ".join(map(str, v)) + f" | {sum(v)} |")
    L.append(f"\n（沒寫大小的陽性共 {len(ns)} 例。）")
    open(os.path.join(a.out, f"label_stats_{'_'.join(splits)}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    ex = ns[(ns.mass_q == True)][["volume", "split", "status", "quotes"]].head(40)  # noqa: E712
    ex.to_csv(os.path.join(a.out, f"examples_nosize_mass_{'_'.join(splits)}.csv"), index=False)
    chg = p[p.size_src.isin(["quote_range", "quote_fill"])][["volume", "split", "largest_mm", "quote_mm", "size_mm", "size_src", "quotes"]]
    chg.to_csv(os.path.join(a.out, f"size_changes_{'_'.join(splits)}.csv"), index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
