#!/usr/bin/env python
"""Evaluate HoloCT zero-shot yes/no scores on CT-RATE dev (simulated 5 mm).

Inputs
  --scores   scores dir (reads scores_shard*.csv) or explicit csv/parquet files
  --labels   one or more label CSVs, merged on the case id (normalised volume
             name).  Columns are found by alias (see COLS); a disease column that
             holds strings (present/absent/...) is treated as a STATUS column.
  --ref      NAME=PATH  our model scores (CSV, id column + disease-key columns)
  --ref_cols JSON {"NAME": {"nodule_def": "B", "nodule_any": "A"}}  optional
  --ref_note NAME=text  lineage note printed in the report

Outputs (--out_dir): metrics_18.csv, metrics_nodule.csv, report.md

Metrics
  * Lung nodule (score of the lung-nodule question):
      T1 確定 vs absent            : cls==2  vs status=='absent'
      T2 確定 vs 明確否認結節       : cls==2  vs absent_deny_nodule
      T3 確定 vs 陰性(全部)         : cls==2  vs cls==0
      T4 (確定+可能) vs 陰性        : cls>=1  vs cls==0
      T5 v6 二元 lung_nodule
    each AUROC + patient-level bootstrap 95% CI + age-matched AUROC (positives
    compared only with negatives within |age diff| <= 2 y, ties 0.5; same rule as
    owl18 redo5mm/atelectasis/src/atel5_pure.py AgeM) with its CI.
  * 18 classes: AUROC with v6 binary labels (NaN = excluded), macro.
  Our reference models are evaluated on exactly the same cases as HoloCT.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import holoct_prompts as HP  # noqa: E402

COLS = {
    "id": ["case_id", "volume", "volume_name", "VolumeName", "scan", "id", "name"],
    "patient": ["patient_id", "patient", "PatientID", "pid"],
    "age": ["age", "Age", "PatientAge", "age_years"],
    "nodule_cls": ["cls_v3", "nodule_cls", "nodule_cls_v3", "lung_nodule_cls", "nodule_class", "nodule3", "cls3"],
    "nodule_status": ["lung_nodule__status", "nodule_status", "lung_nodule_status", "status_lung_nodule", "status"],
    "nodule_deny": ["absent_deny_nodule", "nodule_deny", "nodule_explicit_deny", "explicit_deny", "nodule_absent_explicit"],
}
CLS_MAP = {"確定": 2, "definite": 2, "def": 2, "可能": 1, "probable": 1, "possible": 1,
           "陰性": 0, "negative": 0, "neg": 0}

NODULE_TASKS = [
    ("T1", "確定 vs absent（status=absent）", "def"),
    ("T2", "確定 vs 明確否認結節（absent_deny_nodule）", "def"),
    ("T3", "確定 vs 陰性（全部，cls=0）", "def"),
    ("T4", "(確定+可能) vs 陰性", "any"),
    ("T5", "v6 二元 lung_nodule", "any"),
]


# ------------------------------------------------------------------ metrics
def wauc(y, s, w):
    """Weighted Mann-Whitney AUROC with ties = 0.5 (w = bootstrap counts)."""
    _, inv = np.unique(s, return_inverse=True)
    wp = np.bincount(inv, w * (y == 1))
    wn = np.bincount(inv, w * (y == 0))
    cn = np.cumsum(wn) - wn
    den = wp.sum() * wn.sum()
    return float((wp * (cn + 0.5 * wn)).sum() / den) if den else np.nan


def age_matched_auc(y, s, a, w, tol=2):
    ok = ~np.isnan(a)
    y, s, a, w = y[ok], s[ok], a[ok].astype(int), w[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.0
    for av in np.unique(a[pos]):
        p = pos[a[pos] == av]
        n = neg[np.abs(a[neg] - av) <= tol]
        if not len(n):
            continue
        n = n[np.argsort(s[n], kind="mergesort")]
        sn = s[n]
        cw = np.r_[0.0, np.cumsum(w[n])]
        lo = np.searchsorted(sn, s[p], "left")
        hi = np.searchsorted(sn, s[p], "right")
        num += (w[p] * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum()
        den += w[p].sum() * cw[-1]
    return float(num / den) if den else np.nan


class Boot:
    """Patient-level bootstrap weights shared by all metrics (paired)."""

    def __init__(self, groups, nb=1000, seed=0):
        u, idx = np.unique(groups, return_inverse=True)
        rng = np.random.default_rng(seed)
        self.W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[idx]
                           for _ in range(nb)]).astype(float)


def metric(y, s, age, boot, nb_age=200, ref_s=None):
    m = ~np.isnan(y) & ~np.isnan(s)
    if ref_s is not None:
        m &= ~np.isnan(ref_s)
    yy, ss = y[m], s[m]
    out = {"n_pos": int((yy == 1).sum()), "n_neg": int((yy == 0).sum())}
    if out["n_pos"] == 0 or out["n_neg"] == 0:
        return {**out, "auroc": np.nan}
    one = np.ones(m.sum())
    out["auroc"] = wauc(yy, ss, one)
    bs = np.array([wauc(yy, ss, W[m]) for W in boot.W])
    out["lo"], out["hi"] = np.nanpercentile(bs, [2.5, 97.5])
    if ref_s is not None:
        rr = ref_s[m]
        out["ref_auroc"] = wauc(yy, rr, one)
        d = bs - np.array([wauc(yy, rr, W[m]) for W in boot.W])
        out["delta"] = out["auroc"] - out["ref_auroc"]
        out["d_lo"], out["d_hi"] = np.nanpercentile(d, [2.5, 97.5])
    if age is not None:
        aa = age[m]
        out["age_matched"] = age_matched_auc(yy, ss, aa, one)
        ab = [age_matched_auc(yy, ss, aa, W[m]) for W in boot.W[:nb_age]]
        out["am_lo"], out["am_hi"] = np.nanpercentile(ab, [2.5, 97.5])
        out["n_age"] = int((~np.isnan(aa)).sum())
    return out


# ------------------------------------------------------------------ loading
def _find(cols, names):
    return next((c for c in names if c in cols), None)


def read_table(path):
    p = str(path)
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    return pd.read_csv(p, low_memory=False)


def load_scores(spec):
    files = []
    for s in spec:
        if os.path.isdir(s):
            files += sorted(glob.glob(os.path.join(s, "scores_shard*.csv")))  # shard files are the source of truth
        else:
            files += sorted(glob.glob(s))
    if not files:
        raise SystemExit(f"no score files in {spec}")
    df = pd.concat([read_table(f) for f in files], ignore_index=True)
    df["case_id"] = df["case_id"].map(HP.norm_case_id)
    df = df.drop_duplicates(["case_id", "template", "disease"], keep="last")
    return df, files


def load_labels(paths, colmap=None):
    """Merge label files on normalised id.  Returns frame indexed by case id with
    canonical columns: 18 disease keys (0/1/NaN), nodule_cls (0/1/2/NaN),
    nodule_status (str), nodule_deny (bool/NaN), age, patient."""
    colmap = colmap or {}
    merged = None
    for p in paths:
        df = read_table(p)
        idc = colmap.get("id") or _find(df.columns, COLS["id"])
        if idc is None:
            raise SystemExit(f"{p}: no id column ({COLS['id']})")
        df = df.copy()
        df.index = df[idc].map(HP.norm_case_id)
        df = df[~df.index.duplicated(keep="first")]
        ren = {}
        for k in HP.DISEASE_KEYS:
            for c in (k, f"v6_{k}", f"{k}_v6", f"y_{k}", f"label_{k}"):
                if c in df.columns:
                    num = pd.to_numeric(df[c], errors="coerce")
                    if df[c].notna().sum() and num.notna().sum() == 0:  # strings -> status
                        ren[c] = f"{k}__status"
                    elif c != k:
                        ren[c] = k
                    break
        df = df.rename(columns=ren)
        if merged is None:
            merged = df
        else:
            new = [c for c in df.columns if c not in merged.columns]
            merged = merged.join(df[new], how="outer")
    out = pd.DataFrame(index=merged.index)
    for k in HP.DISEASE_KEYS:
        out[k] = pd.to_numeric(merged[k], errors="coerce") if k in merged.columns else np.nan
        out.loc[~out[k].isin([0, 1]), k] = np.nan
    found = {}
    for canon in ("patient", "age", "nodule_cls", "nodule_status", "nodule_deny"):
        c = colmap.get(canon) or _find(merged.columns, COLS[canon])
        found[canon] = c
        out[canon] = merged[c] if c else np.nan
    if found["nodule_cls"]:
        v = out["nodule_cls"]
        num = pd.to_numeric(v, errors="coerce")
        out["nodule_cls"] = num.where(num.notna(), v.map(lambda x: CLS_MAP.get(str(x).strip().lower(), CLS_MAP.get(str(x).strip()))))
        out["nodule_cls"] = pd.to_numeric(out["nodule_cls"], errors="coerce")
    out["nodule_status"] = out["nodule_status"].astype("object").map(lambda x: str(x).strip().lower() if pd.notna(x) else np.nan)
    if found["nodule_deny"]:
        out["nodule_deny"] = out["nodule_deny"].map(
            lambda x: np.nan if pd.isna(x) else str(x).strip().lower() in ("1", "1.0", "true", "yes"))
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    return out, found


def nodule_targets(L):
    c = L["nodule_cls"].to_numpy(dtype=float)
    st = L["nodule_status"].to_numpy(dtype=object)
    deny = L["nodule_deny"].to_numpy(dtype=object)
    absent = np.array([s == "absent" for s in st])
    den = np.array([d is True or d == 1 for d in deny])
    y = {
        "T1": np.where(c == 2, 1, np.where(absent & (c == 0), 0, np.nan)),
        "T2": np.where(c == 2, 1, np.where(den & (c == 0), 0, np.nan)),
        "T3": np.where(c == 2, 1, np.where(c == 0, 0, np.nan)),
        "T4": np.where(c >= 1, 1, np.where(c == 0, 0, np.nan)),
        "T5": L["lung_nodule"].to_numpy(dtype=float),
    }
    # if no explicit-deny column, T2 is undefined
    if L["nodule_deny"].isna().all():
        y["T2"][:] = np.nan
    if L["nodule_status"].isna().all():
        y["T1"][:] = np.nan
    return y


# ------------------------------------------------------------------ main
def fmt_ci(r, k="auroc", lo="lo", hi="hi"):
    v = r.get(k, np.nan)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if lo in r and not np.isnan(r[lo]):
        return f"{v:.3f} [{r[lo]:.3f}, {r[hi]:.3f}]"
    return f"{v:.3f}"


def parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--colmap", default=None, help='JSON {"nodule_cls": "col", ...} overrides alias search')
    ap.add_argument("--ref", action="append", default=[], help="NAME=PATH (our model scores)")
    ap.add_argument("--ref_cols", default=None)
    ap.add_argument("--ref_note", action="append", default=[], help="NAME=lineage text")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--nboot_age", type=int, default=200)
    ap.add_argument("--score_col", default="score", choices=["score", "score_strict"])
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    S, sfiles = load_scores(a.scores)
    L, found = load_labels(a.labels, json.loads(a.colmap) if a.colmap else None)
    templates = list(dict.fromkeys(S["template"]))
    piv = {t: S[S.template == t].pivot(index="case_id", columns="disease", values=a.score_col).astype(float)
           for t in templates}
    if len(templates) > 1:
        common = sorted(set.intersection(*[set(p.index) for p in piv.values()]))
        piv["mean_templates"] = sum(piv[t].reindex(common) for t in templates) / len(templates)
    holo_cases = sorted(set.intersection(*[set(p.index) for p in piv.values()]))
    cases = [c for c in holo_cases if c in L.index]
    missing_lab = len(holo_cases) - len(cases)
    L = L.reindex(cases)
    age = L["age"].to_numpy(dtype=float) if L["age"].notna().any() else None
    groups = L["patient"].fillna(pd.Series(L.index, index=L.index)).astype(str).to_numpy() \
        if L["patient"].notna().any() else np.array(cases)
    boot = Boot(groups, a.nboot)

    refs = {}
    ref_cols = json.loads(a.ref_cols) if a.ref_cols else {}
    for name, path in parse_kv(a.ref).items():
        R = read_table(path)
        idc = _find(R.columns, COLS["id"])
        R.index = R[idc].map(HP.norm_case_id)
        refs[name] = R.reindex(cases)
    notes = parse_kv(a.ref_note)

    # ---------------- nodule
    Y = nodule_targets(L)
    nod_rows = []
    for tid, tname, kind in NODULE_TASKS:
        y = Y[tid].astype(float)
        for t, P in piv.items():
            s = P.reindex(cases)["lung_nodule"].to_numpy(dtype=float)
            r = metric(y, s, age, boot, a.nboot_age)
            nod_rows.append({"task": tid, "task_name": tname, "model": f"HoloCT-8B [{t}]", **r})
        for name, R in refs.items():
            col = ref_cols.get(name, {}).get(f"nodule_{kind}", "lung_nodule")
            if col not in R.columns:
                continue
            s = R[col].to_numpy(dtype=float)
            r = metric(y, s, age, boot, a.nboot_age)
            nod_rows.append({"task": tid, "task_name": tname, "model": f"{name} ({col})", **r})
    NOD = pd.DataFrame(nod_rows)
    NOD.to_csv(out_dir / "metrics_nodule.csv", index=False)

    # ---------------- 18 classes
    rows = []
    for k in HP.DISEASE_KEYS:
        y = L[k].to_numpy(dtype=float)
        for t, P in piv.items():
            if k not in P.columns:
                continue
            r = metric(y, P.reindex(cases)[k].to_numpy(dtype=float), None, boot)
            rows.append({"disease": k, "zh": HP.DISEASE_ZH[k], "model": f"HoloCT-8B [{t}]", **r})
        for name, R in refs.items():
            if k in R.columns:
                r = metric(y, R[k].to_numpy(dtype=float), None, boot)
                rows.append({"disease": k, "zh": HP.DISEASE_ZH[k], "model": name, **r})
    M = pd.DataFrame(rows)
    M.to_csv(out_dir / "metrics_18.csv", index=False)
    macro = M.groupby("model")["auroc"].agg(["mean", "count"]).rename(columns={"mean": "macro", "count": "n_classes"})

    # ---------------- sanity / meta
    prim = templates[0]
    SP = S[S.template == prim]
    mass = SP["yes_no_mass"].astype(float)
    g = SP[SP["greedy_text"].fillna("").astype(str).str.len() > 0].copy()
    agree = np.nan
    if len(g):
        first = g["greedy_text"].astype(str).str.strip().str.split().str[0].str.strip(".,:;!").str.lower()
        yn = first.map({"yes": 1.0, "no": 0.0})
        agree = float(((g["score"].astype(float) > 0.5).astype(float) == yn)[yn.notna()].mean()) if yn.notna().any() else np.nan
        gen_diff = (g["score"].astype(float) - pd.to_numeric(g["score_gen"], errors="coerce")).abs()
    metas = []
    for f in sfiles:
        d = Path(f).parent
        metas += [json.loads(Path(m).read_text()) for m in sorted(glob.glob(str(d / "meta_shard*.json")))]
        break
    errs = []
    for f in sfiles:
        errs += sorted(glob.glob(str(Path(f).parent / "errors_shard*.jsonl")))
        break
    n_err = sum(sum(1 for _ in open(e)) for e in errs)

    # ---------------- report
    md = []
    md.append("# HoloCT-8B zero-shot：CT-RATE dev（模擬 5 mm）\n")
    md.append("> ⚠️ **污染警告：HoloCT 是用 CT-RATE 官方 train 訓練的（HoloDATA `txt_data/CT-RATE-*.json` 的 train 全是 `train_*`），"
              "而我們的 dev 全部取自官方 train。因此 HoloCT 在本 dev 上的數字是樂觀（contaminated）的，"
              "不能當成乾淨的外部比較；我們的模型則從未用 dev 訓練。**\n")
    md.append("## 設定\n")
    md.append(f"- 分數檔：{len(sfiles)} 個；HoloCT 有分數且有標籤的病例：**{len(cases)}**"
              f"（有分數無標籤 {missing_lab}；推論錯誤 {n_err}）")
    md.append(f"- 模板：{', '.join(f'`{t}`' for t in templates)}（主模板 `{prim}`）；另列 `mean_templates`＝各模板分數平均")
    for t in templates:
        if t in HP.TEMPLATES:
            md.append(f"  - `{t}`：`{HP.TEMPLATES[t]['fmt']}`（{HP.TEMPLATES[t]['source']}）")
    md.append(f"- 分數：`{a.score_col}` = P(yes 類 token) / (P(yes)+P(no))，取答案位置的 next-token 機率")
    md.append(f"- 主模板 yes+no 機率總和：中位數 {mass.median():.3f}，<0.9 的比例 {(mass < 0.9).mean():.1%}")
    if len(g):
        md.append(f"- 貪婪解碼抽查：{g.case_id.nunique()} 例 × {g.disease.nunique()} 題；第一個字 yes/no 與 score>0.5 一致率 {agree:.1%}；"
                  f"KV 分數 vs generate 分數 最大差 {gen_diff.max():.4f}")
    for m in metas:
        if m.get("verify"):
            md.append(f"- verify（{m['args'].get('mode')} vs 逐題 generate）："
                      + "; ".join(f"{v['case_id']} max {v['max_abs_diff']:.4f}" for v in m["verify"]))
    md.append(f"- 標籤欄位：{json.dumps({k: v for k, v in found.items()}, ensure_ascii=False)}；"
              f"bootstrap 以 {'病人' if L['patient'].notna().any() else '病例'}為單位 {a.nboot} 次（年齡配對 {a.nboot_age} 次）\n")

    md.append("## 肺結節\n")
    md.append("| 任務 | 模型 | 陽/陰 | AUROC [95% CI] | 年齡配對 AUROC [95% CI] |")
    md.append("|---|---|---|---|---|")
    for _, r in NOD.iterrows():
        md.append(f"| {r['task_name']} | {r['model']} | {r['n_pos']}/{r['n_neg']} | {fmt_ci(r)} | "
                  f"{fmt_ci(r, 'age_matched', 'am_lo', 'am_hi')} |")
    md.append("")

    md.append("## 18 類（v6 二元標籤）\n")
    models = list(dict.fromkeys(M["model"]))
    md.append("| 疾病 | 陽/陰 | " + " | ".join(models) + " |")
    md.append("|---|---|" + "---|" * len(models))
    for k in HP.DISEASE_KEYS:
        sub = M[M.disease == k].set_index("model")
        if sub.empty:
            continue
        npn = f"{int(sub.iloc[0]['n_pos'])}/{int(sub.iloc[0]['n_neg'])}"
        md.append(f"| {HP.DISEASE_ZH[k]} | {npn} | " + " | ".join(
            fmt_ci(sub.loc[mo]) if mo in sub.index else "—" for mo in models) + " |")
    md.append("| **macro** | | " + " | ".join(
        f"**{macro.loc[mo, 'macro']:.3f}**（{int(macro.loc[mo, 'n_classes'])} 類）" for mo in models) + " |\n")
    if notes:
        md.append("## 我們的對照模型 lineage\n")
        for k, v in notes.items():
            md.append(f"- **{k}**：{v}")
        md.append("")
    if len(g):
        md.append("## 貪婪解碼抽查（前 10 題）\n")
        md.append("| case | 疾病 | score | 回答 |")
        md.append("|---|---|---|---|")
        for _, r in g.head(10).iterrows():
            md.append(f"| {r['case_id']} | {HP.DISEASE_ZH.get(r['disease'], r['disease'])} | {float(r['score']):.3f} | "
                      f"{str(r['greedy_text'])[:80].replace('|', '/')} |")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
