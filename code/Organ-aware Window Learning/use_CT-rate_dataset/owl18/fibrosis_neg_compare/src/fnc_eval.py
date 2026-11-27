#!/usr/bin/env python3
"""fibrosis_neg_compare — CPU-only extra metrics on the EXISTING final fibrosis model predictions (fibrosis_mil full_c1,
MIL + R3 stack).  No refitting.  Score = stack 'ov' = log p2 - log p0 (same as fm_eval M1).
Positives = 明顯纖維化 (fib3==2).  Negatives split by neg_type (absent_整體正常句 / absent_明確否認 / unmentioned).
Exclusion identical to M1: fib3 NaN (grey zone / masked) dropped, age NaN dropped.
Reads only train/dev rows; official valid rows of the v6 status file are dropped line-by-line before parsing;
test_locked never read."""
import io
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import auroc, boot_counts, strat_auc  # noqa: E402

T0 = time.time()
O = "/media/daikso/Tony/CT-rate/owl18"
FM = O + "/fibrosis_mil"
OUT = O + "/fibrosis_neg_compare"
TB = OUT + "/tables"
CFG = "full_c1"
NB = 1000
AGE_TOL = 2.0


# ------------------------------------------------------------------ metrics helpers
def scores_ov(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return lp[:, 2] - lp[:, 0]


def auc_boot(y, s, W):
    """exact (ties 1/2) weighted AUROC for all bootstrap rows W [B, n] at once (same as fo_common._auc_boot)."""
    o = np.argsort(s, kind="mergesort"); s, y, W = s[o], y[o], W[:, o]
    _, start = np.unique(s, return_index=True)
    pw = np.add.reduceat(W * y, start, axis=1); nw = np.add.reduceat(W * (1 - y), start, axis=1)
    below = np.cumsum(nw, 1) - .5 * nw
    P, N = pw.sum(1), nw.sum(1)
    return (pw * below).sum(1) / np.maximum(P * N, 1e-12), P, N


def bin_auc(y, s, age, W=None, width=5):
    """5-y bins, within-bin AUROC weighted by min(n_pos, n_neg).  W None -> point estimate; W [B,n] -> [B] bootstrap."""
    a = np.floor(age / width)
    if W is None:
        num = den = 0.0
        for b in np.unique(a):
            m = a == b
            npos, nneg = y[m].sum(), (1 - y[m]).sum()
            if npos == 0 or nneg == 0:
                continue
            k = min(npos, nneg); num += auroc(y[m], s[m]) * k; den += k
        return num / den
    num = np.zeros(W.shape[0]); den = np.zeros(W.shape[0])
    for b in np.unique(a):
        m = a == b
        if y[m].min() == y[m].max():
            continue
        v, P, N = auc_boot(y[m], s[m], W[:, m])
        k = np.minimum(P, N); num += np.where(k > 0, v, 0) * k; den += k
    return num / np.maximum(den, 1e-12)


def matched(sp, sn, ap, an, WP=None, WN=None):
    """±2 y matched-pair AUROC (fm_eval '年齡配對' definition)."""
    d = sp[:, None] - sn[None]
    G = ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
    near = (np.abs(ap[:, None] - an[None]) <= AGE_TOL).astype(np.float32)
    p = float((G * near).sum() / near.sum())
    if WP is None:
        return p
    tm = WP @ (G * near); dm = (WP @ near * WN).sum(1)
    return p, (tm * WN).sum(1) / dm


def ci(v):
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def fmt_ci(p, lo, hi, d=3):
    return f"{p:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r.values) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------ data
def read_status_train_only(path):
    keep = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i == 0 or line.startswith("train_"):
                keep.append(line)
    return pd.read_csv(io.StringIO("".join(keep)), index_col="volume")


def load(split):
    C = pd.read_csv(FM + "/work/" + ("cohort_full.csv" if split == "train" else "cohort.csv"))
    C = C[C.split == split].set_index("volume")
    z = np.load(f"{FM}/runs/{CFG}/stack_{'oof' if split == 'train' else 'dev'}.npz", allow_pickle=True)
    S = pd.Series(scores_ov(z["P"]), index=z["vol"], name="s")
    C = C.join(S, how="inner")
    # cross-check against the fib3 label file given in the brief
    L = pd.read_csv(O + "/fibrosis_3class/labels_fib3_v1.csv", index_col="volume")
    L = L[L.split == split].reindex(C.index)
    assert ((L.fib3 == C.fib3) | (L.fib3.isna() & C.fib3.isna())).all(), "fib3 mismatch vs labels_fib3_v1"
    assert (L.neg_type.fillna("") == C.neg_type.fillna("")).all(), "neg_type mismatch"
    return C


def attach_status(C):
    best = None
    for fn in ("labels_disease18_status.csv", "labels_disease18_status_v6_1.csv"):
        St = read_status_train_only(O + "/" + fn).reindex(C.index)
        agree = (St.pulmonary_fibrotic_sequela == C.status_v6).mean()
        print(f"[status] {fn}: fibrotic status agreement with cohort status_v6 = {agree:.4f}")
        if best is None or agree > best[0]:
            best = (agree, fn, St)
    agree, fn, St = best
    C = C.copy()
    C["eff"] = St.pleural_effusion.values; C["cons"] = St.consolidation.values
    return C, fn, agree


NEGSETS = [("a", "全部陰性（主指標）", lambda C: C.fib3 == 0),
           ("b", "確定陰性 absent（兩種合計）", lambda C: (C.fib3 == 0) & C.neg_type.str.startswith("absent")),
           ("b1", "absent_整體正常句", lambda C: (C.fib3 == 0) & (C.neg_type == "absent_整體正常句")),
           ("b2", "absent_明確否認", lambda C: (C.fib3 == 0) & (C.neg_type == "absent_明確否認")),
           ("c", "報告沒提到 unmentioned", lambda C: (C.fib3 == 0) & (C.neg_type == "unmentioned"))]


def run(split, tag, seed):
    C = load(split)
    C, sfile, sagree = attach_status(C)
    C = C[C.age.notna()]                                    # M1 drops age-NaN rows (okP/okN)
    s = C.s.values.astype(float); age = C.age.values.astype(float)
    # bootstrap draws on the SAME frame as fm_eval (all rows incl. grey zone, before age filter) -> reproduce CIs
    Call = load(split)
    Wall = boot_counts(Call.patient_id.values, NB, seed)
    pos_idx = {v: i for i, v in enumerate(Call.index)}
    W = Wall[:, [pos_idx[v] for v in C.index]]
    del Wall
    isP = (C.fib3 == 2).values
    sp, ap, WP = s[isP], age[isP], W[:, isP]

    rows, boots = [], {}
    for key, name, nf in NEGSETS:
        isN = nf(C).values
        m = isP | isN
        y = isP[m].astype(float)
        n_neg = int(isN.sum())
        p_auc = auroc(y, s[m])
        r = {"資料": tag, "負例集": f"({key}) {name}", "n 明顯": int(isP.sum()), "n 陰": n_neg, "AUROC": p_auc}
        if n_neg >= 2:
            b_auc, _, _ = auc_boot(y, s[m], W[:, m])
            p_bin = bin_auc(y, s[m], age[m]); b_bin = bin_auc(y, s[m], age[m], W[:, m])
            p_mt, b_mt = matched(sp, s[isN], ap, age[isN], WP, W[:, isN])
            boots[key] = (b_auc, b_bin, b_mt)
            r.update({"AUROC CI 低": ci(b_auc)[0], "AUROC CI 高": ci(b_auc)[1],
                      "年齡配對(5歲層,min權重)": p_bin, "其 CI 低": ci(b_bin)[0], "其 CI 高": ci(b_bin)[1],
                      "年齡配對(±2歲,主報告定義)": p_mt, "±2 CI 低": ci(b_mt)[0], "±2 CI 高": ci(b_mt)[1],
                      "5歲層加權(陽性權重,strat_auc)": strat_auc(y, s[m], age[m]),
                      "年齡單獨當分數 AUROC": auroc(y, age[m])})
        rows.append(r)
    R = pd.DataFrame(rows)

    drows = []
    for a, b in (("b", "c"), ("b1", "c"), ("b2", "c"), ("b1", "b2"), ("a", "c"), ("a", "b")):
        if a not in boots or b not in boots:
            continue
        ra = R[R["負例集"].str.startswith(f"({a})")].iloc[0]; rb = R[R["負例集"].str.startswith(f"({b})")].iloc[0]
        d = {"資料": tag, "比較": f"({a}) − ({b})"}
        for lab, i, col in (("AUROC", 0, "AUROC"), ("5歲層min", 1, "年齡配對(5歲層,min權重)"), ("±2歲配對", 2, "年齡配對(±2歲,主報告定義)")):
            dv = boots[a][i] - boots[b][i]
            d[f"Δ {lab}"] = ra[col] - rb[col]; d[f"Δ {lab} CI 低"], d[f"Δ {lab} CI 高"] = ci(dv)
            d[f"Δ {lab} 單側 p(≤0)"] = float((dv <= 0).mean())
        drows.append(d)
    D = pd.DataFrame(drows)

    # ---------- 2. score distribution + FP share at 80/90 % sensitivity (threshold from all positives)
    thr = {q: float(np.quantile(sp, 1 - q)) for q in (0.8, 0.9)}
    groups = [("明顯纖維化（陽性）", isP), ("輕微疤痕或條帶（參考）", (C.fib3 == 1).values)] + \
             [(f"({k}) {n}", nf(C).values) for k, n, nf in NEGSETS]
    allN = (C.fib3 == 0).values
    fp_tot = {q: int((s[allN] >= t).sum()) for q, t in thr.items()}
    srows = []
    for name, g in groups:
        x = s[g]
        r = {"資料": tag, "群組": name, "n": int(g.sum()), "明顯分數 中位數": np.median(x),
             "Q1": np.quantile(x, .25), "Q3": np.quantile(x, .75)}
        for q, t in thr.items():
            k = int(q * 100)
            r[f"超過門檻比例@{k}%敏感度"] = float((x >= t).mean())
            if name.startswith("(") and not name.startswith("(a)"):
                r[f"占全部陰性比例"] = g.sum() / allN.sum()
                r[f"占全部偽陽性比例@{k}%"] = (x >= t).sum() / max(fp_tot[q], 1)
        srows.append(r)
    S = pd.DataFrame(srows)
    S.attrs["thr"] = thr

    # ---------- 3. age per group (+ effusion / consolidation prevalence for context)
    arows = []
    for name, g in groups:
        x = age[g]
        arows.append({"資料": tag, "群組": name, "n": int(g.sum()), "年齡中位數": np.median(x), "Q1": np.quantile(x, .25),
                      "Q3": np.quantile(x, .75), "≥60 歲比例": float((x >= 60).mean()),
                      "肋膜積液 present 比例": float((C.eff.values[g] == "present").mean()),
                      "實質化 present 比例": float((C.cons.values[g] == "present").mean())})
    A = pd.DataFrame(arows)

    # ---------- 4. within unmentioned negatives: effusion / consolidation split
    un = ((C.fib3 == 0) & (C.neg_type == "unmentioned")).values
    effp = C.eff.values == "present"; consp = C.cons.values == "present"
    splits = [("unmentioned：肋膜積液 present", un & effp), ("unmentioned：實質化 present", un & consp),
              ("unmentioned：積液或實質化 present", un & (effp | consp)),
              ("unmentioned：兩者皆無 present", un & ~(effp | consp)),
              ("對照 absent：積液或實質化 present", (C.fib3 == 0).values & C.neg_type.str.startswith("absent").values & (effp | consp))]
    urows = []
    for name, g in splits:
        m = isP | g; y = isP[m].astype(float)
        r = {"資料": tag, "子群": name, "n 明顯": int(isP.sum()), "n 陰": int(g.sum()), "年齡中位數": float(np.median(age[g])) if g.sum() else np.nan}
        if g.sum() >= 2:
            b_auc, _, _ = auc_boot(y, s[m], W[:, m])
            r.update({"AUROC": auroc(y, s[m]), "CI 低": ci(b_auc)[0], "CI 高": ci(b_auc)[1],
                      "年齡配對(5歲層,min權重)": bin_auc(y, s[m], age[m]), "明顯分數中位數": float(np.median(s[g]))})
        for q, t in thr.items():
            k = int(q * 100)
            r[f"FP率@{k}%"] = float((s[g] >= t).mean()) if g.sum() else np.nan
            r[f"占全部陰性"] = g.sum() / allN.sum()
            r[f"占全部偽陽性@{k}%"] = (s[g] >= t).sum() / max(fp_tot[q], 1)
        urows.append(r)
    U = pd.DataFrame(urows)
    return R, D, S, A, U, (sfile, sagree)


def main():
    out = {}
    for split, tag, seed in (("train", "train OOF", 0), ("dev", "dev", 1)):
        out[tag] = run(split, tag, seed)
        print(f"[{tag}] done  t={time.time() - T0:.0f}s", flush=True)
    # ---------- sanity: reproduce M1 stack row
    ref = {"train OOF": pd.read_csv(FM + "/tables/metrics_oof_full_c1.csv"), "dev": pd.read_csv(FM + "/tables/metrics_dev_full_c1.csv")}
    srows = []
    for tag, (R, *_ ) in out.items():
        r0 = ref[tag]; r0 = r0[(r0["指標"] == "M1") & (r0["模型"] == "(b) MIL＋現行 堆疊")].iloc[0]
        a = R.iloc[0]
        srows.append({"資料": tag, "n 陽 (本次/原)": f"{a['n 明顯']}/{r0['n 陽']}", "n 陰 (本次/原)": f"{a['n 陰']}/{r0['n 陰']}",
                      "AUROC 本次": a["AUROC"], "AUROC 原": r0["AUROC"],
                      "CI 本次": f"[{a['AUROC CI 低']:.4f}, {a['AUROC CI 高']:.4f}]", "CI 原": f"[{r0['AUROC CI 低']:.4f}, {r0['AUROC CI 高']:.4f}]",
                      "±2歲配對 本次": a["年齡配對(±2歲,主報告定義)"], "±2歲配對 原": r0["年齡配對"],
                      "strat 本次": a["5歲層加權(陽性權重,strat_auc)"], "strat 原": r0["5 歲層加權"]})
    SAN = pd.DataFrame(srows)
    SAN.to_csv(TB + "/sanity_m1.csv", index=False)
    print(md(SAN))
    ok = all(abs(r["AUROC 本次"] - r["AUROC 原"]) < 1e-4 for _, r in SAN.iterrows())
    print("SANITY", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(2)
    names = ["auc_by_negtype", "delta", "score_fp", "age", "unmentioned_split"]
    for i, nm in enumerate(names):
        df = pd.concat([out[t][i] for t in out], ignore_index=True)
        df.to_csv(f"{TB}/{nm}.csv", index=False)
        print(f"\n## {nm}\n" + md(df))
    for t in out:
        print(t, "thresholds", out[t][2].attrs["thr"], "status file", out[t][5])
    print(f"runtime {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
