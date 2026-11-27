"""fibrosis_overt_opt shared helpers: data assembly, metrics (raw AUROC, 5-y age-bin AUROC weighted by min(n_pos, n_neg),
±2 y matched, patient bootstrap with paired Δ).  test_locked / official valid never read."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import auroc, boot_counts, fmt, matched_auc, md_table, strat_auc  # noqa: E402,F401

O = "/media/daikso/Tony/CT-rate/owl18"
FO = O + "/fibrosis_overt_opt"
FM = O + "/fibrosis_mil"
WK, TB, MD = FO + "/work", FO + "/tables", FO + "/models"
NB = 1000
AGE_BANDS = [(0, 40, "<40"), (40, 60, "40–59"), (60, 75, "60–74"), (75, 200, "≥75")]
EXCL = {"vol", "nat_dx", "nat_dz", "sec_read", "sec_sim", "sec_total", "n_slab"}


def load_feats(vols):
    rows = []
    for v in vols:
        f = f"{WK}/feat/{v}.json"
        if os.path.exists(f):
            rows.append(json.load(open(f)))
    F = pd.DataFrame(rows).set_index("vol")
    F = F[[c for c in F.columns if c not in EXCL and not (c.startswith("d_") and c.endswith("_n"))]]
    eps = 0.1
    D = pd.DataFrame(index=F.index)
    D["x_bas_api_haa_ratio"] = (F.d_basband_haa + eps) / (F.d_apiband_haa + eps)
    D["x_bas_api_haa_diff"] = F.d_basband_haa - F.d_apiband_haa
    D["x_bas_api_p75_diff"] = F.d_basband_p75 - F.d_apiband_p75
    D["x_bas_api_p90_diff"] = F.d_basband_p90 - F.d_apiband_p90
    D["x_LLUL_band_haa_ratio"] = (F.d_LLband_haa + eps) / (F.d_ULband_haa + eps)
    D["x_LLUL_band_haa_diff"] = F.d_LLband_haa - F.d_ULband_haa
    D["x_LLUL_band_p90_diff"] = F.d_LLband_p90 - F.d_ULband_p90
    D["x_LLband_core_p75_diff"] = F.d_LLband_p75 - F.d_LLcore_p75
    D["x_LLband_core_haa_diff"] = F.d_LLband_haa - F.d_LLcore_haa
    lo = F[["d_LLLband_haa", "d_RLLband_haa"]]
    D["x_lowband_haa_LRmin"] = lo.min(1); D["x_lowband_haa_LRabsdiff"] = (lo.iloc[:, 0] - lo.iloc[:, 1]).abs()
    D["x_lowband_haa_LRsym"] = (lo.min(1) + eps) / (lo.max(1) + eps)
    lo = F[["d_LLLband_p90", "d_RLLband_p90"]]
    D["x_lowband_p90_LRmin"] = lo.min(1); D["x_lowband_p90_LRabsdiff"] = (lo.iloc[:, 0] - lo.iloc[:, 1]).abs()
    D["x_band_haa_LRmin"] = F[["d_Lband_haa", "d_Rband_haa"]].min(1)
    D["x_nd_dep_haa_ratio"] = (F.d_LLband_nd_haa + eps) / (F.d_LLband_dep_haa + eps)
    D["x_nd_dep_p90_diff"] = F.d_LLband_nd_p90 - F.d_LLband_dep_p90
    for k in ("grad", "lsd", "retic", "glcm1_contrast", "glcm1_homog", "glcm1_entropy", "glcm2_contrast", "lbp_entropy"):
        if f"t_LLband_{k}" in F and f"t_ULband_{k}" in F:
            D[f"x_LLUL_{k}_diff"] = F[f"t_LLband_{k}"] - F[f"t_ULband_{k}"]
    D["x_hc600_LLUL_diff"] = F.c_hc600_LL_per100ml - F.c_hc600_UL_per100ml
    D["x_hc400_LLUL_diff"] = F.c_hc400_LL_per100ml - F.c_hc400_UL_per100ml
    return pd.concat([F, D], axis=1).replace([np.inf, -np.inf], np.nan)


def stack_scores(split):
    z = np.load(f"{FM}/runs/full_c1/stack_{'oof' if split == 'train' else 'dev'}.npz", allow_pickle=True)
    P = np.clip(z["P"], 1e-12, 1)
    return pd.Series(np.log(P[:, 2]) - np.log(P[:, 0]), index=z["vol"], name="stack_ov")


def frame(split):
    """cohort rows of `split` (fib3 0/2) with features + current-best stack score; y = 明顯."""
    C = pd.read_csv(WK + "/cohort.csv")
    C = C[C.split == split].set_index("volume")
    F = load_feats(C.index)
    C = C.loc[F.index].join(stack_scores(split), how="left")
    assert C.stack_ov.notna().all(), C.stack_ov.isna().sum()
    C["y"] = (C.fib3 == 2).astype(int)
    C["sexM"] = (C.sex == "M").astype(float).where(C.sex.notna())
    return C, F.loc[C.index]


# ------------------------------------------------------------------------------------------------ metrics
def bin_auc(y, s, age, w=None, width=5):
    """5-y age bins, within-bin AUROC weighted by min(n_pos, n_neg) (with optional row weights)."""
    y = np.asarray(y); s = np.asarray(s, float); a = np.floor(np.asarray(age, float) / width)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    ok = ~np.isnan(s) & ~np.isnan(a)
    num = den = 0.0
    for b in np.unique(a[ok]):
        m = ok & (a == b)
        wp, wn = (w[m] * y[m]).sum(), (w[m] * (1 - y[m])).sum()
        if wp <= 0 or wn <= 0:
            continue
        k = min(wp, wn); num += auroc(y[m], s[m], w[m]) * k; den += k
    return num / den if den else np.nan


def _auc_boot(y, s, W):
    """exact (ties 1/2) weighted AUROC for all bootstrap rows W [B, n] at once."""
    o = np.argsort(s, kind="mergesort"); s, y, W = s[o], y[o], W[:, o]
    _, start = np.unique(s, return_index=True)
    pw = np.add.reduceat(W * y, start, axis=1); nw = np.add.reduceat(W * (1 - y), start, axis=1)
    below = np.cumsum(nw, 1) - .5 * nw
    P, N = pw.sum(1), nw.sum(1)
    return (pw * below).sum(1) / np.maximum(P * N, 1e-12), P, N


class Booter:
    """patient bootstrap shared by every score evaluated on the same row set -> paired Δ."""

    def __init__(self, C, seed=0, nb=NB):
        self.y = C.y.values.astype(float); self.age = C.age.values.astype(float)
        self.W = boot_counts(C.patient_id.values, nb, seed)
        self.bins = np.floor(self.age / 5)
        self.cache = {}

    def run(self, s, key=None):
        s = np.asarray(s, float)
        raw, _, _ = _auc_boot(self.y, s, self.W)
        num = np.zeros(len(self.W)); den = np.zeros(len(self.W))
        for b in np.unique(self.bins[~np.isnan(self.bins)]):
            m = self.bins == b
            if self.y[m].min() == self.y[m].max():
                continue
            a, P, N = _auc_boot(self.y[m], s[m], self.W[:, m])
            k = np.minimum(P, N); ok = k > 0
            num[ok] += a[ok] * k[ok]; den[ok] += k[ok]
        am = num / den
        if key:
            self.cache[key] = (raw, am)
        return raw, am

    def summary(self, s, ref=None):
        y, age = self.y, self.age
        raw, am = self.run(s)
        r = {"AUROC": auroc(y, s), "AUROC CI": ci(raw), "年齡配對(5歲層,min權重)": bin_auc(y, s, age), "年齡配對 CI": ci(am),
             "±2歲配對": matched_auc(y, s, age), "5歲層(陽性權重)": strat_auc(y, s, age)}
        if ref is not None:
            rr, ra = self.run(ref)
            r["ΔAUROC"] = auroc(y, s) - auroc(y, ref); r["ΔAUROC CI"] = ci(raw - rr)
            r["Δ年齡配對"] = bin_auc(y, s, age) - bin_auc(y, ref, age); r["Δ年齡配對 CI"] = ci(am - ra)
            r["P(Δ年齡配對>0)"] = float((am - ra > 0).mean())
        return r


def ci(v):
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return f"[{fmt(lo)}, {fmt(hi)}]" if abs(lo) < 1 else f"[{lo:.3f}, {hi:.3f}]"


def fmtd(x):
    return ("+" if x >= 0 else "−") + fmt(abs(x))


def logit_safe(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p) - np.log(1 - p)
