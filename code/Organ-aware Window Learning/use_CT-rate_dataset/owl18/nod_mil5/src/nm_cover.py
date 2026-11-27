#!/usr/bin/env python3
"""nod_mil5 pilot: coverage of det5v2 candidates (pmax >= .5; analysis only, never a model input) by the patch grid.

For every pilot case with a crop: map candidates to crop coordinates (nm_common.det_to_crop) and count
  k_any    = grid patches whose 3-slab z range (s-1..s+1) contains the candidate's slab and whose 64 px box contains its centre
  k_centre = grid patches whose CENTRE slab is the candidate's slab and whose box contains the centre >= 8 px (5.6 mm)
             from the border (nodule clearly inside the middle channel)
  N        = full-grid patch count;  P(hit) = 1 - C(N-k, 256) / C(N, 256)  (256 draws without replacement)
Case level (union of all candidates of the case, size stratum = largest candidate eqd).  Outputs tables/cover_*.csv/.md."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_common as C  # noqa: E402

NS = [128, 256, 512, 1024]


def p_hit(N, k, n):
    if k <= 0:
        return 0.0
    if n >= N:
        return 1.0
    i = np.arange(n)
    return float(1 - np.exp(np.sum(np.log(np.maximum(N - k - i, 0) + 1e-300) - np.log(N - i))))


def contain(G, cs, cx, cy, mode):
    s, x0, y0 = G[:, 0], G[:, 1], G[:, 2]
    zs = int(np.rint(cs))
    if mode == "any":
        return (np.abs(s - zs) <= 1) & (x0 <= cx) & (cx < x0 + C.PS) & (y0 <= cy) & (cy < y0 + C.PS)
    b = 8
    return (s == zs) & (x0 + b <= cx) & (cx < x0 + C.PS - b) & (y0 + b <= cy) & (cy < y0 + C.PS - b)


def stratum(e):
    return "<5 mm" if e < 5 else ("5-10 mm" if e <= 10 else ">10 mm")


def main():
    D = pd.read_csv(f"{C.ROOT}/work/cohort_pilot.csv")
    rows, nrows = [], []
    for _, r in D.iterrows():
        fm = f"{C.ROOT}/work/meta/{r.volume}.npz"
        if not os.path.exists(fm):
            continue
        m = np.load(fm)
        G = m["grid"].astype(int); N = len(G)
        d = C.load_det(r.volume)
        sel = d["pmax"] >= 0.5
        row = dict(volume=r.volume, y=int(r.y), deny=bool(r.deny), N=N, n_cand=int(sel.sum()))
        if sel.sum():
            cs, cx, cy = C.det_to_crop({k: v[sel] for k, v in d.items()}, m)
            ua, uc = np.zeros(N, bool), np.zeros(N, bool)
            for j in range(sel.sum()):
                a = contain(G, cs[j], cx[j], cy[j], "any"); c = contain(G, cs[j], cx[j], cy[j], "centre")
                ua |= a; uc |= c
                e = float(d["eqd_mm"][sel][j])
                nrows.append(dict(volume=r.volume, y=int(r.y), eqd_mm=e, stratum=stratum(e), pmax=float(d["pmax"][sel][j]),
                                  k_any=int(a.sum()), k_centre=int(c.sum()), N=N,
                                  **{f"p{n}_any": p_hit(N, int(a.sum()), n) for n in NS},
                                  **{f"p{n}_centre": p_hit(N, int(c.sum()), n) for n in NS}))
            emax = float(d["eqd_mm"][sel].max())
            row.update(eqd_max=emax, stratum=stratum(emax), k_any=int(ua.sum()), k_centre=int(uc.sum()),
                       **{f"p{n}_any": p_hit(N, int(ua.sum()), n) for n in NS},
                       **{f"p{n}_centre": p_hit(N, int(uc.sum()), n) for n in NS})
        rows.append(row)
    R = pd.DataFrame(rows); NR = pd.DataFrame(nrows)
    R.to_csv(f"{C.ROOT}/tables/cover_cases.csv", index=False); NR.to_csv(f"{C.ROOT}/tables/cover_nodules.csv", index=False)
    out = []
    out.append("## patch count per case (full grid, all pilot cases)\n")
    out.append(R.groupby("y").N.describe(percentiles=[.1, .5, .9]).round(0).to_string())
    out.append("\n\n## det5v2 candidate (pmax>=.5) availability by class\n")
    out.append(R.assign(has=R.n_cand > 0).groupby("y").has.agg(["mean", "sum", "count"]).round(3).to_string())
    Q = R[(R.y == 2) & (R.n_cand > 0)].copy()
    ag = {"cases": ("volume", "count"), "N_median": ("N", "median"), "k_any_median": ("k_any", "median"),
          "k_centre_median": ("k_centre", "median"), "k_any0_frac": ("k_any", lambda x: float((x == 0).mean()))}
    for n in NS:
        ag[f"P{n}_any"] = (f"p{n}_any", "mean"); ag[f"P{n}_centre"] = (f"p{n}_centre", "mean")
    order = ["<5 mm", "5-10 mm", ">10 mm"]
    T = pd.concat([Q, Q.assign(stratum="all")]).groupby("stratum").agg(**ag).reindex(order + ["all"])
    T.to_csv(f"{C.ROOT}/tables/cover_definite_by_size.csv")
    out.append("\n\n## 確定 cases with det5v2 pmax>=.5: case-level (largest candidate) — P(>=1 nodule patch among n random)\n")
    out.append(T.round(3).to_string())
    if len(NR):
        Nd = NR[NR.y == 2]
        T2 = pd.concat([Nd, Nd.assign(stratum="all")]).groupby("stratum").agg(nodules=("volume", "count"), k_any_median=("k_any", "median"),
                                       k_centre_median=("k_centre", "median"), P256_any=("p256_any", "mean"),
                                       P256_centre=("p256_centre", "mean"), P1024_centre=("p1024_centre", "mean")).reindex(order + ["all"])
        out.append("\n\n## 確定 cases: per candidate nodule\n")
        out.append(T2.round(3).to_string())
    open(f"{C.ROOT}/tables/cover_summary.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
