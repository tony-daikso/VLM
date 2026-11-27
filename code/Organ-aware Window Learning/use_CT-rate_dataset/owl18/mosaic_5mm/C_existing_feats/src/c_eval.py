"""C 組 步驟 4：評估。
OOF（train 21,484，標籤非空）為主；dev 2,384 只看方向。病人層級 bootstrap 1,000 次（同一組樣本 → 配對 Δ）。
  AUROC、Δ vs s5；年齡配對（±2 歲，= radar_probe.matched_auc）及其 Δ；肺容積配對（陰性與陽性肺容積差 ≤150 mL）及其 Δ。
肺容積：優先用 A 組 shared/ 的肺容積表（欄名含 lung 與 ml/vol）；沒有就用 emphysema_5mm B_quant 的 lung_raw_ml（5 mm TS 肺葉 10–14
的體積，5 mm 血統）暫代，並在表上註明。"""
import os, sys, glob, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_common import *

install_guard()
t0 = time.time()
M = pd.read_pickle(W + "/master.pkl")
y = M.y.values; tr = (M.split == "train").values; dv = (M.split == "dev").values; lab = ~np.isnan(y)
ls5 = logit(M.s5.values)
NB = int(os.environ.get("NBOOT", 1000))

# ---------------- lung volume
vol_src = None
for f in sorted(glob.glob(O + "/mosaic_5mm/shared/*.csv")):
    try:
        h = pd.read_csv(f, nrows=2)
    except Exception:
        continue
    cand = [c for c in h.columns if "lung" in c.lower() and ("ml" in c.lower() or "vol" in c.lower())]
    idc = [c for c in h.columns if c in ("volume", "volume_name")]
    if cand and idc:
        t = pd.read_csv(f, index_col=idc[0])
        lv = t[cand[0]].reindex(M.index).values.astype(float); vol_src = f"A 組 {os.path.basename(f)}:{cand[0]}"
        break
if vol_src is None:
    lv = pd.read_pickle(W + "/F_dens.pkl")["lung_raw_ml"].values.astype(float)
    vol_src = "C 組暫代：emphysema_5mm B_quant lung_raw_ml（5 mm TS 肺葉 10–14 體積）"
vbin = np.round(lv / 10.0)          # 10 mL bins, tol 15 bins = ±150 mL
age = M.age.values


def pairs(rows, g, tol):
    """all (pos, neg) index pairs among `rows` with |g_pos − g_neg| ≤ tol (g integer)."""
    idx = np.where(rows & lab & ~np.isnan(g))[0]
    yy = y[idx]; gg = g[idx].astype(np.int64)
    P_ = idx[yy == 1]; Nn = idx[yy == 0]
    order = np.argsort(g[Nn], kind="mergesort"); Nn = Nn[order]; gn = g[Nn].astype(np.int64)
    pi, nj = [], []
    for p in P_:
        lo = np.searchsorted(gn, g[p] - tol, "left"); hi = np.searchsorted(gn, g[p] + tol, "right")
        nj.append(Nn[lo:hi]); pi.append(np.full(hi - lo, p, dtype=np.int64))
    return np.concatenate(pi), np.concatenate(nj)


def load_scores():
    S = {"s5": ls5}
    for n in ["dens", "lobe5", "disp", "d117q", "s17", "mil", "owl", "radar", "d117e", "d117x"]:
        fn = f"{W}/pred_{n}.pkl"
        if os.path.exists(fn):
            d = pd.read_pickle(fn)
            for c in ("f", "fusA", "fusB"):
                S[f"{n}:{c}"] = d[c].values
    if os.path.exists(W + "/pred_combo.pkl"):
        d = pd.read_pickle(W + "/pred_combo.pkl")
        for c in d.columns:
            S[f"combo:{c}"] = d[c].values
    return S


S = load_scores()
names = list(S)
res = []
for part, rows in (("OOF", tr), ("dev", dv)):
    r = rows & lab
    pa = pairs(rows, age, 2); pv = pairs(rows, vbin, 15)
    print(part, "pairs age", len(pa[0]), "vol", len(pv[0]), time.time() - t0, flush=True)
    C_age = {n: ((S[n][pa[0]] > S[n][pa[1]]) + 0.5 * (S[n][pa[0]] == S[n][pa[1]])).astype(np.float32) for n in names}
    C_vol = {n: ((S[n][pv[0]] > S[n][pv[1]]) + 0.5 * (S[n][pv[0]] == S[n][pv[1]])).astype(np.float32) for n in names}
    pt = {n: (wauc(y[r], S[n][r]), C_age[n].mean(), C_vol[n].mean()) for n in names}
    B = {n: np.zeros((NB, 3)) for n in names}
    for b, w in enumerate(boot_weights(M.patient.values, NB, seed=0)):
        wa = (w[pa[0]] * w[pa[1]]).astype(np.float32); wv = (w[pv[0]] * w[pv[1]]).astype(np.float32)
        sa, sv = wa.sum(), wv.sum()
        for n in names:
            B[n][b] = (wauc(y[r], S[n][r], w[r]), C_age[n] @ wa / sa, C_vol[n] @ wv / sv)
        if b % 200 == 0:
            print(part, "boot", b, time.time() - t0, flush=True)
    for n in names:
        d = B[n] - B["s5"]
        lo, hi = np.percentile(B[n], [2.5, 97.5], 0); dlo, dhi = np.percentile(d, [2.5, 97.5], 0)
        dpt = np.array(pt[n]) - np.array(pt["s5"])
        res.append(dict(part=part, score=n, auc=pt[n][0], auc_lo=lo[0], auc_hi=hi[0], d_auc=dpt[0], d_auc_lo=dlo[0], d_auc_hi=dhi[0],
                        age=pt[n][1], age_lo=lo[1], age_hi=hi[1], d_age=dpt[1], d_age_lo=dlo[1], d_age_hi=dhi[1],
                        vol=pt[n][2], vol_lo=lo[2], vol_hi=hi[2], d_vol=dpt[2], d_vol_lo=dlo[2], d_vol_hi=dhi[2],
                        n_pos=int((y[r] == 1).sum()), n_neg=int((y[r] == 0).sum()), pairs_age=len(pa[0]), pairs_vol=len(pv[0])))
R = pd.DataFrame(res)
R.to_csv(T + "/metrics_all.csv", index=False, float_format="%.4f")
# sanity: age-matched point estimate equals radar_probe.matched_auc on s5
sys.path.insert(0, O + "/scripts")
chk = {}
try:
    from radar_probe import matched_auc
    r = tr & lab
    chk["radar_probe_matched_auc_s5_oof"] = float(matched_auc(y[r], M.s5.values[r], age[r]))
except Exception as e:
    chk["radar_probe_import_error"] = repr(e)
chk["ours_age_s5_oof"] = float(R[(R.part == "OOF") & (R.score == "s5")].age.iloc[0])
chk["lung_volume_source"] = vol_src
chk["n_boot"] = NB
json.dump(chk, open(T + "/eval_meta.json", "w"), indent=1, ensure_ascii=False)
print(chk, "DONE", time.time() - t0, flush=True)
