"""步驟 3：s5（opt6 final 5 mm 肺浸潤分數，現行 5 mm 最佳）＋各特徵集 f 的融合、OOF 評估、dev 只評一次。
融合：LR([s5 logit, f])，cross-fit 在 split.csv 同樣 fold（train fold k 由其他 fold 訓練；dev＝全 train 擬合）。
ALL＝LR([s5]＋全部 f，固定不挑選)；ALL_strict＝不含 D117-ft 衍生（d117q、d117e、d117x、quant_all）與 agesex。
評估（train OOF 主、dev 只看方向）：
  全部（v6 二元，uncertain 遮罩）；年齡 ±2 歲配對；
  GGO 型陽性（v6 detail.pattern＝ground_glass）對全部陰性；實質化／混合型陽性對全部陰性；
  全部陽性 對「有肋膜積液或肺塌陷的陰性」（困難陰性）；全部陽性 對「無積液、無塌陷陰性」。
Δ（融合 − s5）CI：病人層級 bootstrap 1,000 次（年齡配對 200 次）。"""
import os, sys, json, pickle, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bf_common import *
from sklearn.linear_model import LogisticRegression

install_guard()
t0 = time.time()
M = pd.read_pickle(W + "/master.pkl")
vols = M.index.values
y = M.y.values; fold = M.fold.values; age = M.age.values
tr = (M.split == "train").values; dev = ~tr
lab = ~np.isnan(y)
SETS = [s for s in ["agesex", "s17", "s17gbm", "dens", "lobe5", "d117q", "disp", "band", "quant_all", "quant_strict", "hist", "band_hist", "mil",
                    "owl", "radar", "d117e", "d117x"] if os.path.exists(W + f"/f_{s}.pkl")]
F = {s: pd.read_pickle(W + f"/f_{s}.pkl").reindex(vols)["f"].values for s in SETS}
STRICT_EX = {"d117q", "d117e", "d117x", "quant_all", "band", "band_hist", "agesex", "s17gbm"}  # band 含 q_（D117）欄
s5 = M.s5.values

pat = M.pattern.values
negm = lab & (y == 0); posm = lab & (y == 1)
hardneg = negm & ((M.eff.values == 1) | (M.atel.values == 1))
easyneg = negm & ~((M.eff.values == 1) | (M.atel.values == 1))
SUB = {  # name -> evaluation row mask (positives subset ∪ negatives subset)
    "all": lab,
    "ggo_vs_neg": (posm & (pat == "ground_glass")) | negm,
    "consmix_vs_neg": (posm & np.isin(pat, ["consolidation", "mixed"])) | negm,
    "pos_vs_hardneg": posm | hardneg,
    "pos_vs_easyneg": posm | easyneg,
}


def crossfit(cols, C=1.0, name=None):
    Xc = np.column_stack(cols).astype(float)
    Xc = np.where(np.isnan(Xc), np.nanmean(Xc[tr], 0), Xc)
    out = np.full(len(vols), np.nan)
    for k in range(5):
        a = tr & lab & (fold != k); b = tr & (fold == k)
        m = LogisticRegression(C=C, max_iter=2000).fit(Xc[a], y[a]); out[b] = m.decision_function(Xc[b])
    a = tr & lab
    m = LogisticRegression(C=C, max_iter=2000).fit(Xc[a], y[a]); out[dev] = m.decision_function(Xc[dev])
    if name:
        pickle.dump({"model": m, "inputs": name}, open(MOD + f"/fuse_{name}.pkl", "wb"))
    return out


BW_tr = boot_weights(M.patient.values[tr], 1000, seed=0)
BW_dev = boot_weights(M.patient.values[dev], 1000, seed=1)


def dci(a, b, mask, BW, rowsel, n=None):
    m = mask[rowsel]; yy = y[rowsel][m]; aa = a[rowsel][m]; bb = b[rowsel][m]
    d0 = wauc(yy, aa) - wauc(yy, bb)
    W_ = BW[:n] if n else BW
    ds = np.array([wauc(yy, aa, w[m]) - wauc(yy, bb, w[m]) for w in W_])
    return d0, np.nanpercentile(ds, 2.5), np.nanpercentile(ds, 97.5)


def dci_agem(a, b, BW, rowsel, n=200):
    m = lab[rowsel]; yy = y[rowsel][m]; aa = a[rowsel][m]; bb = b[rowsel][m]; gg = age[rowsel][m]
    d0 = matched_wauc(yy, aa, gg) - matched_wauc(yy, bb, gg)
    ds = np.array([matched_wauc(yy, aa, gg, w=w[m]) - matched_wauc(yy, bb, gg, w=w[m]) for w in BW[:n]])
    return d0, np.nanpercentile(ds, 2.5), np.nanpercentile(ds, 97.5)


# ---- counts
cnt = {k: dict(train_pos=int((v & posm & tr).sum()), train_neg=int((v & negm & tr).sum()),
               dev_pos=int((v & posm & dev).sum()), dev_neg=int((v & negm & dev).sum())) for k, v in SUB.items()}
json.dump(cnt, open(T + "/subgroup_counts.json", "w"), indent=1)
print(cnt, flush=True)

preds = {"s5": s5}
rows = []
cands = [(s, [F[s]]) for s in SETS]
cands.append(("ALL", [F[s] for s in SETS if s not in ("agesex", "s17gbm")]))
cands.append(("ALL_strict", [F[s] for s in SETS if s not in STRICT_EX]))
for sname, fx in cands:
    fused = crossfit([s5] + fx, name=sname)
    preds[sname] = fused
    r = dict(set=sname, f_oof=wauc(y[tr & lab], F[sname][tr & lab]) if sname in F else np.nan,
             f_dev=wauc(y[dev & lab], F[sname][dev & lab]) if sname in F else np.nan)
    for sub, msk in SUB.items():
        for part, rs, BW in (("oof", tr, BW_tr), ("dev", dev, BW_dev)):
            mm = msk & rs
            r[f"base_{part}_{sub}"] = wauc(y[mm], s5[mm]); r[f"fused_{part}_{sub}"] = wauc(y[mm], fused[mm])
            if sub == "all" or part == "oof":
                d = dci(fused, s5, msk, BW, rs)
                r.update({f"d_{part}_{sub}": d[0], f"d_{part}_{sub}_lo": d[1], f"d_{part}_{sub}_hi": d[2]})
    r["base_oof_agem"] = matched_wauc(y[tr & lab], s5[tr & lab], age[tr & lab])
    r["fused_oof_agem"] = matched_wauc(y[tr & lab], fused[tr & lab], age[tr & lab])
    d = dci_agem(fused, s5, BW_tr, tr); r.update(d_oof_agem=d[0], d_oof_agem_lo=d[1], d_oof_agem_hi=d[2])
    r["base_dev_agem"] = matched_wauc(y[dev & lab], s5[dev & lab], age[dev & lab])
    r["fused_dev_agem"] = matched_wauc(y[dev & lab], fused[dev & lab], age[dev & lab])
    rows.append(r)
    print(sname, {k: round(v, 4) for k, v in r.items() if k.startswith("d_") and not k.endswith(("_lo", "_hi"))}, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).round(4).to_csv(T + "/fusion_all.csv", index=False)
pickle.dump({"preds": preds, "vols": vols}, open(W + "/pred_fusion.pkl", "wb"))
print("DONE", round(time.time() - t0), flush=True)
