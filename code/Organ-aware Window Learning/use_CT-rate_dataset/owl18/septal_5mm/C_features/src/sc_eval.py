"""septal C 步驟 2：5 mm base 與各特徵集的融合、OOF 評估、dev 只評一次。
base（全部純 5 mm，all5mm U3/U4 out5mm；fold 已 assert 與 split.csv 相同）：
  OWL 3 個（E0/E2/E3_late sel）、RADAR 5 個（lin_gate/mlp_gate/shared_mlp/organ_attn/xgb）
  B_OWL ＝ 3 個 OWL 中 train OOF AUROC 最高者；B_RAD ＝ 5 個 RADAR 中最高者（只用 train OOF 挑）
  B8 ＝ 8 個 base logit 的 LR（cross-fit 在同樣 fold；dev＝全 train 擬合）＝ 本報告的「5 mm base」
  s5 ＝ redo5mm opt6_5mm final（純 5 mm 18 類堆疊）只當參考列
融合 A：LR([base logit, f])，cross-fit。mode all：在全部 train 列上；mode op：只在肺浸潤陽性列上訓練與評估。
ALL：LR([base] + 全部 f)（固定，不挑選）。
評估：train OOF AUROC（全部、肺浸潤陽性、肺浸潤陰性、年齡 ±2 配對）；Δ 對 base 用病人層級 bootstrap 1,000 次（同一組權重）。
dev：只在最後評一次（不用來挑任何東西）。模型存 models/。"""
import os, sys, json, pickle, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sc_common import *
from sklearn.linear_model import LogisticRegression

install_guard()
t0 = time.time()
M = pd.read_pickle(W + "/master.pkl")
vols = M.index.values
y = M.y.values; op = M.op.values; fold = M.fold.values
tr = (M.split == "train").values; dev = ~tr
lab = ~np.isnan(y)
OWL = list(OWL_RUNS); RAD = list(RADAR_RUNS)
SETS = [s for s in ["agesex", "s17", "dens", "lobe5", "d117q", "disp", "quant_all", "mil", "owl", "radar", "d117e", "d117x"]
        if os.path.exists(W + f"/f_{s}.pkl")]
F = {s: pd.read_pickle(W + f"/f_{s}.pkl").reindex(vols) for s in SETS}


def auc_on(s, mask):
    m = mask & lab & ~np.isnan(s)
    return wauc(y[m], s[m])


def crossfit(Xc, rowmask, C=1.0, name=None):
    """LR cross-fit：train fold k 由其他 fold 的 rowmask 列訓練；dev 由全部 rowmask train 列訓練。"""
    Xc = np.column_stack(Xc).astype(float)
    Xc = np.where(np.isnan(Xc), np.nanmean(Xc[tr], 0), Xc)
    out = np.full(len(vols), np.nan)
    for k in range(5):
        a = tr & lab & rowmask & (fold != k); b = tr & (fold == k)
        m = LogisticRegression(C=C, max_iter=2000).fit(Xc[a], y[a]); out[b] = m.decision_function(Xc[b])
    a = tr & lab & rowmask
    m = LogisticRegression(C=C, max_iter=2000).fit(Xc[a], y[a]); out[dev] = m.decision_function(Xc[dev])
    if name:
        pickle.dump({"model": m, "inputs": name, "train_rows": "train" + ("_op" if rowmask is not True and rowmask.sum() < tr.sum() else "")},
                    open(MOD + f"/fuse_{name}.pkl", "wb"))
    return out


ALLR = np.ones(len(vols), bool); OPR = op == 1; NOP = op == 0
# ---------------- bases
base_rows = []
for b in OWL + RAD + ["s5"]:
    s = M[b].values
    base_rows.append(dict(base=b, oof_all=auc_on(s, tr), oof_op=auc_on(s, tr & OPR), oof_nonop=auc_on(s, tr & NOP),
                          oof_agem=matched_wauc(y[tr & lab], s[tr & lab], M.age.values[tr & lab]),
                          dev_all=auc_on(s, dev), dev_op=auc_on(s, dev & OPR)))
BT = pd.DataFrame(base_rows).set_index("base")
B_OWL = BT.loc[OWL, "oof_all"].idxmax(); B_RAD = BT.loc[RAD, "oof_all"].idxmax()
S = {"B_OWL": M[B_OWL].values, "B_RAD": M[B_RAD].values,
     "B8": crossfit([M[b].values for b in OWL + RAD], ALLR, name="B8"),
     "B_OWLRAD": crossfit([M[B_OWL].values, M[B_RAD].values], ALLR, name="B_OWLRAD")}
S["B8_op"] = crossfit([M[b].values for b in OWL + RAD], OPR, name="B8_op")
for k in ("B8", "B_OWLRAD", "B8_op"):
    s = S[k]
    BT.loc[k] = dict(oof_all=auc_on(s, tr), oof_op=auc_on(s, tr & OPR), oof_nonop=auc_on(s, tr & NOP),
                     oof_agem=matched_wauc(y[tr & lab], s[tr & lab], M.age.values[tr & lab]), dev_all=auc_on(s, dev), dev_op=auc_on(s, dev & OPR))
BT.index.name = "base"
BT.round(4).to_csv(T + "/base_auroc.csv")
print(BT.round(4), "\nB_OWL", B_OWL, "B_RAD", B_RAD, flush=True)
json.dump({"B_OWL": B_OWL, "B_RAD": B_RAD}, open(W + "/base_choice.json", "w"))

# ---------------- bootstrap weights (patient level), train OOF and dev separately
BW_tr = boot_weights(M.patient.values[tr], 1000, seed=0)
BW_dev = boot_weights(M.patient.values[dev], 1000, seed=1)


def delta_ci(s_new, s_old, mask, BW, rowsel):
    """Δ AUROC (new − old) on rows mask (subset of rowsel), CI from bootstrap weights BW defined on rowsel rows."""
    m = mask[rowsel]
    yy = y[rowsel][m]; a = s_new[rowsel][m]; b = s_old[rowsel][m]
    d0 = wauc(yy, a) - wauc(yy, b)
    ds = np.array([wauc(yy, a, w[m]) - wauc(yy, b, w[m]) for w in BW])
    return d0, np.nanpercentile(ds, 2.5), np.nanpercentile(ds, 97.5)


preds = {}
rows = []
for bname in ("B8", "B_OWL", "B_RAD"):
    bs = S[bname]
    for sname in SETS + ["ALL"]:
        for mode in ("all", "op"):
            rm = ALLR if mode == "all" else OPR
            if sname == "ALL":
                fx = [F[s][f"f_{mode}"].values for s in SETS if s != "agesex"]
                fused = crossfit([bs] + fx, rm, name=f"{bname}_ALL_{mode}")
                falone = np.full(len(vols), np.nan)
            else:
                f = F[sname][f"f_{mode}"].values
                falone = f
                fused = crossfit([bs, f], rm, name=f"{bname}_{sname}_{mode}")
            if mode == "op":
                fused = np.where(OPR, fused, np.nan)       # op-mode 只定義在肺浸潤陽性列
            preds[(bname, sname, mode)] = fused
            r = dict(base=bname, set=sname, mode=mode,
                     f_oof_all=auc_on(falone, tr) if mode == "all" else np.nan, f_oof_op=auc_on(falone, tr & OPR),
                     f_dev_op=auc_on(falone, dev & OPR),
                     base_oof_all=auc_on(bs, tr), base_oof_op=auc_on(bs, tr & OPR),
                     fused_oof_all=auc_on(fused, tr) if mode == "all" else np.nan, fused_oof_op=auc_on(fused, tr & OPR),
                     base_dev_all=auc_on(bs, dev), base_dev_op=auc_on(bs, dev & OPR),
                     fused_dev_all=auc_on(fused, dev) if mode == "all" else np.nan, fused_dev_op=auc_on(fused, dev & OPR))
            if mode == "all":
                r["fused_oof_agem"] = matched_wauc(y[tr & lab], fused[tr & lab], M.age.values[tr & lab])
                r["base_oof_agem"] = matched_wauc(y[tr & lab], bs[tr & lab], M.age.values[tr & lab])
            if bname == "B8":
                if mode == "all":
                    d = delta_ci(fused, bs, lab, BW_tr, tr); r.update(d_oof_all=d[0], d_oof_all_lo=d[1], d_oof_all_hi=d[2])
                    d = delta_ci(fused, bs, lab, BW_dev, dev); r.update(d_dev_all=d[0], d_dev_all_lo=d[1], d_dev_all_hi=d[2])
                d = delta_ci(fused, bs, lab & OPR, BW_tr, tr); r.update(d_oof_op=d[0], d_oof_op_lo=d[1], d_oof_op_hi=d[2])
                d = delta_ci(fused, bs, lab & OPR, BW_dev, dev); r.update(d_dev_op=d[0], d_dev_op_lo=d[1], d_dev_op_hi=d[2])
            else:
                r["d_oof_all"] = r["fused_oof_all"] - r["base_oof_all"] if mode == "all" else np.nan
                r["d_oof_op"] = r["fused_oof_op"] - r["base_oof_op"]
                r["d_dev_op"] = r["fused_dev_op"] - r["base_dev_op"]
            rows.append(r)
            print(bname, sname, mode, {k: round(v, 4) for k, v in r.items() if isinstance(v, float) and k.startswith(("d_oof", "fused_oof"))},
                  round(time.time() - t0), flush=True)
R = pd.DataFrame(rows)
R.round(4).to_csv(T + "/fusion_all.csv", index=False)
pickle.dump({"preds": preds, "S": S, "vols": vols}, open(W + "/pred_fusion.pkl", "wb"))
print("DONE", round(time.time() - t0), flush=True)
