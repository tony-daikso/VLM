"""d117_5mm_full leakage check (report only, the pre-registered models are NOT changed): can the D117 features predict
(a) 'is pilot' (the pilot was enriched for bronchiectasis, ~26 % vs ~9 %) or (b) the extraction platform (H100 vs 3080/GB10)?
Same frozen heads as the prereg (q = ae_eval.gbm on the 141 frozen quant features, e = ae_eval.emb_model(64, .1) on the pilot emb
columns, q+e = ae_eval.lrf on their OOF logits), same master.pkl folds, train rows only (21,481).  OOF AUROC overall and inside label
strata (bronchiectasis neg / pos), because a feature that predicts the disease also predicts pilot membership.
Platform per case = aux5 meta 'gpu' (collected by the merge step into work/platform.csv).
usage: python -B leak_check.py"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/d117_5mm_full/src")
import f_eval as FE  # noqa: E402

AE = FE.AE
O, D, RES, W = FE.O, FE.D, FE.RES, FE.W


def auc(y, s, m=None):
    if m is not None:
        y, s = y[m], s[m]
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def main():
    M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
    s0o = pd.read_csv(O + "/airway_5mm_restack/s0_5mm/oof_scores.csv").set_index("volume")
    mo = pd.read_csv(O + "/bronchiectasis_mil5/runs/full_c2/oof.csv").set_index("volume")
    tr = [i for i in s0o.index if i in mo.index]
    assert len(tr) == 21481
    X, E, feats = FE.features(tr)
    t = M.loc[tr]
    fo = t.fold.values
    pil = set(l.strip() for l in open(D + "/lists/ids_pilot.txt") if l.strip())
    P = pd.read_csv(W + "platform.csv").set_index("id")["gpu"].reindex(tr)
    plat = P.fillna("missing").map(lambda g: "H100" if "H100" in g else ("3080" if "3080" in g else ("GB10" if "GB10" in g else g))).values
    targets = {"是否 pilot": np.array([i in pil for i in tr], int), "平台 H100（vs 3080／GB10）": (plat == "H100").astype(int)}
    ybx = t["y_bronchiectasis"].values
    ypt = t["y_peribronchial_thickening"].values
    rows, prev = [], []
    for g, nm in ((np.array([i in pil for i in tr]), "pilot"), (plat == "H100", "H100"), (plat == "3080", "3080"), (plat == "GB10", "GB10")):
        for lab, yy in (("支氣管擴張", ybx), ("支氣管周圍增厚", ypt)):
            ok = ~np.isnan(yy)
            prev.append({"群組": nm, "n": int(g.sum()), "疾病": lab, "陽性率 群組內": float(np.nanmean(yy[g & ok])),
                         "陽性率 群組外": float(np.nanmean(yy[~g & ok]))})
    for tn, y in targets.items():
        if y.sum() == 0 or y.sum() == len(y):
            rows.append({"目標": tn, "註": "只有單一類別，無法檢查"})
            continue
        q = AE.L(AE.cv(AE.gbm, X.values, y, fo)[0])
        e = AE.L(AE.cv(lambda: AE.emb_model(AE.PRIMARY["n_pc"], AE.PRIMARY["C"]), E.values, y, fo)[0])
        qe = AE.cv(AE.lrf, np.c_[q, e], y, fo)[0]
        npil = np.array([i not in pil for i in tr])
        for fn, s in (("D117 定量 q", q), ("D117 嵌入 e", e), ("q＋e", qe)):
            r = {"目標": tn, "特徵": fn, "n 正": int(y.sum()), "AUROC 全部": auc(y, s),
                 "AUROC 支擴陰性內": auc(y, s, ybx == 0), "AUROC 支擴陽性內": auc(y, s, ybx == 1)}
            if tn.startswith("平台"):
                r["AUROC 非 pilot 內"] = auc(y, s, npil)
                r["AUROC 非 pilot＋支擴陰性內"] = auc(y, s, npil & (ybx == 0))
            rows.append(r)
    R, Pv = pd.DataFrame(rows), pd.DataFrame(prev)
    R.to_csv(RES + "leak_check_oof.csv", index=False)
    Pv.to_csv(RES + "leak_check_prevalence.csv", index=False)
    cnt = pd.Series(plat).value_counts().to_dict()
    cntp = pd.crosstab(plat, targets["是否 pilot"]).to_dict()
    json.dump({"platform_counts_train": cnt, "platform_by_pilot": {str(k): v for k, v in cntp.items()}}, open(RES + "leak_check_counts.json", "w"),
              ensure_ascii=False, indent=1, default=int)
    from ba_common import md_table
    print(md_table(R.round(3)))
    print(md_table(Pv.round(3)))
    print(cnt, cntp)


if __name__ == "__main__":
    main()
