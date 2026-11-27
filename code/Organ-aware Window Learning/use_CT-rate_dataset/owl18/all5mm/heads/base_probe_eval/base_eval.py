#!/usr/bin/env python3
"""肺結節 base（無優化）：既有 5 mm 凍結特徵 probe 分數，用頁面主指標重算 AUROC（不訓練、不推論）。
rows / labels / bootstrap = all5mm/src/a5_nod_final.py（det5mm main set、labels v3、沒提到算陰性、病人 bootstrap 1000，
OOF seed 0、dev seed 1）。分數 = 各 probe 既有 oof_scores.csv / dev_scores.csv 的 lung_nodule 機率。test_locked / 官方 valid 不讀。"""
import os, sys
import numpy as np, pandas as pd
A5 = "/media/daikso/Tony/CT-rate/owl18/all5mm"
sys.path.insert(0, os.path.join(A5, "src"))
import a5_nod_final as F  # noqa
OUT = os.path.join(A5, "heads", "base_probe_eval")
SRC = {
    "OWL E0 全平均（v6，5 mm）": os.path.join(A5, "heads/U4_owl_probe/out5mm/v6/runs/E0__mean__stdunit"),
    "OWL E0 逐類選（v6，5 mm）": os.path.join(A5, "heads/U4_owl_probe/out5mm/v6/runs/E0__sel__stdunit"),
    "RADAR lin_gate（5 mm）": os.path.join(A5, "heads/U3_radar_base/out5mm/lin_gate"),
}
def score(d, vols):
    o = pd.read_csv(os.path.join(d, "oof_scores.csv")).drop(columns=["fold"], errors="ignore")
    v = pd.read_csv(os.path.join(d, "dev_scores.csv"))
    x = pd.concat([o, v]).drop_duplicates("volume").set_index("volume").reindex(vols)["lung_nodule"].values.astype(float)
    assert not np.isnan(x).any()
    return x
Zall = F.S7.load_all()
Z = F.rows_main(Zall)
Z = dict(Z, cls_v2=Z["cls_v3"])
tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
a5, b5 = F.read_r4(Z["vol"])
S = {k: score(d, Z["vol"]) for k, d in SRC.items()}
res = []
for part, idx, seed in (("train OOF", tr, 0), ("dev", dv, 1)):
    models = {k: {"A": s[idx], "B": s[idx]} for k, s in S.items()}
    models["R4 單獨・5 mm（對照）"] = {"A": a5[idx], "B": b5[idx]}
    R, _ = F.evaluate(models, Z, idx, [], seed)
    R["part"] = part
    res.append(R)
R = pd.concat(res)
R.to_csv(os.path.join(OUT, "nodule_base.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 100):
    print(R)
