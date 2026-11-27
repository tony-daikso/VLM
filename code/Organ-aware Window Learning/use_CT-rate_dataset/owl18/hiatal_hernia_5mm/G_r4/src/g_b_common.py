"""G_r4 heads_b (食道裂孔疝氣, 5 mm only): shared rows / labels / strata.

Rows  = A_baseline/baseline_scores.csv (train 21,484 + dev 2,384, order == U5 data5mm/split_traindev.csv; folds from here).
Label = baseline_scores.label (== v6 labels_traindev.csv hiatal_hernia, asserted).
Status= U5 data5mm/opt6_aux_traindev.csv st_hiatal_hernia (the v6 status file the lung-nodule R4 heads read).
Strata= A_baseline/work/strata_cols.csv (tier / sizeg / typeg / neg_type / eso_mentioned), report-text rules only.
test_locked / official valid are never opened (not present in any of these files; asserted).
"""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
HH = O + "/hiatal_hernia_5mm"
A = HH + "/A_baseline"
G = HH + "/G_r4"
OUT = G + "/heads_b"
U5D = O + "/all5mm/heads/U5_opt6/data5mm"
U5SRC = O + "/all5mm/heads/U5_opt6/src"
RADAR5 = O + "/all5mm/features/radar5.h5"
F = "hiatal_hernia"


def load_rows():
    b = pd.read_csv(A + "/baseline_scores.csv")
    assert set(b["split"]) == {"train", "dev"}
    sp = pd.read_csv(U5D + "/split_traindev.csv")
    assert (sp["volume"].values == b["case_id"].values).all()
    lab = pd.read_csv(U5D + "/labels_traindev.csv").set_index("volume").loc[b["case_id"]]
    assert (lab[F].values == b["label"].values).all(), "baseline label != v6 labels_traindev"
    aux = pd.read_csv(U5D + "/opt6_aux_traindev.csv", usecols=["volume", "split", "st_" + F]).set_index("volume").loc[b["case_id"]]
    assert (aux["split"].values == b["split"].values).all()
    st = pd.read_csv(A + "/work/strata_cols.csv").set_index("volume").loc[b["case_id"]]
    D = SimpleNamespace(vol=b["case_id"].values.astype(str), S=b["split"].values, age=b["age"].values.astype(float),
                        pid=sp["patient_id"].values, y=b["label"].values.astype(float),
                        fold=b["fold"].fillna(-1).values.astype(int), status=aux["st_" + F].values,
                        tier=st["tier"].fillna("").values, sizeg=st["sizeg"].fillna("").values,
                        typeg=st["typeg"].fillna("").values, neg_type=st["neg_type"].fillna("").values,
                        eso=st["eso_mentioned"].values.astype(bool))
    assert (sp.loc[sp["split"] == "train", "fold"].values == D.fold[D.S == "train"]).all()
    D.tr = np.where(D.S == "train")[0]
    D.dv = np.where(D.S == "dev")[0]
    D.folds = sorted(set(D.fold[D.tr]))
    pos = D.y == 1
    assert ((D.tier != "") == pos).all(), "strata tier must be set exactly on positives"
    # 3-class (R4 lin_r_cum / lin_r_soft analogue): 0 陰性, 1 小型/輕度 or v6 probable, 2 其餘陽性
    D.cls = np.where(~pos, 0, np.where((D.sizeg == "small") | (D.status == "probable"), 1, 2)).astype(float)
    D.y_any = (D.cls >= 1).astype(float)
    D.y_def = (D.cls == 2).astype(float)
    assert (D.y_any == D.y).all()
    return D
