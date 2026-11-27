#!/usr/bin/env python3
"""emphysema_balmil5 step 0 (CT-rate CPU): cohort + emphysema-specific 1:1 matched pairs.

cohort.csv = mosaic_5mm/F_MIL cohort rows (volume, patient_id, split, fold, age, sex, lung_ml_5mm, mask_qc_bad, host) with
  label = official 肺氣腫 D0 label (emphysema_5mm/final/scores emph_binary; 46 uncertain -> NaN, predicted but not trained),
  s5 = opt6 final 5 mm 18-class emphysema score (OOF on train), best = current official D0 score F_D_nk (s5 + 5 mm quant GBM,
  no age/sex, no kernel) OOF on train / final model on dev, kgroup = emphysema_5mm kernel group.
Lineage: F_MIL lineage_rows (copied from Spark) asserted for every row: image root = all5mm vol5 (or md5 copy), z 5.0 mm;
  mask root = 5 mm TS mask, z 5.0 mm; patch [128,3,64,64] uint8.  (mask grid == vol5 grid was asserted at extraction.)
pairs: per positive 1 negative, same split+fold, same sex, |age| <= 2 y, |lung_ml| <= 150 mL, nearest, no replacement."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e_common as C  # noqa: E402

C.guard()
W = C.ROOT + "/work"
F = pd.read_csv(W + "/F_cohort_src.csv")
E = pd.concat([pd.read_csv(C.O + f"/emphysema_5mm/final/scores/emph5_scores_{p}.csv") for p in ("train_oof", "dev")]).set_index("volume")
LIN = pd.read_csv(W + "/F_lineage_rows.csv.gz").set_index("volume")
d = F.drop(columns=["label", "status", "s5"]).set_index("volume")
assert (d.fold == E.fold.reindex(d.index)).all() and (d.split == E.split.reindex(d.index)).all()
d["label"] = E.emph_binary.reindex(d.index)
d["severity"] = E.severity.reindex(d.index)
d["s5"] = E.s5.reindex(d.index)
d["best"] = E.F_D_nk.reindex(d.index)
d["kgroup"] = E.kgroup.reindex(d.index)
L = LIN.reindex(d.index)
pres = L.present.fillna(False).astype(bool)
P = L[pres]
assert (P.img_z.sub(5).abs() < 1e-3).all() and (P.mask_z.sub(5).abs() < 1e-3).all()
assert P.img_ok.astype(bool).all() and P.mask_ok.astype(bool).all() and P.shape_ok.astype(bool).all()
d["lineage_ok"] = pres.values
d = d[d.lineage_ok].reset_index()
assert d.volume.str.startswith("train_").all() and set(d.split) <= {"train", "dev"}
d.to_csv(W + "/cohort.csv", index=False)
print("cohort", len(d), d.groupby(["host", "split"]).label.agg(["count", "sum"]).to_string())

def make_pairs(keys, out):
    rows = []
    for kk, g in d[d.label.notna() & d.sex.notna()].groupby(keys):
        sp, fo = g.split.iloc[0], g.fold.iloc[0]
        pos = g[g.label == 1].sample(frac=1, random_state=0); neg = g[g.label == 0].copy()
        used = set()
        for _, p in pos.iterrows():
            c = neg[(~neg.index.isin(used)) & ((neg.age - p.age).abs() <= 2) & ((neg.lung_ml_5mm - p.lung_ml_5mm).abs() <= 150)]
            if not len(c):
                continue
            dist = (c.age - p.age).abs() / 2 + (c.lung_ml_5mm - p.lung_ml_5mm).abs() / 150
            j = dist.idxmin(); used.add(j)
            pid = f"{sp}_{fo}_{p.volume}"
            rows.append(dict(volume_name=p.volume, split=sp, fold=fo, role="case", pair_id=pid))
            rows.append(dict(volume_name=g.loc[j, "volume"], split=sp, fold=fo, role="control", pair_id=pid))
    pr = pd.DataFrame(rows)
    pr.to_csv(W + "/" + out, index=False)
    print(out, "pairs", pr[pr.role == "case"].groupby("split").size().to_dict(), "of positives",
          d[d.label == 1].groupby("split").size().to_dict())


make_pairs(["split", "fold", "sex"], "pairs_emph_age_sex_lv.csv")                     # full cohort
make_pairs(["host", "split", "fold", "sex"], "pairs_emph_age_sex_lv_byhost.csv")       # pilot (spark-host rows pair within host)
