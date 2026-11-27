#!/usr/bin/env python3
"""Strict 'probable missed label' audit on negatives (report text only): non-negated sentence with a lung-context mosaic-related
phrase; sentences about thyroid / bone / liver / kidney / mass / nodule / lesion dropped (the broad rep_kw net is mostly
thyroid / bone heterogeneity).  Output tables/q2_probable_missed.csv + per-case flags work/probmiss.pkl."""
import re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/A_labels_age/src")
from ma5_common import *
guard()
M = pd.read_pickle(A + "/work/master.pkl"); n = M[M.y == 0]
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
OFF = r"thyroid|bone|liver|kidney|mass|nodul|lesion"
CATS = {"mosaic／air trapping／perfusion 字眼": r"mosaic|air[- ]?trap|trapping|perfusion",
        "肺實質密度不均（parenchyma/lung＋heterogeneous／density difference）":
            r"(parenchym|lung).*(heterogene|inhomogene|density difference|attenuation difference|aeration difference)|"
            r"(heterogene|inhomogene|density difference|attenuation difference|aeration difference).*(parenchym|lung)",
        "small airway disease／bronchiolitis": r"small airway|bronchiolit"}
txt = (n.findings + " " + n.impression)
tot = np.zeros(len(n), bool); R = []
negr = M[(M.split == "train") & (M.y == 0)].s5.rank(pct=True)
for k, p in CATS.items():
    hit = txt.map(lambda t: any(re.search(p, s, re.I) and not re.search(NEG, s, re.I) and not re.search(OFF, s, re.I)
                                for s in re.split(r"(?<=[.;])\s+", str(t)))).values
    tot |= hit
    for sp in ("train", "dev"):
        m = (n.split == sp).values
        R.append({"類別": k, "split": sp, "陰性中命中": int(hit[m].sum()), "占陰性%": 100 * hit[m].mean(),
                  "命中者 s5 在陰性中的百分位中位": negr.reindex(n.index[m & hit]).median() if sp == "train" else np.nan})
for sp in ("train", "dev"):
    m = (n.split == sp).values
    R.append({"類別": "任一（可判定疑漏標）", "split": sp, "陰性中命中": int(tot[m].sum()), "占陰性%": 100 * tot[m].mean(),
              "命中者 s5 在陰性中的百分位中位": negr.reindex(n.index[m & tot]).median() if sp == "train" else np.nan})
M["probmiss"] = False; M.loc[n.index[tot], "probmiss"] = True
tr = M[M.split == "train"]
R.append({"類別": f"D0 OOF 排除疑漏標陰性後 AUROC＝{auroc(tr[~tr.probmiss].y, tr[~tr.probmiss].s5):.4f}（原 {auroc(tr.y, tr.s5):.4f}）",
          "split": "train", "陰性中命中": np.nan, "占陰性%": np.nan, "命中者 s5 在陰性中的百分位中位": np.nan})
R = pd.DataFrame(R); R.to_csv(A + "/tables/q2_probable_missed.csv", index=False)
open(A + "/tables/q2_probable_missed.md", "w").write(md_table(R) + "\n"); print(md_table(R))
M[["probmiss"]].to_pickle(A + "/work/probmiss.pkl")
