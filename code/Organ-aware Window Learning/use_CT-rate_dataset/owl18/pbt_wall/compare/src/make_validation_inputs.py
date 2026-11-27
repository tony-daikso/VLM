#!/usr/bin/env python3
"""Build validation inputs for compare.py (no new model, no labels touched):
  work/validation_inputs/train3_<id>.csv   standard score CSV from pbt3/train3/oof/scores_train_oof_and_dev.csv
                                           (H_B_p = self-check, H_A_p2 / H_A_p2h / H_L0_p = other retrained variants)
  work/validation_inputs/noise50.csv       50 Gaussian-noise features (seed 1118) -> leakage check of the feature-stack path
  work/validation_inputs/routes_validation.tsv  registry for the validation runs"""
import os

import numpy as np
import pandas as pd

T3 = "/media/daikso/Tony/CT-rate/owl18/pbt3/train3"
VI = "/media/daikso/Tony/CT-rate/owl18/pbt_wall/compare/work/validation_inputs"
os.makedirs(VI, exist_ok=True)
S = pd.read_csv(T3 + "/oof/scores_train_oof_and_dev.csv", index_col=0)
assert set(S.split.unique()) <= {"train", "dev"}
IDS = ["H_B_p", "H_A_p2", "H_A_p2h", "H_L0_p"]
for i in IDS:
    pd.DataFrame({"volume": S.index, "split": S.split.values, "fold": S.fold.values, "score_pbt": S[i].values,
                  "score_bronchiectasis": np.nan, "variant": i}).to_csv(f"{VI}/train3_{i}.csv", index=False)
rng = np.random.default_rng(1118)
tr = S[S.split == "train"]
N = pd.DataFrame(rng.standard_normal((len(tr), 50)), index=tr.index, columns=[f"noise{j:02d}" for j in range(50)])
N.index.name = "volume"
N.to_csv(f"{VI}/noise50.csv")
R = ["#name\trole\tkind\tpath\tvariant\tfused\tprimary\tfeat_regex",
     f"H_B_p（自己對自己）\tval\tscore\t{VI}/train3_H_B_p.csv\t\t1\t\t",
     f"H_A_p2\tval\tscore\t{VI}/train3_H_A_p2.csv\t\t1\t\t",
     f"H_A_p2h\tval\tscore\t{VI}/train3_H_A_p2h.csv\t\t1\t\t",
     f"H_L0_p\tval\tscore\t{VI}/train3_H_L0_p.csv\t\t1\t\t",
     f"H_L0_p 堆疊路徑測試\tval\tscore\t{VI}/train3_H_L0_p.csv\t\t0\t\t",
     f"noise50 特徵（洩漏檢查）\tval\tfeature\t{VI}/noise50.csv\t\t\t\t"]
open(f"{VI}/routes_validation.tsv", "w").write("\n".join(R) + "\n")
print("wrote", VI, os.listdir(VI))
