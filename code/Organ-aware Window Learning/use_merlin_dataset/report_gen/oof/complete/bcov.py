import pandas as pd
W = "/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/outputs_final/biliary_improve/work/"
M = pd.read_csv("missing_cells.csv"); m = M[M.disease == "biliary_ductal_dilation"]
tr = set(m[m.split == "train"].study_id); va = set(m[m.split == "val"].study_id)
for f in ("labels_trval.csv", "meta_trval.csv", "oof_train.csv", "scores_val_descriptive.csv", "bd2_oof_train.csv", "bd2_val.csv", "bd5_oof_train.csv", "bd5_val.csv", "hu_all.csv", "bd3_all.csv"):
    d = pd.read_csv(W + f); ids = set(d.study_id)
    print(f, len(d), "tr", len(tr & ids), "val", len(va & ids), list(d.columns)[:8])
