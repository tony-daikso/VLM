import pandas as pd, numpy as np, os
OF = "/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/outputs_final/"; RU = OF + "region_units/"
M = pd.read_csv("missing_cells.csv")
for code, unit, fd in (("hn", "hydronephrosis", "hydronephrosis"), ("fa", "free_air", "free_air"), ("asc", "ascites", "ascites"),
                       ("ath", "atherosclerosis", "atherosclerosis"), ("gs", "gallstones", "gallstones")):
    ids = set(M[M.disease == fd].study_id)
    z = np.load(RU + f"probe_inputs/main_{code}.npz", mmap_mode="r"); mi = set(z["ids"])
    lab = pd.read_csv(RU + f"probe_inputs/labels_{code}.csv")
    emb = set(f[:-4] for f in os.listdir(RU + unit + "/emb"))
    l = lab[lab.study_id.isin(ids)]
    print(code, "miss", len(ids), "in main", len(ids & mi), "emb files", len(ids & emb), "in labels", len(l), "y NaN", int(l.y.isna().sum()),
          "labels cols", list(lab.columns), lab.split.value_counts().to_dict())
for nm, d in (("rlq", OF + "appendicitis_rlq_unit/emb_rlq"), ("bd5", OF + "biliary_improve/emb_porta")):
    fd = "appendicitis" if nm == "rlq" else "biliary_ductal_dilation"
    ids = set(M[M.disease == fd].study_id); emb = set(f[:-4] for f in os.listdir(d))
    print(nm, "miss", len(ids), "emb files", len(ids & emb), "total files", len(emb))
