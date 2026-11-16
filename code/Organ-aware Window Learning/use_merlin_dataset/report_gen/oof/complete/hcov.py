import pandas as pd
OF = "/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/outputs_final/"
M = pd.read_csv("missing_cells.csv")
J = [("hepatic_steatosis","steatosis",["oof_train.csv","scores_val_descriptive.csv","oof_train_concat_diff.csv","scores_val_concat_diff.csv"]),
     ("splenomegaly","splenomegaly",["oof_train.csv","scores_val.csv"]),
     ("hydronephrosis","hydronephrosis",["oof_train.csv","scores_val_descriptive.csv"]),
     ("ascites","ascites",["oof_train.csv","scores_val_descriptive.csv"]),
     ("bowel_obstruction","bowel_obstruction",["oof_train.csv","scores_val_descriptive.csv"]),
     ("osteopenia","osteopenia",["oof_train.csv","scores_val_descriptive.csv"]),
     ("abdominal_aortic_aneurysm","aaa",["oof_train.csv","scores_val_descriptive.csv"]),
     ("surgically_absent_gallbladder","absent_gb",["oof_train.csv","scores_val_descriptive.csv"]),
     ("atherosclerosis","atherosclerosis",["oof_train.csv","scores_val_descriptive.csv"]),
     ("free_air","free_air",["oof_train.csv","scores_val_descriptive.csv"]),
     ("appendicitis","appendicitis",["oof_train.csv","scores_val_descriptive.csv"]),
     ("biliary_ductal_dilation","biliary",["oof_train.csv","scores_val_descriptive.csv"]),
     ("gallstones","gallstones",["oof_train.csv","scores_val_descriptive.csv"])]
for fd, a, fs in J:
    m = M[M.disease == fd]; tr = set(m[m.split == "train"].study_id); va = set(m[m.split == "val"].study_id)
    out = []
    for f in fs:
        try:
            d = pd.read_csv(OF + f"analysis_{a}/{f}"); ids = set(d.study_id)
            cols = [c for c in d.columns if c not in ("study_id", "fold")]
            out.append(f"{f}: n={len(d)} tr {len(tr & ids)}/{len(tr)} val {len(va & ids)}/{len(va)} cols={cols[:6]}")
        except Exception as e: out.append(f"{f}: ERR {e}")
    print(fd, "\n   " + "\n   ".join(out))
