import pandas as pd, os, glob
OF = "/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/outputs_final/"
M = pd.read_csv("missing_cells.csv")
J = [("hydronephrosis", "region_units/hydronephrosis/out/"), ("free_air", "region_units/free_air/out/"),
     ("ascites", "region_units/ascites/out/"), ("atherosclerosis", "region_units/atherosclerosis/out/"),
     ("gallstones", "region_units/gallstones/out/"), ("appendicitis", "appendicitis_rlq_unit/out/"),
     ("biliary_ductal_dilation", "biliary_improve/out/"), ("osteopenia", "osteopenia_v15/")]
for fd, d in J:
    m = M[M.disease == fd]; tr = set(m[m.split == "train"].study_id); va = set(m[m.split == "val"].study_id)
    print("==", fd, d)
    for f in sorted(glob.glob(OF + d + "*.csv")):
        try: x = pd.read_csv(f, usecols=["study_id"])
        except Exception: continue
        ids = set(x.study_id); print(f"   {os.path.basename(f)}: n={len(x)} tr {len(tr & ids)}/{len(tr)} val {len(va & ids)}/{len(va)}")
