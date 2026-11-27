"""pbt_wall5 measure: case groups inside the 3,567 airway_emb_pilot ids (train only; labels read-only; test/valid never read).
Group definitions = pbt_wall/measure/src/select_pilot.py (and eval_pilot.py contrasts):
  pos_definite_clear : y3_L1==2 & clear==1
  neg_clean          : y3_L1==0 & no other lung finding (LUNG10 from peribronchial_thickening_analysis master.pkl)
  unment_comorbid    : neg_type=='unmentioned' & y3_L1!=2 & (bronchiectasis | emphysema)
(no matching here: kernel-stratified and kernel+age +-5 y pair weighting is done in eval).
Writes tables/manifest_3567.csv and lists/ids_{ct,spark}_prio.txt (pilot-303 overlap first, then pos / neg_clean / comorbid, rest)."""
import numpy as np, pandas as pd, os
O = "/media/daikso/Tony/CT-rate/owl18"
AE = O + "/airway_emb_5mm/lists"
ME = O + "/pbt_wall5/measure"
L = pd.read_csv(O + "/pbt3/labels/pbt3_labels.csv", index_col="volume")
M = pd.read_pickle(O + "/peribronchial_thickening_analysis/work/master.pkl")
LUNG = ["emphysema", "atelectasis", "lung_nodule", "lung_opacity", "pleural_effusion", "mosaic_attenuation_pattern",
        "consolidation", "bronchiectasis", "interlobular_septal_thickening", "pulmonary_fibrotic_sequela"]
ids = [l.strip() for l in open(AE + "/ids_order.txt") if l.strip()]
ct = {l.strip() for l in open(AE + "/ids_ct_all.txt") if l.strip()}
sp = {l.strip() for l in open(AE + "/ids_spark_all.txt") if l.strip()}
assert len(ct & sp) == 0 and set(ids) == ct | sp
pil = pd.read_csv(O + "/pbt_wall/measure/tables/pilot_manifest.csv", index_col="volume")
D = L.reindex(ids).join(M[["y_" + f for f in LUNG]], how="left")
D["n_oth"] = D[["y_" + f for f in LUNG]].fillna(0).sum(1)
D["host"] = np.where(D.index.isin(ct), "ct", "spark")
D["in_pilot303"] = D.index.isin(pil.index)
D["pilot_group"] = pil.group.reindex(D.index)
g = pd.Series("other", index=D.index)
g[(D.neg_type == "unmentioned") & (D.y3_L1 != 2) & ((D.y_bronchiectasis == 1) | (D.y_emphysema == 1))] = "unment_comorbid"
g[(D.y3_L1 == 0) & (D.n_oth == 0)] = "neg_clean"
g[(D.y3_L1 == 2) & (D.clear == 1)] = "pos_definite_clear"
D["group"] = g
D["comorbid"] = np.where(D.y_bronchiectasis == 1, "bronchiectasis", np.where(D.y_emphysema == 1, "emphysema", ""))
assert not D.index.str.startswith(("test", "valid")).any()
print(pd.crosstab(D.group, D.split)); print(pd.crosstab(D.group, D.in_pilot303))
chk = D[D.in_pilot303]
print("pilot group agreement:", (chk.group == chk.pilot_group).mean(), len(chk))
D[["split", "fold", "patient_id", "age", "sex", "kernel", "y3_L1", "clear", "neg_type", "group", "comorbid", "n_oth", "host",
   "in_pilot303", "pilot_group"]].to_csv(ME + "/tables/manifest_3567.csv")
pr = {"pos_definite_clear": 1, "neg_clean": 1, "unment_comorbid": 1, "other": 2}
D["prio"] = np.where(D.in_pilot303, 0, D.group.map(pr)) + np.where(D.split == "train", 0, 5)
os.makedirs(ME + "/lists", exist_ok=True)
for h in ("ct", "spark"):
    d = D[D.host == h].sort_values("prio", kind="stable")
    open(f"{ME}/lists/ids_{h}_prio.txt", "w").write("\n".join(d.index) + "\n")
    print(h, len(d), d.prio.value_counts().sort_index().to_dict())
