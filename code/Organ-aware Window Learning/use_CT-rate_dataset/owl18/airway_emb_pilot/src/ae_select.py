"""airway_emb_pilot step 0: pick the pilot ids (train/dev only; test_locked never read).
Universe = the 7,402 train/dev cases that already have airway quant features (fibrosis_analysis/work/quant_raw.pkl).
  dev  : all 868 subset dev cases (one-shot check at the end)
  train: all subset train cases positive for 支氣管擴張 or 支氣管周圍增厚 + random others (stratified by fold) -> 2,700
Writes lists/ids_pilot.txt (train first, then dev), lists/pilot_meta.csv."""
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
A = O + "/airway_emb_pilot"
M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
sp = pd.read_csv(O + "/split.csv", usecols=["volume", "split"]).set_index("volume").split
D = M.loc[M.index.intersection(Q.index)]
assert set(sp.loc[D.index]) <= {"train", "dev"}
assert (sp.loc[D.index] == D.split).all()
rng = np.random.default_rng(20261118)
tr = D[D.split == "train"]
pos = tr[(tr.y_bronchiectasis == 1) | (tr.y_peribronchial_thickening == 1)]
rest = tr.drop(pos.index)
N_TR = 2700
need = N_TR - len(pos)
pick = []
for k, g in rest.groupby("fold"):     # proportional per fold
    n = int(round(need * len(g) / len(rest)))
    pick += list(rng.choice(g.index.values, size=min(n, len(g)), replace=False))
pick = pick[:need]
trs = list(pos.index) + pick
dv = list(D[D.split == "dev"].index)
ids = sorted(trs) + sorted(dv)
open(A + "/lists/ids_pilot.txt", "w").write("\n".join(ids) + "\n")
P = D.loc[ids, ["split", "fold", "age", "y_bronchiectasis", "y_peribronchial_thickening", "y_emphysema", "y_atelectasis"]]
P.to_csv(A + "/lists/pilot_meta.csv")
print(len(ids), P.groupby("split")[["y_bronchiectasis", "y_peribronchial_thickening", "y_emphysema", "y_atelectasis"]].agg(["sum", "count"]).T)
print(P[P.split == "train"].fold.value_counts().sort_index())
