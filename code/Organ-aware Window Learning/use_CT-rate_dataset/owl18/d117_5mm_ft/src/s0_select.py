"""d117_5mm_ft step 0: pick the fine-tuning cases (train split only, patient-disjoint from the 3,567 pilot, dev, test_locked,
exclude) + an nnU-Net monitor set + a held-out QC set.
 - one volume per patient (first reconstruction in sorted order), chest region, 5 mm TS total mask present in all5mm
 - enrichment (labels_disease18_v6_1, train labels only; seg training uses no disease label otherwise):
   ~30 % of train/monitor cases are bronchiectasis or peribronchial-thickening positive; QC = 50 bronchiectasis-positive + 100 other
 - seed 117
outputs lists/: ids_train.txt (2,400), ids_monitor.txt (100, nnU-Net val), ids_qc.txt (150), ids_all_ft.txt (= union),
                ids_pilot.txt (copy of airway_emb_pilot/lists/ids_pilot.txt), select_meta.csv, select_report.json
test_locked is never opened (ids only from split.csv column split)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

O = Path("/media/daikso/Tony/CT-rate/owl18")
D = O / "d117_5mm_ft"
rng = np.random.default_rng(117)
s = pd.read_csv(O / "split.csv")
L = pd.read_csv(O / "labels_disease18_v6_1.csv", usecols=["volume", "bronchiectasis", "peribronchial_thickening"])
pil = [l.strip() for l in open(O / "airway_emb_pilot/lists/ids_pilot.txt") if l.strip()]
masks = {p.name[:-7] for p in (O / "all5mm/features/masks").glob("*.nii.gz")}
bad_pat = set(s.patient_id[s.split.isin(["dev", "test_locked", "exclude"])]) | set(s.patient_id[s.volume.isin(pil)])
c = s[(s.split == "train") & ~s.patient_id.isin(bad_pat) & s.region_combo.astype(str).str.contains("胸部") & s.volume.isin(masks)]
c = c.sort_values("volume").groupby("patient_id", as_index=False).first()
c = c.merge(L, on="volume", how="left")
c["be"] = (c.bronchiectasis == 1).astype(int)
c["pbt"] = (c.peribronchial_thickening == 1).astype(int)
c["pos"] = ((c.be + c.pbt) > 0).astype(int)
print("candidates", len(c), "be+", c.be.sum(), "pbt+", c.pbt.sum(), "either", c.pos.sum())
qc_be = c[c.be == 1].sample(50, random_state=117)
rest = c.drop(qc_be.index)
qc_ot = rest[rest.be == 0].sample(100, random_state=118)
qc = pd.concat([qc_be, qc_ot])
rest = rest.drop(qc_ot.index)
n_tr = 2500
n_pos = min(int(0.3 * n_tr), int(rest.pos.sum()))
tr = pd.concat([rest[rest.pos == 1].sample(n_pos, random_state=119), rest[rest.pos == 0].sample(n_tr - n_pos, random_state=120)])
tr = tr.sample(frac=1, random_state=121)
mon, trn = tr.iloc[:100], tr.iloc[100:]
for a, b in [(trn, mon), (trn, qc), (mon, qc)]:
    assert not set(a.patient_id) & set(b.patient_id)
allp = set(trn.patient_id) | set(mon.patient_id) | set(qc.patient_id)
assert not allp & bad_pat and not (set(trn.volume) | set(mon.volume) | set(qc.volume)) & set(pil)
L_ = D / "lists"
L_.mkdir(exist_ok=True)
w = lambda n, v: (L_ / n).write_text("".join(f"{x}\n" for x in sorted(v)))
w("ids_train.txt", trn.volume); w("ids_monitor.txt", mon.volume); w("ids_qc.txt", qc.volume)
w("ids_all_ft.txt", list(trn.volume) + list(mon.volume) + list(qc.volume)); w("ids_pilot.txt", pil)
meta = pd.concat([trn.assign(role="train"), mon.assign(role="monitor"), qc.assign(role="qc")])
meta[["volume", "patient_id", "role", "be", "pbt", "age", "sex"]].to_csv(L_ / "select_meta.csv", index=False)
rep = dict(candidates=int(len(c)), train=len(trn), monitor=len(mon), qc=len(qc),
           train_be=int(trn.be.sum()), train_pbt=int(trn.pbt.sum()), qc_be=int(qc.be.sum()), pilot=len(pil),
           rule="train split only; patients disjoint from pilot, dev, test_locked, exclude; 1 vol/patient; chest; 5 mm mask present")
(L_ / "select_report.json").write_text(json.dumps(rep, indent=1))
print(rep)
