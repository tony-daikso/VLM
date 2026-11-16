"""S2 Exp O inputs (as cg10k_best/cg_bprobe.py prep, CG main only): <code>/main.npz (Merlin main_frp rows + CG main rows,
5 pelvis units), <code>/labels.csv (Merlin labels_<code> train/val + CG rows split 'cg', y 0 = never fitted), <code>/emb symlinks."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import s2common as C
U = C.DATA / "u"
m = np.load(U / "probe_inputs/main_frp.npz"); units = [str(u) for u in m["units"]]
C.assert_trval(m["ids"])
z = np.load(U / "mat/cg_main.npz"); cu = [str(u) for u in z["units"]]; ui = [cu.index(u) for u in units]
cg_ids = z["ids"].astype("<U12"); assert not any(i.startswith(("AC", "D_")) for i in cg_ids)
E = np.concatenate([m["E"], z["E"][:, ui].astype(m["E"].dtype)]); P = np.concatenate([m["P"], z["P"][:, ui].astype(m["P"].dtype)])
ids = np.concatenate([m["ids"].astype("<U12"), cg_ids])
for code in ("frp", "frpp"):
    d = U / code; (d / "emb").mkdir(parents=True, exist_ok=True)
    np.savez(d / "main.npz", E=E, P=P, ids=ids, units=m["units"])
    lab = pd.read_csv(U / f"probe_inputs/labels_{code}.csv")
    assert set(lab.split) <= {"train", "val"}; C.assert_trval(lab.study_id, lab.split)
    pd.concat([lab, pd.DataFrame({"study_id": cg_ids, "split": "cg", "y": 0.0})], ignore_index=True).to_csv(d / "labels.csv", index=False)
    for src in (U / "fracture_pelvis_r2/emb", U / "bemb/frp/main"):
        for f in os.listdir(src):
            t = d / "emb" / f
            if not t.exists(): os.symlink(src / f, t)
    print(code, E.shape, len(os.listdir(d / "emb")), flush=True)
