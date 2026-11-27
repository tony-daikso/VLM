"""馬賽克衰減 × R4（E 組，2026-11-26）shared paths / 5 mm guard / helpers.

R4 = nodule3 `n3_stack.py` set "R4" = blocks base_radar + opt6_radar + emb_radar (RADAR-only stack), as re-run on 5 mm by
all5mm/heads/U6_stacks/src/u6_n3_stack.py (out5mm/R4).  Here the same recipe is rebuilt for mosaic_attenuation_pattern:
  base_radar : U3 out5mm 5 RADAR bases (lin_gate, mlp_gate, shared_mlp, organ_attn, xgb), mosaic column, logit
  opt6_radar : opt6 `rflat` heads (opt6_u5.py, LBFGS weighted LR on RADAR whole+organ emb) re-trained for mosaic on radar5
  emb_radar  : n3_emb `lin_r` (class-balanced LBFGS LR on the same RADAR flat features, lam grid 1e-3..1), binary head A
  stacker    : StandardScaler + LogisticRegression, nested by split.csv fold, C in (.001,.003,.01,.03,.1,1) on OOF AUROC,
               dev = full-train refit (identical to u6_n3_stack.nested / fit_bin).
Pure 5 mm: every input is radar5.h5 (RADAR+ frozen on all5mm vol5 + all5mm 5 mm TS mask) or a model trained on it.
train 5-fold OOF = main evidence; dev only for direction; test_locked / official valid never opened.
"""
import builtins
import fcntl
import os
import sys

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
E = O + "/mosaic_5mm/E_R4"
SH = O + "/mosaic_5mm/shared"
A5 = O + "/all5mm"
RADAR5 = A5 + "/features/radar5.h5"
RADAR5_NPZ = A5 + "/features/radar"
MASK5 = A5 + "/features/masks"
U3 = A5 + "/heads/U3_radar_base/out5mm"
U5 = A5 + "/heads/U5_opt6"
U5D = U5 + "/data5mm"
R5F = O + "/redo5mm/atelectasis/opt6_5mm/final"       # s5 (pure 5 mm, A-group verified)
LOCK = O + "/hdd.lock"
F = "mosaic_attenuation_pattern"
RADAR_BASES = ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"]

# forbidden: thin products, old void analyses, thin-hardware reruns, A6000 thin backups, raw CTDATA, test/valid
FORBID = ("test_locked", "valid_fixed", "valid_reports", "validation_", "/media/daikso/CTDATA", "/owl18/masks/",
          "ft_cache", "masks_thin", "mosaic_attenuation_analysis", "/owl18/opt6/", "opt6/final/v6", "owl_probe",
          "nodule_feats", "airway_emb_5mm", "pbt_wall5", "/owl18/det5mm/", "/owl18/nodule3/", "/owl18/nodule_enc/",
          "out_thin", "runs_thin", "U5_opt6/data/", "out_repro", "Tony_backup", "/A6000/", "/owl18/radar_models",
          "/owl18/radar_probe", "/owl18/emb/", "/owl18/patches", "/owl18/prep/", "emb_matrix_thin", "deprecated/",
          "radar_traindev_thin", "/owl18/pbt_wall/")
H5_ALLOWED = (RADAR5, U5D + "/radar_traindev.h5")
OPENED = set()


def _bad(p):
    return any(f in p for f in FORBID)


def guard():
    """audit hook: refuse opening any forbidden path; h5py (C-level open, no audit event) is whitelisted explicitly."""
    def hook(ev, args):
        if ev in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.fsdecode(args[0]) if not isinstance(args[0], str) else args[0]
            p = os.path.abspath(p)
            if _bad(p):
                raise PermissionError("FORBIDDEN (5 mm rule) read: " + p)
            if ev == "open" and p.startswith("/media/"):
                OPENED.add(p)
    sys.addaudithook(hook)
    try:
        import h5py
        _orig = h5py.File.__init__

        def _init(self, name, *a, **k):
            if not isinstance(name, (str, bytes, os.PathLike)):      # internal re-wrap of an already-open FileID
                return _orig(self, name, *a, **k)
            p = os.path.abspath(os.fsdecode(name))
            if p not in H5_ALLOWED:
                raise PermissionError("h5 not whitelisted (5 mm rule): " + p)
            OPENED.add(p)
            return _orig(self, name, *a, **k)
        h5py.File.__init__ = _init
    except ImportError:
        pass


def opened_summary():
    """opened /media files collapsed per directory (n files) for the lineage record."""
    from collections import Counter
    c = Counter(os.path.dirname(p) for p in OPENED)
    return {d: n for d, n in sorted(c.items())}


class hdd_lock:
    def __enter__(self):
        self.f = open(LOCK, "a"); fcntl.flock(self.f, fcntl.LOCK_EX); return self

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN); self.f.close()


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def rows():
    """train + dev rows of split.csv (fold from split.csv), v6 mosaic label, status, age/sex, patient id, lung volume."""
    sp = pd.read_csv(O + "/split.csv")
    sp = sp[sp.split.isin(["train", "dev"])].copy()
    lab = pd.read_csv(O + "/labels_disease18.csv").set_index("volume")
    st = pd.read_csv(O + "/labels_disease18_status.csv").set_index("volume")
    lt = pd.read_csv(SH + "/lung5mm_table.csv").set_index("volume_name")
    d = pd.DataFrame({"volume_name": sp.volume.values, "patient_id": sp.patient_id.values, "split": sp.split.values,
                      "fold": np.where(sp.split.values == "train", sp.fold.values, -1).astype(int),
                      "age": sp.age.values.astype(float), "sex": sp.sex.values})
    d["label"] = lab.loc[d.volume_name, F].values.astype(float)
    d["status"] = st.loc[d.volume_name, F].values
    d["lung_ml"] = lt.loc[d.volume_name, "lung_ml_5mm"].values.astype(float)
    d["mask_qc_bad"] = lt.loc[d.volume_name, "mask_qc_bad"].values
    d["s5"] = lt.loc[d.volume_name, "s5"].values.astype(float)
    assert len(d) == 23868 and (d.split == "train").sum() == 21484
    return d.reset_index(drop=True)
