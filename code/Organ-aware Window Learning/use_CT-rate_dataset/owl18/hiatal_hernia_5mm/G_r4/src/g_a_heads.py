#!/usr/bin/env python3
"""G_r4 heads_a (hiatal_hernia, 5 mm only): lung-nodule R4 binary RADAR heads (weight variants) transferred to hiatal_hernia.

Implementation = the R4 code itself: all5mm/heads/U5_opt6/src/opt6_u5.py, `head --head rflat --solver lbfgs`
(imported, not copied; bytecode writing disabled so nothing is written into U5_opt6/):
  * features: RADAR whole_emb + organ_emb of organs present in >= 50% of train rows (flattened) + organ_present flags,
    z-scored on the fitting rows (std=unit), or per kernel group (std=kgroup; groups < 200 fitting rows -> global stats)
  * weighted logistic regression, full-batch L-BFGS, L2 lam on the weights; class balance pos mass = neg mass
  * lam picked by train 5-fold OOF AUROC (original labels); dev = full-train refit at that lam (not used for selection)
  * weights (make_targets): age = per 5-year age-bin pos/neg balance (clip 0.2-5); unmX = negatives whose v6 status is
    'unmentioned' get weight x X (absent negatives unchanged)
Only differences vs R4: task = hiatal_hernia; folds / ages from A_baseline/baseline_scores.csv (asserted identical to
R4's split_used.csv for train); RADAR features read from all5mm/features/radar5.h5 directly (R4 read its train/dev
subset data5mm/radar_traindev.h5 built from the same file by prep_data.py); device = CPU.
test_locked / official validation: never opened (only train/dev rows of every file are used).

usage: g_a_heads.py prep | head <key> | collect
"""
import argparse
import json
import os
import shutil
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
U5 = O + "/all5mm/heads/U5_opt6"
HH = O + "/hiatal_hernia_5mm"
HA = HH + "/G_r4/heads_a"
BASE = HH + "/A_baseline/baseline_scores.csv"
sys.path.insert(0, U5 + "/src")
import opt6_u5 as R4  # noqa: E402
from radar_probe import auroc, matched_auc  # noqa: E402

F = "hiatal_hernia"
L2 = "0.03,0.1,0.3,1,3"           # R4 "rflat2" lam grid; "lb" heads use opt6 default LAMS 0.003-0.3
HEADS = {  # key: (R4 analogue, w, std, lams)
    "w0":     ("nod_rflat2_w0",    "w0",      "unit",   L2),
    "w0_lb":  ("nod_rflat_lb_w0",  "w0",      "unit",   ""),
    "age":    ("nod_rflat2_age",   "age",     "unit",   L2),
    "lb_kg":  ("nod_rflat_lb_kg",  "w0",      "kgroup", ""),
    "kg_age": ("nod_rflat2_kg_age", "age",    "kgroup", L2),
    "unm05":  ("nod_rflat2_unm05", "unm0.5",  "unit",   L2),
    "unm025": ("(new) unm0.25",    "unm0.25", "unit",   L2),
}
PATHS = dict(split=HA + "/data/split_hh.csv", labels=U5 + "/data5mm/labels_traindev.csv",
             aux=U5 + "/data5mm/opt6_aux_traindev.csv", radar_h5=O + "/all5mm/features/radar5.h5",
             out_dir=HA + "/runs", emb_matrix="", owl_emb_dir="")


def prep():
    os.makedirs(HA + "/data", exist_ok=True)
    s = pd.read_csv(U5 + "/data5mm/split_used.csv")
    b = pd.read_csv(BASE).set_index("case_id")
    assert set(b["split"]) == {"train", "dev"} and len(b) == len(s) and set(b.index) == set(s["volume"])
    b = b.loc[s["volume"]]
    assert (b["split"].values == s["split"].values).all()
    tr = s["split"].values == "train"
    assert (b["fold"].values[tr].astype(int) == s["fold"].values[tr].astype(int)).all()
    assert b["fold"].isna().values[~tr].all()
    a1, a2 = b["age"].values.astype(float), s["age"].values.astype(float)
    assert np.allclose(np.nan_to_num(a1, nan=-1), np.nan_to_num(a2, nan=-1))
    out = pd.DataFrame({"volume": s["volume"].values, "split": s["split"].values, "fold": b["fold"].values,
                        "patient_id": s["patient_id"].values, "age": a1})
    out.to_csv(PATHS["split"], index=False)
    lab = pd.read_csv(PATHS["labels"]).set_index("volume").loc[s["volume"]]
    assert (lab[F].values.astype(int) == b["label"].values.astype(int)).all()
    aux = pd.read_csv(PATHS["aux"]).set_index("volume").loc[s["volume"]]
    st6 = pd.read_csv(O + "/labels_disease18_status.csv", usecols=["volume", F]).set_index("volume").loc[s["volume"]]
    assert (aux["st_" + F].values == st6[F].values).all()
    y = b["label"].values.astype(int)
    lines = [f"rows {len(s)} (train {tr.sum()}, dev {(~tr).sum()}); order = U5_opt6 data5mm/split_used.csv",
             "fold/age from A_baseline/baseline_scores.csv == split_used.csv (train folds, ages): OK",
             "labels_traindev.csv hiatal_hernia == baseline label: OK",
             "opt6_aux st_hiatal_hernia == owl18/labels_disease18_status.csv (v6) hiatal_hernia: OK",
             "status x label (train):"]
    lines += [f"  {k}: {v}" for k, v in pd.crosstab(aux["st_" + F].values[tr], y[tr]).stack().items()]
    lines += ["status x label (dev):"]
    lines += [f"  {k}: {v}" for k, v in pd.crosstab(aux["st_" + F].values[~tr], y[~tr]).stack().items()]
    kg = pd.Series(aux["kgroup"].fillna("unknown").values[tr])
    lines += ["kgroup (train):"] + [f"  {k}: {v}" for k, v in kg.value_counts().items()]
    open(HA + "/data/prep_checks.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def head(key):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
    r4, w, std, lams = HEADS[key]
    R4.PATHS.update(PATHS)
    a = SimpleNamespace(name="hh_" + key, tasks=F, head="rflat", w=w, std=std, trachea=False, device="cpu",
                        gpu_gb=0, force=False, solver="lbfgs", lams=lams, hid=128, seed=0, lr=1e-3,
                        wds="1e-3,1e-2", ckpts="2,4,6,8,12,16,20,30")
    t0 = time.time()
    R4.run_head(a)
    export(key, time.time() - t0)


def export(key, sec=None):
    od = os.path.join(PATHS["out_dir"], "hh_" + key)
    s = pd.read_csv(PATHS["split"])
    o = pd.read_csv(od + "/oof_scores.csv"); d = pd.read_csv(od + "/dev_scores.csv")
    sc = pd.concat([o[["volume", F]], d[["volume", F]]]).set_index("volume")[F]
    out = s[["volume", "split", "fold"]].rename(columns={"volume": "case_id"})
    out["fold"] = out["fold"].astype("Int64")
    p = sc.loc[out["case_id"]].values.astype(float)
    out["score"] = p
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    out["score_logit"] = np.log(pc / (1 - pc))
    out.to_csv(f"{HA}/{key}.csv", index=False, float_format="%.6f")
    os.makedirs(HA + "/models", exist_ok=True)
    shutil.copy(od + "/model_full.pt", f"{HA}/models/{key}_full.pt")
    shutil.copy(od + "/model_folds.pt", f"{HA}/models/{key}_folds.pt")
    print("EXPORT", key, f"{sec:.0f}s" if sec else "", flush=True)


def collect():
    s = pd.read_csv(PATHS["split"]).set_index("volume")
    b = pd.read_csv(BASE).set_index("case_id").loc[s.index]
    y = b["label"].values.astype(float); age = s["age"].values.astype(float)
    tr = s["split"].values == "train"; dv = ~tr
    rows = []

    def ev(name, p, extra):
        rows.append({"head": name, **extra,
                     "oof_auroc": auroc(y[tr], p[tr]), "oof_age_matched": matched_auc(y[tr], p[tr], age[tr]),
                     "dev_auroc": auroc(y[dv], p[dv]), "dev_age_matched": matched_auc(y[dv], p[dv], age[dv])})
    ev("baseline(A, opt6 final 5mm)", b["score"].values, {})
    for key, (r4, w, std, lams) in HEADS.items():
        f = f"{HA}/{key}.csv"
        if not os.path.exists(f):
            continue
        h = pd.read_csv(f).set_index("case_id").loc[s.index]
        m = json.load(open(f"{PATHS['out_dir']}/hh_{key}/meta.json"))
        ev(key, h["score"].values, {"r4_analogue": r4, "w": w, "std": std, "lam": m["lam"],
                                     "lam_grid": lams or "0.003,0.01,0.03,0.1,0.3", "sec": m["sec"]})
    t = pd.DataFrame(rows)
    t.to_csv(HA + "/summary.csv", index=False, float_format="%.4f")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("key", nargs="?")
    a = ap.parse_args()
    {"prep": lambda: prep(), "head": lambda: head(a.key), "export": lambda: export(a.key),
     "collect": lambda: collect()}[a.cmd]()
