#!/usr/bin/env python3
"""nod_xres A: thin vs 5 mm cross-resolution 6-cell comparison of the base linear probes for lung nodule (train OOF only).

Probe code = the unchanged base programs (imported, not copied):
  RADAR base = radar_probe.py organ_gate (lin_gate; RP.Feat / RP.fit / RP.predict), HP fixed to the base choice
               (wd 0, 40 epochs, lr 1e-3, bs 512, seed 0; identical choice on thin and 5 mm in U3), the 26 base organs.
  OWL base   = owl_probe.py E0 (baseline window, single mode) __mean__stdunit (OP.Feat / OP.train_probe / OP.predict),
               HP fixed to the base choice (lr 1e-3, wd 1e-3, 60 epochs; identical on thin and 5 mm in U4).
Both are trained exactly as the base: 18 findings jointly, v6 labels (labels_disease18.csv), all 21,484 train rows of
split.csv; only the lung_nodule output is scored. Folds = split.csv folds (== nod5 Z['fold'], asserted).
Cells: train res in {thin, 5mm, mix} x test res in {thin, 5mm}; one fold model per (train res, fold) predicts its held-out
fold at both test resolutions. mix = the same fitting volumes twice (thin row + 5 mm row; same fold, same epochs,
standardisation fitted on the union).  Only the resolution of the input features changes between cells.
Evaluation = nod5 (all5mm/src/a5_nod_final.py): det5mm main rows (rest_clean train), labels v3, tasks/bootstrap of
F.evaluate with NB = 2000 patient-bootstrap draws (seed 0), paired deltas with the same draws.
Dev / test_locked / official valid are never read (thin RADAR h5 rows are selected by train volume name only).
usage: python xres_probe.py train radar|owl ; python xres_probe.py eval
"""
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch

OWL18 = "/media/daikso/Tony/CT-rate/owl18"
A5 = f"{OWL18}/all5mm"
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18"
OUT = f"{OWL18}/nod_xres/probe/out"
SPLIT, LABELS = f"{BK}/data/split.csv", f"{BK}/data/labels_disease18.csv"
SRC = {"radar": {"thin": f"{BK}/data/ctrate_radar.h5", "5mm": f"{A5}/features/radar5.h5"},
       "owl": {"thin": f"{A5}/heads/U4_owl_probe/build_check/cache/emb_matrix.npz",     # built from owl18/emb (thin, = orig)
               "5mm": f"{A5}/heads/U4_owl_probe/out5mm/cache/emb_matrix.npz"}}          # built from all5mm/features/owl5/emb
BASE_META = {"radar": f"{A5}/heads/U3_radar_base/out5mm/lin_gate/meta.json",
             "owl": f"{A5}/heads/U4_owl_probe/out5mm/v6/runs/E0__mean__stdunit/meta.json"}
U4SRC = f"{A5}/heads/U4_owl_probe/src"
sys.path.insert(0, U4SRC)
from make_labels_split import FINDINGS  # noqa: E402
NODI = FINDINGS.index("lung_nodule")
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def train_rows():
    spl = pd.read_csv(SPLIT)
    td = spl[spl["split"] == "train"].reset_index(drop=True)
    keepv = set(td["volume"])
    vcol = pd.read_csv(LABELS, usecols=["volume"])["volume"]
    lab = pd.read_csv(LABELS, skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keepv])
    assert len(lab) == len(td)
    lab = lab.set_index("volume").loc[td["volume"]]
    return td["volume"].values, td["fold"].values.astype(int), lab[FINDINGS].values.astype(np.float32)


def load_radar(path, vols, keep):
    with h5py.File(path, "r") as h:
        vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
        pos = pd.Series(np.arange(len(vn)), index=vn).loc[vols].values      # train volumes only
        o = np.argsort(pos); inv = np.argsort(o); sp = pos[o]
        W = h["whole_emb"][sp][inv].astype(np.float32)
        P = h["organ_present"][sp][inv][:, keep].astype(np.float32)
        E = np.empty((len(vols), len(keep), 256), np.float32)
        for i in range(0, len(sp), 2000):
            E[o[i:i + 2000]] = h["organ_emb"][sp[i:i + 2000]][:, keep]
    return W, E, P


def load_owl(path, vols):
    z = np.load(path, allow_pickle=False)
    ix = pd.Series(np.arange(len(z["vol"])), index=z["vol"]).loc[vols].values
    units = [str(u) for u in z["units"]]
    E = z["E"][ix][:, :, :1]            # window 0 = baseline (E0); [N,U,1,448] fp16
    P = z["P"][ix]
    return E, P, units


def train(model):
    dev = torch.device("cuda")
    vols, fold, Y = train_rows()
    N = len(vols)
    meta0 = json.load(open(BASE_META[model]))
    od = os.path.join(OUT, model); os.makedirs(od, exist_ok=True)
    if model == "radar":
        import radar_probe as RP
        keep = meta0["organ_index_in_h5"]
        Wt, Et, Pt = [], [], []
        for r in ("thin", "5mm"):
            W, E, P = load_radar(SRC[model][r], vols, keep); Wt.append(W); Et.append(E); Pt.append(P)
            say(model, r, E.shape, "present frac", P.mean().round(3))
        say("thin vs 5mm whole_emb corr (first 200 rows)", np.corrcoef(Wt[0][:200].ravel(), Wt[1][:200].ravel())[0, 1].round(3))
        feat = RP.Feat("organ_gate", *(torch.from_numpy(np.concatenate(x)).to(dev) for x in (Wt, Et, Pt)))
        wd, ep = meta0["chosen"]["wd"], meta0["chosen"]["epochs"]
        hp = dict(wd=wd, epochs=ep, lr=RP.LR, bs=RP.BS, seed=RP.SEED)
        fit = lambda idx: RP.fit("organ_gate", feat, Yg, idx, wd, ep, dev)[0]
        pred = lambda m, idx: RP.predict(m, feat, idx)
        stats = lambda: feat.stats()
    else:
        import owl_probe as OP
        Es, Ps = [], []
        for r in ("thin", "5mm"):
            E, P, units = load_owl(SRC[model][r], vols); Es.append(E); Ps.append(P)
            say(model, r, E.shape)
        cfg = OP.load_cfg()
        assert list(cfg.organ_map) == units
        fs = OP.finding_struct(cfg, units, "mean")
        assert fs[0][NODI] == meta0["finding_units"][NODI]
        feat = OP.Feat(torch.from_numpy(np.concatenate(Es)).to(dev), torch.from_numpy(np.concatenate(Ps).astype(np.float32)).to(dev), "unit")
        spec = {"mode": "single", "win_idx": 0}
        c = meta0["chosen"]
        hp = dict(c, bs=OP.BS, seed=OP.SEED, exp="E0__mean__stdunit")
        fit = lambda idx: OP.train_probe(spec, fs, feat, Yg, idx, c["lr"], c["wd"], c["epochs"], dev)[0]
        pred = lambda m, idx: OP.predict(m, feat, idx)
        stats = lambda: feat.stats()
    Yg = torch.from_numpy(np.concatenate([Y, Y])).to(dev)
    off = {"thin": 0, "5mm": N}
    T = lambda x: torch.from_numpy(np.asarray(x)).to(dev)
    tr_sets = {"thin": ["thin"], "5mm": ["5mm"], "mix": ["thin", "5mm"]}
    for trn, rs in tr_sets.items():
        cd = os.path.join(od, f"train_{trn}"); os.makedirs(cd, exist_ok=True)
        if os.path.exists(os.path.join(cd, "meta.json")):
            say("skip", model, trn); continue
        oof = {te: np.full((N, len(FINDINGS)), np.nan, np.float32) for te in ("thin", "5mm")}
        folds = {}
        for k in range(5):
            fi = np.where(fold != k)[0]; ho = np.where(fold == k)[0]
            idx = np.concatenate([fi + off[r] for r in rs])
            m = fit(T(idx))
            for te in ("thin", "5mm"):
                oof[te][ho] = pred(m, T(ho + off[te]))
            folds[k] = {"state": {n: t.cpu() for n, t in m.state_dict().items()}, "stats": stats()}
            say(model, trn, "fold", k, "n_fit", len(idx))
        m = fit(T(np.concatenate([np.arange(N) + off[r] for r in rs])))
        meta = dict(model=model, train_res=trn, hp=hp, n_train_volumes=int(N), n_fit_rows_full=int(N * len(rs)),
                    findings=FINDINGS, scored="lung_nodule", sources=SRC[model], labels=LABELS, split=SPLIT,
                    note="mix: same volumes at both resolutions, same fold; epochs fixed => 2x optimizer steps")
        torch.save({"folds": folds, "meta": meta}, os.path.join(cd, "model_folds.pt"))
        torch.save({"state": {n: t.cpu() for n, t in m.state_dict().items()}, "stats": stats(), "meta": meta}, os.path.join(cd, "model_full.pt"))
        for te in ("thin", "5mm"):
            d = pd.DataFrame(oof[te], columns=FINDINGS); d.insert(0, "fold", fold); d.insert(0, "volume", vols)
            d.to_csv(os.path.join(cd, f"oof_test_{te}.csv"), index=False, float_format="%.6f")
        json.dump(meta, open(os.path.join(cd, "meta.json"), "w"), indent=1)
        say("DONE", model, trn)


CELLS = [(1, "thin", "thin"), (2, "thin", "5mm"), (3, "5mm", "thin"), (4, "5mm", "5mm"), (5, "mix", "thin"), (6, "mix", "5mm")]


def evaluate():
    sys.path.insert(0, f"{A5}/src")
    import a5_nod_final as F
    F.NB = 2000
    Zall = F.S7.load_all()
    Z = F.rows_main(Zall)
    Z = dict(Z, cls_v2=Z["cls_v3"])
    tr = np.where(Z["S"] == "train")[0]
    spl = pd.read_csv(SPLIT); spl = spl[spl.split == "train"].set_index("volume")
    assert (spl.loc[Z["vol"][tr], "fold"].values == Z["fold"][tr]).all()
    allR, allD = [], []
    for model in ("radar", "owl"):
        S = {}
        for c, trn, te in CELLS:
            o = pd.read_csv(os.path.join(OUT, model, f"train_{trn}", f"oof_test_{te}.csv")).set_index("volume")
            s = o.loc[Z["vol"][tr], "lung_nodule"].values.astype(float)
            assert not np.isnan(s).any()
            S[f"格{c}"] = {"A": s, "B": s}
        pairs = [("格2", "格4"), ("格3", "格1"), ("格5", "格1"), ("格5", "格3"), ("格6", "格4"), ("格6", "格2"), ("格1", "格4")]
        R, D = F.evaluate(S, Z, tr, pairs, 0)
        R["probe"] = D["probe"] = model
        R = R[R.task.isin(["主：確定 vs 明確否認（absent）", "確定 vs 陰性（含沒提到）"])]
        D = D[D.task.isin(["主：確定 vs 明確否認（absent）", "確定 vs 陰性（含沒提到）"])]
        allR.append(R); allD.append(D)
    R, D = pd.concat(allR), pd.concat(allD)
    R.to_csv(os.path.join(OUT, "xres_oof_auroc.csv"), index=False)
    D.to_csv(os.path.join(OUT, "xres_oof_delta.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 200):
        print(R); print(D)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2])
    else:
        evaluate()
