#!/usr/bin/env python3
"""Retrain the 8 stack bases of stack_radar5_owl3 on the v7_atel labels (atelectasis relabel rule, see ../README.md).
Copy of opt6/retrain_v61.py (v6.1 precedent) with: root = OWL_ROOT (atelectasis_relabel/root_v7atel, whose
data/labels_disease18.csv = v7_atel; split / features are symlinks to the v6 root in Tony_backup_20261116); V6 = that backup
root. Hyper-parameters are FIXED to the ones chosen on the v6 train OOF (no new search); the OWL mean-vs-MIL-max choice per
finding is redone on the v7 train OOF (select-agg), then the per-finding stacker is refitted (owl_probe stack, same grid).
xgb: the RADAR xgb base is 18 INDEPENDENT per-finding boosters, so only the atelectasis booster is retrained (`xgb_atel`, same
cfg / rounds / in-fold PCA); the other 17 columns are copied from the v6 xgb run (identical labels => identical boosters).
test_locked: no predictions are made, no labels read (RADAR test rows are dropped right after loading).
usage: OWL_ROOT=<root_v7atel> python retrain_v7atel.py owl|radar [exps]|xgb_atel|stack"""
import json
import os
import pickle
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

V61 = os.environ["OWL_ROOT"]
V6 = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18"   # v6 root (A6000 backup, read-only)
assert os.path.realpath(V61) != os.path.realpath(V6)
sys.path.insert(0, os.path.join(V61, "src")); sys.path.insert(0, os.path.join(V61, "owl_probe"))
import owl_probe as OPm  # noqa: E402  (ROOT = OWL_ROOT = v6.1 root)
import radar_models as RM  # noqa: E402
import radar_probe as RP  # noqa: E402
from make_labels_split import FINDINGS  # noqa: E402

assert os.path.realpath(OPm.ROOT) == os.path.realpath(V61)
OWL_RUNS = [("E2", "mean"), ("E2", "max"), ("E3_late", "mean"), ("E3_late", "max"), ("E0", "mean"), ("E0", "max")]


def owl():
    for exp, agg in OWL_RUNS:
        name = OPm.run_name(exp, agg, "unit")
        m6 = json.load(open(os.path.join(V6, "owl_probe", "full", "runs", name, "meta.json")))
        c = m6["chosen"]
        OPm.LRS, OPm.WDS, OPm.WDS_WIDE, OPm.CKPTS = [c["lr"]], [c["wd"]], [c["wd"]], [c["epochs"]]
        a = SimpleNamespace(exp=[exp], agg=agg, std="unit", tag="full", emb_dir=os.path.join(V61, "owl_probe", "emb"), debug=False,
                            quick=False, force=False, cache_only=False, device="cuda")
        print("OWL", name, "fixed", c, flush=True)
        OPm.run_probe(a)
    OPm.run_select_agg(SimpleNamespace(exp=["E2", "E3_late", "E0"], std="unit", tag="full", emb_dir=os.path.join(V61, "owl_probe", "emb"), debug=False))


def load_radar():
    D = RM.load_data(V61)
    n = D.ntd                                        # drop test_locked rows (features never used, labels never read)
    for k in ("W", "E", "Pm"):
        setattr(D, k, getattr(D, k)[:n])
    D.vol, D.S, D.fold, D.age, D.pid = D.vol[:n], D.S[:n], D.fold[:n], D.age[:n], D.pid[:n]
    D.te = np.array([], dtype=int)
    return D


def save(od, D, p_oof, p_dev):
    os.makedirs(od, exist_ok=True)
    d = pd.DataFrame(p_oof, columns=FINDINGS); d.insert(0, "fold", D.fold[D.tr].astype(int)); d.insert(0, "volume", D.vol[D.tr])
    d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    d = pd.DataFrame(p_dev, columns=FINDINGS); d.insert(0, "volume", D.vol[D.dv])
    d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")


def radar(which):
    dev = "cuda"
    D = load_radar()
    T = lambda x: torch.from_numpy(np.asarray(x)).to(dev)
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    Yt = T(D.Y)
    md = os.path.join(V61, "radar_models")
    for exp in which:
        t0 = time.time()
        od = os.path.join(md, exp)
        if os.path.exists(os.path.join(od, "meta.json")):
            print("skip", exp); continue
        m6 = json.load(open(os.path.join(V6, "radar_models", exp, "meta.json")))
        c = dict(m6["chosen"])
        p_oof = np.full((len(tr), len(FINDINGS)), np.nan, np.float32)
        if exp == "lin_gate":
            feat = RP.Feat("organ_gate", T(D.W), T(D.E), T(D.Pm))
            folds = {}
            for k in range(5):
                m, out = RP.fit("organ_gate", feat, Yt, T(tr[fold != k]), c["wd"], c["epochs"], dev, T(tr[fold == k]), [c["epochs"]])
                p_oof[fold == k] = out[c["epochs"]]
                folds[k] = {"state": {n: t.cpu() for n, t in m.state_dict().items()}, "stats": feat.stats()}
            model, _ = RP.fit("organ_gate", feat, Yt, T(tr), c["wd"], c["epochs"], dev)
            p_dev = RP.predict(model, feat, T(D.dv))
            meta = {"exp": exp, "chosen": c, "variant": "radar_probe organ_gate", "wd": c["wd"], "epochs": c["epochs"]}
            os.makedirs(od, exist_ok=True)
            torch.save({"state": {n: t.cpu() for n, t in model.state_dict().items()}, "stats": feat.stats(), "meta": meta}, os.path.join(od, "model_full.pt"))
            torch.save({"folds": folds, "meta": meta}, os.path.join(od, "model_folds.pt"))
        elif exp in RM.GRIDS:
            ep = c.pop("epochs")
            feat = RM.Feat3("x", T(D.W), T(D.E), T(D.Pm))
            folds = {}
            for k in range(5):
                m, _ = RM.train_nn(exp, c, feat, Yt, T(tr[fold != k]), ep, dev)
                p_oof[fold == k] = RM.predict(m, feat, T(tr[fold == k]))
                folds[k] = {"state": {n: t.cpu() for n, t in m.state_dict().items()}, "stats": feat.stats()}
            model, _ = RM.train_nn(exp, c, feat, Yt, T(tr), ep, dev)
            p_dev = RM.predict(model, feat, T(D.dv))
            meta = {"exp": exp, "cfg": c, "epochs": ep, "chosen": {**c, "epochs": ep}, "model_class": RM.MODELS[exp].__name__,
                    "organs_kept": D.kept, "organ_index_in_h5": D.keep.tolist()}
            os.makedirs(od, exist_ok=True)
            torch.save({"state": {n: t.cpu() for n, t in model.state_dict().items()}, "stats": feat.stats(), "meta": meta}, os.path.join(od, "model_full.pt"))
            torch.save({"folds": folds, "meta": meta}, os.path.join(od, "model_folds.pt"))
        elif exp == "xgb":
            import xgboost as xgb
            r = c.pop("rounds"); cfg = {**RM.XGB_BASE, **c}
            Y = D.Y

            def dmat(X, idx, f=None):
                dm = xgb.DMatrix(X, missing=np.nan)
                if f is not None:
                    y = Y[idx, f]; ok = ~np.isnan(y); npos = (y[ok] == 1).sum(); nneg = ok.sum() - npos
                    w = np.where(~ok, 0.0, np.where(y == 1, ok.sum() / (2 * npos), ok.sum() / (2 * nneg)))
                    dm.set_label(np.nan_to_num(y)); dm.set_weight(w.astype(np.float32))
                return dm
            folds = {}
            for k in range(5):
                itr, iho = tr[fold != k], tr[fold == k]
                pf = RM.PCAFeat().fit(D.W, D.E, D.Pm, itr)
                Xtr, dho = pf(D.W, D.E, D.Pm, itr), dmat(pf(D.W, D.E, D.Pm, iho), iho)
                bs = {}
                for f in range(len(FINDINGS)):
                    b = xgb.train(cfg, dmat(Xtr, itr, f), r)
                    p_oof[fold == k, f] = b.predict(dho); bs[FINDINGS[f]] = bytes(b.save_raw("ubj"))
                folds[k] = {"pca": pf.__dict__, "boosters_ubj": bs}
                print("xgb fold", k, f"{time.time() - t0:.0f}s", flush=True)
            pf = RM.PCAFeat().fit(D.W, D.E, D.Pm, tr)
            Xtr, ddv = pf(D.W, D.E, D.Pm, tr), dmat(pf(D.W, D.E, D.Pm, D.dv), D.dv)
            full, p_dev = {}, np.zeros((len(D.dv), len(FINDINGS)), np.float32)
            for f in range(len(FINDINGS)):
                b = xgb.train(cfg, dmat(Xtr, tr, f), r); full[FINDINGS[f]] = bytes(b.save_raw("ubj")); p_dev[:, f] = b.predict(ddv)
            meta = {"exp": "xgb", "params": cfg, "rounds": r, "chosen": {**c, "rounds": r}, "organs_kept": D.kept, "organ_index_in_h5": D.keep.tolist()}
            os.makedirs(od, exist_ok=True)
            pickle.dump({"pca": pf.__dict__, "boosters_ubj": full, "meta": meta}, open(os.path.join(od, "model_full.pkl"), "wb"))
            pickle.dump({"folds": folds, "meta": meta}, open(os.path.join(od, "model_folds.pkl"), "wb"))
        save(od, D, p_oof, p_dev)
        meta.update(labels="v7_atel", hp="fixed = v6 OOF choice", oof_macro=RM.macro(D.Y[tr], p_oof), sec=round(time.time() - t0),
                    note="test_locked: no predictions, labels never read")
        json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1, default=str)
        print(exp, "DONE OOF", round(meta["oof_macro"], 4), meta["sec"], "s", flush=True)


def xgb_atel():
    """retrain only the atelectasis booster of the RADAR xgb base (5 folds + full refit), copy the other 17 columns."""
    sys.path.append("/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel/pylib_xgb")   # xgboost 2.1.4 x86_64 (pip --target; radar env lacks it, the A6000 venv_xgb is aarch64)
    import xgboost as xgb
    t0 = time.time()
    D = load_radar()
    tr, fold = D.tr, D.fold[D.tr].astype(int)
    od = os.path.join(V61, "radar_models", "xgb")
    if os.path.exists(os.path.join(od, "meta.json")):
        print("skip xgb"); return
    m6 = json.load(open(os.path.join(V6, "radar_models", "xgb", "meta.json")))
    c = dict(m6["chosen"]); r = c.pop("rounds"); cfg = {**RM.XGB_BASE, **c, "nthread": int(os.environ.get("XGB_NTHREAD", "4"))}
    fi = FINDINGS.index("atelectasis")
    o6 = pd.read_csv(os.path.join(V6, "radar_models", "xgb", "oof_scores.csv")).set_index("volume").loc[D.vol[tr]]
    d6 = pd.read_csv(os.path.join(V6, "radar_models", "xgb", "dev_scores.csv")).set_index("volume").loc[D.vol[D.dv]]
    assert (o6["fold"].values.astype(int) == fold).all()
    p_oof = o6[FINDINGS].values.astype(np.float32).copy(); p_dev = d6[FINDINGS].values.astype(np.float32).copy()
    p_oof[:, fi] = np.nan
    Y = D.Y

    def dmat(X, idx):
        dm = xgb.DMatrix(X, missing=np.nan)
        y = Y[idx, fi]; ok = ~np.isnan(y); npos = (y[ok] == 1).sum(); nneg = ok.sum() - npos
        w = np.where(~ok, 0.0, np.where(y == 1, ok.sum() / (2 * npos), ok.sum() / (2 * nneg)))
        dm.set_label(np.nan_to_num(y)); dm.set_weight(w.astype(np.float32))
        return dm
    folds = {}
    for k in range(5):
        itr, iho = tr[fold != k], tr[fold == k]
        pf = RM.PCAFeat().fit(D.W, D.E, D.Pm, itr)
        b = xgb.train(cfg, dmat(pf(D.W, D.E, D.Pm, itr), itr), r)
        p_oof[fold == k, fi] = b.predict(xgb.DMatrix(pf(D.W, D.E, D.Pm, iho), missing=np.nan))
        folds[k] = {"pca": pf.__dict__, "boosters_ubj": {"atelectasis": bytes(b.save_raw("ubj"))}}
        print("xgb_atel fold", k, f"{time.time() - t0:.0f}s", flush=True)
    pf = RM.PCAFeat().fit(D.W, D.E, D.Pm, tr)
    b = xgb.train(cfg, dmat(pf(D.W, D.E, D.Pm, tr), tr), r)
    p_dev[:, fi] = b.predict(xgb.DMatrix(pf(D.W, D.E, D.Pm, D.dv), missing=np.nan))
    meta = {"exp": "xgb", "params": cfg, "rounds": r, "chosen": {**c, "rounds": r}, "organs_kept": D.kept, "organ_index_in_h5": D.keep.tolist(),
            "retrained": ["atelectasis"], "other_17_from": os.path.join(V6, "radar_models", "xgb") + " (oof_scores.csv / dev_scores.csv / model_*.pkl)"}
    os.makedirs(od, exist_ok=True)
    pickle.dump({"pca": pf.__dict__, "boosters_ubj": {"atelectasis": bytes(b.save_raw("ubj"))}, "meta": meta}, open(os.path.join(od, "model_full.pkl"), "wb"))
    pickle.dump({"folds": folds, "meta": meta}, open(os.path.join(od, "model_folds.pkl"), "wb"))
    save(od, D, p_oof, p_dev)
    from radar_probe import auroc as _au
    meta.update(labels="v7_atel", hp="fixed = v6 OOF choice", oof_macro=RM.macro(D.Y[tr], p_oof), sec=round(time.time() - t0),
                oof_atelectasis_v7=float(_au(D.Y[tr, fi], p_oof[:, fi])), oof_atelectasis_v6model_v7labels=float(_au(D.Y[tr, fi], o6["atelectasis"].values)),
                note="test_locked: no predictions, labels never read")
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1, default=str)
    print("xgb_atel DONE", meta["oof_atelectasis_v6model_v7labels"], "->", meta["oof_atelectasis_v7"], meta["sec"], "s", flush=True)


def stack():
    a = SimpleNamespace(emb_dir=os.path.join(V61, "owl_probe", "emb"), debug=False, tag="full", name="stack_radar5_owl3", n_jobs=8,
                        bases=["radar:lin_gate", "radar:mlp_gate", "radar:shared_mlp", "radar:organ_attn", "radar:xgb",
                               "owl:E2__sel__stdunit", "owl:E3_late__sel__stdunit", "owl:E0__sel__stdunit"])
    OPm.run_stack(a)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "owl":
        owl()
    elif cmd == "radar":
        radar(sys.argv[2].split(",") if len(sys.argv) > 2 else ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn"])
    elif cmd == "xgb_atel":
        xgb_atel()
    elif cmd == "stack":
        stack()
