#!/usr/bin/env python3
"""all5mm — 肺結節 final stack with an all-5 mm RADAR R4 (CT-rate CPU).

Final config (det5mm/cls/final_config.json): 舊＋新 detector f3b bases (S5gbm, M5lr, MIL of the old Dataset913 and of the
5 mm-fine-tuned detector; 5 mm-sim already) + R4 logits -> multinomial LR stack, C on the train-OOF main metric
(確定 vs absent), labels v3, "沒提到" counted as negative, rows = det5mm main set (rest_clean train + dev).
Here ONLY the R4 inputs change: R4 (thin RADAR) -> R4-5mm (U6: all5mm/heads/U6_stacks/out5mm/R4).  The f3b bases are the
cached det5mm runs (they never see R4).  Code = s7_cls.f3b_both (copied; writes only under all5mm/heads/nodule_stack).
stages:  oof  -> tables/nodule_oof.csv            dev (once; refuses twice) -> tables/nodule_dev.csv
Metrics: patient bootstrap 1000 (radar_models.boot_weights, same draws for every model -> paired Δ vs the current mixed stack).
test_locked / official valid never read."""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

D5 = "/media/daikso/Tony/CT-rate/owl18/det5mm"
A5 = "/media/daikso/Tony/CT-rate/owl18/all5mm"
OUT = os.environ.get("A5_NOD_OUT", os.path.join(A5, "heads", "nodule_stack"))
TB = os.environ.get("A5_TB", os.path.join(A5, "tables"))
R4DIR = os.environ.get("A5_R4", os.path.join(A5, "heads", "U6_stacks", "out5mm", "R4"))
R4THIN = os.environ.get("A5_R4_THIN", os.path.join(A5, "heads", "U6_stacks", "out_thinhw", "R4"))   # same-hardware thin rebuild
sys.path.insert(0, os.path.join(D5, "src"))
import s7_cls as S7  # noqa: E402  (imports nodule_enc ne_common / s2_eval / s3_full / s3_softmax / s3_more; read-only)

N, M = S7.N, S7.M
NB = 1000
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def rows_main(Zall):
    trv, dvv = set(S7.ids("rest_clean_ids.txt")), set(S7.ids("dev_ids.txt"))
    r = np.where([(v in trv and s == "train") or (v in dvv and s == "dev") for v, s in zip(Zall["vol"], Zall["S"])])[0]
    return S7.subset(Zall, r)


def read_r4(vols, r4dir=None):
    r4dir = r4dir or R4DIR
    o = pd.read_csv(os.path.join(r4dir, "oof_scores.csv")).drop(columns=["fold"], errors="ignore")
    d = pd.read_csv(os.path.join(r4dir, "dev_scores.csv"))
    x = pd.concat([o, d]).drop_duplicates("volume").set_index("volume").reindex(vols)
    assert x[["A", "B"]].notna().all().all(), "R4-5mm missing rows"
    return x["A"].values.astype(float), x["B"].values.astype(float)


def stack_both(Z, ro, rn, XR):
    """= s7_cls.f3b_both with explicit R4 logits XR; returns (oof logp, dev logp, C, oof main, fitted stack)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    assert np.array_equal(ro["vol_tr"], Z["vol"][tr]) and np.array_equal(rn["vol_tr"], Z["vol"][tr])
    fold, y = Z["fold"], Z["cls_v2"]
    cols = []
    for r in (ro, rn):
        for k in ("S5gbm", "M5lr", "MIL"):
            v = np.zeros((len(Z["vol"]), 3))
            v[tr], v[dv] = r["bases"][k]["oof"], r["bases"][k]["dev"]
            cols.append(v)
    X = np.concatenate(cols + [XR], 1)
    mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 1.0):
        oof = np.zeros((len(tr), 3))
        for k in np.unique(fold[tr]):
            fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
            te = np.where(fold[tr] == k)[0]
            oof[te] = mk(C).fit(X[fi], y[fi].astype(int)).predict_log_proba(X[tr[te]])
        sc = M.main_metric(Z, tr, oof[:, 2])
        say(f"  C={C} OOF main {sc:.4f}")
        if best is None or sc > best[0]:
            best = (sc, C, oof)
    fi = tr[~np.isnan(y[tr])]
    stk = mk(best[1]).fit(X[fi], y[fi].astype(int))
    return best[2], stk.predict_log_proba(X[dv]), best[1], best[0], stk


def tasks(Z, idx):
    c, st = Z["cls_v2"][idx], Z["status"][idx]
    return [("主：確定 vs 明確否認（absent）", (c == 2) | (st == "absent"), c == 2, "B"),
            ("確定 vs 陰性（含沒提到）", (c == 2) | (c == 0), c == 2, "B"),
            ("確定 vs 可能", (c == 2) | (c == 1), c == 2, "B"),
            ("可能 vs 陰性", (c == 1) | (c == 0), c == 1, "A")]


def evaluate(models, Z, idx, pairs, seed):
    """AUROC + patient-bootstrap CI per (task, model); paired Δ (same draws) for every (model, reference) in pairs."""
    import torch
    RM = N.C3.RM
    Wb = RM.boot_weights(Z["pid"][idx], NB, seed, torch.device("cpu"))
    rows, drows = [], []
    for tn, sel, pos, key in tasks(Z, idx):
        r = np.where(sel & ~np.isnan(Z["cls_v2"][idx]))[0]
        y = pos[r].astype(float)
        W = Wb[:, torch.from_numpy(r)]
        bs, pt = {}, {}
        for mn, sc in models.items():
            p = np.asarray(sc[key], float)[r]
            bs[mn] = RM.wauc_boot(y, p, W)
            pt[mn] = N.auroc(y, p)
            lo, hi = np.nanpercentile(bs[mn], [2.5, 97.5])
            rows.append(dict(model=mn, task=tn, auroc=pt[mn], lo=lo, hi=hi, n_pos=int(y.sum()), n_neg=int(len(y) - y.sum())))
        for m, rf in pairs:
            d = bs[m] - bs[rf]
            drows.append(dict(task=tn, model=m, ref=rf, d=pt[m] - pt[rf], d_lo=np.nanpercentile(d, 2.5), d_hi=np.nanpercentile(d, 97.5)))
    return pd.DataFrame(rows), pd.DataFrame(drows)


def build(Zall):
    Z = rows_main(Zall)
    y = Z["cls_v3"]
    Z = dict(Z, cls_v2=y)
    ro = pickle.load(open(os.path.join(S7.CACHE, "f3b_main_v3_old.pkl"), "rb"))
    rn = pickle.load(open(os.path.join(S7.CACHE, "f3b_main_v3_new.pkl"), "rb"))
    rb = pickle.load(open(os.path.join(S7.CACHE, "f3b_main_v3_both.pkl"), "rb"))     # current mixed final (thin R4)
    a5, b5 = read_r4(Z["vol"])
    XR5 = np.stack([N.logit(a5), N.logit(b5)], 1)
    at, bt = read_r4(Z["vol"], R4THIN)
    XRh = np.stack([N.logit(at), N.logit(bt)], 1)
    XRt = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    os.makedirs(OUT, exist_ok=True)
    fp = os.path.join(OUT, "stack_all5mm.pkl")
    if os.path.exists(fp):
        res = pickle.load(open(fp, "rb"))
    else:
        say("refit 舊＋新 f3b stack with thin R4 (reproduction of the current final)")
        oo_t, dv_t, C_t, m_t, _ = stack_both(Z, ro, rn, XRt)
        say("fit 舊＋新 f3b stack with R4-5mm")
        oo, dv, C, m, stk = stack_both(Z, ro, rn, XR5)
        say("fit 舊＋新 f3b stack with R4 same-hardware thin")
        oo_h, dv_h, C_h, m_h, stk_h = stack_both(Z, ro, rn, XRh)
        res = dict(oof=oo, dev=dv, C=C, oof_main=m, repro=dict(oof=oo_t, dev=dv_t, C=C_t, oof_main=m_t),
                   thinhw=dict(oof=oo_h, dev=dv_h, C=C_h, oof_main=m_h),
                   vol=Z["vol"], R4_5mm=np.stack([a5, b5], 1), R4_thinhw=np.stack([at, bt], 1))
        pickle.dump(dict(stack=stk_h, inputs="old+new f3b bases + logit R4 same-hardware thin"), open(os.path.join(OUT, "model_stack_thinhw.pkl"), "wb"))
        pickle.dump(res, open(fp, "wb"))
        pickle.dump(dict(stack=stk, inputs="old S5gbm/M5lr/MIL (3x3) + new S5gbm/M5lr/MIL (3x3) + logit R4-5mm A,B"),
                    open(os.path.join(OUT, "model_stack_all5mm.pkl"), "wb"))
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    assert np.allclose(res["repro"]["oof"], rb["oof"], atol=1e-6), "thin-R4 refit != cached current final (OOF)"
    return Z, tr, dv, rb, res, a5, b5, at, bt


CUR, THW, ALL5 = "現行正式（f3b 舊＋新 ＋ R4 薄切・A6000）", "同硬體薄切（f3b 舊＋新 ＋ R4 薄切・重建）", "全 5 mm（f3b 舊＋新 ＋ R4-5mm）"
R4C, R4H, R4F = "R4 單獨・薄切正式", "R4 單獨・同硬體薄切", "R4 單獨・5 mm"
PAIRS = [(ALL5, THW), (ALL5, CUR), (THW, CUR), (R4F, R4H), (R4F, R4C), (R4H, R4C)]


def models_for(part, Z, idx, rb, res, a5, b5, at, bt):
    k = "oof" if part == "OOF" else "dev"
    sc = lambda lp: {"A": 1 - np.exp(lp[:, 0]), "B": np.exp(lp[:, 2])}
    return {CUR: sc(rb[k]), THW: sc(res["thinhw"][k]), ALL5: sc(res[k]),
            R4C: {"A": Z["R4A"][idx], "B": Z["R4B"][idx]}, R4H: {"A": at[idx], "B": bt[idx]}, R4F: {"A": a5[idx], "B": b5[idx]}}


def main():
    st = sys.argv[1]
    os.makedirs(TB, exist_ok=True)
    Zall = S7.load_all()
    Z, tr, dv, rb, res, a5, b5, at, bt = build(Zall)
    say(f"rows train {len(tr)} dev {len(dv)}; C thin-refit {res['repro']['C']} (cached {rb['info']['C']}), C 5mm {res['C']}; "
        f"OOF main thin {res['repro']['oof_main']:.4f} 5mm {res['oof_main']:.4f}")
    if st == "oof":
        R, D = evaluate(models_for("OOF", Z, tr, rb, res, a5, b5, at, bt), Z, tr, PAIRS, 0)
        R["part"] = D["part"] = "train OOF"
        R.to_csv(os.path.join(TB, "nodule_oof.csv"), index=False); D.to_csv(os.path.join(TB, "nodule_oof_delta.csv"), index=False)
    elif st == "dev":
        done = os.path.join(OUT, "dev.done")
        assert not os.path.exists(done), "dev already evaluated"
        R, D = evaluate(models_for("dev", Z, dv, rb, res, a5, b5, at, bt), Z, dv, PAIRS, 1)
        R["part"] = D["part"] = "dev"
        R.to_csv(os.path.join(TB, "nodule_dev.csv"), index=False); D.to_csv(os.path.join(TB, "nodule_dev_delta.csv"), index=False)
        pd.DataFrame({"volume": Z["vol"][dv], **{f"logp{k}": res["dev"][:, k] for k in range(3)}}).to_csv(
            os.path.join(OUT, "pred_dev_all5mm.csv"), index=False)
        open(done, "w").write(pd.Timestamp.now().isoformat())
    pd.DataFrame({"volume": Z["vol"][tr], **{f"logp{k}": res["oof"][:, k] for k in range(3)}}).to_csv(
        os.path.join(OUT, "pred_oof_all5mm.csv"), index=False)
    json.dump(dict(C=res["C"], oof_main=res["oof_main"], repro_C=res["repro"]["C"], repro_oof_main=res["repro"]["oof_main"],
                   thinhw_C=res["thinhw"]["C"], thinhw_oof_main=res["thinhw"]["oof_main"]),
              open(os.path.join(OUT, "meta.json"), "w"), indent=1, default=float)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(R); print(D)


if __name__ == "__main__":
    main()
