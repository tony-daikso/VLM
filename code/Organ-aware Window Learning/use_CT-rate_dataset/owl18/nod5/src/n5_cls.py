#!/usr/bin/env python3
"""nod5 step 1 (C group): f3b bases of BOTH 5 mm-native detectors + the 6-base final stack, all from nod5 features.

= det5mm/src/s7_cls.py f3b / f3b_both (copied; md5 937ca7153fc31f3f625d671e49dd17d7) with these changes:
  * features: N5_FEATS/<TAG_OLD>/cases (Dataset913 on the C5 cache) and N5_FEATS/<TAG_NEW>/cases (B group's re-fine-tuned
    det5mm on the C5 cache), provenance-checked per file (n5_common.load_case).  No nodule_enc/s3/cache/data.npz, no
    det5mm/cls/cache/data_new.npz, no cases_t5 / cases_new.
  * R4 = all5mm R4-5mm (Z["R4A"], Z["R4B"]) everywhere (also inside each single-detector f3b stack).
  * rows = rest_clean train + dev (det5mm lists); labels from nodule_enc/labels (v2 file: cls_v2 / status / deny, v3: cls_v3).
  * caches: N5_CLS/cache/f3b_<key>_<fingerprint>.pkl; fingerprint = features + R4 + labels + rows (stale reuse impossible).
  * final config fixed beforehand (det5mm final_config.json: 舊＋新, labels v3) -> this script fits it; dev is NOT touched here
    (dev predictions are produced by the refit-on-train models, but no dev metric is computed; n5_final.py dev does that once).
Outputs: N5_CLS/cache/*.pkl, N5_CLS/models_<key>.pkl, N5_CLS/fit_summary.json, N5_CLS/opened_files.txt (audit).
usage: python n5_cls.py [--labels v3]       (N5_DRYRUN=1: fake features, pseudo-dev from train rows, cls_dryrun/)
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n5_common as C  # noqa: E402

C.install_guard()
N, S2, F, M, MO = C.import_helpers()
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def build_Z(say=say):
    nt, npd = int(os.environ.get("N5_DRY_NTRAIN", "3000")), int(os.environ.get("N5_DRY_NPDEV", "500"))
    Z = C.skeleton(nt, npd)
    a5, b5 = C.read_r4_5mm(Z["vol"])
    Z["R4A"], Z["R4B"] = a5, b5
    say(f"rows {len(Z['vol'])}: train {(Z['S'] == 'train').sum()} dev {(Z['S'] == 'dev').sum()}{' (DRY RUN: pseudo-dev from train)' if C.DRY else ''}")
    assert C.MD5_NEW, "N5_MD5_NEW (md5 of B group's checkpoint_final.pth) must be set for the real run"
    fo = C.features(C.TAG_OLD, C.MD5_OLD, list(Z["vol"]), say)
    fn = C.features(C.TAG_NEW, C.MD5_NEW, list(Z["vol"]), say)
    assert list(fo["scols"]) == list(fn["scols"])
    Zo, Zn = dict(Z), dict(Z)
    for k in ("S5", "scols", "lung", "tok", "valid", "cn"):
        Zo[k], Zn[k] = fo[k], fn[k]
    assert not np.array_equal(Zo["S5"], Zn["S5"]) or not np.array_equal(Zo["tok"], Zn["tok"]), "old == new features?"
    return Z, Zo, Zn


def fp_of(Z, extra):
    return C.fingerprint(Z["vol"], Z["S"], Z["fold"], Z["cls_v2"], Z["R4A"], Z["R4B"], Z["S5"], Z["tok"], Z["lung"], extra)[:12]


def stack_cols(Z, results, tr, dv):
    cols = []
    for r in results:
        for k in ("S5gbm", "M5lr", "MIL"):
            v = np.zeros((len(Z["vol"]), 3))
            v[tr], v[dv] = r["bases"][k]["oof"], r["bases"][k]["dev"]
            cols.append(v)
    return cols


def lr_stack(Z, X, tr, dv, y, fold):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mk = lambda C_: make_pipeline(StandardScaler(), LogisticRegression(C=C_, max_iter=5000))
    best = None
    for C_ in (0.003, 0.01, 0.03, 0.1, 1.0):
        oof = np.zeros((len(tr), 3))
        for k in np.unique(fold[tr]):
            fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
            te = np.where(fold[tr] == k)[0]
            oof[te] = mk(C_).fit(X[fi], y[fi].astype(int)).predict_log_proba(X[tr[te]])
        sc = M.main_metric(Z, tr, oof[:, 2])
        say(f"  stack C={C_} OOF main {sc:.4f}")
        if best is None or sc > best[0]:
            best = (sc, C_, oof)
    fi = tr[~np.isnan(y[tr])]
    stk = mk(best[1]).fit(X[fi], y[fi].astype(int))
    return best, stk


def f3b(Z, key):
    """= s7_cls.f3b (S5gbm, M5lr, MIL bases -> LR stack with logit R4-5mm), fingerprinted cache."""
    fp = os.path.join(C.CLS, "cache", f"f3b_{key}_{fp_of(Z, key)}.pkl")
    if os.path.exists(fp):
        say(key, "cache hit", os.path.basename(fp))
        return pickle.load(open(fp, "rb"))
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    fold, y = Z["fold"], Z["cls_v2"]
    ok = np.ones(len(Z["vol"]), bool)
    Xs = S2.log1p_nonneg(Z["S5"].astype(float), ok)
    Xm = S2.m5_flat(Z["lung"], Z["tok"], Z["valid"], Z["cn"])
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    B, models = {}, {}
    o, d, inf, m = M.mc_gbm_oof(Xs, y, fold, tr, dv)
    B["S5gbm"], models["S5gbm"] = dict(oof=o, dev=d, info=inf), m
    say(key, "S5gbm", inf)
    o, d, inf, m = M.mc_lr_oof(Xm, y, fold, tr, dv, Cs=(1e-4, 3e-4, 1e-3, 3e-3))
    B["M5lr"], models["M5lr"] = dict(oof=o, dev=d, info=inf), m
    say(key, "M5lr", inf)
    o, d, inf, st = MO.mil3(Z["tok"], Z["valid"], Z["lung"], Z["cn"], y, fold, tr, dv)
    B["MIL"], models["MIL_states"] = dict(oof=o, dev=d, info=inf), st
    say(key, "MIL", inf)
    X = np.concatenate(stack_cols(Z, [dict(bases=B)], tr, dv) + [XR], 1)
    best, stk = lr_stack(Z, X, tr, dv, y, fold)
    models["stack"] = stk
    res = dict(oof=best[2], dev=stk.predict_log_proba(X[dv]), info=dict(C=best[1], oof_main=best[0], bases={k: v["info"] for k, v in B.items()}),
               bases=B, vol_tr=Z["vol"][tr], vol_dv=Z["vol"][dv], r4="R4-5mm", key=key)
    pickle.dump(res, open(fp, "wb"))
    pickle.dump(models, open(os.path.join(C.CLS, f"models_{key}.pkl"), "wb"))
    say(key, "stack C", best[1], "OOF main", round(best[0], 4))
    return res


def f3b_both(Z, ro, rn, key):
    """= s7_cls.f3b_both / a5_nod_final.stack_both: 6 bases (old S5gbm/M5lr/MIL + new S5gbm/M5lr/MIL) + logit R4-5mm."""
    fp = os.path.join(C.CLS, "cache", f"f3b_{key}_{fp_of(Z, [key, ro['info']['oof_main'], rn['info']['oof_main']])}.pkl")
    if os.path.exists(fp):
        say(key, "cache hit", os.path.basename(fp))
        return pickle.load(open(fp, "rb"))
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    assert np.array_equal(ro["vol_tr"], Z["vol"][tr]) and np.array_equal(rn["vol_tr"], Z["vol"][tr])
    fold, y = Z["fold"], Z["cls_v2"]
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    X = np.concatenate(stack_cols(Z, [ro, rn], tr, dv) + [XR], 1)
    best, stk = lr_stack(Z, X, tr, dv, y, fold)
    res = dict(oof=best[2], dev=stk.predict_log_proba(X[dv]), info=dict(C=best[1], oof_main=best[0], bases="nod5 old(D913)+new(det5v2) f3b bases + R4-5mm"),
               vol_tr=Z["vol"][tr], vol_dv=Z["vol"][dv], r4="R4-5mm", key=key)
    pickle.dump(res, open(fp, "wb"))
    pickle.dump(dict(stack=stk, inputs="nod5: D913-C5 S5gbm/M5lr/MIL (3x3) + det5v2-C5 S5gbm/M5lr/MIL (3x3) + logit R4-5mm A,B"),
                open(os.path.join(C.CLS, f"models_{key}.pkl"), "wb"))
    say(key, "stack C", best[1], "OOF main", round(best[0], 4))
    return res


def fit_all(labels):
    os.makedirs(os.path.join(C.CLS, "cache"), exist_ok=True)
    Z, Zo, Zn = build_Z()
    out = {}
    for lab in labels:
        y = Z["cls_v2"] if lab == "v2" else Z["cls_v3"]
        Zo_, Zn_ = dict(Zo, cls_v2=y), dict(Zn, cls_v2=y)
        ro = f3b(Zo_, f"main_{lab}_d913c5")
        rn = f3b(Zn_, f"main_{lab}_det5v2c5")
        rb = f3b_both(Zo_, ro, rn, f"main_{lab}_both")
        out[lab] = dict(old=ro, new=rn, both=rb)
    return Z, Zo, Zn, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="v3")
    a = ap.parse_args()
    say(f"nod5 n5_cls: CLS={C.CLS} FEATS={C.FEATS} old={C.TAG_OLD}({C.MD5_OLD}) new={C.TAG_NEW}({C.MD5_NEW}) R4={C.R4DIR} DRY={C.DRY}")
    say("guard self-test: refused", C.selftest_guard(), "stale cache paths")
    Z, Zo, Zn, out = fit_all(a.labels.split(","))
    summ = {lab: {k: dict(C=v["info"]["C"], oof_main=v["info"]["oof_main"], bases=v["info"].get("bases")) for k, v in d.items()} for lab, d in out.items()}
    json.dump(dict(summary=summ, cls=C.CLS, feats=C.FEATS, tags=[C.TAG_OLD, C.TAG_NEW], md5=[C.MD5_OLD, C.MD5_NEW], r4=C.R4DIR, dry=C.DRY,
                   n_train=int((Z["S"] == "train").sum()), n_dev=int((Z["S"] == "dev").sum())),
              open(os.path.join(C.CLS, "fit_summary.json"), "w"), indent=1, ensure_ascii=False, default=str)
    open(os.path.join(C.CLS, "opened_files.txt"), "w").write("\n".join(sorted(set(p.rsplit("/", 1)[0] if "/cases/" in p else p for p in C.OPENED))) + "\n")
    say("done", json.dumps(summ, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
