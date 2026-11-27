#!/usr/bin/env python3
"""nod5 step 2 (C group): evaluate the nod5 final lung-nodule stack (6 f3b bases from the two 5 mm-native detectors on the
C5 cache + R4-5mm, labels v3) on train OOF, and on dev ONCE.

= all5mm/src/a5_nod_final.py tasks / evaluate (copied; md5 b30705db686a6c7f23d09ad92b18766b) with:
  * the stack comes from n5_cls.py (fingerprinted caches under N5_CLS; refit if anything changed) - no stack_all5mm.pkl
  * dev guard N5_CLS/final/dev.done (new file; the old all5mm/heads/nodule_stack/dev.done is irrelevant and never read)
  * reference rows: R4-5mm alone and the CURRENT all5mm final (its saved predictions pred_oof_all5mm.csv / pred_dev_all5mm.csv,
    read-only, not an input of any nod5 model; N5_REF=0 drops it).  Paired Δ: nod5 final vs current all5mm final, vs R4-5mm.
stages:  oof -> N5_CLS/final/nodule_oof.csv (+ _delta)      dev (once; refuses twice) -> N5_CLS/final/nodule_dev.csv
usage: python n5_final.py oof|dev
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n5_cls as K  # noqa: E402  (installs the guard, imports the helpers)

C, N, M = K.C, K.N, K.M
NB = 1000
T0 = time.time()
OUT = os.path.join(C.CLS, "final")


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def tasks(Z, idx):
    c, st = Z["cls_v2"][idx], Z["status"][idx]
    return [("主：確定 vs 明確否認（absent）", (c == 2) | (st == "absent"), c == 2, "B"),
            ("確定 vs 陰性（含沒提到）", (c == 2) | (c == 0), c == 2, "B"),
            ("確定 vs 可能", (c == 2) | (c == 1), c == 2, "B"),
            ("可能 vs 陰性", (c == 1) | (c == 0), c == 1, "A")]


def evaluate(models, Z, idx, pairs, seed):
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
            if m in bs and rf in bs:
                d = bs[m] - bs[rf]
                drows.append(dict(task=tn, model=m, ref=rf, d=pt[m] - pt[rf], d_lo=np.nanpercentile(d, 2.5), d_hi=np.nanpercentile(d, 97.5)))
    return pd.DataFrame(rows), pd.DataFrame(drows)


FIN, ONLY_O, ONLY_N, R4F, REF = ("nod5 最終（f3b D913-C5＋det5v2-C5 ＋ R4-5mm）", "nod5 f3b・D913-C5 單獨（＋R4-5mm）",
                                 "nod5 f3b・det5v2-C5 單獨（＋R4-5mm）", "R4-5mm 單獨", "現行 all5mm 最終（參考，舊 C 快取特徵）")
PAIRS = [(FIN, REF), (FIN, R4F), (FIN, ONLY_O), (FIN, ONLY_N)]


def main():
    st = sys.argv[1]
    assert st in ("oof", "dev")
    os.makedirs(OUT, exist_ok=True)
    say("guard self-test: refused", C.selftest_guard(), "stale cache paths")
    Z, Zo, Zn, out = K.fit_all(["v3"])
    r = out["v3"]
    Z = dict(Z, cls_v2=Z["cls_v3"])          # labels v3 (= det5mm final_config), "沒提到" = negative as before
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    idx, k, part = (tr, "oof", "train OOF") if st == "oof" else (dv, "dev", "dev")
    sc = lambda lp: {"A": 1 - np.exp(lp[:, 0]), "B": np.exp(lp[:, 2])}
    models = {FIN: sc(r["both"][k]), ONLY_O: sc(r["old"][k]), ONLY_N: sc(r["new"][k]),
              R4F: {"A": Z["R4A"][idx], "B": Z["R4B"][idx]}}
    if os.environ.get("N5_REF", "1") == "1" and not C.DRY:
        ref = C.read_ref(Z["vol"][idx], k)
        if ref is not None:
            models[REF] = sc(ref)
        else:
            say("reference all5mm predictions do not cover these rows -> no reference row")
    if st == "dev":
        done = os.path.join(OUT, "dev.done")
        assert not os.path.exists(done), f"dev already evaluated ({done})"
        open(done, "w").write(pd.Timestamp.now().isoformat())    # written BEFORE scoring: a crash cannot lead to a 2nd look
    R, D = evaluate(models, Z, idx, PAIRS, 0 if st == "oof" else 1)
    R["part"] = D["part"] = part
    R.to_csv(os.path.join(OUT, f"nodule_{k}.csv"), index=False)
    D.to_csv(os.path.join(OUT, f"nodule_{k}_delta.csv"), index=False)
    lp = r["both"][k]
    pd.DataFrame({"volume": Z["vol"][idx], **{f"logp{j}": lp[:, j] for j in range(3)}}).to_csv(os.path.join(OUT, f"pred_{k}_nod5.csv"), index=False)
    json.dump(dict(stage=st, C=r["both"]["info"]["C"], oof_main=r["both"]["info"]["oof_main"], bases_old=r["old"]["info"]["bases"],
                   bases_new=r["new"]["info"]["bases"], tags=[C.TAG_OLD, C.TAG_NEW], md5=[C.MD5_OLD, C.MD5_NEW], r4=C.R4DIR, dry=C.DRY,
                   n=len(idx)), open(os.path.join(OUT, f"meta_{k}.json"), "w"), indent=1, ensure_ascii=False, default=str)
    open(os.path.join(OUT, f"opened_files_{k}.txt"), "w").write("\n".join(sorted(set(p.rsplit("/", 1)[0] if "/cases/" in p else p for p in C.OPENED))) + "\n")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
        print(R)
        print(D)
    say("done")


if __name__ == "__main__":
    main()
