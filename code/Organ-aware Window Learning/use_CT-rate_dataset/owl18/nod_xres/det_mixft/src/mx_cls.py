#!/usr/bin/env python3
"""nod_xres det_mixft: downstream classifier for cells 5 (det5mix x thin) and 6 (det5mix x 5 mm).
= det_infer/src/xres_det_cls.py (B group, same day) with only these changes:
  * detector det5mix (Dataset953 = d913 + FT on C5 5 mm + thin copies 50/50; md5 3b62c7e8498afb571c551a204ecf7759)
  * features from det_mixft/feats_{thin,c5}/det5mix_{thin,c5}/cases (pulled from nano5b); TRAIN rows only on both sides:
    dev rows get zero placeholder features (dev never scored; f3b bases are fitted on train folds, dev is only predicted,
    so train OOF does not depend on dev rows).  Provenance checked per file: thin = det_infer check_prov_thin (data_thin,
    thick 0, not 5 mm); 5 mm = nod5 check_prov (nod5 C5 cache, already_5mm, thick 0).
  * outputs / caches under det_mixft (cls/, results/).
Classifier, labels v3, rows, folds, stacks (noR4 main, R4 reference), bootstrap (patient, 2,000, seed 0): identical.
usage: python mx_cls.py --cells 5   |   --cells 6"""
import argparse
import json
import os
import sys
import time

OUTD = "/media/daikso/Tony/CT-rate/owl18/nod_xres/det_mixft"
XI = "/media/daikso/Tony/CT-rate/owl18/nod_xres/det_infer"
os.environ["N5_CLS"] = os.path.join(OUTD, "cls")
os.environ["N5_MD5_NEW"] = "ade2fdbf5cec5552c06d8d4dabd4f13a"
os.environ["N5_REF"] = "0"
os.environ["N5_EXTRA_ALLOW"] = ":".join([OUTD, XI + "/src"])
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nod5/src")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import n5_cls as K  # noqa: E402
sys.path.insert(0, XI + "/src")
import xres_common as XC  # noqa: E402
import xres_det_cls as XD  # noqa: E402  (stacks / evaluate reused; its env defaults are overwritten below)

os.environ["N5_CLS"] = os.path.join(OUTD, "cls")       # XD import overwrote these two -> restore ours
os.environ["N5_EXTRA_ALLOW"] = ":".join([OUTD, XI + "/src"])
C, N = K.C, K.N
assert C.CLS == os.path.join(OUTD, "cls"), C.CLS
MD5_MIX = "3b62c7e8498afb571c551a204ecf7759"
CELLS = {5: ("det5mix", "thin"), 6: ("det5mix", "5mm")}
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def load_case_any(cid, cases_dir, tag, md5, res):
    if res == "thin":
        return XC.load_case_thin(cid, cases_dir, tag, md5)
    return C.load_case(cid, cases_dir, tag, md5)          # nod5 5 mm provenance check


def features_mix(res, vols, train_vols):
    tag = "det5mix_thin" if res == "thin" else "det5mix_c5"
    cases = os.path.join(OUTD, "feats_thin" if res == "thin" else "feats_c5", tag, "cases")
    have = [v for v in vols if v in train_vols]
    miss = [v for v in have if not os.path.exists(os.path.join(cases, v + ".npz"))]
    assert not miss, f"{tag}: {len(miss)} train feature files missing, e.g. {miss[:3]}"
    fp = dict(tag=tag, md5=MD5_MIX, cases=cases, files=C.files_fp(cases, have), n=len(vols), n_have=len(have), input=res)
    os.makedirs(os.path.join(C.CLS, "cache"), exist_ok=True)
    cf = os.path.join(C.CLS, "cache", f"feat_{tag}.npz")
    if os.path.exists(cf):
        z = np.load(cf, allow_pickle=True)
        if json.loads(str(z["fp"])) == fp and list(z["vol"]) == list(vols):
            say(f"features {tag}: cache hit")
            return {k: z[k] for k in z.files if k != "fp"}
    from joblib import Parallel, delayed
    R = Parallel(n_jobs=8, batch_size=64)(delayed(load_case_any)(v, cases, tag, MD5_MIX, res) for v in have)
    S5 = pd.DataFrame([r[1] for r in R], index=have)
    pos = {v: i for i, v in enumerate(vols)}
    ix = np.array([pos[v] for v in have])
    n = len(vols)
    lung = np.zeros((n,) + R[0][2].shape, np.float32); tok = np.zeros((n,) + R[0][3].shape, np.float32)
    valid = np.zeros((n,) + R[0][4].shape, bool); s5 = np.zeros((n, S5.shape[1]), np.float32); cn = np.zeros(n, int)
    lung[ix], tok[ix], valid[ix], s5[ix] = np.stack([r[2] for r in R]), np.stack([r[3] for r in R]), np.stack([r[4] for r in R]), S5.values
    cn[ix] = [r[5] for r in R]
    out = dict(vol=np.array(vols), S5=s5, scols=np.array(S5.columns), lung=lung, tok=tok, valid=valid, cn=cn, has=np.isin(np.array(vols), have))
    np.savez(cf, fp=json.dumps(fp), **out)
    say(f"features {tag}: built ({len(have)} train cases, provenance checked; {n - len(have)} non-train rows = zero placeholder)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    a = ap.parse_args()
    cells = [int(x) for x in a.cells.split(",")]
    out = os.path.join(OUTD, "results")
    os.makedirs(out, exist_ok=True)
    say("guard self-test: refused", C.selftest_guard())
    Z = C.skeleton()
    Z["R4A"], Z["R4B"] = C.read_r4_5mm(Z["vol"])
    Z = dict(Z, cls_v2=Z["cls_v3"])
    tr = np.where(Z["S"] == "train")[0]
    train = set(Z["vol"][tr])
    say(f"rows: train {len(tr)}")
    preds, meta = {}, {}
    for cid in cells:
        det, res = CELLS[cid]
        f = features_mix(res, list(Z["vol"]), train)
        Zc = dict(Z)
        for k in ("S5", "scols", "lung", "tok", "valid", "cn"):
            Zc[k] = f[k]
        key = f"xres_v3_det5mix_{'thin' if res == 'thin' else 'c5'}"
        say(f"cell {cid}: fitting f3b bases ({key})")
        r = K.f3b(Zc, key)
        s = XD.stacks(Zc, r)
        for v, d in s.items():
            preds[f"格{cid}_{v}"] = d["oof"]
            meta[f"格{cid}_{v}"] = dict(det=det, test_input=res, C=d["C"], oof_main_internal=d["main"],
                                        bases={k: r["info"]["bases"][k] for k in r["info"]["bases"]})
            say(f"cell {cid} {v}: stack C {d['C']} OOF main {d['main']:.4f}")
        np.savez(os.path.join(out, f"oof_cell{cid}.npz"), vol=Z["vol"][tr], noR4=s["noR4"]["oof"], R4=s["R4"]["oof"])
    R, _ = XD.evaluate(Z, preds)
    tag = "_".join(map(str, cells))
    R.to_csv(os.path.join(out, f"auroc_cells_{tag}.csv"), index=False)
    json.dump(meta, open(os.path.join(out, f"meta_cells_{tag}.json"), "w"), indent=1, ensure_ascii=False, default=str)
    with pd.option_context("display.width", 200, "display.max_columns", 10):
        print(R)
    say("done")


if __name__ == "__main__":
    main()
