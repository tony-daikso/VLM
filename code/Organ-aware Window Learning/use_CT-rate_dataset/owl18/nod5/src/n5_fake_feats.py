#!/usr/bin/env python3
"""nod5 dry run only: synthetic detector-feature npz files (same keys / shapes / dtypes as n5_extract.py) for the dry-run rows
(N5_DRYRUN=1 skeleton: train rows only, pseudo-dev from train).  A weak label signal is injected so that a row / label
mis-alignment anywhere downstream would show up as AUROC ~ .5.  n5_prov carries cache 'DRYRUN-fake' + md5 'dryrun', which
the real-run provenance check refuses -> these files can never be used as real features.
usage: N5_DRYRUN=1 python n5_fake_feats.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["N5_DRYRUN"] = "1"
import n5_common as C  # noqa: E402

C.install_guard()
COMP_COLS = ["k", "vol_mm3", "eqd_mm", "pmax", "pmean", "hu_mean", "hu_max", "lobe", "ext_max_mm", "cx", "cy", "cz"]
GEO_COLS = ["n_vox", "vol_mm3", "eqd_mm", "ext_z_mm", "ext_y_mm", "ext_x_mm", "pmax", "pmean", "rel_z", "rel_y", "rel_x", "lobe"]


def comps(rng, n, big):
    eq = rng.gamma(2, 2, n) + big * rng.uniform(3, 8, n)
    vol = np.pi / 6 * eq ** 3
    return np.stack([np.arange(n), vol, eq, rng.uniform(.5, 1, n), rng.uniform(.4, .9, n), rng.normal(-200, 300, n),
                     rng.normal(100, 200, n), rng.integers(1, 6, n), eq * 1.2, *rng.uniform(0, 300, (3, n))], 1).astype(np.float32)


def main():
    Z = C.skeleton(int(os.environ.get("N5_DRY_NTRAIN", "3000")), int(os.environ.get("N5_DRY_NPDEV", "500")))
    y = np.nan_to_num(Z["cls_v3"], nan=0)
    for tag, s in ((C.TAG_OLD, 1), (C.TAG_NEW, 2)):
        od = os.path.join(C.FEATS, tag, "cases")
        os.makedirs(od, exist_ok=True)
        for i, (v, c) in enumerate(zip(Z["vol"], y)):
            rng = np.random.default_rng(s * 1_000_003 + i)
            sig = 0.6 * c
            n = int(rng.poisson(0.5 + sig))
            cp = comps(rng, n, c >= 2)
            c3 = comps(rng, n + int(rng.poisson(1)), c >= 2)
            nc = min(n, 5)
            geo = np.full((5, len(GEO_COLS)), np.nan, np.float32)
            if nc:
                geo[:nc] = np.concatenate([cp[:nc, [1, 1, 2, 8, 8, 8, 3, 4]], rng.uniform(0, 1, (nc, 3)), cp[:nc, 7:8]], 1)
            f = lambda d, k=5: (rng.normal(sig * 0.3, 1, (k, d)) * (np.arange(k) < nc)[:, None]).astype(np.float16)
            g = lambda d: rng.normal(sig * 0.2, 1, d).astype(np.float16)
            out = dict(comps=cp, comps_p03=c3, comp_cols=np.array(COMP_COLS), geo_cols=np.array(GEO_COLS),
                       extra=json.dumps(dict(pmax_lung=float(rng.uniform(0, 1)), pmax_all=float(rng.uniform(0, 1)), psum=float(rng.gamma(2, 50)),
                                             psum_lung=float(rng.gamma(2, 40)))),
                       cand_dec_mean=f(32), cand_dec_max=f(32), cand_s4=f(128), cand_s8=f(256), cand_bn=f(320), cand_geo=geo,
                       cand_n=np.int32(n), lung_bn_max=g(320), lung_bn_topk=g(320), lung_bn_mean=g(320), lung_s8_max=g(256),
                       lung_s8_topk=g(256), lung_s8_mean=g(256), lung_s8_pw=g(256), lung_bn_ncell=np.int32(100), lung_s8_ncell=np.int32(800),
                       lung_s8_pw_w=np.float32(1), shape15=np.array([160, 120, 170]),
                       n5_prov=json.dumps(dict(tag=tag, task="DRYRUN", ckpt_md5="dryrun", cache="DRYRUN-fake", thick=0.0, already_5mm=True,
                                               code="nod5/src/n5_fake_feats.py", id=v)))
            np.savez_compressed(os.path.join(od, v + ".npz"), **out)
        print(tag, len(Z["vol"]), "fake cases ->", od, flush=True)


if __name__ == "__main__":
    main()
