"""nod_xres det_infer: THIN-input feature loader for cells 1 / 3 (= n5_common.load_case / features with the provenance check
inverted for thin input).  Thin is allowed ONLY for this cross-resolution comparison (user 11-26).
Provenance demanded on every npz (written by nod_xres/det_infer/src/xres_extract.py on nano5b):
  tag == expected tag, ckpt_md5 == expected detector md5, thick == 0, already_5mm is False, input == "thin",
  cache ends with /nod_xres/data_thin.  Everything else (stats_one, LUNG_KEYS, CAND_KEYS, geo_tok, cache fingerprint) = nod5.
Thin features exist for TRAIN ids only: rows without a thin file (dev) get zero placeholder features (shape filler for the f3b
refit code; dev is never scored and never enters any training fold)."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nod5/src")
import n5_common as C  # noqa: E402

THIN_SUFFIX = "/nod_xres/data_thin"


def check_prov_thin(pv, tag, md5):
    assert pv, "feature npz without n5_prov"
    assert pv.get("tag") == tag, f"prov tag {pv.get('tag')} != {tag}"
    assert pv.get("ckpt_md5") == md5, f"prov ckpt {pv.get('ckpt_md5')} != expected {md5}"
    assert float(pv.get("thick", -1)) == 0, f"thin cell: thick {pv.get('thick')} != 0"
    assert pv.get("already_5mm") is False and pv.get("input") == "thin", f"not thin input: {pv.get('already_5mm')} {pv.get('input')}"
    assert str(pv.get("cache", "")).rstrip("/").endswith(THIN_SUFFIX), f"prov cache {pv.get('cache')} is not data_thin"


def load_case_thin(cid, cases_dir, tag, md5):
    C.install_guard()
    if os.path.join(C.ROOT, "nodule_enc", "src") not in sys.path:
        sys.path.insert(0, os.path.join(C.ROOT, "nodule_enc", "src"))
    import s2_eval as S2
    assert S2.CASES.startswith(C.GUARD_NE)
    z = np.load(os.path.join(cases_dir, cid + ".npz"))
    pv = json.loads(str(z["n5_prov"])) if "n5_prov" in z.files else {}
    check_prov_thin(pv, tag, md5)
    assert pv.get("id") == cid
    s = S2.stats_one(z)
    lung = np.concatenate([z[k].astype(np.float32) for k in S2.LUNG_KEYS])
    cand = np.concatenate([z[k].astype(np.float32) for k in S2.CAND_KEYS], 1)
    g = z["cand_geo"]
    valid = ~np.isnan(g[:, 0])
    tok = np.concatenate([cand, S2.geo_tok(g)], 1)
    tok[~valid] = 0
    return cid, s, lung, tok, valid, int(z["cand_n"])


def features_thin(tag, md5, vols, train_vols, feats_dir, say=print):
    """thin block for rows vols (order kept); every TRAIN row must have its file, other rows -> zero placeholder."""
    cases = os.path.join(feats_dir, tag, "cases")
    have = [v for v in vols if v in train_vols]
    miss = [v for v in have if not os.path.exists(os.path.join(cases, v + ".npz"))]
    assert not miss, f"{tag}: {len(miss)} train feature files missing in {cases}, e.g. {miss[:3]}"
    fp = dict(tag=tag, md5=md5, cases=cases, files=C.files_fp(cases, have), n=len(vols), n_have=len(have), input="thin")
    os.makedirs(os.path.join(C.CLS, "cache"), exist_ok=True)
    cf = os.path.join(C.CLS, "cache", f"feat_{tag}.npz")
    if os.path.exists(cf):
        z = np.load(cf, allow_pickle=True)
        if json.loads(str(z["fp"])) == fp and list(z["vol"]) == list(vols):
            say(f"features {tag}: cache hit (fingerprint match)")
            return {k: z[k] for k in z.files if k != "fp"}
        say(f"features {tag}: cache fingerprint differs -> rebuild")
    from joblib import Parallel, delayed
    R = Parallel(n_jobs=8, batch_size=64)(delayed(load_case_thin)(v, cases, tag, md5) for v in have)
    S5 = pd.DataFrame([r[1] for r in R], index=have)
    pos = {v: i for i, v in enumerate(vols)}
    ix = np.array([pos[v] for v in have])
    n = len(vols)
    lung = np.zeros((n,) + R[0][2].shape, np.float32)
    tok = np.zeros((n,) + R[0][3].shape, np.float32)
    valid = np.zeros((n,) + R[0][4].shape, bool)
    s5 = np.zeros((n, S5.shape[1]), np.float32)
    cn = np.zeros(n, int)
    lung[ix], tok[ix], valid[ix], s5[ix] = np.stack([r[2] for r in R]), np.stack([r[3] for r in R]), np.stack([r[4] for r in R]), S5.values
    cn[ix] = [r[5] for r in R]
    out = dict(vol=np.array(vols), S5=s5, scols=np.array(S5.columns), lung=lung, tok=tok, valid=valid, cn=cn,
               has=np.isin(np.array(vols), list(have)))
    np.savez(cf, fp=json.dumps(fp), **out)
    say(f"features {tag}: built from {cases} ({len(have)} train cases, provenance thin checked on every file; "
        f"{n - len(have)} non-train rows = zero placeholder)")
    return out
