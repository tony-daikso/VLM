"""肺浸潤 F_detemb step 1: gather the whole-lung ENCODER embeddings of the 5 mm nodule detectors (no labels read).
Sources (pure 5 mm, same files agent C used for detector statistics; here only the encoder pools are taken):
  nod5/feats/det5v2_c5/cases/<id>.npz = Dataset952 det5v2 (TS913 fine-tuned on 5 mm C5 crops), ckpt md5 ade2fdbf...
  nod5/feats/d913_c5/cases/<id>.npz   = frozen TS Dataset913 on the same 5 mm C5 crops, ckpt md5 331a0e29...
  Input of both = nod5/ft_cache5 (vol5 5 mm volume + 5 mm TS lobe-mask crop, meta already_5mm=true, extractor thick=0).
  n5_prov is asserted per file (ckpt md5, thick==0, already_5mm, cache path ends /nod5/ft_cache5, id match).
Pools (n5_extract.candidates, lung = 5 mm TS lobes, coarse cells with lung fraction > .25):
  bn  = encoder.stages[5] (320 ch, stride 32): max / top-16 mean / mean
  s8  = encoder.stages[3] (256 ch, stride 8) : max / top-32 mean / mean / nodule-prob-weighted mean
Out: work/emb_lung.pkl (float32 DataFrame, index volume, cols <tag>_<pool>_<c>), work/emb_prov.json."""
import json, os, sys, collections
import numpy as np, pandas as pd
from multiprocessing import Pool

O = "/media/daikso/Tony/CT-rate/owl18"
OUT = O + "/lung_opacity_5mm/F_detemb/work"
TAGS = {"v2": ("det5v2_c5", "ade2fdbf5cec5552c06d8d4dabd4f13a"), "d913": ("d913_c5", "331a0e29fcfc3805fc76d84704e6cd57")}
POOLS = ["lung_bn_max", "lung_bn_topk", "lung_bn_mean", "lung_s8_max", "lung_s8_topk", "lung_s8_mean", "lung_s8_pw"]
FORBID = ("test_locked", "/CTDATA", "/ft_cache/", "valid_", "det5mm/cases", "nodule_feats", "nodule_enc/cases", "/masks/")


def guard():
    def _a(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.fsdecode(args[0])
            for f in FORBID:
                if f in p:
                    raise PermissionError("forbidden path " + p)
    sys.addaudithook(_a)


def one(cid):
    vals, prov = [], {}
    for k, (tag, md5) in TAGS.items():
        z = np.load(f"{O}/nod5/feats/{tag}/cases/{cid}.npz", allow_pickle=False)
        pv = json.loads(str(z["n5_prov"]))
        assert pv["ckpt_md5"] == md5 and pv["thick"] == 0 and pv["already_5mm"] is True and pv["id"] == cid, (cid, k, pv)
        assert pv["cache"].endswith("/nod5/ft_cache5"), pv["cache"]
        for p in POOLS:
            vals.append(z[p].astype(np.float32))
        vals.append(np.array([np.log1p(float(z["lung_s8_pw_w"])), np.log1p(float(z["lung_bn_ncell"])),
                              np.log1p(float(z["lung_s8_ncell"]))], np.float32))
        prov[k] = (pv["ckpt_md5"], pv["cache"], pv["thick"], pv["already_5mm"], pv["code_md5"])
    return cid, np.concatenate(vals), prov


if __name__ == "__main__":
    guard()
    ids = sorted(f[:-4] for f in os.listdir(f"{O}/nod5/feats/det5v2_c5/cases") if f.endswith(".npz"))
    ids2 = set(f[:-4] for f in os.listdir(f"{O}/nod5/feats/d913_c5/cases") if f.endswith(".npz"))
    assert set(ids) == ids2 and len(ids) == 17804, "id sets differ"
    assert all(i.startswith("train_") for i in ids)
    cols = []
    for k in TAGS:
        for p, n in zip(POOLS, [320] * 3 + [256] * 4):
            cols += [f"{k}_{p[5:]}_{c}" for c in range(n)]
        cols += [f"{k}_pw_w", f"{k}_bn_ncell", f"{k}_s8_ncell"]
    with Pool(6) as pool:
        res = pool.map(one, ids, chunksize=64)
    X = pd.DataFrame(np.stack([r[1] for r in res]), index=[r[0] for r in res], columns=cols)
    X.index.name = "volume"
    cnt = collections.Counter(json.dumps(r[2], sort_keys=True) for r in res)
    assert np.isfinite(X.values).all(), "non-finite embedding values"
    X.to_pickle(OUT + "/emb_lung.pkl")
    json.dump({"n": len(X), "n_cols": X.shape[1], "prov_variants": {k: v for k, v in cnt.items()}}, open(OUT + "/emb_prov.json", "w"),
              indent=1)
    print(X.shape, "prov variants:", len(cnt))
    for k, v in cnt.items():
        print(v, k)
