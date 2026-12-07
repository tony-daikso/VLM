#!/usr/bin/env python3
"""S4: pack the 5 mm Merlin OWL features into ONE token file per study (914 tokens, CPU only).

5 MM REDO of method4/pack_features.py: vert15 and rib15 are removed, so T = 60 + 102 + 108 + 644 = 914.
  organ3   12 organ units (organ_map_preB.yaml; NOT the 29-unit organ_map.yaml) x 5 windows, mean   <owl5>/emb/<win>/<id>.npz                emb [12,448], organ_present
  bone3    17 bone units x 3 windows x {mean,max}           <owl5>/emb_bones/<win>/<id>.npz          emb, emb_max [17,448]
  rib3     18 rib units  x 3 windows x {mean,max}           <owl5>/emb_ribs/<win>/<id>.npz           emb, emb_max [18,448]
  ru_*     9 region-unit groups, [K,R,W,896 = mean|max]     <units5>/<dir>/emb/<id>.npz              emb [K,R,W,896], present [K]
tok order inside a group is the same as the old file (organ3: unit x window; bone3/rib3: unit x window x pool; ru: k x r x w x pool).
Unit / window names do NOT come from a reference study: they are derived from organ_map*.yaml and the constants below, and the K,R,W of
every region group are hard-coded (RU) and asserted against the files, so a degenerate first case cannot change the layout.
token_meta.csv is written once (--meta-only) and every shard re-derives it and checks the md5 (a mismatch is an error).
Output (--out, default <M5_ROOT>/feat5):  main/<id>.npz {tok fp16 [914,448], mask bool [914]} | token_meta.csv | manifest.csv (after --manifest)
Train/val whitelist only: ids come from --ids (ids_trval.txt) + --split-csv; there is no code path that lists a directory.
usage: pack_features5.py --root $M5_ROOT --mw-dir code/mw_exp --meta-only
       pack_features5.py --root $M5_ROOT --mw-dir code/mw_exp --shard i/N        (one array task)
       pack_features5.py --root $M5_ROOT --manifest                               (single process, after all shards)
"""
import argparse
import csv
import hashlib
import os
import sys

import numpy as np

WIN5 = ["baseline", "soft_tissue_L40_W400", "liver_L60_W150", "narrow_abd_L40_W250", "bone_L400_W1800"]
WIN3 = ["baseline", "soft_tissue_L40_W400", "bone_L400_W1800"]
POOL = ["mean", "max"]
D = 448
# group -> (directory under units5/, K, R, W); emb file = units5/<dir>/emb/<id>.npz.  Order = token order.
RU = {
    "hydronephrosis": ("hydronephrosis", 2, 4, 5),
    "ascites": ("ascites", 3, 4, 5),
    "atherosclerosis": ("atherosclerosis", 4, 2, 6),
    "free_air": ("free_air", 2, 4, 6),
    "gallstones": ("gallstones", 1, 3, 7),
    "bile_duct": ("bile_duct_r2", 1, 3, 5),
    "bowel": ("bowel_obstruction_r2", 2, 3, 5),
    "pelvis_fx": ("fracture_pelvis_r2", 4, 2, 5),
    "rlq": ("rlq", 1, 4, 5),                       # rlq_extract writes emb [R,W,896] + scalar present
}
N_ORGAN, N_BONE, N_RIB = 12, 17, 18
T_EXPECT = N_ORGAN * 5 + (N_BONE + N_RIB) * 3 * 2 + sum(k * r * w * 2 for _, k, r, w in RU.values())
assert T_EXPECT == 60 + 102 + 108 + 644 == 914


def unit_names(mw_dir):
    import yaml
    ld = lambda f: list(yaml.safe_load(open(os.path.join(mw_dir, f))).keys())
    o, b, r = ld("organ_map_preB.yaml"), ld("organ_map_bones.yaml"), ld("organ_map_ribs.yaml")
    assert (len(o), len(b), len(r)) == (N_ORGAN, N_BONE, N_RIB), (len(o), len(b), len(r))
    return o, b, r


def build_meta(organs, bones, ribs):
    meta = [("organ3", u, "", w, "mean") for u in organs for w in WIN5]
    meta += [("bone3", u, "", w, p) for u in bones for w in WIN3 for p in POOL]
    meta += [("rib3", u, "", w, p) for u in ribs for w in WIN3 for p in POOL]
    for g, (_, K, R, W) in RU.items():
        meta += [(f"ru_{g}", f"k{k}", f"r{r}", f"w{w}", p) for k in range(K) for r in range(R) for w in range(W) for p in POOL]
    assert len(meta) == T_EXPECT
    return meta


def meta_text(meta):
    import io
    bio = io.StringIO()
    wr = csv.writer(bio, lineterminator="\n")
    wr.writerow(["tok", "group", "unit", "region", "window", "pool"])
    wr.writerows([i, *m] for i, m in enumerate(meta))
    return bio.getvalue()


def load(p, key="emb"):
    """npz or None when the file is missing or has no `key` (region-unit files of absent crops hold only present=False)."""
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return z if key in z.files else None


def pack_one(cid, owl5, units5, organs, bones, ribs):
    """-> tok fp16 [914,448], mask bool [914], plus the list of problems (shape mismatches) found."""
    T = T_EXPECT
    tok = np.zeros((T, D), np.float16)
    mask = np.zeros(T, bool)
    probs = []
    j = 0
    blk = np.zeros((len(organs), len(WIN5), D), np.float16)
    bm = np.zeros((len(organs), len(WIN5)), bool)
    for wi, w in enumerate(WIN5):
        z = load(f"{owl5}/emb/{w}/{cid}.npz")
        if z is not None:
            if z["emb"].shape != (len(organs), D):
                probs.append(f"organ3 {w} {z['emb'].shape}")
            else:
                blk[:, wi], bm[:, wi] = z["emb"], z["organ_present"]
    tok[j:j + bm.size] = blk.reshape(-1, D)
    mask[j:j + bm.size] = bm.reshape(-1)
    j += bm.size
    for grp, units in (("emb_bones", bones), ("emb_ribs", ribs)):
        blk = np.zeros((len(units), len(WIN3), 2, D), np.float16)
        bm = np.zeros((len(units), len(WIN3), 2), bool)
        for wi, w in enumerate(WIN3):
            z = load(f"{owl5}/{grp}/{w}/{cid}.npz")
            if z is not None:
                if z["emb"].shape != (len(units), D) or z["emb_max"].shape != (len(units), D):
                    probs.append(f"{grp} {w} {z['emb'].shape}")
                    continue
                blk[:, wi, 0], blk[:, wi, 1] = z["emb"], z["emb_max"]
                bm[:, wi, :] = z["organ_present"][:, None]
        tok[j:j + bm.size] = blk.reshape(-1, D)
        mask[j:j + bm.size] = bm.reshape(-1)
        j += bm.size
    for g, (sub, K, R, W) in RU.items():
        nt = K * R * W * 2
        z = load(f"{units5}/{sub}/emb/{cid}.npz")
        if z is not None:
            e = z["emb"]
            if e.shape != (K, R, W, 2 * D) and not (K == 1 and e.shape == (R, W, 2 * D)):
                probs.append(f"ru_{g} {e.shape} != {(K, R, W, 2 * D)}")
            else:
                e = e.reshape(K, R, W, 2, D)
                pres = np.atleast_1d(z["present"]).astype(bool)
                pk = np.broadcast_to(pres.reshape(-1, 1, 1, 1), (K, R, W, 2)) if pres.size == K else \
                    np.full((K, R, W, 2), bool(pres.all()))
                tok[j:j + nt] = e.reshape(-1, D)
                mask[j:j + nt] = pk.reshape(-1)
        j += nt
    assert j == T, (j, T)
    mask &= np.abs(tok.astype(np.float32)).sum(1) > 0
    tok[~mask] = 0                      # extractors already write zeros for absent units; this makes 'mask False => tok 0' an invariant
    return tok, mask, probs


def read_split(path):
    so = {}
    for r in csv.DictReader(open(path)):
        if r["split"] in ("train", "val"):
            so[r.get("study_id") or r["id"]] = r["split"]
    return so


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("M5_ROOT", "/mnt/home/tony.tu/Tony/merlin_m4"))
    ap.add_argument("--mw-dir", default="", help="dir with organ_map*.yaml (default <root>/code/mw_exp)")
    ap.add_argument("--ids", default="", help="default <root>/lists/ids_trval.txt")
    ap.add_argument("--split-csv", default="", help="default <root>/lists/split_trval.csv")
    ap.add_argument("--out", default="", help="default <root>/feat5")
    ap.add_argument("--shard", default="")
    ap.add_argument("--meta-only", action="store_true")
    ap.add_argument("--manifest", action="store_true", help="write manifest.csv from the files in main/ (whitelist ids only)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = a.root.rstrip("/")
    mw = a.mw_dir or f"{root}/code/mw_exp"
    out = (a.out or f"{root}/feat5").rstrip("/") + "/"
    owl5, units5 = f"{root}/owl5", f"{root}/units5"
    os.makedirs(out + "main", exist_ok=True)
    organs, bones, ribs = unit_names(mw)
    meta = build_meta(organs, bones, ribs)
    mt = meta_text(meta)
    md5 = hashlib.md5(mt.encode()).hexdigest()
    mp = out + "token_meta.csv"
    if a.meta_only or not os.path.exists(mp):
        if not a.meta_only:
            print("token_meta.csv missing; run --meta-only first", file=sys.stderr)
            sys.exit(1)
        open(mp + ".tmp", "w").write(mt)
        os.replace(mp + ".tmp", mp)
        print("token_meta.csv", len(meta), "tokens md5", md5)
        return
    if hashlib.md5(open(mp).read().encode()).hexdigest() != md5:
        sys.exit("token_meta.csv on disk differs from the layout derived here (organ_map / constants changed?)")

    split = read_split(a.split_csv or f"{root}/lists/split_trval.csv")
    ids = [l.strip() for l in open(a.ids or f"{root}/lists/ids_trval.txt") if l.strip()]
    bad = [i for i in ids if i not in split]
    if bad:
        sys.exit(f"{len(bad)} ids not train/val: {bad[:3]}")
    if a.manifest:
        rows = []
        for cid in ids:
            fo = out + f"main/{cid}.npz"
            if os.path.exists(fo):
                rows.append((cid, split[cid], f"main/{cid}.npz", int(np.load(fo)["mask"].sum())))
        with open(out + "manifest.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["study_id", "split", "path", "n_valid"])
            wr.writerows(rows)
        print("manifest", len(rows), "of", len(ids))
        return
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        ids = ids[i::n]
    if a.limit:
        ids = ids[:a.limit]
    n_new, n_prob = 0, 0
    for k, cid in enumerate(ids):
        fo = out + f"main/{cid}.npz"
        if os.path.exists(fo):
            continue
        tok, mask, probs = pack_one(cid, owl5, units5, organs, bones, ribs)
        if probs:
            n_prob += 1
            print("SHAPE_PROBLEM", cid, probs, flush=True)
            with open(out + f"pack_problems_{a.shard.replace('/', 'of') or 'all'}.txt", "a") as f:
                f.write(f"{cid}\t{probs}\n")
            continue                                   # not written -> validate_stage s4 reports it as missing
        np.savez(fo + ".tmp.npz", tok=tok, mask=mask)
        os.replace(fo + ".tmp.npz", fo)
        n_new += 1
        if k % 200 == 0:
            print(k, cid, int(mask.sum()), flush=True)
    print(f"PACK_DONE shard={a.shard or 'all'} new {n_new} problems {n_prob} tokens {T_EXPECT}", flush=True)
    sys.exit(1 if n_prob else 0)


if __name__ == "__main__":
    main()
