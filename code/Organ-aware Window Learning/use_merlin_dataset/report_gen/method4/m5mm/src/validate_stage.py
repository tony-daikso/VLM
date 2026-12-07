#!/usr/bin/env python3
"""Acceptance checks per stage (count, shape, dtype, finite, no id outside the train/val whitelist).  Exit 0 = pass, 1 = fail.

Whitelist method: the expected id set is ids_trval.txt (or its shard ids[i::N]); every file name found in a stage directory must be in
that set (a name outside it = FAIL, and nothing ever lists or reads test ids).  Leftover *.tmp files are reported as FAIL too.
Per-shard mode (--shard i/N) is run at the end of every array task (a failing shard blocks `--dependency=aftercorr`); global mode (no
--shard) is run once by the user after a whole stage (counts over all 20,364 ids, deep checks on --sample random files).
On success writes <root>/logs/DONE_<stage>[_<i>of<N>].json.

stages: s0 vol5 | s1a ts5 (masks/prep/patches) | s1b owl5/emb | s1c owl5/emb_bones + emb_ribs | s2a units5/*/crops_s* | s2b units5/*/emb |
        s3 feat5 measurements | s4 feat5/main + token_meta + manifest
usage: validate_stage.py --stage s1a --root $M5_ROOT [--shard i/N] [--sample 50] [--max-fail-frac 0.0]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys
import time

import numpy as np

WIN5 = ["baseline", "soft_tissue_L40_W400", "liver_L60_W150", "narrow_abd_L40_W250", "bone_L400_W1800"]
WIN3 = ["baseline", "soft_tissue_L40_W400", "bone_L400_W1800"]
# group dir -> (K, R, W)    emb [K,R,W,896]  (rlq: [R,W,896])
RU = {"hydronephrosis": (2, 4, 5), "ascites": (3, 4, 5), "atherosclerosis": (4, 2, 6), "free_air": (2, 4, 6),
      "gallstones": (1, 3, 7), "bile_duct_r2": (1, 3, 5), "bowel_obstruction_r2": (2, 3, 5),
      "fracture_pelvis_r2": (4, 2, 5), "rlq": (1, 4, 5)}
S3_COLS = {"aaa_geom": ["abd_eq_rmax"], "sp_geom": ["sp_ml", "sp_cc_main_cm"], "bd_hu": ["liver_hu", "spleen_hu"],
           "hu_feats": ["nh_infrarenal_max", "nh_infrarenal_n300"]}
T, D = 914, 448


class Report:
    def __init__(self):
        self.fail, self.warn, self.info = [], [], []

    def f(self, m):
        self.fail.append(m)

    def w(self, m):
        self.warn.append(m)


def read_ids(path):
    return [l.strip() for l in open(path) if l.strip()]


SHARD_IDS = None   # set in --shard mode: tmp/hidden files only count when they belong to one of this shard's ids


def _own_tmp(n):
    return SHARD_IDS is None or any(i in n for i in SHARD_IDS)


def check_dir(rep, d, ids, suffix, what, allow_missing=0):
    """names in d must be a subset of the whitelist; every id of `ids` must exist (up to allow_missing); no tmp files."""
    if not os.path.isdir(d):
        rep.f(f"{what}: directory missing {d}")
        return set()
    names = os.listdir(d)
    have, tmp = set(), 0
    for n in names:
        if n.endswith(suffix) and ".tmp" not in n and not n.startswith("."):
            have.add(n[:-len(suffix)])
        elif ".tmp" in n or n.startswith("."):
            tmp += 1 if _own_tmp(n) else 0
    return have, tmp


def compare(rep, what, have_tmp, white, ids, allow_missing):
    if not isinstance(have_tmp, tuple):
        return set()
    have, tmp = have_tmp
    out = have - white
    if out:
        rep.f(f"{what}: {len(out)} files outside the train/val whitelist, e.g. {sorted(out)[:3]}")
    missing = set(ids) - have
    if len(missing) > allow_missing:
        rep.f(f"{what}: {len(missing)} missing (allowed {allow_missing}), e.g. {sorted(missing)[:3]}")
    elif missing:
        rep.w(f"{what}: {len(missing)} missing (within allowance)")
    if tmp:
        rep.f(f"{what}: {tmp} leftover tmp/hidden files (unfinished writes)")
    rep.info.append(f"{what}: {len(have & set(ids))}/{len(ids)}")
    return have & set(ids)


def finite(a):
    return bool(np.isfinite(np.asarray(a, np.float32)).all())


def deep_pick(have, sample, shard_mode):
    have = sorted(have)
    if shard_mode or len(have) <= sample:
        return have
    return random.Random(0).sample(have, sample)


def s0(rep, root, ids, white, a):
    import blosc2
    h = compare(rep, "vol5", check_dir(rep, f"{root}/vol5", ids, ".npz", "vol5"), white, ids, a.allow_missing)
    for cid in deep_pick(h, a.sample, bool(a.shard)):
        z = np.load(f"{root}/vol5/{cid}.npz")
        aff = z["affine"]
        zz = float(np.linalg.norm(aff[:3, 2]))
        if abs(zz - 5.0) > 1e-3:
            rep.f(f"vol5 {cid}: z spacing {zz}")
        sim = json.loads(str(z["sim"]))
        if float(sim.get("T_mm", 0)) != 5.0:
            rep.f(f"vol5 {cid}: sim.T_mm {sim.get('T_mm')}")
        if a.deep:
            hu = blosc2.unpack_array2(z["hu"].tobytes())
            if tuple(hu.shape) != tuple(z["shape"]) or hu.dtype != np.int16 or not finite(hu):
                rep.f(f"vol5 {cid}: hu shape/dtype/finite")
            if hu.min() < -1100 and (hu < -1100).mean() > 0.5:
                rep.w(f"vol5 {cid}: unusual HU range {hu.min()}..{hu.max()}")


def s1a(rep, root, ids, white, a):
    import nibabel as nib
    ts = f"{root}/ts5"
    hs = {}
    for sub, suf in (("masks", ".nii.gz"), ("prep", ".npz"), ("patches", ".json")):
        hs[sub] = compare(rep, f"ts5/{sub}", check_dir(rep, f"{ts}/{sub}", ids, suf, sub), white, ids, a.allow_missing)
    both = hs["masks"] & hs["prep"] & hs["patches"]
    for cid in deep_pick(both, a.sample, bool(a.shard)):
        m = nib.load(f"{ts}/masks/{cid}.nii.gz")
        hu = np.load(f"{ts}/prep/{cid}.npz")["hu"]
        if tuple(m.shape) != tuple(hu.shape[::-1]):
            rep.f(f"ts5 {cid}: mask shape {m.shape} != prep {hu.shape[::-1]} (crop scripts would skip it)")
        info = json.loads(open(f"{ts}/patches/{cid}.json").read())
        if not np.allclose(info["spacing"], 3.0):
            rep.f(f"ts5 {cid}: patches spacing {info['spacing']}")
        if info.get("mask_regridded"):
            rep.f(f"ts5 {cid}: mask_regridded flag set")
    if not a.shard and both:   # present-rate report (D3: own QC only)
        rows, n = {}, 0
        for cid in sorted(both):
            n += 1
            for u, d in json.loads(open(f"{ts}/patches/{cid}.json").read())["units"].items():
                rows.setdefault(u, [0, 0])
                rows[u][0] += int(d["present"])
                rows[u][1] += int(d["voxels"])
        os.makedirs(f"{root}/logs", exist_ok=True)
        with open(f"{root}/logs/s1a_present_rate.csv", "w") as f:
            f.write("unit,present_rate,mean_voxels\n")
            for u, (p, v) in rows.items():
                f.write(f"{u},{p / n:.4f},{v / n:.1f}\n")
        rep.info.append(f"present-rate table -> logs/s1a_present_rate.csv ({n} cases)")


def s1b(rep, root, ids, white, a):
    for w in WIN5:
        h = compare(rep, f"owl5/emb/{w}", check_dir(rep, f"{root}/owl5/emb/{w}", ids, ".npz", w), white, ids, a.allow_missing)
        for cid in deep_pick(h, a.sample, bool(a.shard)):
            z = np.load(f"{root}/owl5/emb/{w}/{cid}.npz")
            if z["emb"].shape != (12, D) or z["emb"].dtype != np.float16 or z["organ_present"].shape != (12,) or not finite(z["emb"]):
                rep.f(f"emb {w} {cid}: shape/dtype/finite {z['emb'].shape} {z['emb'].dtype}")
            else:   # 3 per-stage L2-normalised blocks (64+128+256); tile averaging can only shrink them -> 0.2 < |v| <= sqrt(3)
                p = z["organ_present"]
                if p.any():
                    nrm = np.linalg.norm(z["emb"][p].astype(np.float32), axis=1)
                    if nrm.max() > np.sqrt(3) + 0.05 or nrm.min() < 0.2:
                        rep.f(f"emb {w} {cid}: norm {nrm.min():.3f}..{nrm.max():.3f} outside (0.2, sqrt(3)]")


def s1c(rep, root, ids, white, a):
    for sub, U in (("emb_bones", 17), ("emb_ribs", 18)):
        for w in WIN3:
            h = compare(rep, f"owl5/{sub}/{w}", check_dir(rep, f"{root}/owl5/{sub}/{w}", ids, ".npz", f"{sub}/{w}"), white, ids,
                        a.allow_missing)
            for cid in deep_pick(h, a.sample, bool(a.shard)):
                z = np.load(f"{root}/owl5/{sub}/{w}/{cid}.npz")
                if z["emb"].shape != (U, D) or z["emb_max"].shape != (U, D) or z["organ_present"].shape != (U,) \
                        or not finite(z["emb"]) or not finite(z["emb_max"]):
                    rep.f(f"{sub} {w} {cid}: shape/finite {z['emb'].shape} {z['emb_max'].shape}")
    # organ_present is a property of the mask, so it must be identical in the 3 windows
    for sub in ("emb_bones", "emb_ribs"):
        for cid in deep_pick(set(ids), min(a.sample, 20), bool(a.shard))[:20]:
            ps = [f"{root}/owl5/{sub}/{w}/{cid}.npz" for w in WIN3]
            if all(os.path.exists(p) for p in ps):
                pr = [np.load(p)["organ_present"] for p in ps]
                if not (np.array_equal(pr[0], pr[1]) and np.array_equal(pr[0], pr[2])):
                    rep.f(f"{sub} {cid}: organ_present differs between windows")


def s2a(rep, root, ids, white, a):
    for g, (K, R, W) in RU.items():
        base = f"{root}/units5/{g}"
        dirs = sorted(glob.glob(f"{base}/crops_s*")) if not a.shard else [f"{base}/crops_s{a.shard.split('/')[0]}"]
        dirs = [d for d in dirs if os.path.isdir(d) or a.shard]
        have_all, tmp_all = set(), 0
        for d in dirs:
            r = check_dir(rep, d, ids, ".npz", f"crops {g}")
            if isinstance(r, tuple):
                have_all |= r[0]
                tmp_all += r[1]
        h = compare(rep, f"units5/{g}/crops", (have_all, tmp_all), white, ids, a.allow_missing)
        for cid in deep_pick(h, a.sample, bool(a.shard)):
            fz = [f"{d}/{cid}.npz" for d in dirs if os.path.exists(f"{d}/{cid}.npz")][0]
            z = np.load(fz)
            pres = np.atleast_1d(z["present"])
            if g != "rlq" and pres.shape != (K,):
                rep.f(f"crop {g} {cid}: present {pres.shape} != ({K},)")
            if "method" in z.files and g == "gallstones" and any("gs6" in str(m) for m in np.atleast_1d(z["method"])):
                rep.f(f"crop {g} {cid}: method contains gs6 (GS6_SEG must not be set)")
        n_shape = 0
        for info in glob.glob(f"{base}/crops_s*_info.jsonl"):
            for l in open(info):
                try:
                    if json.loads(l).get("status") == "shape":
                        n_shape += 1
                except ValueError:
                    pass
        if n_shape:
            rep.f(f"crops {g}: {n_shape} cases skipped with status 'shape' (mask grid != prep grid)")


def s2b(rep, root, ids, white, a):
    for g, (K, R, W) in RU.items():
        h = compare(rep, f"units5/{g}/emb", check_dir(rep, f"{root}/units5/{g}/emb", ids, ".npz", f"emb {g}"), white, ids,
                    a.allow_missing)
        want = (K, R, W, 896) if g != "rlq" else None
        for cid in deep_pick(h, a.sample, bool(a.shard)):
            z = np.load(f"{root}/units5/{g}/emb/{cid}.npz")
            if "emb" not in z.files:   # all-absent unit (rlq_extract writes only present=False): legal
                if bool(np.any(z["present"])):
                    rep.f(f"emb {g} {cid}: present but no emb")
                continue
            e = z["emb"]
            ok = (e.shape == want) if want else (e.shape in ((R, W, 896), (1, R, W, 896)))
            if not ok or e.dtype != np.float16 or not finite(e):
                rep.f(f"emb {g} {cid}: shape {e.shape} dtype {e.dtype} finite {finite(e)} (want {want or (R, W, 896)})")


def s3(rep, root, ids, white, a):
    import pandas as pd
    parts = f"{root}/feat5/parts"
    for name, cols in S3_COLS.items():
        if a.shard:
            i, n = a.shard.split("/")
            files = [f"{parts}/{name}_s{i}.csv"]
        else:
            files = [f"{root}/feat5/{name}.csv"]
        if not os.path.exists(files[0]):
            rep.f(f"s3: missing {files[0]}")
            continue
        df = pd.read_csv(files[0])
        got = set(df["study_id"].astype(str))
        out = got - white
        if out:
            rep.f(f"s3 {name}: {len(out)} ids outside whitelist")
        if len(df) != df["study_id"].nunique():
            rep.f(f"s3 {name}: duplicate study_id rows")
        miss = set(ids) - got
        if len(miss) > a.allow_missing:
            rep.f(f"s3 {name}: {len(miss)} ids missing, e.g. {sorted(miss)[:3]}")
        for c in cols:
            if c not in df.columns:
                rep.f(f"s3 {name}: column {c} missing")
            else:
                rep.info.append(f"s3 {name}.{c}: NaN rate {df[c].isna().mean():.3f} median {df[c].median():.2f}")
        if "err" in df.columns and df["err"].notna().sum() > a.allow_missing:
            rep.f(f"s3 {name}: {int(df['err'].notna().sum())} rows with err")
    if not a.shard:
        mp = f"{root}/feat5/measure_trval.csv"
        if not os.path.exists(mp):
            rep.f("s3: measure_trval.csv missing (run merge_measure.py)")
        else:
            m = pd.read_csv(mp)
            if len(m) != len(ids):
                rep.f(f"s3 measure_trval: {len(m)} rows != {len(ids)}")
            if set(m["split"]) - {"train", "val"}:
                rep.f("s3 measure_trval: split column has values other than train/val")
            if "sp_ml" in m and not m["sp_ml"].dropna().between(5, 3000).all():
                rep.w("s3: sp_ml outside 5-3000 mL for some cases")


def s4(rep, root, ids, white, a):
    fd = f"{root}/feat5"
    mp = f"{fd}/token_meta.csv"
    if not os.path.exists(mp):
        rep.f("s4: token_meta.csv missing")
    else:
        n = sum(1 for _ in csv.DictReader(open(mp)))
        if n != T:
            rep.f(f"s4: token_meta has {n} rows != {T}")
    h = compare(rep, "feat5/main", check_dir(rep, f"{fd}/main", ids, ".npz", "main"), white, ids, a.allow_missing)
    nv = []
    for cid in deep_pick(h, a.sample, bool(a.shard)):
        z = np.load(f"{fd}/main/{cid}.npz")
        tok, mask = z["tok"], z["mask"]
        if tok.shape != (T, D) or tok.dtype != np.float16 or mask.shape != (T,) or mask.dtype != bool:
            rep.f(f"main {cid}: tok {tok.shape} {tok.dtype} mask {mask.shape} {mask.dtype}")
        elif not finite(tok):
            rep.f(f"main {cid}: NaN/Inf in tok")
        elif (np.abs(tok[~mask].astype(np.float32)).sum() != 0):
            rep.f(f"main {cid}: masked-out tokens are not zero")
        else:
            nv.append(int(mask.sum()))
    if nv:
        nv = np.array(nv)
        rep.info.append(f"n_valid median {np.median(nv):.0f} min {nv.min()} max {nv.max()}; <400 valid: {(nv < 400).sum()}")
    if not a.shard:
        mf = f"{fd}/manifest.csv"
        if not os.path.exists(mf):
            rep.f("s4: manifest.csv missing")
        else:
            rows = list(csv.DictReader(open(mf)))
            if {r["study_id"] for r in rows} - white or {r["split"] for r in rows} - {"train", "val"}:
                rep.f("s4: manifest has ids outside the whitelist or a non train/val split")
            if len(rows) != len(h):
                rep.f(f"s4: manifest rows {len(rows)} != main files {len(h)}")


STAGES = {"s0": s0, "s1a": s1a, "s1b": s1b, "s1c": s1c, "s2a": s2a, "s2b": s2b, "s3": s3, "s4": s4}


def main():
    global SHARD_IDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--root", default=os.environ.get("M5_ROOT", "/mnt/home/tony.tu/Tony/merlin_m4"))
    ap.add_argument("--ids", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--sample", type=int, default=50, help="global mode: number of files opened for the deep checks")
    ap.add_argument("--allow-missing", type=int, default=0, help="ids that may be missing (S0 failures: <= 0.2%% = 40)")
    ap.add_argument("--deep", action="store_true", help="s0: also decode hu (slow)")
    a = ap.parse_args()
    ids_all = read_ids(a.ids or f"{a.root}/lists/ids_trval.txt")
    white = set(ids_all)
    ids = ids_all
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        ids = ids_all[i::n]
        SHARD_IDS = set(ids)
    rep = Report()
    STAGES[a.stage](rep, a.root, ids, white, a)
    for m in rep.info:
        print("  ", m)
    for m in rep.warn:
        print("WARN", m)
    for m in rep.fail:
        print("FAIL", m)
    status = "PASS" if not rep.fail else "FAIL"
    print(f"VALIDATE {a.stage} {a.shard or 'global'} {status} (ids {len(ids)}, fail {len(rep.fail)}, warn {len(rep.warn)})")
    if not rep.fail:
        os.makedirs(f"{a.root}/logs", exist_ok=True)
        tag = f"_{a.shard.replace('/', 'of')}" if a.shard else ""
        json.dump({"stage": a.stage, "shard": a.shard, "n_ids": len(ids), "time": time.strftime("%F %T"), "info": rep.info},
                  open(f"{a.root}/logs/DONE_{a.stage}{tag}.json", "w"), indent=1)
    sys.exit(1 if rep.fail else 0)


if __name__ == "__main__":
    main()
