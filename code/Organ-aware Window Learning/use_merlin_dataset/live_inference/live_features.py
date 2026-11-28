"""Per-case model inputs in the models/live_loader.py feature format (see /media/daikso/Tony/owl_live/models/MANIFEST.md):
  units : dict(E=[29,5,448] float16, P=[29] bool, units=[29 names])  = build_cg_matrix.py / probe.load_data layout
          (12 main units x 5 windows from work/base/emb; 17 bone units from work/base/emb_bones with the bone-window
          fallback baseline->baseline, liver/narrow_abd/soft->soft_tissue, bone->bone; mean pool 'emb')
  feat  : dict{column: float}  union of the disease's handcrafted feature scripts, each run on the single case
          (original scripts, CLI "ids.txt prep_dir mask_dir out.csv nproc") -> work/feat/<script>.csv
usage: python live_features.py JOB_DIR [--diseases hepatic_steatosis,...]   -> work/features/<disease>.json (+ units npz)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_live import AC, PY, Job, write_json  # noqa: E402

WK = ["baseline", "soft_tissue_L40_W400", "liver_L60_W150", "narrow_abd_L40_W250", "bone_L400_W1800"]
BKW = {"baseline": "baseline", "soft_tissue_L40_W400": "soft_tissue_L40_W400", "liver_L60_W150": "soft_tissue_L40_W400",
       "narrow_abd_L40_W250": "soft_tissue_L40_W400", "bone_L400_W1800": "bone_L400_W1800"}
MAIN = ["liver", "spleen", "pancreas", "kidney_left", "kidney_right", "gallbladder", "stomach", "adrenal", "aorta",
        "small_bowel", "colon", "lumbar_spine"]
BONE = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5", "ribs_left", "ribs_right", "sacrum", "hip_left",
        "hip_right", "femur_left", "femur_right"]

# handcrafted feature scripts per disease = CG10k run_feat.sh (same frozen analysis_code, bit-exact on Merlin cases).
# arg style: "pm" = ids prep masks out nproc ; "root" = ids <base root> out nproc ; "p" = ids prep out nproc ; + extra args
FS = {
    "hs_hu": (AC / "steatosis/hs_hu.py", "pm", []),
    "sp_geom": (AC / "splenomegaly/sp_geom.py", "pm", []),
    "ag_feat": (AC / "absent_gb/ag_feat.py", "pm", ["x", "0.336,0.700,0.661"]),
    "aaa_geom": (AC / "aaa/aaa_geom.py", "pm", []),
    "sbo_feat": (AC / "bowel_obstruction/sbo_feat.py", "pm", []),
    "hn_hu": (AC / "hydronephrosis/hn_hu.py", "root", []),
    "ath_hu": (AC / "atherosclerosis/ath_hu.py", "pm", []),
    "fa_air": (AC / "free_air/fa_air.py", "pm", []),
    "asc_hu": (AC / "ascites/asc_hu.py", "root", []),
    "ap_hu": (AC / "appendicitis/ap_hu.py", "p", []),
    "op_hu": (AC / "osteopenia/op_hu.py", "pm", []),
    "bd3_feat": (AC / "biliary/bd3_feat.py", "pm", []),
    "gs_hu": (AC / "gallstones/gs_hu.py", "p", []),
    "gs1_feat": (AC / "gallstones/gs1_feat.py", "p", []),
}
FEAT_SCRIPTS = {
    "hepatic_steatosis": ["hs_hu"],
    "splenomegaly": ["sp_geom"],
    "surgically_absent_gallbladder": ["ag_feat"],
    "abdominal_aortic_aneurysm": ["aaa_geom"],
    "bowel_obstruction": ["sbo_feat"],
    "hydronephrosis": ["hn_hu"],
    "atherosclerosis": ["ath_hu"],
    "free_air": ["fa_air"],
    "ascites": ["asc_hu"],
    "appendicitis": ["ap_hu"],
    "osteopenia": ["op_hu"],
    "biliary_ductal_dilation": ["bd3_feat"],      # = bd_hu features + tube + porta/HDL (CG run_bd3.sh)
    "gallstones": ["gs_hu", "ag_feat", "gs1_feat"],  # Exp N N_U frame (live_loader gallstones_N_U / lib/gs_feats.py)
}
# per-disease column renames of a feature script (Exp N: absent_gb ag_feat columns prefixed 'ag_', its gb_vox dropped,
# the gs_hu gb_vox is the one used)
FEAT_PREFIX = {("gallstones", "ag_feat"): ("ag_", ["gb_vox"])}


def units_row(job: Job):
    p = job.work / "features" / "units29.npz"
    if p.exists():
        z = np.load(p)
        return dict(E=z["E"], P=z["P"], units=[str(u) for u in z["units"]])
    cid, b = job.cid, job.base
    zs = [np.load(b / "emb" / k / f"{cid}.npz") for k in WK]
    assert list(zs[0]["organ_names"]) == MAIN
    e = np.stack([z["emb"] for z in zs], 1)
    pr = zs[0]["organ_present"]
    zb = {k: np.load(b / "emb_bones" / k / f"{cid}.npz") for k in set(BKW.values())}
    bn = list(next(iter(zb.values()))["organ_names"])
    bi = [bn.index(u) for u in BONE]
    eb = np.stack([zb[BKW[k]]["emb"][bi] for k in WK], 1)
    E = np.concatenate([e, eb.astype(e.dtype)], 0).astype(np.float16)
    P = np.concatenate([pr, next(iter(zb.values()))["organ_present"][bi]]).astype(bool)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, E=E, P=P, units=np.array(MAIN + BONE))
    return dict(E=E, P=P, units=MAIN + BONE)


def run_script(job: Job, name: str) -> dict:
    import pandas as pd
    script, style, extra = FS[name]
    out = job.sub("feat") / f"{script.stem}.csv"
    if not out.exists():
        ids = job.work / "feat" / "ids.txt"
        ids.write_text(job.cid + "\n")
        mid = {"pm": [job.base / "prep", job.base / "masks"], "root": [job.base], "p": [job.base / "prep"]}[style]
        t = time.time()
        r = subprocess.run([str(PY), "-W", "ignore", str(script), str(ids), *map(str, mid), str(out), "1", *extra],
                           capture_output=True, text=True, cwd=str(script.parent))
        job.timing(f"feat:{script.stem}", time.time() - t, rc=r.returncode)
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(f"{script.name} failed: {(r.stderr or r.stdout)[-800:]}")
    df = pd.read_csv(out)
    row = df[df.study_id.astype(str) == job.cid]
    if row.empty:
        return {}
    d = row.iloc[0].drop(labels=["study_id"]).to_dict()
    return {k: (None if (isinstance(v, float) and np.isnan(v)) else (float(v) if isinstance(v, (int, float, np.number)) else v))
            for k, v in d.items()}


# region-crop units (CG cg10k_best run_bcrop.sh crops + b_extract.sh / a6_gs extract args; Merlin region_units scripts)
BSRC = Path.home() / "OWL/cg10k_best/bsrc"
from common_live import MODELS, MW, OF, TS297, GPU_LOCK  # noqa: E402
RU = OF / "region_units/scripts"
CROPS = {   # code: (crop cmd builder, extract script, extra windows)
    "hn": ("ru", RU / "ru_crop.py", RU / "ru_extract.py", []),
    "asc": ("ru", RU / "ru_crop.py", RU / "ru_extract.py", []),
    "fa": ("ru", RU / "ru_crop.py", RU / "ru_extract.py", ["air:-700:1000"]),
    "ath": ("ru", RU / "nu_crop.py", RU / "nu_extract.py", ["calc:300:800"]),
    "gs": ("ru", RU / "nu_crop.py", RU / "nu_extract.py", ["stone:60:250", "calc:300:800"]),   # + GS6_SEG (a6_gs.sh)
}
GI = OF / "gallstones_improve/scripts"
AP = OF / "appendicitis_rlq_unit/scripts"
BI = OF / "biliary_improve/scripts"


def single_crop(job: Job, key: str) -> dict:
    """rlq (appendicitis RLQ, 4 regions) / porta (biliary BD5, 4 regions) / gs5 (gallstones GB crop, 3 regions; a6_gs.sh):
    crop -> extract (config_final.yaml)."""
    d = job.sub("crops", key)
    ids = d / "ids.txt"
    ids.write_text(job.cid + "\n")
    emb = d / "emb" / f"{job.cid}.npz"
    if not emb.exists():
        (d / "crops").mkdir(exist_ok=True)
        if key == "rlq":
            cmd = [AP / "rlq_crop.py", ids, d / "crops", 1, f"{job.base / 'prep'}:{job.base / 'masks'}"]
            ext = AP / "rlq_extract.py"
        elif key == "gs5":
            cmd = [GI / "gs5_crop.py", ids, d / "crops", job.base / "prep", job.base / "masks", 1]
            ext = GI / "gs5_extract.py"
        else:
            cmd = [BI / "bd5_crop.py", ids, job.base / "prep", job.base / "masks", d / "crops"]
            ext = BI / "bd5_extract.py"
        t = time.time()
        r = subprocess.run([str(PY), "-W", "ignore", *map(str, cmd)], capture_output=True, text=True)
        job.timing(f"crop:{key}", time.time() - t, rc=r.returncode)
        if not (d / "crops" / f"{job.cid}.npz").exists():
            return {"_missing": f"no {key} crop ({(r.stderr or r.stdout)[-200:]})"}
        cfg = d / "config_live.yaml"                    # config_final.yaml with A6000 paths -> this host / this job
        cfg.write_text("\n".join(f"ts_model_dir: {TS297}" if l.startswith("ts_model_dir:") else
                                 f"output_dir: {d / 'cfg_out'}" if l.startswith("output_dir:") else l
                                 for l in (OF.parent / "config_final.yaml").read_text().splitlines()) + "\n")
        t = time.time()
        r = subprocess.run(["flock", str(GPU_LOCK), str(PY), "-W", "ignore", str(ext), "--crops", str(d / "crops"), "--out",
                            str(d / "emb"), "--ids", str(ids), "--device", "cuda", "--config", str(cfg),
                            "--ts-model-dir", str(TS297)],
                           capture_output=True, text=True, cwd=str(OF.parent), env=dict(__import__("os").environ, OMP_NUM_THREADS="2"))
        job.timing(f"crop_extract:{key}", time.time() - t, rc=r.returncode)
        if not emb.exists():
            return {"_missing": f"{key} extract failed ({(r.stderr or r.stdout)[-200:]})"}
    z = np.load(emb)
    if "emb" not in z.files:                            # gs5: crop without a GB/fossa -> absent (present=False)
        nreg = {"gs5": 3}.get(key, 4)
        return dict(emb=np.zeros((nreg, 5, 896), np.float16), present=np.asarray(False), region_vox=np.zeros(nreg))
    return dict(emb=z["emb"], present=np.asarray(z["present"], bool), region_vox=z["region_vox"])


def v15_levels(job: Job) -> dict:
    """osteopenia v15: L1-L4 1.5 mm level embeddings (frac_one seg15/emb15, Dataset292), mean pool 'emb', 3 windows."""
    p = job.work / "frac/v15/emb15" / f"{job.cid}.npz"
    if not p.exists():
        import frac_one
        frac_one.seg15(frac_one.Ctx(job))
    z = np.load(p)
    lv = [str(x) for x in z["levels"]]
    idx = [lv.index(l) for l in ("L1", "L2", "L3", "L4")]
    return dict(E=np.asarray(z["emb"])[idx].astype(np.float16), P=np.asarray(z["present"], bool)[idx])


GSA = AC / "gallstones"
GS15 = Path("/media/daikso/Tony/VLM/data/CT/merlin/gs15_stage/scripts/gs15_crop.py")


def gs6(job: Job) -> Path | None:
    """GS6 (3 mm TS gallbladder < 100 vox): gs6_boxes -> gs6_rawcrop (1.5 mm crop of the original CT) -> gs6_seg
    (TS Dataset291 full-res organs: 1 = GB, 2 = liver). Returns the GS6 mask dir (empty when GS6 not needed)."""
    import pandas as pd
    d = job.sub("crops", "gs6")
    (d / "masks").mkdir(exist_ok=True)
    if (d / "DONE").exists():
        return d / "masks"
    ids = d / "ids.txt"
    ids.write_text(job.cid + "\n")
    t = time.time()
    subprocess.run([str(PY), "-W", "ignore", str(Path.home() / "OWL/cg10k_best/gs6_boxes.py"), str(ids), str(job.base / "prep"),
                    str(d / "boxes_all.csv")], capture_output=True, text=True, check=True)
    b = pd.read_csv(d / "boxes_all.csv")
    b = b[b.gb_vox3 < 100]
    b.to_csv(d / "boxes.csv", index=False)
    if len(b):
        (d / "raw15").mkdir(exist_ok=True)
        subprocess.run([str(PY), "-W", "ignore", str(Path.home() / "OWL/cg10k_best/gs6_rawcrop.py"), str(d / "boxes.csv"),
                        str(job.work / "base_in"), str(d / "raw15"), "1"], capture_output=True, text=True, check=True)
        (d / "raw15" / "DONE_SENDING").touch()
        subprocess.run(["flock", str(GPU_LOCK), str(PY), "-W", "ignore", str(GSA / "gs6_seg.py"), "--inbox", str(d / "raw15"),
                        "--out", str(d / "masks"), "--device", "cuda"], capture_output=True, text=True, check=True,
                       env=dict(__import__("os").environ, MW_SRC=str(Path.home() / "OWL/mw_exp/src")))
    (d / "DONE").write_text(f"gs6 cases {len(b)}\n")
    job.timing("gs6", time.time() - t, n=int(len(b)))
    return d / "masks"


def gs15_crop(job: Job) -> dict:
    """gallstones gs15_ft input: 96^3 x 1.5 mm gallbladder / GB-fossa crop from the ORIGINAL CT (gs15_crop.py: centre =
    3 mm GB, else GS6 GB, else liver-fossa point) -> JOB/work/crops/gs15/crops/<cid>.npz (hu, regions, GB mask, HU feats).
    The fine-tuned gs15 head (TS encoder stages 3-4) is applied by models/gallstones when its manifest lands."""
    d = job.sub("crops", "gs15")
    out = d / "crops" / f"{job.cid}.npz"
    if not out.exists():
        g6 = gs6(job)
        (d / "ids.txt").write_text(job.cid + "\n")
        (d / "maskmap.tsv").write_text(f"{job.cid}\t{job.base / 'masks' / (job.cid + '.nii.gz')}\n")
        t = time.time()
        r = subprocess.run([str(PY), "-W", "ignore", str(GS15), "--ids", str(d / "ids.txt"), "--maskmap", str(d / "maskmap.tsv"),
                            "--gs6", str(g6), "--root", str(d), "--wid", "0", "--ct-dir", str(job.work / "base_in"),
                            "--threads", "2", "--tag", "live"], capture_output=True, text=True)
        job.timing("crop:gs15", time.time() - t, rc=r.returncode)
        if not out.exists():
            return {"_missing": f"gs15 crop failed ({(r.stderr or r.stdout)[-200:]})"}
    return {"path": str(out)}


GS15X = OF / "gallstones15/scripts"                 # gs15_extract.py + gs15_windows.yaml (6 windows), as run_gs15.sh
GS15_SCORE = Path(__file__).resolve().parent / "gallstones_full" / "score_case.py"


def gs15_unit(job: Job) -> dict:
    """gallstones gs15_ft inputs: gs15 crop -> (a) gs15_extract.py frozen TS297 embedding emb [1,5,6,896] (h15 probe heads),
    (b) FT logit of the 2 final-seed fine-tuned encoders on the central 64^3 + GB r0 (score_case.py ft, GPU).
    Missing crop -> present False + ft NaN (= the training scripts' train-median fill in the L2 LR)."""
    c = gs15_crop(job)
    absent = dict(emb=np.zeros((1, 5, 6, 896), np.float16), present=np.zeros(1, bool), region_vox=np.zeros((1, 5)),
                  ft=np.asarray(np.nan), emb_ok=np.asarray(False))
    if "_missing" in c:
        return absent
    d = job.work / "crops" / "gs15"
    emb = d / "emb" / f"{job.cid}.npz"
    if not emb.exists():
        t = time.time()
        r = subprocess.run(["flock", str(GPU_LOCK), str(PY), "-W", "ignore", str(GS15X / "gs15_extract.py"), "--crops", str(d / "crops"),
                            "--out", str(d / "emb"), "--ts-model-dir", str(TS297), "--windows", str(GS15X / "gs15_windows.yaml"),
                            "--ids", str(d / "ids.txt"), "--device", "cuda", "--vram-gb", "6", "--threads", "2"],
                           capture_output=True, text=True, cwd=str(MW),
                           env=dict(__import__("os").environ, MW_ROOT=".", OMP_NUM_THREADS="2"))
        job.timing("crop_extract:gs15", time.time() - t, rc=r.returncode)
        if not emb.exists():
            raise RuntimeError(f"gs15 extract failed ({(r.stderr or r.stdout)[-300:]})")
    ftj = d / "ft.json"
    if not ftj.exists():
        t = time.time()
        r = subprocess.run(["flock", str(GPU_LOCK), str(PY), "-W", "ignore", str(GS15_SCORE), "ft", c["path"], str(ftj),
                            str(MODELS / "gallstones")], capture_output=True, text=True,
                           env=dict(__import__("os").environ, OMP_NUM_THREADS="2"))
        job.timing("ft:gs15", time.time() - t, rc=r.returncode)
        if not ftj.exists():
            raise RuntimeError(f"gs15 FT failed ({(r.stderr or r.stdout)[-300:]})")
    z = np.load(emb)
    if "emb" not in z.files:
        out = dict(absent)
    else:
        out = dict(emb=z["emb"], present=np.asarray(z["present"], bool), region_vox=z["region_vox"], emb_ok=np.asarray(True))
    f = json.loads(ftj.read_text()).get("ft")
    out["ft"] = np.asarray(np.nan if f is None else float(f))
    return out


DISEASE_EXTRA = {"appendicitis": ("rlq", single_crop), "biliary_ductal_dilation": ("porta", single_crop),
                 "osteopenia": ("v15", None)}
# gallstones (gs15_ft L2 = Exp N N_U + gs15 heads): crop 'gs' (nu_crop + GS6), gs5 (single_crop), gs15 (gs15_unit)
DISEASE_CROPS = {"hydronephrosis": ["hn"], "atherosclerosis": ["ath"], "ascites": ["asc"], "free_air": ["fa"],
                 "gallstones": ["gs"]}


def crop_emb(job: Job, code: str) -> dict:
    """one region-crop unit for this case -> dict(emb [K,R,W,896] f16, present [K], region_vox [K,R]) (or absent)."""
    kind, crop_py, ext_py, extra = CROPS[code]
    d = job.sub("crops", code)
    ids = d / "ids.txt"
    ids.write_text(job.cid + "\n")
    emb = d / "emb" / f"{job.cid}.npz"
    if not emb.exists():
        (d / "crops").mkdir(exist_ok=True)
        t = time.time()
        env = dict(__import__("os").environ, OMP_NUM_THREADS="2")
        if code == "gs":                                   # Exp N / a6_gs.sh: GS6 GB replaces the 3 mm GB when it exists
            env["GS6_SEG"] = str(gs6(job))
        r = subprocess.run([str(PY), "-W", "ignore", str(crop_py), code, str(ids), str(d / "crops"), "1",
                            f"{job.base / 'prep'}:{job.base / 'masks'}"], capture_output=True, text=True, env=env)
        job.timing(f"crop:{code}", time.time() - t, rc=r.returncode)
        if not (d / "crops" / f"{job.cid}.npz").exists():
            return {"_missing": f"no {code} crop ({(r.stderr or r.stdout)[-200:]})"}
        if code == "ath":                                  # wall HU (A+ prompt) = nu_hufeat on the same crops
            subprocess.run([str(PY), "-W", "ignore", str(RU / "nu_hufeat.py"), str(d / "crops"), str(d / "ath_hufeat.csv")],
                           capture_output=True, text=True)
        t = time.time()
        r = subprocess.run(["flock", str(GPU_LOCK), str(PY), "-W", "ignore", str(ext_py), "--crops", str(d / "crops"),
                            "--out", str(d / "emb"), "--ts-model-dir", str(TS297), "--windows", "windows.yaml",
                            "--vram-gb", "6", "--threads", "2"] + (["--extra", *extra] if extra else []),
                           capture_output=True, text=True, cwd=str(OF.parent),
                           env=dict(__import__("os").environ, MW_ROOT=str(OF.parent), OMP_NUM_THREADS="2"))
        job.timing(f"crop_extract:{code}", time.time() - t, rc=r.returncode)
        if not emb.exists():
            return {"_missing": f"{code} extract failed ({(r.stderr or r.stdout)[-200:]})"}
    z = np.load(emb)
    return dict(emb=z["emb"], present=z["present"], region_vox=z["region_vox"])


def features_for(job: Job, disease: str) -> dict:
    """-> live_loader features dict (in memory; arrays) and writes work/features/<disease>.json (json-safe summary)."""
    feat = {}
    for s in FEAT_SCRIPTS.get(disease, []):
        r = run_script(job, s)
        if (disease, s) in FEAT_PREFIX:
            pre, drop = FEAT_PREFIX[(disease, s)]
            r = {pre + k: v for k, v in r.items() if k not in drop}
        feat.update(r)
    F = {"units": units_row(job), "feat": {k: (np.nan if v is None else v) for k, v in feat.items()}}
    for code in DISEASE_CROPS.get(disease, []):
        c = crop_emb(job, code)
        if "_missing" in c:
            raise RuntimeError(c["_missing"])
        F.setdefault("crop", {})[code] = c
        hf = job.work / "crops" / code / "ath_hufeat.csv"
        if code == "ath" and hf.exists():               # nu_hufeat 12 wall-HU columns (stack input + A+ wall HU)
            import pandas as pd
            r = pd.read_csv(hf)
            r = r[r.study_id.astype(str) == job.cid]
            if len(r):
                F["feat"].update({k: float(v) for k, v in r.iloc[0].drop(labels=["study_id"]).items()})
    if disease in DISEASE_EXTRA:
        key, fn = DISEASE_EXTRA[disease]
        c = v15_levels(job) if key == "v15" else fn(job, "rlq" if key == "rlq" else "porta")
        if "_missing" in c:
            raise RuntimeError(c["_missing"])
        F[key] = c
    if disease == "gallstones":
        c = single_crop(job, "gs5")
        if "_missing" in c:
            raise RuntimeError(c["_missing"])
        F["gs5"] = c
        F["gs15"] = gs15_unit(job)
    write_json(job.work / "features" / f"{disease}.json",
               dict(disease=disease, units="work/features/units29.npz", feat=feat,
                    scripts=[str(FS[s][0]) for s in FEAT_SCRIPTS.get(disease, [])]))
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--diseases", default=",".join(FEAT_SCRIPTS))
    a = ap.parse_args()
    job = Job(a.job_dir)
    for d in a.diseases.split(","):
        t = time.time()
        features_for(job, d)
        print(d, f"{time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
