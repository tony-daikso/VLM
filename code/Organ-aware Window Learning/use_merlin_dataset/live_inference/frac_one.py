"""Single-case FRACTURE driver: production model a6x10w2_tv7 (S3n = S2 + FT, site max), inference only from the saved
files under OF/models/fracture_a6x10w2_tv7 (manifest.json scoring_order), same scripts as the CG10k run, one id.

Inputs : JOB/work/raw.nii.gz (base_in/<cid>.nii.gz link), JOB/work/base (TS297 masks/prep/emb/emb_bones; base.py)
Work   : JOB/work/frac/  (ids.txt, v15/, ribs15/, pe15/, sp15/, pv15/, sp3/, rib/, rs/, s2/, frp/, ft/, probe_scores/)
Output : JOB/work/scores/fracture_raw.json {raw_score (= `selected` = max site logit, the calib.json fracture scale),
         site_logits, members, imputed, timing}
Steps (each logged to work/timing.jsonl as frac:<step>):
  seg15      v15 (Dataset292, src_v15/vert15_full.py extract) + ribs15 (Dataset295, ribs_code rib15_full.py extract)
             + 3 mm single-rib units (ribs_code extract_bones.py --organ-map organ_map_ribs.yaml -> base/emb_ribs)
  cpu_crops  rib15_full boxes -> rib_prep -> rs_tile ; pe15_crop ; spine15_crop ; pv15_crop ; crop_prep (3 mm spine pack)
             ; no_crop.py frp (pelvic ring crops)                                  (CG cpu_chain.sh / a6_frp.sh)
  gpu_feats  pe_feat (bf16), rib_feat3 (--maxst 1 --bone --nsec 24), rs_feat, rs_feat2 (stages 0-2, base+bone),
             nu_extract (frp crops)                                                (CG gpu_queue.sh)
  s2         prep_s2 matrices for one row -> saved full-train models: J_add (10), L (5), LJ (5), expI x5 groups,
             U_frpp (U, U_org), U_frp (U_org); per-model scores, seed means exactly as assemble_s2.py
  probes     fullfit_rs / fullfit_rp2 --mode score for lev28, rs15, a6, pe, pe2, ftrib runs (scripts_4090/score_cg.sh)
  ft         FT_sp (frac_ft_full --mode score), FT_sp15 (frac15_ft --score) and P15FT (pv15_ft --score, s0+s1): sandbox
             with ONLY this id (patched/: score-only exit before the train-OOF assemble; no Merlin val recompute)
  integrate  integ/stacker.pkl: z-combinations with the saved train-OOF params, train-median imputation, 3 site LR,
             max  (= integrate.py saved_inputs/score)
usage: python frac_one.py JOB_DIR [--steps seg15,cpu_crops,gpu_feats,s2,probes,ft,integrate] [--device cuda]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_live import CGI, GPU_LOCK, MERLIN, OF, PY, TS297, Job, write_json  # noqa: E402

MOD = OF / "models/fracture_a6x10w2_tv7"
S2S = MOD / "s2/scripts"
CGB_HOME = Path.home() / "OWL/cg10k_best"
CGW = Path("/media/daikso/Tony/VLM/data/CT/CG/10000_data/owl_frac_v3")    # CG work dir (scripts only, read)
SRC = Path.home() / "OWL/mw_exp/src"
NU_SCRIPTS = OF / "region_units/scripts"
PATCHED = HERE / "patched"
STEPS = ["seg15", "cpu_crops", "gpu_feats", "s2", "probes", "ft", "integrate"]
LV = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
RIBU = ["rib_left_1_4"] + [f"rib_left_{i}" for i in range(5, 13)] + ["rib_right_1_4"] + [f"rib_right_{i}" for i in range(5, 13)]
WINS3 = ["baseline", "soft_tissue_L40_W400", "bone_L400_W1800"]
GROUPS = ["hn_b2", "lv1", "age_full", "hn_m3", "r18"]


class Ctx:
    def __init__(self, job: Job, device="cuda"):
        self.job, self.cid, self.device = job, job.cid, device
        self.F = job.sub("frac")
        self.ids = self.F / "ids.txt"
        self.ids.write_text(self.cid + "\n")
        self.raw_dir = job.work / "base_in"
        self.mask = job.base / "masks"
        self.env = dict(os.environ, OMP_NUM_THREADS="3", MKL_NUM_THREADS="3",
                        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", RAW15=str(self.raw_dir))

    def run(self, name, args, cwd=None, gpu=False, env=None):
        """subprocess in the radar env; GPU steps hold the owl_live flock (other owl_live jobs wait, others untouched)."""
        cmd = [str(PY), "-W", "ignore", *map(str, args)]
        if gpu:
            cmd = ["flock", str(GPU_LOCK)] + cmd
        t = time.time()
        with open(self.F / f"log_{name}.txt", "a") as lg:
            r = subprocess.run(cmd, cwd=str(cwd or self.F), stdout=lg, stderr=subprocess.STDOUT, env=env or self.env)
        dt = time.time() - t
        self.job.timing(f"frac:{name}", dt, rc=r.returncode)
        if r.returncode != 0:
            raise RuntimeError(f"{name} rc={r.returncode}: " + (self.F / f"log_{name}.txt").read_text()[-1200:])
        return dt


# ------------------------------------------------------------------------------------------------ steps
def seg15(c: Ctx):
    if not (c.F / "v15/emb15" / f"{c.cid}.npz").exists():
        c.run("v15", ["vert15_full.py", "extract", "--ids", c.ids, "--out", c.F / "v15", "--mask-dirs", c.mask,
                      "--ct-local", c.raw_dir, "--device", c.device, "--wid", 0, "--threads", 3], cwd=CGI / "src_v15", gpu=True)
    if not (c.F / "ribs15/emb15" / f"{c.cid}.npz").exists():
        c.run("ribs15", ["src/rib15_full.py", "extract", "--ids", c.ids, "--out", c.F / "ribs15", "--mask-dirs", c.mask,
                         "--ct-local", c.raw_dir, "--wid", 0, "--threads", 3], cwd=CGB_HOME / "ribs_code", gpu=True)
    if not all((c.job.base / "emb_ribs" / w / f"{c.cid}.npz").exists() for w in WINS3):
        cfg = c.F / "expG.yaml"
        txt = (CGB_HOME / "config_expG_main.yaml").read_text().splitlines()
        cfg.write_text("\n".join(f"output_dir: {c.job.base}" if l.startswith("output_dir:") else l for l in txt) + "\n")
        c.run("ribs3", ["extract_bones.py", "--config", cfg, "--organ-map", "organ_map_ribs.yaml", "--emb-subdir", "emb_ribs",
                        "--ids-file", c.ids], cwd=CGB_HOME / "ribs_code/src", gpu=True)


def cpu_crops(c: Ctx):
    F, M, I, K = c.F, MERLIN, c.ids, c.mask
    for d in ("pe15", "sp15", "pv15", "sp3", "rib", "rs", "frp/crops"):
        (F / d).mkdir(parents=True, exist_ok=True)
    jobs = []
    if not (F / "rib/rib_boxes.npz").exists():
        jobs.append(("rib_boxes", ["src/rib15_full.py", "boxes", "--ids", I, "--mask-dirs", K, "--out", F / "rib/rib_boxes.npz",
                                   "--jobs", 1], CGB_HOME / "ribs_code"))
    lane_a = [("rib_prep", [M / "rib_ft/scripts/rib_prep.py", I, F / "rib", "--ct-dir", c.raw_dir, "--seg", F / "ribs15/seg15",
                            "--boxes", F / "rib/rib_boxes.npz", "--jobs", 1], None),
              ("rs_tile", [M / "rib_straight/scripts/rs_tile.py", F / "rib/roi", F / "rs", "--ids", I, "--jobs", 1], None)]
    lane_b = [("pe15_crop", [M / "push90/pe15/scripts/pe15_crop.py", I, F / "pe15", 1, F / "v15/seg15", K], None),
              ("sp15_crop", [M / "frac15_raw/scripts/spine15_crop.py", I, F / "sp15", 1, F / "v15/seg15", K], None),
              ("pv15_crop", [M / "pelvis15/scripts/pv15_crop.py", I, F / "pv15", 1, K], None),
              ("sp3_crop", [CGW / "spine_ft_scripts/crop_prep.py", I, c.job.base / "prep", F / "sp3/pack_cg.npz", 1, K], None),
              ("frp_crop", [NU_SCRIPTS / "no_crop.py", "frp", I, F / "frp/crops", 1, f"{c.job.base / 'prep'}:{K}"], None)]
    from concurrent.futures import ThreadPoolExecutor
    def lane(steps):
        for n, a, cwd in steps:
            c.run(n, a, cwd=cwd)
    with ThreadPoolExecutor(2) as ex:                 # = cpu_chain.sh lanes A and B in parallel
        futs = [ex.submit(lane, jobs + lane_a), ex.submit(lane, lane_b)]
        for f in futs:
            f.result()


def gpu_feats(c: Ctx):
    F, M = c.F, MERLIN
    c.run("pe_feat", [M / "push90/pe15/scripts/pe_feat.py", "pe15/crops", "pe15/feats", "--ids", c.ids, "--src", SRC,
                      "--amp", "bf16", "--vram-gb", 6], gpu=True)
    c.run("rib_feat3", [M / "rib_ft/scripts/rib_feat3.py", "rib/roi", "rib/feats3", "--maxst", 1, "--bone", "--nsec", 24,
                        "--once", "--src", SRC], gpu=True)
    c.run("rs_feat", [CGW / "scripts/rs_feat.py", "rs/tiles", "rs/feats", "--ids", c.ids, "--src", SRC, "--vram-gb", 6], gpu=True)
    c.run("rs_feat2", [M / "push90/scripts/rs_feat2.py", "rs/tiles", "rs/feats_v2", "--ids", c.ids, "--stages", "0,1,2",
                       "--wins", "base,bone", "--src", SRC, "--vram-gb", 6], gpu=True)
    env = dict(c.env, MW_ROOT=str(OF.parent))
    c.run("frp_extract", [NU_SCRIPTS / "nu_extract.py", "--crops", F / "frp/crops", "--out", F / "frp/emb", "--ts-model-dir",
                          TS297, "--windows", "windows.yaml", "--vram-gb", 6, "--threads", 3], cwd=OF.parent, gpu=True, env=env)


def _rows(root, cid, U_expect=None):
    """= cg10k_best/cg_frac_rows.py for one id: E [1,U,3,2,448] (emb, emb_max), P [1,U]"""
    zs = [np.load(f"{root}/{w}/{cid}.npz") for w in WINS3]
    units = [str(u) for u in zs[0]["organ_names"]]
    U = len(units)
    E = np.zeros((1, U, 3, 2, 448), np.float16)
    for w, z in enumerate(zs):
        assert [str(u) for u in z["organ_names"]] == units
        E[0, :, w, 0], E[0, :, w, 1] = z["emb"], z["emb_max"]
    P = zs[0]["organ_present"][None].astype(bool)
    return E, P, units


def build_s2_matrices(c: Ctx):
    """prep_s2.cg() for one row -> F/s2/{l_matrix.npz, v15/v15_matrix.npz, bones/bone_matrix.npz, bones/rib_matrix.npz}"""
    D = c.F / "s2"
    (D / "v15").mkdir(parents=True, exist_ok=True)
    (D / "bones").mkdir(parents=True, exist_ok=True)
    ids = np.array([c.cid])
    Eb, Pb, bunits = _rows(c.job.base / "emb_bones", c.cid)
    Er, Pr, runits = _rows(c.job.base / "emb_ribs", c.cid)
    assert runits == RIBU, runits
    b17 = np.ascontiguousarray(Eb[:, :, :, 0])
    r3 = np.ascontiguousarray(Er[:, :, :, 0])
    v15 = np.zeros((1, 10, 3, 448), np.float16)
    Pv = np.zeros((1, 10), bool)
    pv = c.F / "v15/emb15" / f"{c.cid}.npz"
    if pv.exists():
        e = np.load(pv)
        assert list(e["levels"]) == LV and list(e["windows"]) == ["baseline", "soft_tissue", "bone"]
        v15[0], Pv[0] = e["emb"], e["present"]
    r15 = np.zeros((1, 18, 3, 448), np.float16)
    r15x = np.zeros_like(r15)
    nv = np.zeros((1, 18), np.int64)
    has = np.zeros(1, bool)
    pr = c.F / "ribs15/emb15" / f"{c.cid}.npz"
    if pr.exists():
        e = np.load(pr)
        assert list(e["units"]) == RIBU and list(e["windows"]) == ["baseline", "soft_tissue", "bone"]
        r15[0], r15x[0], nv[0], has[0] = e["emb"], e["emb_max"], e["nvox"], True
    S = np.array(["cg"])
    np.savez(D / "l_matrix.npz", ids=ids, split=S, b17=b17, Pb=Pb, b17_units=np.array(bunits), r3=r3, Pr3=Pr, v15=v15, Pv=Pv,
             r15=r15, r15x=r15x, nvox15=nv, has15=has)
    E = np.zeros((1, 27, 3, 1, 448), np.float16)
    E[:, :17, :, 0] = b17
    E[:, 17:, :, 0] = v15
    P = np.zeros((1, 27), bool)
    P[:, :17], P[:, 17:] = Pb, Pv
    np.savez(D / "v15/v15_matrix.npz", E=E, P=P, ids=ids, split=S, units=np.array(bunits + [f"v15_{l}" for l in LV]),
             has15=P[:, 17:].any(1))
    np.savez(D / "bones/bone_matrix.npz", E=b17[:, :, :, None], P=Pb, ids=ids, split=S, units=np.array(bunits))
    np.savez(D / "bones/rib_matrix.npz", E=r3[:, :, :, None], P=Pr, ids=ids, units=np.array(RIBU))
    return D, dict(v15_present=int(Pv.sum()), r15=bool(has[0]), ribs3_present=int(Pr.sum()), bones_present=int(Pb.sum()))


def s2(c: Ctx):
    import torch
    t = time.time()
    D, info = build_s2_matrices(c)
    sys.path.insert(0, str(S2S))
    import vert15_full as V
    import rib15_full as R
    import bone_expI_full as X
    dev = torch.device("cpu")                       # S2 members were scored on CPU/GPU; CPU is exact for these MLP heads
    nanmax = lambda a: np.nanmax(np.where(np.isnan(a), -np.inf, a), 1)  # noqa: E731
    out = {}
    r = V.score_matrix(sorted(glob.glob(str(MOD / "s2/J_add/models/add_s*.pt"))), D / "v15/v15_matrix.npz", dev)
    out["J_add"] = float(np.mean([q["logit"][0] for q in r]))
    for m, pat in (("L", "L_repl-rl03-lrc_s*.pt"), ("LJ", "Jadd_s*.pt")):
        r = R.score_matrix(sorted(glob.glob(str(MOD / f"s2/{m}/models/{pat}"))), D / "l_matrix.npz", dev, False, None)
        for k, n in enumerate(["v3", "p", "v15", "r"]):
            out[f"{m}_{n}"] = float(np.mean([q["site_logit"][0, k] for q in r]))
        if m == "L":
            out["L"] = float(np.mean([q["logit"][0] for q in r]))
            v = [nanmax(q["inst"])[0] for q in r]
            v = [x for x in v if np.isfinite(x)]
            out["L_rinst"] = float(np.mean(v)) if v else None
    for g in GROUPS:
        r = X.score_matrix(sorted(glob.glob(str(MOD / f"s2/expI_{g}/models/*.pt"))), D / "bones", dev)
        for k, n in enumerate("vrp"):
            out[f"I{g}_{n}"] = float(np.mean([q["site_logit"][0, k] for q in r]))
    c.job.timing("frac:s2_members", time.time() - t)
    out.update(u_scores(c))
    write_json(c.F / "s2_scores.json", dict(scores=out, inputs=info))
    return out


def u_scores(c: Ctx):
    """Exp O pelvic-ring heads: no_probe_full.py --score-only with the saved stats + seed models (U_frpp, U_frp)."""
    import pandas as pd
    import live_features
    U = live_features.units_row(c.job)
    d = c.F / "frp"
    if not (d / "emb" / f"{c.cid}.npz").exists():
        return {"U_pel": None, "U_org_pel": None, "U_org_out": None}
    np.savez(d / "main.npz", E=U["E"][None], P=U["P"][None], ids=np.array([c.cid]), units=np.array(U["units"]))
    pd.DataFrame({"study_id": [c.cid], "split": ["cg"], "y": [0.0]}).to_csv(d / "labels.csv", index=False)
    env = dict(c.env, NT="3", MW_SRC=str(MOD / "s2/U_frp/scripts"))
    res = {}
    for code, views, cols in (("frpp", "U,U_org", {"U": "U_pel", "U_org": "U_org_pel"}), ("frp", "U_org", {"U_org": "U_org_out"})):
        o = d / f"out_{code}"
        c.run(f"U_{code}", [MOD / "s2/U_frp/scripts/no_probe_full.py", code, d / "emb", d / "main.npz", d / "labels.csv", o,
                            "--variants", views, "--device", "cpu", "--score-only", MOD / f"s2/U_{code}/models"], env=env)
        s = pd.read_csv(o / "scores_all.csv").set_index("study_id")
        for v, col in cols.items():
            res[col] = float(s.loc[c.cid, v])
    return res


PROBE_FEATS = {"lev28": "rib/feats3", "ftrib": "rib/feats3", "rs15": "rs/feats", "a6": "rs/feats_v2", "pe": "pe15/feats",
               "pe2": "pe15/feats"}


def probes(c: Ctx):
    """all saved probe runs scored in ONE process (runpy of the unchanged engines; = score_cg.sh)."""
    code = f"""
import runpy, sys, os, glob
S = {str(MOD / 'scripts_4090')!r}; F = {str(c.F)!r}; MOD = {str(MOD)!r}
FD = {PROBE_FEATS!r}
sys.path.insert(0, S); os.makedirs(F + "/probe_scores", exist_ok=True)
for leaf, fd in FD.items():
    for r in sorted(glob.glob(MOD + "/probes/" + leaf + "/*/")):
        r = r.rstrip("/"); eng = "fullfit_rp2.py" if leaf == "ftrib" else "fullfit_rs.py"
        sys.argv = [eng, "x", F + "/" + fd, r, "--mode", "score", "--score-ids", F + "/ids.txt",
                    "--score-out", F + "/probe_scores/" + leaf + "__" + os.path.basename(r) + ".csv"]
        runpy.run_path(S + "/" + eng, run_name="__main__")
"""
    (c.F / "score_probes.py").write_text(code)
    c.run("probes", [c.F / "score_probes.py"])


def _patched(src: Path, name: str) -> Path:
    """copy of an FT script that exits right after the score-only fold loop (before the train-OOF assemble)."""
    PATCHED.mkdir(exist_ok=True)
    dst = PATCHED / name
    if not dst.exists():
        lines = src.read_text().splitlines()
        i = next(k for k, l in enumerate(lines) if l.startswith("# assemble"))
        lines.insert(i, "if a.score:  # owl_live patch: score-only run of ONE new id; the train-OOF assemble below needs the full label table\n    print('LIVE_SCORE_DONE', flush=True); sys.exit(0)")
        # the original resolves its sibling modules (encoder.py, ...) from its own directory
        lines.insert(0, f"import sys; sys.path.insert(0, {str(src.parent)!r})  # owl_live: original script dir")
        dst.write_text("\n".join(lines) + "\n")
    return dst


def _ft_sandbox(c: Ctx, name, models, crops_src):
    import pandas as pd
    S = c.F / "ft" / name
    (S / "out").mkdir(parents=True, exist_ok=True)
    (S / "crops").mkdir(exist_ok=True)
    for f in models:
        t = S / "out" / Path(f).name
        if not t.exists():
            t.symlink_to(f)
    for k in range(5):
        z = S / "out" / f"fold{k}.npz"
        if not z.exists():
            np.savez(z, b_ids=np.zeros(0, "U16"), pb=np.zeros(0), v_ids=np.zeros(0, "U16"), pv=np.zeros(0))
    src = crops_src / f"{c.cid}.npz"
    t = S / "crops" / f"{c.cid}.npz"
    if src.exists() and not t.exists():
        t.symlink_to(src)
    for st in ("status.tsv",):
        if (crops_src.parent / st).exists() and not (S / st).exists():
            (S / st).symlink_to(crops_src.parent / st)
    pd.DataFrame([dict(study_id=c.cid, split="val", y=0.0, t_vert=0.0, t_pel=0.0, t_rib=0.0, age=np.nan, fold=-1,
                       in_sitewise=False, tierA=False, prio=0)]).to_csv(S / "labels.csv", index=False)
    return S


def _fold_mean(S: Path, cid):
    v = []
    for k in range(5):
        z = np.load(S / "out" / f"fold{k}.npz")
        ids = list(z["v_ids"].astype(str))
        if cid in ids:
            v.append(float(z["pv"][ids.index(cid)]))
    return float(np.mean(v)) if len(v) == 5 else None


def ft(c: Ctx):
    import pandas as pd
    res = {}
    # FT_sp: full-train 3 mm spine FT, mean of 2 seeds
    S = c.F / "ft" / "sp3"
    S.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(str(MOD / "ft_sp/model_full_s*.pt"))):
        t = S / Path(f).name
        if not t.exists():
            t.symlink_to(f)
    c.run("FT_sp", [CGW / "scripts/frac_ft_full.py", "--mode", "score", "--branch", "spine", "--labels", "none", "--packs",
                    c.F / "sp3/pack_cg.npz", "--out", S, "--src", SRC, "--enc", 297, "--train-from", 2, "--pool", "lse",
                    "--vram-gb", 6, "--pred-bs", 2, "--threads", 3, "--score-out", S / "scores.csv"], gpu=True)
    s = pd.read_csv(S / "scores.csv").set_index("study_id")
    res["FT_sp"] = float(s.loc[c.cid, "ft"]) if c.cid in s.index and pd.notna(s.loc[c.cid, "ft"]) else None
    # FT_sp15: 5 saved fold models (spine15_ft s0_tf2lse), fold mean
    S = _ft_sandbox(c, "sp15", sorted(glob.glob(str(MOD / "ft_sp15/models/model_f*_s0.pt"))), c.F / "sp15/crops")
    c.run("FT_sp15", [_patched(MERLIN / "frac15_raw/scripts/frac15_ft.py", "frac15_ft_score1.py"), "--labels", S / "labels.csv",
                      "--crops", S / "crops", "--out", S / "out", "--src", SRC, "--score", "--folds", "0,1,2,3,4",
                      "--train-from", 2, "--pool", "lse", "--mask", "m", "--wins", "base,bone,soft", "--amp", "none", "--seeds", 1,
                      "--seed0", 0, "--vram-gb", 6, "--pred-bs", 2, "--threads", 3, "--workers", 0], gpu=True)
    res["FT_sp15"] = _fold_mean(S, c.cid)
    # P15FT: pelvis15 FT, seeds s0 and s1 (5 fold models each), mean of the two fold means; missing ROI -> None
    pv = []
    for sd in (0, 1):
        S = _ft_sandbox(c, f"pv15_s{sd}", sorted(glob.glob(str(MOD / f"p15ft/s{sd}/models/model_f*_s{sd}.pt"))), c.F / "pv15/roi")
        if not (S / "crops" / f"{c.cid}.npz").exists():
            pv.append(None)
            continue
        c.run(f"P15FT_s{sd}", [_patched(MERLIN / "pelvis15_ft/scripts/pv15_ft.py", "pv15_ft_score1.py"), "--labels", S / "labels.csv",
                               "--roi", S / "crops", "--out", S / "out", "--src", SRC, "--ts", TS297, "--score", "--folds", "0,1,2,3,4",
                               "--train-from", 2, "--seeds", 1, "--seed0", 0, "--pool-ids", MERLIN / "pelvis15_ft/pool_ids.txt",
                               "--side-csv", MERLIN / "pelvis15/pel_side.csv", "--cell", 2, "--minvox", 64, "--maxshape", "176,144,240",
                               "--fixed", "--shift", 6, "--amp", "bf16", "--target", "t_pel", "--wins", "base,bone", "--vram-gb", 6,
                               "--threads", 3, "--workers", 0], gpu=True)
        pv.append(_fold_mean(S, c.cid))
    res["P15FT"] = float(np.mean(pv)) if all(v is not None for v in pv) else None   # integrate: mean(skipna=False)
    write_json(c.F / "ft_scores.json", res)
    return res


def integrate(c: Ctx):
    """= integrate.py saved_inputs('cg') + score() for one row, from stacker.pkl (no refit)."""
    import pandas as pd
    st = pickle.load(open(MOD / "integ/stacker.pkl", "rb"))
    HEADS, FEATS, MED, ZP, SEL = st["heads"], st["feats"], st["medians"], st["zparams"], st["expI_groups"]
    s2s = json.loads((c.F / "s2_scores.json").read_text())["scores"]
    fts = json.loads((c.F / "ft_scores.json").read_text())
    ps = {}
    for f in glob.glob(str(c.F / "probe_scores/*.csv")):
        leaf, run = Path(f).stem.split("__")
        q = pd.read_csv(f).set_index("study_id")
        ps[f"{leaf}/{run}"] = q.loc[c.cid] if c.cid in q.index else None
    row = {k: s2s.get(k) for k in ["J_add", "L_v15", "L_v3", "LJ_v15", "LJ_v3", "L_r", "L_rinst", "LJ_r", "U_pel", "U_org_pel",
                                   "U_org_out", "L_p", "LJ_p"]}
    for nm, sx in (("I_v", "v"), ("I_r", "r"), ("I_p", "p")):
        row[nm] = float(np.mean([(s2s[f"I{g}_{sx}"] - ZP[f"{nm}:{g}"]["mu"]) / ZP[f"{nm}:{g}"]["sd"] for g in SEL]))

    def zcomb(name, runs, col):
        v = []
        for fr in runs:
            q = ps.get(fr)
            if q is None or pd.isna(q[col]):
                return None
            p = ZP[f"{name}:{fr}"]
            v.append((float(q[col]) - p["mu"]) / p["sd"])
        return float(np.mean(v))
    RV3 = [f"lev28/{r}" for r in ["v3_side_lev", "v3_sl_s10", "v3_sl_s20", "v3_sl_s30", "v3_sl_s40", "v3_s1l_s50"]]
    RS15 = [f"rs15/{r}" for r in ["t8_sl_s0", "t8_sl_s20", "t8_s1l_s30"]]
    A6 = ["a6/f_a6", "a6/f_a6_s5", "a6/f_w2"]
    parts = {"lev28": zcomb("lev28", RV3, "ft_side"), "rs15": zcomb("rs15", RS15, "ft_side"), "a6x10w2": zcomb("a6x10w2", A6, "ft_side")}
    if any(v is None for v in parts.values()):
        row["RVRS"] = None
    else:
        row["RVRS"] = float(np.mean([(v - ZP[f"zmix:{k}"]["mu"]) / ZP[f"zmix:{k}"]["sd"] for k, v in parts.items()]))
    row["PE"] = zcomb("PE", ["pe/pf_ctx"], "ft_head")
    row["PE2"] = zcomb("PE2", [f"pe2/pe_tv_s{s}" for s in (0, 5, 10, 15, 20, 25, 30)], "ft_head")
    row["FT_rib"] = zcomb("FT_rib", ["ftrib/final_f3_a", "ftrib/final_f3_b"], "ft")
    row.update({k: fts.get(k) for k in ("FT_sp", "FT_sp15", "P15FT")})
    imputed = []
    for k, v in list(row.items()):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            if k in MED:
                row[k] = MED[k]
                imputed.append(k)
            else:
                imputed.append(k + "(no train median: S2 NaN -> integrate.py uses tr median)")
                row[k] = np.nan
    F = pd.DataFrame([row])
    L = {}
    for s in ("vert", "rib", "pel"):
        X = F[FEATS[s]].values
        if np.isnan(X).any():
            raise RuntimeError(f"site {s}: NaN inputs {[f for f in FEATS[s] if np.isnan(F[f].iloc[0])]}")
        sc, lr = HEADS[s]
        L[s] = float(lr.decision_function(sc.transform(X))[0])
    raw = max(L.values())
    return dict(raw_score=raw, site_logits=L, members=row, imputed=imputed,
                score_kind="a6x10w2_tv7 `selected` = max(site_vert, site_rib, site_pel) logit (calib.json fracture scale)")


def run(job: Job, steps=STEPS, device="cuda"):
    c = Ctx(job, device)
    t0 = time.time()
    T = {}
    out = {}
    for st in steps:
        t = time.time()
        try:
            r = globals()[st](c)
        except Exception as e:  # noqa: BLE001
            T[st] = round(time.time() - t, 2)
            rec = dict(raw_score=None, reason=f"fracture_driver_failed at {st}: {str(e)[:400]}", timing=T)
            write_json(job.work / "scores" / "fracture_raw.json", rec)
            raise
        T[st] = round(time.time() - t, 2)
        if st == "integrate":
            out = r
    if "integrate" in steps:
        out["timing"] = T
        out["total"] = round(time.time() - t0, 2)
        write_json(job.work / "scores" / "fracture_raw.json", out)
        print(f"fracture {job.cid} raw {out['raw_score']:.4f} sites {out['site_logits']} imputed {out['imputed']} {T}", flush=True)
    job.timing("frac_total", time.time() - t0, **T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    run(Job(a.job_dir), [s for s in a.steps.split(",") if s], a.device)


if __name__ == "__main__":
    main()
