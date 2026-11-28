"""Crop-unit probe heads with their ORIGINAL scripts (Merlin train only, val predicted), weights + standardisation
captured by refit_hook and exported to models/<disease>/heads/:
  rlq  : appendicitis_rlq_unit/scripts/rlq_probe.py  y_ap x {E3_late, E3cs, U_rlq_cs}  (OOF skipped: refit uses rng(0))
  g3b  : gallstones_improve/scripts/gs3b_oof.py      view g3b_livfb only (per-view rng)  -> gallstones/N_U
  gbx  : gallstones_improve/scripts/gs5_probe.py     gbx_r0, gbx_r1, gbx_cat             -> gallstones/N_U
  bd5  : biliary_improve/scripts/bd5_probe.py        P5_porta, P5_cat4_porta (full OOF: refit rng follows folds)
Templates: cg10k_best/cg_brlq.py, cg_gs.py, cg_biliary.py.  usage: refit_crop.py run|check|export <job>"""
import os, sys, re, subprocess, numpy as np, pandas as pd, torch

BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/"; MW = BK + "mw_exp/"; OF = MW + "outputs_final/"
G = OF + "gallstones_improve/"; BI = OF + "biliary_improve/"; U = OF + "appendicitis_rlq_unit/"
LIVE = "/media/daikso/Tony/owl_live/"; HOOK = LIVE + "code/refit"; SB = LIVE + "refit_work/crop/"; MODELS = LIVE + "models/"
PY = os.path.expanduser("~/miniconda3/envs/radar/bin/python"); A6 = "/home/advantech/Desktop/Tony/VLM/OWL/"
MAT = OF + "results/emb_matrix_baseline+soft_tissue_L40_W400+liver_L60_W150+narrow_abd_L40_W250+bone_L400_W1800+bones_emb_notest.npz"

JOBS = {   # script, argv(out dir d), stored val csv, val csv written by the run, heads, disease dir, val var, skip OOF
    "rlq": (U + "scripts/rlq_probe.py", lambda d: [U + "emb_rlq", d + "out", "--device", "cuda", "--targets", "y_ap", "--variants", "E3_late,E3cs,U_rlq_cs"],
            U + "out/val_scores.csv", "out/val_scores.csv", ["y_ap__E3_late", "y_ap__E3cs", "y_ap__U_rlq_cs"], "appendicitis", "vai", "for k in range(5):"),
    "g3b": (G + "scripts/gs3b_oof.py", lambda d: [d + "out"], G + "gs3b/gs3b_val.csv", "out/gs3b_val.csv", ["g3b_livfb"], "gallstones/N_U", "vai", None),
    "gbx": (G + "scripts/gs5_probe.py", lambda d: [G + "gs5/emb", d + "out"], G + "gs5/gbx_val.csv", "out/gbx_val.csv", ["gbx_r0", "gbx_r1", "gbx_cat"], "gallstones/N_U", "vai", None),
    "bd5": (BI + "scripts/bd5_probe.py", lambda d: [MAT, BI + "emb_porta", OF + "analysis_biliary/labels_trval.csv", OF + "analysis_biliary/oof_train.csv", d + "out"],
            BI + "out/bd5_val.csv", "out/bd5_val.csv", ["P5_porta", "P5_cat4_porta"], "biliary_ductal_dilation", "vai", None),
}


def patch(code, job):
    code = code.replace(A6, BK)                                       # read-only inputs; every output goes to argv OUT
    if job == "bd5":
        code = code.replace("sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))", f"sys.path.insert(0, {BI + 'scripts'!r})")
    if job == "g3b":
        code = re.sub(r'(VIEWS = \{"g3b_base".*?\n.*?\n.*?\n.*?"g3b_gbliv_max".*?\}\n)', r'\1VIEWS = {"g3b_livfb": VIEWS["g3b_livfb"]}  # refit: only the stacked view (per-view rng)\n', code, flags=re.S)
        assert 'VIEWS = {"g3b_livfb": VIEWS["g3b_livfb"]}' in code
    skip = JOBS[job][7]
    if skip:
        assert code.count(skip) == 1; code = code.replace(skip, "for k in []:  # refit: OOF skipped (full-train refit uses its own rng(0))")
    code = f"import sys as _rs; _rs.path.insert(0, {HOOK!r})\n" + code
    assert code.count("from probe import Probe, auroc") == 1
    code = code.replace("from probe import Probe, auroc", "from probe import Probe, auroc; Probe = __import__('refit_hook').wrap(Probe)")
    code, n1 = re.subn(r"(\w+)\.load_state_dict\(bst\)", r"\1.load_state_dict(bst); __import__('refit_hook').cap(\1, locals(), globals())", code)
    code, n2 = re.subn(r"(mu, sd = [^;\n]*)", r"\1; __import__('refit_hook').stat(mu, sd, locals())", code)
    assert n1 == 1 and n2 == 1, (n1, n2)
    return code


def run(job):
    sc, argv, ref, outf, heads, dis, vv, skip = JOBS[job]
    d = SB + job + "/"; os.makedirs(d + "out", exist_ok=True)
    p = d + "patched_" + os.path.basename(sc); open(p, "w").write(patch(open(sc).read(), job))
    env = dict(os.environ, NT="4", OMP_NUM_THREADS="4", REFIT_CAP=d + "cap.pt", REFIT_VALVAR=vv, MW_SRC=MW + "src")
    r = subprocess.run(["nice", "-n", "10", PY, p] + argv(d), stdout=open(d + "probe.log", "w"), stderr=subprocess.STDOUT, env=env, cwd=MW)
    print(job, "exit", r.returncode, flush=True); check(job)


def check(job):
    sc, argv, ref, outf, heads, dis, vv, skip = JOBS[job]
    o = pd.read_csv(ref); v = pd.read_csv(SB + job + "/" + outf); m = o.merge(v, on="study_id", suffixes=("_old", "_new"))
    for h in heads:
        print(f"  {job} {h}: n {len(m)}/{len(o)} max|d| {np.nanmax(np.abs(m[h+'_old']-m[h+'_new'])):.3e}", flush=True)


def export(job):
    sc, argv, ref, outf, heads, dis, vv, skip = JOBS[job]
    C = torch.load(SB + job + "/cap.pt", weights_only=False); out = MODELS + dis + "/heads/"; os.makedirs(out, exist_ok=True)
    for h in heads:
        key = h.split("__")[1] if job == "rlq" else h
        fits = [f for f in C["fits"] if f["full"] and (f["glb_small"].get("vname") if job == "rlq" else f["name"]) == key]
        seeds = [f["loc"]["seed"] for f in fits]
        assert len(fits) == 2 and sorted(seeds) == [42, 43], (job, h, len(fits), seeds)
        torch.save(dict(job=job, head=h, script=sc, ctor=fits[0]["ctor"], seeds=seeds, states=[f["state"] for f in fits], stats=C["stats"],
                        note="Probe(*ctor[1], **ctor[2]); stats tagged in call order (u = unit/region index); view per script, see live_loader"),
                   out + f"{job}__{h}.pt")
        print("saved", out + f"{job}__{h}.pt", flush=True)


if __name__ == "__main__":
    {"run": run, "check": check, "export": export}[sys.argv[1]](sys.argv[2])
