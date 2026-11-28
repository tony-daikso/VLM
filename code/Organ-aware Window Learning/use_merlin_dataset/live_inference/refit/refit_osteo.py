"""Osteopenia formal best '5win+v15' (val .890): run the ORIGINAL osteopenia_v15/scripts/ov_run.py on a sandbox data dir
built from the original Merlin train/val inputs (as cg10k_best/cg_osteo_v15.py, without CG rows), patched to
  * skip the MIL variants (OOF .898-.902 < v15_LR_levelcat .9046 = the selected best_v15, selection.json) and every stack
    except '5win+v15' (each stack is selected/fit independently; the 5win+v15 frame does not use the others),
  * capture the stdz statistics (refit_hook.stat) and save the full-train LR of every cv_lr variant + the 5win+v15 stack.
Then export models/osteopenia/{v15_lr_levelcat.joblib, stack_5win_v15.joblib, v15_std.pt}.
usage: refit_osteo.py run | export"""
import os, sys, re, json, subprocess, shutil, joblib, numpy as np, pandas as pd, torch
sys.path.insert(0, "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/mw_exp/outputs_final/integrated_best/scripts")  # ib_core (Prep) for unpickling
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/"; OF = BK + "mw_exp/outputs_final/"
LIVE = "/media/daikso/Tony/owl_live/"; HOOK = LIVE + "code/refit"; SB = LIVE + os.environ.get("OSTEO_SB", "refit_work/osteo/"); D = SB + "data/"; O = SB + "out/"   # OSTEO_SB=refit_work/osteo_arm/ = Spark (aarch64) fit
MODELS = LIVE + "models/osteopenia/"; PY = os.path.expanduser("~/miniconda3/envs/radar/bin/python")


def prep():
    os.makedirs(D, exist_ok=True); A = OF + "analysis_osteopenia/"
    src = {"ov_emb15_L1L4_trval.npz": BK + "cg10k_best/osteo_v15/data/merlin_ov.npz",      # ov_build.py output, Merlin train/val only
           "labels_trval.csv": A + "labels_trval.csv", "oof_train.csv": A + "oof_train.csv", "bundle_trval.csv": A + "bundle_trval.csv",
           "scores_val_descriptive.csv": A + "scores_val_descriptive.csv", "osteopenia_oof.csv": OF + "integrated_best/scores/osteopenia_oof.csv",
           "osteopenia_val.csv": OF + "integrated_best/scores/osteopenia_val.csv", "ib_core.py": OF + "integrated_best/scripts/ib_core.py",
           "geom15_levels.csv": BK + "mw_exp/outputs_vert15/final_eval/geom15/geom15_levels.csv"}
    for k, v in src.items():
        if not os.path.lexists(D + k): os.symlink(v, D + k)


def patch(code):
    code = f"import sys as _rs; _rs.path.insert(0, {HOOK!r})\n_RF = {{}}\n" + code
    rep = [
        ('    return oof, m.decision_function(XV), dict(C=C, oof=a)', '    _RF["lr_" + tag] = m\n    return oof, m.decision_function(XV), dict(C=C, oof=a)'),
        ('for mode in ["mean", "max", "attn"]:', 'for mode in []:  # refit: MIL variants skipped (not the selected best_v15)'),
        ('    rr = AT[PT]; mu, sd = rr.mean(0), rr.std(0) + 1e-6', '    rr = AT[PT]; mu, sd = rr.mean(0), rr.std(0) + 1e-6; __import__("refit_hook").stat(mu, sd)'),
        ('res = {}\nfor name, (fs, cands) in stacks.items():', 'stacks = {k: v for k, v in stacks.items() if k == "5win+v15"}  # refit: formal stack only\nres = {}\nfor name, (fs, cands) in stacks.items():'),
        ('log("ALL_DONE")', 'import joblib as _jl; _jl.dump(dict(lr=_RF, stack={k: dict(model=r["model"], prep=r["prep"], cols=r["cols"], cand=r["cand"], featset=r["featset"]) for k, r in res.items()}, best_v15=best_v15), OUT + "refit_models.joblib")\nlog("ALL_DONE")'),
    ]
    for a, b in rep:
        assert code.count(a) == 1, a; code = code.replace(a, b)
    return code


def run():
    prep(); os.makedirs(O, exist_ok=True)
    p = SB + "patched_ov_run.py"; open(p, "w").write(patch(open(OF + "osteopenia_v15/scripts/ov_run.py").read()))
    r = subprocess.run(["nice", "-n", "10", PY, p, D, O], stdout=open(SB + "run.log", "w"), stderr=subprocess.STDOUT,
                       env=dict(os.environ, OMP_NUM_THREADS="4", REFIT_CAP=SB + "cap.pt"))
    print("ov_run exit", r.returncode)
    for f, c in (("v15_val.csv", "v15_LR_levelcat"), ("stack_val.csv", "5win+v15")):
        n = pd.read_csv(O + f); o = pd.read_csv(OF + "osteopenia_v15/" + f); m = o.merge(n, on="study_id")
        print(f, c, len(m), "max|d|", np.nanmax(np.abs(m[c + "_x"] - m[c + "_y"])))


def export():
    os.makedirs(MODELS, exist_ok=True)
    R = joblib.load(O + "refit_models.joblib"); C = torch.load(SB + "cap.pt", weights_only=False)
    assert R["best_v15"] == "v15_LR_levelcat"
    lr = R["lr"]["lr_LR per-level concat"]
    joblib.dump(dict(model=lr, std_mu=C["stats"][0]["mu"].numpy(), std_sd=C["stats"][0]["sd"].numpy(), levels=["L1", "L2", "L3", "L4"],
                     windows=["baseline", "soft_tissue", "bone"], note="X = ((E[4,1344]-mu)/sd)*P[:,None] -> reshape 4*1344 -> decision_function; mu/sd from stdz(ET) (first stat)"),
                MODELS + "v15_lr_levelcat.joblib")
    st = R["stack"]["5win+v15"]; joblib.dump(st, MODELS + "stack_5win_v15.joblib")
    print("saved", lr, st["cand"], st["cols"])


if __name__ == "__main__":
    {"run": run, "export": export}[sys.argv[1]]()
