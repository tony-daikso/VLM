"""Biliary BD5 formal stack 'cat4+E3_late+E0+porta_emb+HU+tube+porta|gbm' (val .911): run the ORIGINAL bd_stack.py on the
original biliary_improve/work inputs (read-only; ONLY filter = formal config, as cg_biliary.py), patched to save the
full-train level-2 models with their prep medians and column lists (bd_stack.py only wrote CSVs).
Exports models/biliary_ductal_dilation/stack_bd5.joblib.  usage: refit_bdstack.py run | export"""
import os, sys, subprocess, joblib, numpy as np, pandas as pd
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/"; BI = BK + "mw_exp/outputs_final/biliary_improve/"
LIVE = "/media/daikso/Tony/owl_live/"; SB = LIVE + "refit_work/bdstack/"; MODELS = LIVE + "models/biliary_ductal_dilation/"
PY = os.path.expanduser("~/miniconda3/envs/radar/bin/python"); COL = "cat4+E3_late+E0+porta_emb+HU+tube+porta|gbm"


def run():
    os.makedirs(SB + "out", exist_ok=True)
    code = open(BI + "scripts/bd_stack.py").read()
    rep = [("sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))", f"sys.path.insert(0, {BI + 'scripts'!r})\n_BD = {{}}"),
           ("    m = model(kind).fit(Xtr, y)\n    return p, score(m, Xv)",
            "    m = model(kind).fit(Xtr, y)\n    _BD[kind + '|' + ','.join(cols)] = dict(model=m, med=med, cols=list(cols), kind=kind, Xcols=list(Xtr.columns))\n    return p, score(m, Xv)"),
           ("P_T.to_csv(os.path.join(O, \"stack_oof_train.csv\"), index=False)",
            "import joblib as _jl; _jl.dump(dict(models=_BD, configs=configs), os.path.join(O, 'refit_models.joblib'))\nP_T.to_csv(os.path.join(O, \"stack_oof_train.csv\"), index=False)")]
    for a, b in rep:
        assert code.count(a) == 1, a; code = code.replace(a, b)
    p = SB + "patched_bd_stack.py"; open(p, "w").write(code)
    r = subprocess.run(["nice", "-n", "10", PY, p, BI + "work", SB + "out"], stdout=open(SB + "run.log", "w"), stderr=subprocess.STDOUT,
                       env=dict(os.environ, ONLY="cat4+E3_late+E0+porta_emb+HU+tube+porta", OMP_NUM_THREADS="4"))
    print("bd_stack exit", r.returncode)
    n = pd.read_csv(SB + "out/stack_val.csv"); o = pd.read_csv(BI + "stack_bd5/stack_val.csv"); m = o[["study_id", COL]].merge(n[["study_id", COL]], on="study_id")
    print("val", len(m), "max|d|", np.abs(m[COL + "_x"] - m[COL + "_y"]).max())


def export():
    os.makedirs(MODELS, exist_ok=True)
    R = joblib.load(SB + "out/refit_models.joblib")
    cols = R["configs"]["cat4+E3_late+E0+porta_emb+HU+tube+porta"]
    M = R["models"]["gbm|" + ",".join(cols)]
    joblib.dump(dict(M, config=COL, prep_rule="bd_stack.prep: log1p(clip>=0) on cols ending _n/_vox/_maxcc/_ncc/_ml/_vol/_skel/_branch/_ends or containing maxcc; miss_any = any NaN; fillna(med)"),
                MODELS + "stack_bd5.joblib")
    print("saved", cols)


if __name__ == "__main__":
    {"run": run, "export": export}[sys.argv[1]]()
