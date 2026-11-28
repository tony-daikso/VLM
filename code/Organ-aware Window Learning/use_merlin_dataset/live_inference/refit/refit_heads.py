"""Tier-A OWL unit-matrix probe heads: refit with the ORIGINAL analysis OOF scripts (same seeds/folds/inner-ES/hparams,
Merlin train only, val only predicted) inside a sandbox, capture the full-train refit weights + standardisation stats via
refit_hook (cap after `load_state_dict(bst)`), then export them to models/<disease>/heads/<head>.pt.
Template: cg10k_best/cg_heads.py (same patches, no CG rows). Test is never loaded (notest matrix, labels_trval only).
usage (CT-rate, env radar):
  refit_heads.py prep
  refit_heads.py run <job> [...]      # sandbox run, writes <job>.cap.pt + logs
  refit_heads.py check [job ...]      # script val output vs stored val (max|d|)
  refit_heads.py export [job ...]     # write models/<disease>/heads/*.pt from the capture files"""
import os, sys, re, json, subprocess, numpy as np, pandas as pd, torch

BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/"
OF = BK + "mw_exp/outputs_final/"; SRC = BK + "mw_exp/src"; AC = OF + "integrated_best/scripts/analysis_code/"
LIVE = "/media/daikso/Tony/owl_live/"; HOOK = LIVE + "code/refit"
SB = LIVE + "refit_work/heads/"; R = SB + "R/"; CAPD = SB + "cap/"
MODELS = LIVE + "models/"
MAT = "results/emb_matrix_baseline+soft_tissue_L40_W400+liver_L60_W150+narrow_abd_L40_W250+bone_L400_W1800+bones_emb_notest.npz"
PY = os.path.expanduser("~/miniconda3/envs/radar/bin/python")
A6 = "/home/advantech/Desktop/Tony/VLM/OWL/"
ANA = ["steatosis", "splenomegaly", "hydronephrosis", "ascites", "bowel_obstruction", "osteopenia", "aaa", "absent_gb",
       "atherosclerosis", "free_air", "biliary", "gallstones"]


def mirror(src, dst):
    """csv/txt/json copied (scripts write there), npz symlinked (read-only inputs); A6000 symlinks re-pointed to BK."""
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        s = os.path.join(src, f); t = os.path.join(dst, f)
        if f in ("scripts", "error_gallery", "subgroups", "__pycache__") or os.path.lexists(t):
            continue
        if os.path.islink(s):
            tgt = os.readlink(s)
            if tgt.startswith(A6): tgt = BK + tgt[len(A6):]
            s = tgt
        if os.path.isdir(s):
            mirror(s, t)
        elif s.endswith(".npz") or os.path.getsize(s) > 200e6:
            os.symlink(s, t)
        else:
            subprocess.run(["cp", s, t], check=True)


def prep():
    os.makedirs(R + "results", exist_ok=True); os.makedirs(CAPD, exist_ok=True)
    if not os.path.lexists(R + MAT): os.symlink(OF + MAT, R + MAT)
    for a in ANA:
        mirror(OF + f"analysis_{a}", R + f"analysis_{a}")
    d = R + "analysis_steatosis/data/"; os.makedirs(d, exist_ok=True)          # hs_oof reads D/data/
    for f in ("liver_emb_trval.npz", "spleen_emb_trval.npz", "std_stats_main12.npz", "labels_trval.csv"):
        if not os.path.lexists(d + f): os.symlink(R + "analysis_steatosis/" + f, d + f)
    z = np.load(OF + MAT, mmap_mode="r"); units = [str(u) for u in z["units"]]; ids = z["ids"]
    for a, fn, un, dt in (("ascites", "emb12_trval.npz", units[:12], np.float16),
                          ("bowel_obstruction", "emb_sb_co_st_trval.npz", ["small_bowel", "colon", "stomach"], None)):
        if os.path.exists(R + f"analysis_{a}/{fn}"): continue
        lab = set(pd.read_csv(OF + f"analysis_{a}/labels_trval.csv").study_id); k = np.array([i in lab for i in ids])
        ui = [units.index(x) for x in un]
        e = np.asarray(z["E"])[k][:, ui]
        np.savez(R + f"analysis_{a}/{fn}", E=e.astype(dt) if dt else e, P=np.asarray(z["P"])[k][:, ui], ids=ids[k], units=np.array(un))
        print("built", a, fn, e.shape, flush=True)
    os.makedirs(R + "analysis_ascites/scripts", exist_ok=True)
    if not os.path.lexists(R + "analysis_aaa/emb.npz"): os.symlink(R + MAT, R + "analysis_aaa/emb.npz")
    print("prep done", flush=True)


# job -> (script, argv, sandbox dir, val output file, heads to keep, drop E1 specs (shared rng, E1 after E3_late))
JOBS = {
    "hs": ("steatosis/hs_oof.py", [SRC, R + "analysis_steatosis"], "analysis_steatosis", "scores_val_descriptive.csv", ["E3_late"], True),
    "hs_cd": ("steatosis/hs_oof_spleen.py", [SRC, R + "analysis_steatosis", "concat_diff"], "analysis_steatosis", "scores_val_concat_diff.csv", ["E3_late_concat_diff"], False),
    "sp": ("splenomegaly/sp_oof.py", [SRC, R + "analysis_splenomegaly"], "analysis_splenomegaly", "scores_val.csv", ["E3_late"], False),
    "hn": ("hydronephrosis/hn_oof.py", [R + "analysis_hydronephrosis", SRC, "E3_late", "E3_late_max"], "analysis_hydronephrosis", "scores_val_descriptive.csv", ["E3_late", "E3_late_max"], False),
    "asc": ("ascites/asc_oof.py", ["E3_late", "E3_late_all12"], "analysis_ascites", "scores_val_descriptive.csv", ["E3_late", "E3_late_all12"], False),
    "sbo": ("bowel_obstruction/sbo_oof.py", [R + "analysis_bowel_obstruction/emb_sb_co_st_trval.npz", R + "analysis_bowel_obstruction/labels_trval.csv", SRC, R + "analysis_bowel_obstruction"],
            "analysis_bowel_obstruction", "scores_val_descriptive.csv", ["E3_late", "E3_late_st"], False),
    "op": ("osteopenia/op_oof.py", [], "analysis_osteopenia", "scores_val_descriptive.csv", ["E3_late", "E0", "E1_soft_tissue", "E1_liver", "E1_narrow_abd", "E1_bone"], False),
    "aaa": ("aaa/aaa_oof_local.py", [], "analysis_aaa", "scores_val_descriptive.csv", ["E3_late"], True),
    "ag": ("absent_gb/ag_oof.py", [], "analysis_absent_gb", "scores_val_descriptive.csv", ["E3_late"], True),
    "ath": ("atherosclerosis/ath_oof.py", [], "analysis_atherosclerosis", "scores_val_descriptive.csv", ["E3_late"], True),
    "fa": ("free_air/fa_oof.py", [], "analysis_free_air", "scores_val_descriptive.csv", ["E3_late"], True),
    "bd": ("biliary/bd_oof.py", ["E0", "E3_late", "E3late_cat_+gb_duod"], "analysis_biliary", "scores_val_descriptive.csv", ["E0", "E3_late", "E3late_cat_+gb_duod"], False),
    "gs": ("gallstones/gs_oof.py", [], "analysis_gallstones", "scores_val_descriptive.csv", ["E3_late"], True),
}


def patch(code, drop_e1):
    code = code.replace(A6 + "mw_exp/outputs_final/", R)
    code = code.replace(A6 + "data/split.csv", BK + "data/split.csv")
    code = re.sub(r'R = "/private/tmp/[^"]*/aaa/"', f'R = "{R}analysis_aaa/"', code)
    code = code.replace('sys.path.insert(0, A + "scripts")', f'sys.path.insert(0, "{SRC}")')
    code = code.replace("/Users/tony.tu/Desktop/戴承智慧/VLM/code/Organ-aware Window Learning/use_merlin_dataset/mw_exp/src", SRC)
    code = code.replace(A6 + "mw_exp/src", SRC)
    code = code.replace('specs["L1unit_E0"] = (1, {"mode": "single", "win_idx": 0}); specs["L1unit_E3_late"] = (1, {"mode": "late"})', "")
    if drop_e1:
        n0 = code.count('    specs[f"E1_{w}"] = {"mode": "single", "win_idx": i}')
        assert n0 == 1, n0
        code = code.replace('    specs[f"E1_{w}"] = {"mode": "single", "win_idx": i}', "    pass  # refit: E1 specs come after E3_late (shared rng) and are unused")
    # hook: Probe ctor args, standardisation stats, full-train weights
    code = f"import sys as _rs; _rs.path.insert(0, {HOOK!r})\n" + code
    assert code.count("from probe import Probe, auroc") == 1
    code = code.replace("from probe import Probe, auroc", "from probe import Probe, auroc; Probe = __import__('refit_hook').wrap(Probe)")
    code, n1 = re.subn(r"(\w+)\.load_state_dict\(bst\)", r"\1.load_state_dict(bst); __import__('refit_hook').cap(\1, locals(), globals())", code)
    code, n2 = re.subn(r"(?m)^(\s*)mu, sd = (.*)$", r"\1mu, sd = \2; __import__('refit_hook').stat(mu, sd)", code)
    assert n1 == 1 and n2 == 1, (n1, n2)
    return code


def run(jobs):
    os.makedirs(SB + "patched", exist_ok=True); os.makedirs(SB + "logs", exist_ok=True); os.makedirs(CAPD, exist_ok=True)
    for j in jobs:
        sc, argv, d, fv, heads, drop = JOBS[j]
        p = SB + "patched/" + j + "_" + os.path.basename(sc); open(p, "w").write(patch(open(AC + sc).read(), drop))
        env = dict(os.environ, ADIR=R + "analysis_ascites/", OP_DIR=R + "analysis_osteopenia/", OWL_SRC=SRC, OMP_NUM_THREADS="4",
                   REFIT_CAP=CAPD + j + ".cap.pt", REFIT_VALVAR="vai")
        print(j, "start", flush=True)
        r = subprocess.run(["nice", "-n", "10", PY, p] + argv, stdout=open(SB + f"logs/{j}.log", "w"), stderr=subprocess.STDOUT, env=env, cwd=SB)
        print(j, "exit", r.returncode, flush=True)


def check(jobs):
    rows = []
    for j in jobs:
        sc, argv, d, fv, heads, drop = JOBS[j]
        new = pd.read_csv(R + d + "/" + fv); old = pd.read_csv(OF + d + "/" + fv)
        m = old.merge(new, on="study_id", suffixes=("_old", "_new"))
        for h in heads:
            df = (m[h + "_old"] - m[h + "_new"]).abs()
            rows.append(dict(job=j, head=h, n_val=len(m), n_old=len(old), max_abs_diff=float(df.max())))
    r = pd.DataFrame(rows); print(r.to_string()); return r


# disease that consumes each job's heads (export location); ag also feeds gallstones (chole_logit)
DISEASE = {"hs": "hepatic_steatosis", "hs_cd": "hepatic_steatosis", "sp": "splenomegaly", "hn": "hydronephrosis",
           "asc": "ascites", "sbo": "bowel_obstruction", "op": "osteopenia", "aaa": "abdominal_aortic_aneurysm",
           "ag": "surgically_absent_gallbladder", "ath": "atherosclerosis", "fa": "free_air", "bd": "biliary_ductal_dilation",
           "gs": "gallstones/N_U"}


def export(jobs):
    for j in jobs:
        sc, argv, d, fv, heads, drop = JOBS[j]
        C = torch.load(CAPD + j + ".cap.pt", weights_only=False)
        out = MODELS + DISEASE[j] + "/heads/"; os.makedirs(out, exist_ok=True)
        for h in heads:
            key = h[:-len("_concat_diff")] if j == "hs_cd" else h            # hs_cd names its column E3_late_concat_diff
            fits = [f for f in C["fits"] if f["full"] and f["name"] == key]
            seeds = [f["loc"].get("seed", f["loc"].get("sd_", f["loc"].get("sd", f["loc"].get("s")))) for f in fits]
            assert len(fits) in (1, 2) and len(set(seeds)) == len(seeds), (j, h, len(fits), seeds)
            obj = dict(job=j, head=h, script=AC + sc, argv=argv, ctor=fits[0]["ctor"], seeds=seeds,
                       states=[f["state"] for f in fits], stats=C["stats"], spec=fits[0]["loc"].get("spec"),
                       note="Probe(*ctor[1], **ctor[2]) from mw_exp/src/probe.py; score = mean over seeds; input recipe in live_loader.HEADS")
            torch.save(obj, out + f"{j}__{h}.pt"); print("saved", out + f"{j}__{h}.pt", seeds, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]; js = sys.argv[2:] or list(JOBS)
    {"prep": lambda: prep(), "run": lambda: run(js), "check": lambda: check(js), "export": lambda: export(js)}[cmd]()
