"""Region-unit probe heads (Exp M ru_probe.py: hn/fa/asc; Exp N nu_probe.py: ath/gs): refit the ORIGINAL scripts on Merlin
train, predict Merlin val only, capture full-train weights + every standardisation (per crop x region, per main unit)
via refit_hook, export to models/<disease>/heads/. Template: cg10k_best/cg_bprobe.py. The 5-fold OOF loop is skipped:
the full-train refit uses its own rng(0) permutation, independent of the folds (CG reproduced val bit-exact this way).
usage: refit_bprobe.py run <code> [--device cuda --vram-gb 4] | check <code> | export <code>"""
import os, sys, re, subprocess, numpy as np, pandas as pd, torch

BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/"; OF = BK + "mw_exp/outputs_final/"; RU = OF + "region_units/"
LIVE = "/media/daikso/Tony/owl_live/"; HOOK = LIVE + "code/refit"; SB = LIVE + "refit_work/bprobe/"; MODELS = LIVE + "models/"
PY = os.path.expanduser("~/miniconda3/envs/radar/bin/python")
UNITDIR = {"hn": "hydronephrosis", "fa": "free_air", "asc": "ascites", "ath": "atherosclerosis", "gs": "gallstones"}
SCRIPT = {"hn": "ru_probe.py", "fa": "ru_probe.py", "asc": "ru_probe.py", "ath": "nu_probe.py", "gs": "nu_probe.py"}
# heads consumed downstream ("全部單元頭" = every column of out/oof_train.csv; asc stack uses U_org; gallstones N_U uses U)
HEADS = {"hn": ["U_mil", "U_mean", "U_org_mil"], "fa": ["U", "U_org", "U_noair"], "asc": ["U_org"],
         "ath": ["U", "U_org", "U_std5"], "gs": ["U"]}
DISEASE = {"hn": "hydronephrosis", "fa": "free_air", "asc": "ascites", "ath": "atherosclerosis", "gs": "gallstones/N_U"}


def patch(code):
    code = f"import sys as _rs; _rs.path.insert(0, {HOOK!r})\n" + code
    code = code.replace("from probe import Probe, auroc", "from probe import Probe, auroc; Probe = __import__('refit_hook').wrap(Probe)")
    code, n0 = re.subn(r"for k in sorted\(np\.unique\(fid\)\):", "for k in []:  # refit: OOF skipped (full-train refit is fold-independent)", code)
    code, n1 = re.subn(r"(\w+)\.load_state_dict\(bst\)", r"\1.load_state_dict(bst); __import__('refit_hook').cap(\1, locals(), globals())", code)
    code, n2 = re.subn(r"(?m)^(\s*)mu, sd = (.*)$", r"\1mu, sd = \2; __import__('refit_hook').stat(mu, sd, locals())", code)
    assert n0 == 1 and n1 == 1 and n2 == 1, (n0, n1, n2)
    return code


def run(code, extra):
    d = SB + code + "/"; os.makedirs(d, exist_ok=True)
    src = RU + "scripts/" + SCRIPT[code]
    p = d + "patched_" + SCRIPT[code]; open(p, "w").write(patch(open(src).read()))
    var = ",".join(HEADS[code])
    env = dict(os.environ, MW_SRC=BK + "mw_exp/src", NT="4", OMP_NUM_THREADS="4", REFIT_CAP=d + "cap.pt", REFIT_VALVAR="vai")
    r = subprocess.run(["nice", "-n", "10", PY, p, code, RU + UNITDIR[code] + "/emb", RU + f"probe_inputs/main_{code}.npz",
                        RU + f"probe_inputs/labels_{code}.csv", d + "out", "--variants", var] + extra,
                       stdout=open(d + "probe.log", "w"), stderr=subprocess.STDOUT, env=env)
    print(code, "exit", r.returncode, flush=True)
    check(code)


def check(code):
    d = SB + code + "/"
    v = pd.read_csv(d + "out/val_scores.csv"); o = pd.read_csv(RU + UNITDIR[code] + "/out/val_scores.csv")
    m = o.merge(v, on="study_id", suffixes=("_old", "_new"))
    for c in HEADS[code]:
        print(f"  {code} {c}: n {len(m)}/{len(o)} max|d| {np.abs(m[c+'_old']-m[c+'_new']).max():.3e}", flush=True)


def export(code):
    d = SB + code + "/"; C = torch.load(d + "cap.pt", weights_only=False)
    out = MODELS + DISEASE[code] + "/heads/"; os.makedirs(out, exist_ok=True)
    for h in HEADS[code]:
        fits = [f for f in C["fits"] if f["full"] and f["glb_small"].get("vname") == h]   # module-level loop variable
        seeds = [f["loc"]["seed"] for f in fits]
        assert len(fits) == 2 and sorted(seeds) == [42, 43], (code, h, len(fits), seeds)
        obj = dict(job="bprobe_" + code, head=h, script=RU + "scripts/" + SCRIPT[code], ctor=fits[0]["ctor"], seeds=seeds,
                   states=[f["state"] for f in fits], mil=fits[0]["loc"].get("mil"), stats=C["stats"], device_note="refit on CT-rate 3080",
                   note="Probe(*ctor[1], **ctor[2]); input view per ru_probe/nu_probe inst()/single(); stats tagged (u,r,X_shape) in call order")
        torch.save(obj, out + f"{code}__{h}.pt"); print("saved", out + f"{code}__{h}.pt", flush=True)


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2], sys.argv[3:]), "check": lambda: check(sys.argv[2]), "export": lambda: export(sys.argv[2])}[sys.argv[1]]()
