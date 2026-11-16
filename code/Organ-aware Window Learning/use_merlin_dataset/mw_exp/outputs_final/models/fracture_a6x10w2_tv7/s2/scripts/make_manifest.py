import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import s2common as C
O = C.S2 / "out"; eps = json.load(open(O / "best_epochs.json"))
STD = ("per unit x window z-score with mean/std (+1e-6) of PRESENT Merlin TRAIN rows (all 15,057 train rows, incl. the "
       "early-stop holdout; == bone_probe.std_unit on the fit rows), absent units -> 0; mu/sd saved in every model .pt ('mu','sd')")
REC = (f"full-train refit: fit on ALL Merlin train rows with a fracture label (15,057); inner 10 % stratified early-stop holdout "
       f"(sklearn train_test_split(test_size=0.1, stratify=y, random_state={C.HOLD_SEED}), new fixed seed), Adam, max 100 epochs, "
       "patience 10 on hold-out hard-label AUROC (best state kept); torch seed 42 + 100*seed_off (= the original fold-0 seed). "
       "Model/loss/data/standardisation identical to the original script; Merlin test never loaded.")
M = {
 "_common": {"recipe": REC, "standardisation": STD, "merlin_rows": "train 15,057 + val 4,961 (train scores are IN-SAMPLE, not OOF)",
             "cg_rows": "CG main 6,970 ids (cg10k owl/main; non-D_), split 'cg'", "labels": "data/merlin/labels_trval.csv (train/val only)",
             "code_dir": "scripts/ (copies of the original src scripts + S2 patch; s2common.py; bone_probe.py with csv label loader)"},
 "J_add": {"script": "vert15_full.py --stage full --cfgs add --hp-json hp_add.json --seeds 0..9", "hp": "lr 1e-3 wd 1e-4 (final_eval/oof/full/hp_add.json)",
           "input": "v15_matrix.npz: E[N,27,3,1,448] fp16 (17 bone units 3 mm mean pool + v15 T8..L5 1.5 mm mean pool, 3 windows), P[N,27], ids, split",
           "outputs": {"J_add": "seed-mean logit"},
           "score": "python vert15_full.py --stage score --out <dir with v15_matrix.npz> --models models/add_s*.pt --score-out x.npz", "best_epochs": eps["J_add"]},
 "L": {"script": "rib15_full.py --stage full --variants L_repl+rl03+lrc --seeds 0..4", "hp": "lr 1e-3 wd 1e-4 (rib15_probe defaults, as original)",
       "input": "l_matrix.npz (rib15_probe build layout: b17/Pb, r3/Pr3, v15/Pv, r15/r15x/nvox15/has15, ids, split); rib instance supervision from rib_positives_train.csv (train rows)",
       "outputs": {"L": "logit", "L_v3/L_p/L_v15/L_r": "site_logit[:,0..3] (site_grp v,p,v,r)", "L_rinst": "mean over seeds of nanmax over inst (per-rib logits, absent = NaN)"},
       "score": "python rib15_full.py --stage score --out <dir with l_matrix.npz> --variants L_repl+rl03+lrc --models models/*.pt --score-out x.npz", "best_epochs": eps["L"]},
 "LJ": {"script": "rib15_full.py --stage full --variants Jadd --seeds 0..4", "hp": "lr 1e-3 wd 1e-4", "input": "l_matrix.npz",
        "outputs": {"LJ_v3/LJ_p/LJ_v15/LJ_r": "site_logit[:,0..3]"}, "score": "rib15_full.py --stage score ... --models models/Jadd_s*.pt", "best_epochs": eps["LJ"]},
 "U_frpp": {"script": "no_probe_full.py frpp <emb dir> main.npz labels.csv <out> --variants U,U_org", "hp": "lr 1e-3 wd 1e-4, seeds 42/43, rng(0) permutation of labelled train rows, first 15 % = early stop (unchanged Exp O refit)",
            "input": "per-case crop embeddings fracture_pelvis_r2/emb/<id>.npz (emb [K,R,W,448], present, region_vox) + main.npz (5 pelvis TS units E[N,5,5,448], P)",
            "standardisation": "per crop x region (and per main unit) z-score on present TRAIN rows (skipped if <10 rows); saved in models/stats.pt",
            "outputs": {"U_pel": "view U (seed mean)", "U_org_pel": "view U_org"}, "label": "pelvis-site label (labels_frpp.csv)",
            "score": "MW_SRC=<scripts> python no_probe_full.py frpp <emb> <main.npz> <labels.csv with split col> <outdir> --variants U,U_org --score-only <models dir> -> <outdir>/scores_all.csv", "best_epochs": eps["U_frpp"]},
 "U_frp": {"script": "no_probe_full.py frp ... --variants U_org", "outputs": {"U_org_out": "view U_org"}, "label": "overall fracture (labels_frp.csv)",
           "score": "as U_frpp with frp / --variants U_org", "best_epochs": eps["U_frp"]},
}
for g in ["hn_b2", "lv1", "age_full", "hn_m3", "r18"]:
    M[f"expI_{g}"] = {"script": f"bone_expI_full.py --variant {g} --full --seed-offs {'0' if g == 'hn_m3' else '0 1'} (CPU, as original)",
                      "hp": "E3_late.json hp (lr 1e-3 wd 1e-3)",
                      "input": "bone_matrix.npz E[N,17,3,1|2,448] (mean pool used), P; r18 also rib_matrix.npz E[N,18,3,1|2,448]; training also uses meta_expI.csv (hn flags / age / levels) and rib_positives_train.csv",
                      "outputs": {f"I{g}_v/_r/_p": "seed-mean RAW site_logit[:,0..2] = vert, rib, pel (not z-scored)", f"expI_logit_{g}": "seed-mean logit"},
                      "score": f"python bone_expI_full.py --variant {g} --score models/*.pt --cg-base <dir with bone_matrix.npz[/rib_matrix.npz]> --score-out x.npz",
                      "best_epochs": eps[f"expI_{g}"]}
json.dump(M, open(O / "manifest_s2.json", "w"), indent=1); print("manifest written")
