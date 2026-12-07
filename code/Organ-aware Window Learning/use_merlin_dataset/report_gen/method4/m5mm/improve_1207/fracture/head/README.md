# cs_fracture head improvement (per-unit LR ensemble)
Env: $M5/env/m5 ; Slurm: source /etc/profile; module load slurm/slurm/26.05; sbatch -x cnode2-001. Train/val only, test never read.
1. extract.sbatch (array 0-19) -> tok/p*.npz : 295 tokens (organ3 lumbar 55-59, bone3+rib3 60-269, ru_pelvis_fx 794-873) from feat5/main, 20364 train/val studies.
2. exp_cpu.py: sbatch run.sbatch final B fB  (CS=0.01 env) -> per-unit LR (C=.01, balanced, 5-fold OOF by oof5/folds.csv, val from full-train fit), 40 units, z-score mean. Saves scores/B_units_C0.01.npy (N x 40, rows sorted by study_id).
3. nested.py (sbatch nested.sbatch): strict nested selection among {mean_all,no_rib3,bone3_lum,w2,w4,stack}; inner OOF per outer fold; writes scores/NESTED_final.csv, nested_choices.csv.
NESTED_final.csv columns: study_id, split, y_cs, score_final (train: OOF-unit based, mildly optimistic; val: final), score_nested_oof (train only, unbiased), score_mean_all (new baseline).
Fusion with ts_ft: use score_nested_oof for train OOF and score_final for val; z-score both streams on train OOF stats.
Labels: oof5_split/labels/labels_cs_fracture_trval.csv (y_cs). Other experiments (MIL mil.py, subtype heads, pooled/HGB) in exp_cpu.py, results_*.csv.
