# gb_sludge label audit (train/val only; no report text stored here except short spans in sample_*.csv, taipei1 only)
Rule: mw_exp/outputs_final/gallbladder_sludge/label_rules.md + sl_labels.py (copy: sl_labels_ref.py). Report/quotes keyword (sludge*, microlithiasis) + GB context, minus negation/hypothesis/history/duct-only.
Counts: train 15309 pos 221 (1.44%), val 5055 pos 73 (1.44%). y NaN = 0 in both. No exclusion of surgically-absent GB (train 3379 = 22%, val 1058; pos 0 train / 1 val).
Overlap (train): gs yes 37, probably_yes 12, unclear 60, probably_no 102, no 10. cholecystitis kw (non-negated) 327 -> sludge rate 5.8% vs 1.4% base.
Samples: sample_TP30.csv, sample_suspFP30.csv, sample_suspFN30.csv; auc_sens.py = AUROC sensitivity.
