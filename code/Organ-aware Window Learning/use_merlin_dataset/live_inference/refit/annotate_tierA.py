"""Mark the 3 tier-A stacks whose val rows differ on GBM split ties as pass_with_note (diagnosis from diag_feature_drift.py
+ the near-tie scan), with the expected feature version."""
import json
M = "/media/daikso/Tony/owl_live/models/"
note = {
 "surgically_absent_gallbladder": {"tie_cols": {"f50_n300": 41, "gb_f_fat": 2, "gb_liver_contact": 1}, "bad": 44, "tie_rows": 44},
 "abdominal_aortic_aneurysm": {"tie_cols": {"thor_eq_med": 19, "all_eq_med": 8, "infra_vol_ml": 2, "infra_lowfrac": 1, "abd_major_rmax": 1}, "bad": 28, "tie_rows": 26},
 "bowel_obstruction": {"tie_cols": {"unl_gasnearfluid_ml": 14, "sb_co_p99_ratio": 4, "unl_gas_ml": 3, "co_diam_p99": 1}, "bad": 21, "tie_rows": 21},
}
for d, n in note.items():
    m = json.load(open(M + d + "/manifest.json")); r = m["val_reproduction"]
    r["status"] = "pass_with_note"
    r["note"] = ("stack.joblib is the ORIGINAL production model (integrated_best/models, byte copy); heads reproduce <1e-5; "
                 f"{n['bad']} val rows differ >1e-4, AUROC diff <=1.2e-5. Diagnosis (refit_work/diag/{d}_drift.*, near-tie scan): "
                 f"{n['tie_rows']}/{n['bad']} of those rows have a feature value within 1e-9 (relative) of a GBM split threshold but not bit-equal "
                 "(e.g. absent GB: every val row with f50_n300 == 13 -> Prep log1p(13) lies 1 ulp from the split threshold 2.63905733 learned on the A6000 aarch64 build), "
                 "so that split goes the other way on x86. Same feature values and same feature-script version (re-parsing the CSVs with every pandas float_precision "
                 "gives the same rows); NOT a recomputed feature. Live score_one.py must use the same feature scripts (ib_stack.CFG feats, unchanged); expect ~0.5-0.9% "
                 "of studies to fall on the other side of such a tie split.")
    r["tie_columns"] = n["tie_cols"]
    r["expected_feature_version"] = {"source": "integrated_best/scripts/analysis_code/<analysis>/ feature scripts as in the A6000 backup (feature CSVs dated 2026-11-05)",
                                     "feature_files": m["inputs"]["feat"]}
    json.dump(m, open(M + d + "/manifest.json", "w"), indent=1, ensure_ascii=False)
    print(d, r["status"])
