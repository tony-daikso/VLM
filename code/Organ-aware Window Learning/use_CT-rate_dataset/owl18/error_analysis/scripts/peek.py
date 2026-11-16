import json, sys, os
OUT = sys.argv[1]
def r3(x):
    return "–" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
for f in sys.argv[2].split(","):
    R = json.load(open(os.path.join(OUT, "tables", f + ".json")))
    print("=" * 30, R["zh"], f)
    print("n", R["n"], "npos", R["npos"], "prev", r3(R["prev"]), "masked", R["masked"], "AUC", r3(R["auc"]), "PR", r3(R["prauc"]), "t", r3(R["t_f1"]), R["conf"])
    print("calib", {k: v for k, v in R["calib"].items() if k != "bins"}, R["calib"]["bins"])
    print("age_auc", r3(R["age_auc"]), "age_matched", r3(R["age_matched_auc"]), "sp_age_neg", r3(R["sp_age_neg"]), "age fp/tn", R["age_fp_tn"])
    print("DEV", {k: (r3(v) if not isinstance(v, (dict, list)) else v) for k, v in R["dev"].items() if k != "calib"})
    print("status", [(x["status"], x["n"], r3(x["mean"]), r3(x["above_t"])) for x in R["status_rows"]])
    print("auc pres/abs", r3(R["auc_pres_vs_abs"]), "pres/unm", r3(R["auc_pres_vs_unm"]), "prob/abs", r3(R["auc_prob_vs_abs"]), "pos/abs", r3(R["auc_pos_vs_abs"]), "pos/unm", r3(R["auc_pos_vs_unm"]),
          "unc_vs_neg", r3(R.get("auc_unc_vs_neg")), "pos_vs_unc", r3(R.get("auc_pos_vs_unc")), "n_abs", R["n_abs"], "n_unm", R["n_unm"])
    print("sub_label:"); [print("   ", x) for x in R["sub_label"]]
    for k, rows in R["detail"].items():
        print("detail", k); [print("   ", {a: r3(b) for a, b in x.items()}) for x in rows[:9]]
    for k, rows in R["strata"].items():
        print("strata", k); [print("   ", {a: r3(b) for a, b in x.items()}) for x in rows]
    print("comorb", [(x["other"], r3(x["p_fp"]), r3(x["p_tn"]), r3(x["lift"]), r3(x["score_rho"])) for x in R["comorb"]])
    print("fp top3 comorb", r3(R["fp_with_top3_comorb"]), "tn", r3(R["tn_with_top3_comorb"]), "nfp", R["n_fp"], "nfn", R["n_fn"], "othercnt fp/tn", R["other_cnt_fp_tn"])
    print("fp_kw_rate", r3(R["fp_kw_rate"]), "tn_kw_rate", r3(R["tn_kw_rate"]), "fp_status", R["fp_status"], "tn_status", R["tn_status"], "fn_status", R["fn_status"])
    print("stack recv", r3(R["stack_recv_auc"]), "radar only", r3(R["radar_only_auc"]), "owl only", r3(R["owl_only_auc"]))
    [print("   ", {a: r3(b) for a, b in x.items()}) for x in R["bases"]]
