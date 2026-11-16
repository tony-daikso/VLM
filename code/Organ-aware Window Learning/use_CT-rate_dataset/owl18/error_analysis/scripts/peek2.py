import json, sys, os
OUT = sys.argv[1]
def r(x): return "–" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
for f in sys.argv[2].split(","):
    R = json.load(open(os.path.join(OUT, "tables", f + ".json")))
    c = R["conf"]; d = R["dev"]
    print("=====", R["zh"], "n", R["n"], "pos", R["npos"], "AUC", r(R["auc"]), "PR", r(R["prauc"]), "t", r(R["t_f1"]), "sens", r(c["sens"]), "spec", r(c["spec"]), "ppv", r(c["ppv"]), "| dev AUC", r(d["auc"]), "dev sens/spec", r(d["conf"]["sens"]), r(d["conf"]["spec"]))
    print(" age_auc", r(R["age_auc"]), "age_matched", r(R["age_matched_auc"]), "sp_age_neg", r(R["sp_age_neg"]), "age fp/tn", [round(x,1) for x in R["age_fp_tn"]])
    print(" status", [(x["status"], x["n"], r(x["mean"])) for x in R["status_rows"]], "pos/abs", r(R["auc_pos_vs_abs"]), "pos/unm", r(R["auc_pos_vs_unm"]), "dev pos/abs", r(d["auc_pos_vs_abs"]), "dev pos/unm", r(d["auc_pos_vs_unm"]), "unc_vs_neg", r(R.get("auc_unc_vs_neg")))
    print(" sub", [(x["group"][:8], x["npos"], r(x.get("sens")), r(x.get("auc"))) for x in R["sub_label"] if x["npos"]])
    print(" dev mild", d["sens_mild"], "nonmild", d["sens_nonmild"], "imp", d["sens_imp_only"])
    for k, rows in R["detail"].items():
        print(" detail", k, [(x["group"][:22], x["npos"], r(x.get("sens")), r(x.get("auc"))) for x in rows[:8]])
    print(" dev detail0", {k: (v[0], round(v[1], 3)) for k, v in d["detail0"].items()})
    for k in ["切片厚度(ZSpacing mm)", "kernel 分組", "kernel", "廠牌", "年齡", "性別", "顯影劑(報告 Technique)"]:
        print(" strata", k, [(x["group"], x["npos"], r(x["auc"]), r(x["sens"]), r(x["spec"]), "dev", r(x.get("dev_auc"))) for x in R["strata"][k] if x["npos"] >= 30])
    print(" comorb", [(x["other"], r(x["p_fp"]), r(x["p_tn"]), round(x["lift"], 1)) for x in R["comorb"][:5]], "fp_top3", r(R["fp_with_top3_comorb"]), "tn", r(R["tn_with_top3_comorb"]))
    print(" fp_kw", r(R["fp_kw_rate"]), "tn_kw", r(R["tn_kw_rate"]), "fp_status", {k: round(v, 2) for k, v in R["fp_status"].items()}, "nfp", R["n_fp"], "nfn", R["n_fn"])
    print(" stack", r(R["stack_recv_auc"]), "radar", r(R["radar_only_auc"]), "owl", r(R["owl_only_auc"]), [(x["base"].replace("RADAR ", "R:").replace("OWL ", "O:"), r(x["oof_auc"]), r(x.get("loo_drop")), r(x.get("coef_std"))) for x in R["bases"]])
