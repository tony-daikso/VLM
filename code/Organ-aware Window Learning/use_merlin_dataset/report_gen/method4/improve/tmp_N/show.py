import json
c = json.load(open("data_unit_pil_attr/attr_checks.json"))
L = c["no_leak"]
for lab in ("by_target_positive", "by_cue_label"):
    print("==", lab)
    for k, v in L[lab]["pooled"].items():
        s = L[lab]["stored_prompt"][k]
        print("%-36s n_pos %5d n_other %6d pos %.4f other %.4f diff %+.4f z %+.2f auc %.4f | stored other %.4f z %+.2f" % (k, v["n_pos"]//3, v["n_other"]//3, v["on_rate_pos"], v["on_rate_other"], v["diff"], v["z"], v["switch_auroc_for_label"], s["on_rate_other"], s["z"]))
    for p in ("pass0","pass1","pass2"):
        print(p, "max|z|", max(abs(v["z"]) for v in L[lab][p].values()))
print("== whole vector")
for d, e in L["whole_vector"].items(): print(d, {k: ([round(x,4) for x in v] if isinstance(v, list) else round(v,4)) for k, v in e.items()})
print(c["all_on"]); print(c["token_lengths"])
