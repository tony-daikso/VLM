import json, sys, os
def row(p):
    m = json.load(open(os.path.join(p, "metrics.json")))
    pr = {(r["definition"], r["mode"], r["disease"]): r for r in m.get("presence", [])}
    ma = pr.get(("owl", "strict", "ALL_macro"), {}); mi = pr.get(("owl", "strict", "ALL_micro"), {})
    cr = [r for r in m.get("critical", []) if r["disease"] == "ALL"]
    cr = cr[0] if cr else {}
    st = m.get("style", {})
    q = m.get("qwen", {})
    return dict(n=q.get("n_extracted_ok"), sens=ma.get("sens"), spec=ma.get("spec"), F1=ma.get("F1"), microF1=mi.get("F1"),
                crit=cr.get("critical_rate"), omit=cr.get("omission_rate"), crit_n=f'{cr.get("critical")}/{cr.get("ref_pos")}',
                omit_n=f'{cr.get("omitted")}/{cr.get("ref_pos")}', BLEU4=st.get("BLEU-4"), ROUGEL=st.get("ROUGE-L"), BERT=st.get("BERTScore_F"))
for p in sys.argv[1:]:
    if os.path.exists(os.path.join(p, "metrics.json")):
        r = row(p)
        print(os.path.basename(p.rstrip("/")), " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
