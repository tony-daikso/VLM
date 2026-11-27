#!/usr/bin/env python3
"""Rebuild the emphysema negative-type (text only) in the final workspace WITHOUT emphysema_analysis/work/master.pkl
(audit fix 1).  Logic = emphysema_analysis/src/em_build.py L137-141:
  status (labels_disease18_status.csv, emphysema) + v6 quotes (disease18/full_v6/full_v6_merged.jsonl, answer.emphysema.quotes,
  only train/dev text_ids parsed) -> absent & quote mentions emphysem|bull|bleb = absent_明確否認, absent otherwise =
  absent_整體正常句, unmentioned, uncertain; present -> ''.
Writes final/work/neg_type.csv (+ agreement with B_quant meta.csv for the record)."""
import json, re
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
FN = O + "/emphysema_5mm/final"
F = "emphysema"
SP = pd.read_csv(O + "/split.csv", index_col="volume")
SP = SP[SP.split.isin(["train", "dev"])]
assert (SP.official_split == "train").all()
ids = SP.index
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)[F]
need = set(SP.text_id); v6 = {}
pat = re.compile(r'"text_id": "([0-9a-f]+)"')
with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
    for line in fh:
        m = pat.search(line[:80])
        if not m or m.group(1) not in need:
            continue
        r = json.loads(line); a = r["answer"][F]
        v6[r["text_id"]] = dict(st=a["status"], q=a["quotes"])
print("v6 found", len(v6), "of", len(need))
q = SP.text_id.map(lambda t: " || ".join(v6.get(t, {}).get("q", []) or [])).str.lower()
spec = q.str.contains(r"emphysem|bull|bleb")
nt = np.select([(st == "absent") & spec, (st == "absent") & ~spec, st == "unmentioned", st == "uncertain"],
               ["absent_明確否認", "absent_整體正常句", "unmentioned", "uncertain"], default="")
out = pd.DataFrame({"status": st.values, "neg_type": nt}, index=ids)
out.to_csv(FN + "/work/neg_type.csv", index_label="volume")
Mb = pd.read_csv(O + "/emphysema_5mm/B_quant/work/meta.csv", index_col=0)
agree = (out.neg_type.reindex(Mb.index).replace("", np.nan).fillna("NA").values == Mb.neg_type.fillna("NA").values)
print(out.neg_type.value_counts())
print("agreement with B meta.csv neg_type:", agree.mean(), "disagree n", int((~agree).sum()))
json.dump({"n": len(out), "v6_found": len(v6), "agree_with_B_meta": float(agree.mean()), "disagree_n": int((~agree).sum()),
           "counts": out.neg_type.value_counts().to_dict()}, open(FN + "/tables/neg_type_rebuild.json", "w"), ensure_ascii=False, indent=1)
