#!/usr/bin/env python3
"""v7_atel labels: atelectasis (肺塌陷) relabel rule, train + dev rows only (test_locked / official valid never opened).
Rule (report-text fields only; applies to rows with v6 atelectasis label = 0, status = unmentioned, pleural effusion = 1):
  pe_amount in {moderate, large}            -> atelectasis = 1        status 'present_pe_rule'
  pe_amount in {minimal, small, not_stated} -> atelectasis = NaN      status 'uncertain_pe_rule' (loss-masked / excluded)
status = absent rows are left as 0; the other 17 findings are untouched.
pe_amount = v6 LLM detail.amount of pleural_effusion (atelectasis_analysis/work/master.pkl, parsed from full_v6_merged.jsonl).
Writes labels/labels_disease18_v7_atel.csv, labels/labels_disease18_status_v7_atel.csv, labels/changes_v7_atel.csv,
root_v7atel/data/labels_disease18.csv and root_v7atel/opt6/data/opt6_aux_traindev.csv (st_atelectasis updated)."""
import json
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
A = O + "/atelectasis_relabel"
R = A + "/root_v7atel"
F, PE = "atelectasis", "pleural_effusion"

sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].reset_index(drop=True)
assert set(sp.official_split) == {"train"}
keepv = set(sp.volume)


def read_td(path):
    """read only the train/dev rows of a labels csv (other rows are skipped, never parsed)."""
    vcol = pd.read_csv(path, usecols=["volume"])["volume"]
    d = pd.read_csv(path, skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keepv])
    assert len(d) == len(keepv) and set(d.volume) == keepv
    return d.set_index("volume").loc[sp.volume]


lab = read_td(O + "/labels_disease18.csv")
st = read_td(O + "/labels_disease18_status.csv")
M = pd.read_pickle(O + "/atelectasis_analysis/work/master.pkl").loc[sp.volume]
assert (M.split.values == sp.split.values).all()
assert np.array_equal(M.y.fillna(-1).values, lab[F].fillna(-1).values)
assert (M.status.values == st[F].values).all()

cand = (lab[F] == 0) & (st[F] == "unmentioned") & (lab[PE] == 1)
amt = M.pe_amount.fillna("not_stated")
print("pe_amount among candidates:", amt[cand].value_counts().to_dict())
assert set(amt[cand]) <= {"minimal", "small", "moderate", "large", "not_stated"}
to_pos = cand & amt.isin(["moderate", "large"])
to_unc = cand & amt.isin(["minimal", "small", "not_stated"])
assert (to_pos | to_unc).sum() == cand.sum()

new = lab.copy(); nst = st.copy()
new.loc[to_pos, F] = 1.0; new.loc[to_unc, F] = np.nan
nst.loc[to_pos, F] = "present_pe_rule"; nst.loc[to_unc, F] = "uncertain_pe_rule"
other = [c for c in lab.columns if c != F]
assert lab[other].fillna(-9).equals(new[other].fillna(-9)) and st[[c for c in st.columns if c != F]].equals(nst[[c for c in st.columns if c != F]])

cnt = {}
for s in ("train", "dev"):
    m = (sp.split == s).values
    cnt[s] = {"candidates": int(cand[m].sum()), "to_positive": int(to_pos[m].sum()), "to_uncertain": int(to_unc[m].sum()),
              "absent_pe_kept_negative": int(((lab[F] == 0) & (st[F] == "absent") & (lab[PE] == 1))[m].sum()),
              "v6_pos": int((lab[F] == 1)[m].sum()), "v6_neg": int((lab[F] == 0)[m].sum()), "v6_nan": int(lab[F].isna()[m].sum()),
              "v7_pos": int((new[F] == 1)[m].sum()), "v7_neg": int((new[F] == 0)[m].sum()), "v7_nan": int(new[F].isna()[m].sum()),
              "pe_amount_to_positive": amt[to_pos & m].value_counts().to_dict(), "pe_amount_to_uncertain": amt[to_unc & m].value_counts().to_dict()}
print(json.dumps(cnt, indent=1))

out = new.reset_index(); out.to_csv(A + "/labels/labels_disease18_v7_atel.csv", index=False)
out.to_csv(R + "/data/labels_disease18.csv", index=False)
nst.reset_index().to_csv(A + "/labels/labels_disease18_status_v7_atel.csv", index=False)
ch = pd.DataFrame({"volume": sp.volume.values, "split": sp.split.values, "fold": sp.fold.values, "status_v6": st[F].values,
                   "pe_amount": amt.values, "y_v6": lab[F].values, "y_v7": new[F].values, "status_v7": nst[F].values})[cand.values]
ch.to_csv(A + "/labels/changes_v7_atel.csv", index=False)
json.dump(cnt, open(A + "/labels/counts_v7_atel.json", "w"), indent=1)

aux = pd.read_csv(O + "/opt6_aux_traindev.csv").set_index("volume")
assert set(aux.index) == keepv
print("aux st_atelectasis vs status csv mismatches:", int((aux.loc[sp.volume, "st_" + F].values != st[F].values).sum()))
print("aux pe_amount vs master among candidates mismatches:",
      int((aux.loc[sp.volume[cand.values], "pe_amount"].fillna("not_stated").values != amt[cand].values).sum()))
aux.loc[sp.volume, "st_" + F] = nst[F].values
aux.reset_index().to_csv(R + "/opt6/data/opt6_aux_traindev.csv", index=False)
print("written")
