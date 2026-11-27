"""Extract lung findings (TAX) from Findings_EN + Impressions_EN for all train+dev cases in work/master.pkl.
Writes work/nc_flags.pkl (per case: f_<key> 1=asserted/hedged, h_<key> hedged-only, o_<key> old kw_sent rule), work/nc_hits.pkl (long),
tables/coverage_residual.csv (target-group lung sentences with no taxonomy hit, to extend the taxonomy)."""
import sys, re, collections
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/neg_comorbid/src")
from pt_common import *
from nc_common import *

M = pd.read_pickle(FA + "/work/master.pkl")
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
M["n_oth"] = M[["y_" + f for f in OTH]].fillna(0).sum(1)
TXT = M.findings + " \n " + M.impression
rows, hits = [], []
for v, t in TXT.items():
    r = extract(t)
    d = {"volume": v}
    for k in KEYS:
        st = [x[1] for x in r.get(k, [])]
        d["f_" + k] = int(any(x in ("pos", "hedge") for x in st))   # ddx / neg / org not counted
        d["h_" + k] = int(d["f_" + k] and not any(x == "pos" for x in st))
        d["n_" + k] = int(any(x == "neg" for x in st) and not d["f_" + k])
    old = extract_old(t)
    for k in KEYS:
        d["o_" + k] = int(k in old)
    rows.append(d)
    for k, L in r.items():
        for s, st in L:
            hits.append((v, k, st, s))
Fl = pd.DataFrame(rows).set_index("volume")
Fl.to_pickle(NC + "/work/nc_flags.pkl")
H = pd.DataFrame(hits, columns=["volume", "key", "status", "sentence"]); H.to_pickle(NC + "/work/nc_hits.pkl")
tr = M[M.split == "train"]
tg = tr[(tr.y == 0) & (tr.neg_type == "unmentioned") & (tr.n_oth > 0)].index
pos = tr[tr.y == 1].index
print("target", len(tg), "pos", len(pos))
S = pd.DataFrame({"zh": [ZHN[k] for k in KEYS],
                  "tg_new": [Fl.loc[tg, "f_" + k].sum() for k in KEYS], "tg_old": [Fl.loc[tg, "o_" + k].sum() for k in KEYS],
                  "tg_hedge": [Fl.loc[tg, "h_" + k].sum() for k in KEYS],
                  "pos_new": [Fl.loc[pos, "f_" + k].mean() for k in KEYS]}, index=KEYS)
print(S.to_string())
# residual: target lung sentences (non-negated) with no hit
cnt = collections.Counter()
for v in tg:
    for s0 in split_sent(TXT[v]):
        s = norm(s0)
        if not re.search(LUNGW, s) or any(RX[k].search(s) for k in KEYS):
            continue
        if re.search(r"\b(?:no|not|normal|natural|open)\b", s):
            continue
        cnt[re.sub(r"\d+([.,]\d+)?", "#", s)[:160]] += 1
R = pd.DataFrame(cnt.most_common(400), columns=["sentence", "n"]); R.to_csv(NC + "/tables/coverage_residual.csv", index=False)
print(R.head(120).to_string())
