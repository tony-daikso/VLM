"""exploration: frequent lung sentences / terms in the target group (train unmentioned negatives with other lung disease)."""
import sys, re, collections
import pandas as pd, numpy as np
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *
M = pd.read_pickle(FA + "/work/master.pkl")
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
M["n_oth"] = M[["y_" + f for f in OTH]].fillna(0).sum(1)
tr = M[M.split == "train"]
tg = tr[(tr.y == 0) & (tr.neg_type == "unmentioned") & (tr.n_oth > 0)]
print("target", len(tg), "unmentioned", (tr.neg_type == "unmentioned").sum(), "pos", int((tr.y == 1).sum()))
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
cnt = collections.Counter(); wc = collections.Counter(); bi = collections.Counter()
for t in (tg.findings + " " + tg.impression):
    for s in re.split(r"(?<=[.;])\s+", t):
        s2 = re.sub(r"\d+([.,]\d+)?", "#", s.lower()).strip()
        if re.search(NEG, s2): continue
        if not re.search(r"lung|lobe|pulmon|bronch|pleur|parenchym|alveol|interstit|segment|emphysem|nodul|opacit|ground|consolid|atelect|fibro|densit|infiltr|septal|mosaic|apical|basal|lingul", s2): continue
        cnt[s2[:140]] += 1
        ws = re.findall(r"[a-z\-]+", s2)
        for w in set(ws): wc[w] += 1
        for a, b in set(zip(ws, ws[1:])): bi[a + " " + b] += 1
print("== top words"); print(", ".join(f"{w}:{c}" for w, c in wc.most_common(400)))
print("== top bigrams"); print(", ".join(f"{w}:{c}" for w, c in bi.most_common(500)))
print("== top sentences")
for s, c in cnt.most_common(150): print(c, "|", s)
