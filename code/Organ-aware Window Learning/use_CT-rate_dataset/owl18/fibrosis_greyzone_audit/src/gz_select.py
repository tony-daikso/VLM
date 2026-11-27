#!/usr/bin/env python3
"""fibrosis_greyzone_audit — step 1: case selection (TRAIN split only, CPU).

Grey zone = labels_fib3_v1 grey_atel==True (negatives whose report mentions only linear/plate/subsegmental/band atelectasis).
Score = fibrosis_mil full_c1 stack OOF P(明顯) (stack_oof.npz column 2; LogisticRegression classes_ = [0,1,2] = 陰性/輕微/明顯).
Strata (grey, train): 12 random from the top 10 % of P(明顯), 6 random from the middle (45-55th pct), 6 random from the bottom 10 %.
Teaching: 4 明顯 (ild/distort subgroup, P(明顯) top quartile of that subgroup), 4 輕微 (band/scar subgroup, report without
          bronchiectasis/traction/honeycomb/distortion/interstitial/reticular words, v6 location upper only (classic apical scar),
          P(陰性) bottom half),
          4 陰性 (neg_type absent_整體正常句, not grey, P(明顯) bottom 10 %).
Seed 20261118; one case per patient across the whole page.  dev / test_locked / official valid never touched.
-> work/selection.csv (+ report sentences, v6 quotes, lobe words) and cases.csv"""
import re

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
OUT = O + "/fibrosis_greyzone_audit"
SEED = 20261118

L = pd.read_csv(O + "/fibrosis_3class/labels_fib3_v1.csv").set_index("volume")
L = L[L.split == "train"]
assert set(L.index.str.split("_").str[0]) == {"train"}
z = np.load(O + "/fibrosis_mil/runs/full_c1/stack_oof.npz", allow_pickle=True)
P = pd.DataFrame(z["P"], index=z["vol"], columns=["p0", "p1", "p2"])
L = L.join(P, how="inner")
M = pd.read_pickle(O + "/fibrosis_analysis/work/master.pkl").reindex(L.index)
rng = np.random.default_rng(SEED)
used_pat = set()


def pick(df, n, label):
    df = df.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    out = []
    for v, r in df.iterrows():
        if r.patient_id in used_pat:
            continue
        used_pat.add(r.patient_id); out.append(v)
        if len(out) == n:
            break
    assert len(out) == n, (label, len(out))
    x = L.loc[out].copy(); x["stratum"] = label
    return x.sort_values("p2", ascending=False)


G = L[L.grey_atel]
q = G.p2.quantile([.10, .45, .55, .90])
sel = [pick(G[G.p2 >= q[.90]], 12, "灰區｜P(明顯) 最高"),
       pick(G[(G.p2 >= q[.45]) & (G.p2 <= q[.55])], 6, "灰區｜P(明顯) 中間"),
       pick(G[G.p2 <= q[.10]], 6, "灰區｜P(明顯) 最低")]
ov = L[(L.fib3 == 2) & L.pos_subgroup.isin(["ild", "distort"])]
sel.append(pick(ov[ov.p2 >= ov.p2.quantile(.75)], 4, "教學範例｜明顯纖維化"))
SEV = M.quotes.fillna("").str.cat(M.findings.fillna("") + " " + M.impression.fillna(""), sep=" ").str.contains(
    r"bronchiect|traction|tractional|honeycomb|distortion|interstitial|reticul", case=False)
mi = L[(L.fib3 == 1) & L.pos_subgroup.isin(["band", "scar"]) & ~SEV & M.loc_upper & ~M.loc_lower & ~M.loc_middle]
sel.append(pick(mi[mi.p0 <= mi.p0.quantile(.5)], 4, "教學範例｜輕微疤痕或條帶"))
ng = L[(L.fib3 == 0) & ~L.grey_atel & (L.neg_type == "absent_整體正常句")]
sel.append(pick(ng[ng.p2 <= ng.p2.quantile(.10)], 4, "教學範例｜陰性（報告寫肺正常）"))
S = pd.concat(sel)
S.insert(0, "no", np.arange(1, len(S) + 1))

# report text: atelectasis / fibrosis sentences + v6 quotes + location words
ATEL = re.compile(r"atelecta", re.I)
FIBK = re.compile(r"fibro|scar|sequela|band|reticul|honeycomb|traction|distortion|interstitial|parenchymal (density|densities)", re.I)
NORM = re.compile(r"(lung|parenchym|aerat).{0,60}(normal|natural|no (mass|infiltrat|nodul|active))|no (mass|infiltrat).{0,40}lung", re.I)


def sents(t):
    return [s.strip() for s in re.split(r"(?<=[.])\s+", str(t)) if s.strip()]


def loc_words(t):
    t = t.lower()
    u = bool(re.search(r"upper lobe|apex|apical|apices|apicoposterior", t))
    lo = bool(re.search(r"lower lobe|basal|bases|base of|basilar|diaphragm|posterobasal|laterobasal", t))
    mid = bool(re.search(r"middle lobe|lingula", t))
    return ("上" if u else "") + ("中" if mid else "") + ("下" if lo else "")


rows = []
for v, r in S.iterrows():
    m = M.loc[v]
    ss = sents(m.findings) + sents(m.impression)
    if r.stratum.startswith("灰區"):
        rel = [s for s in ss if ATEL.search(s)]
    elif "陰性" in r.stratum:
        rel = [s for s in ss if NORM.search(s)][:2]
    else:
        rel = [s for s in ss if FIBK.search(s)]
    seen = set(); rel = [s for s in rel if not (s.lower() in seen or seen.add(s.lower()))][:4]
    quotes = [x for x in str(m.quotes).split(" || ") if x.strip() and x != "nan"]
    rows.append(dict(volume=v, sentences=" ||| ".join(rel), v6_quotes=" ||| ".join(quotes), v6_status=m.status, v6_lobes=m.lobes,
                     rep_loc=loc_words(" ".join(rel + quotes)), sex=m.sex))
T = pd.DataFrame(rows).set_index("volume")
S = S.join(T[["sentences", "v6_quotes", "v6_status", "v6_lobes", "rep_loc"]])
S.to_csv(OUT + "/work/selection.csv")
cols = ["no", "stratum", "patient_id", "fold", "age", "sex", "fib3_name", "pos_subgroup", "neg_type", "grey_atel", "p0", "p1", "p2", "rep_loc"]
S[cols].to_csv(OUT + "/cases.csv", float_format="%.4f")
print("grey quantiles of P(明顯):", q.round(3).to_dict(), "n grey", len(G), "argmax==2", float((G[["p0", "p1", "p2"]].values.argmax(1) == 2).mean()))
print(S.groupby("stratum").agg(n=("p2", "size"), p2min=("p2", "min"), p2max=("p2", "max"), age=("age", "median")))
print("patients unique:", S.patient_id.is_unique)
