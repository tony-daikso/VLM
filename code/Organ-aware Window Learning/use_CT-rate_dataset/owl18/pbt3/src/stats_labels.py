"""pbt3 label statistics: group counts / proportions per version and split, possible-reason counts (overlap + exclusive),
age and kernel distribution per group.  Writes tables/*.csv.  Reads labels/pbt3_labels.csv only."""
import os
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/pbt3/labels")

P = "/media/daikso/Tony/CT-rate/owl18/pbt3"
T = P + "/tables/"; os.makedirs(T, exist_ok=True)
o = pd.read_csv(P + "/labels/pbt3_labels.csv")
ZH = {2: "確定", 1: "可能", 0: "陰性"}

# 1. counts per version
rows = []
for split in ["train", "dev"]:
    s = o[o.split == split]; n = len(s)
    rows.append(dict(version="L0", split=split, 確定=int((s.y_L0 == 1).sum()), 可能=int(s.y_L0.isna().sum()), 陰性=int((s.y_L0 == 0).sum()), n=n))
    for v in ("y3_L1", "y3_L2", "y3_L3"):
        rows.append(dict(version=v[3:], split=split, **{ZH[k]: int((s[v] == k).sum()) for k in (2, 1, 0)}, n=n))
C = pd.DataFrame(rows)
for k in ("確定", "可能", "陰性"):
    C[k + "_%"] = (100 * C[k] / C.n).round(1)
C.to_csv(T + "t1_counts_by_version.csv", index=False)
print(C.to_string(), "\n")

# 2. possible reasons (L1 and L2), overlap counts and exclusive (first reason in priority)
PRI = ["pos_loc_only", "pos_caliber", "pos_other", "v6_uncertain", "bronchiectasis", "tib_centrilobular", "bronchitis", "mosaic_or_sad",
       "peri_infilt", "mucus", "implicit_wording", "edema_pattern", "L2_emphysema"]
rr = []
for split in ["train", "dev"]:
    for ver in ("L1", "L2"):
        s = o[(o.split == split) & (o["y3_" + ver] == 1)]
        rs = s.possible_reasons.fillna("").str.split(";")
        rs = rs.map(lambda L: [x for x in L if x and (ver == "L2" or x != "L2_emphysema")])
        first = rs.map(lambda L: min(L, key=PRI.index) if L else "")
        only = rs.map(lambda L: L[0] if len(L) == 1 else "")
        for k in PRI:
            if ver == "L1" and k == "L2_emphysema":
                continue
            rr.append(dict(version=ver, split=split, reason=k, n_any=int(rs.map(lambda L: k in L).sum()),
                           n_only_this=int((only == k).sum()), n_exclusive_priority=int((first == k).sum()), n_possible=len(s)))
        nrs = rs.map(len)
        rr.append(dict(version=ver, split=split, reason="(#reasons ≥2)", n_any=int((nrs >= 2).sum()), n_possible=len(s)))
    s = o[(o.split == split) & (o.y3_L3 == 1)]
    rs = s.possible_reasons_L3.fillna("").str.split(";").map(lambda L: [x for x in L if x])
    import rules as R
    for k in ["pos_loc_only", "pos_caliber", "pos_other", "v6_uncertain"] + R.L3_KEYS:
        rr.append(dict(version="L3", split=split, reason=k, n_any=int(rs.map(lambda L: k in L).sum()),
                       n_only_this=int(rs.map(lambda L: L == [k]).sum()), n_possible=len(s)))
    rr.append(dict(version="L3", split=split, reason="(#reasons ≥2)", n_any=int((rs.map(len) >= 2).sum()), n_possible=len(s)))
Rr = pd.DataFrame(rr); Rr["pct_of_possible_any"] = (100 * Rr.n_any / Rr.n_possible).round(1)
Rr.to_csv(T + "t2_possible_reasons.csv", index=False)
print(Rr.to_string(), "\n")

# 3. age per group
ar = []
for split in ["train", "dev"]:
    for ver in ("y3_L1", "y3_L2", "y3_L3"):
        for k in (2, 1, 0):
            a = o[(o.split == split) & (o[ver] == k)].age
            ar.append(dict(version=ver[3:], split=split, group=ZH[k], n=len(a), mean=round(a.mean(), 1), sd=round(a.std(), 1),
                           median=a.median(), q25=a.quantile(.25), q75=a.quantile(.75), pct_ge60=round(100 * (a >= 60).mean(), 1)))
    s = o[o.split == split]
    for nt, g in s.groupby("neg_type"):
        a = g.age; ar.append(dict(version="neg_type", split=split, group=nt, n=len(a), mean=round(a.mean(), 1), sd=round(a.std(), 1),
                                  median=a.median(), q25=a.quantile(.25), q75=a.quantile(.75), pct_ge60=round(100 * (a >= 60).mean(), 1)))
A = pd.DataFrame(ar); A.to_csv(T + "t3_age_by_group.csv", index=False); print(A.to_string(), "\n")

# 4. kernel per group (top kernels, rest = other); column % within group, and positive-rate per kernel
top = o.kernel.value_counts().index[:8]
o["kern"] = np.where(o.kernel.isin(top), o.kernel, "other")
kr = []
for split in ["train", "dev"]:
    for ver in ("y3_L1", "y3_L2", "y3_L3"):
        s = o[o.split == split]
        ct = pd.crosstab(s.kern, s[ver].map(ZH))
        pct = (100 * ct / ct.sum()).round(1)
        rowp = (100 * ct.div(ct.sum(1), axis=0)).round(1)
        for kn in ct.index:
            kr.append(dict(version=ver[3:], split=split, kernel=kn, n=int(ct.loc[kn].sum()),
                           **{f"{g}_n": int(ct.loc[kn].get(g, 0)) for g in ("確定", "可能", "陰性")},
                           **{f"{g}_colpct": pct.loc[kn].get(g, 0) for g in ("確定", "可能", "陰性")},
                           **{f"{g}_rowpct": rowp.loc[kn].get(g, 0) for g in ("確定", "可能", "陰性")}))
K = pd.DataFrame(kr); K.to_csv(T + "t4_kernel_by_group.csv", index=False)
print(K[(K.version == "L1")].to_string(), "\n")

# 5. flags within 確定 + neg_type within groups
F = []
for split in ["train", "dev"]:
    s = o[(o.split == split) & (o.y3_L1 == 2)]
    F.append(dict(split=split, n_確定=len(s), mild=int(s.mild.sum()), clear=int(s.clear.sum()), mild_and_clear=int((s.mild & s.clear).sum()),
                  sev_mild_only=int((s.sev_words == "mild_only").sum()), sev_severe_only=int((s.sev_words == "severe_only").sum()),
                  sev_both=int((s.sev_words == "both").sum()), sev_none=int((s.sev_words == "none").sum())))
pd.DataFrame(F).to_csv(T + "t5_definite_flags.csv", index=False); print(pd.DataFrame(F).to_string())
N = pd.crosstab([o.split, o.neg_type], o.y3_L1.map(ZH)); N.to_csv(T + "t6_negtype_by_group_L1.csv"); print(N)

# 7. L1 vs L3 overlap among unmentioned + how much of L1-possible enters ONLY via mosaic/SAD and/or edema pattern
u = o[o.neg_type == "unmentioned"]
X = []
for split in ["train", "dev"]:
    g = u[u.split == split]; l1 = g.y3_L1 == 1; l3 = g.y3_L3 == 1
    rs = g.possible_reasons.fillna("").str.split(";").map(lambda L: {x for x in L if x and x != "L2_emphysema"})
    via = lambda S: rs.map(lambda r: len(r) > 0 and r <= S)
    X.append(dict(split=split, unmentioned=len(g), L1_possible=int(l1.sum()), L3_possible=int(l3.sum()), both=int((l1 & l3).sum()),
                  L1_only=int((l1 & ~l3).sum()), L3_only=int((l3 & ~l1).sum()),
                  L1_only_via_mosaic_or_sad=int(via({"mosaic_or_sad"}).sum()), L1_only_via_edema=int(via({"edema_pattern"}).sum()),
                  L1_only_via_mosaic_and_or_edema=int(via({"mosaic_or_sad", "edema_pattern"}).sum()),
                  L1_possible_unmentioned_total=int(l1.sum())))
X = pd.DataFrame(X); X.to_csv(T + "t7_L1_vs_L3_unmentioned.csv", index=False); print(X.T)
