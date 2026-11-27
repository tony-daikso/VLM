"""verify_paracardiac: is 'paracardiac passive atelectasis without effusion' (G1) small (like mild, G4) or real lobar volume loss (G3)?
CPU only; reuses step-A lobe features (work/lobe_feats.jsonl) + vp_feats.jsonl (paracardiac LUL/RML density) + existing scores.
Groups (report-text rules, descriptive only; NO label/definition is changed):
  G1  atel3=2, no effusion, passive/compressive reason, paracardiac / RML medial / lingula wording   (G1a only paracardiac, G1b + other site)
  G2  atel3=2, no effusion, passive/compressive reason, not paracardiac  (osteophyte-compression flagged)
  G3  atel3=2, no effusion, lobar / segmental / collapse / marked volume loss (non-passive reason)
  G4  atel3=1, no effusion (sub-groups by atel3 reason)
  G5  atel3=0, no effusion
train = main; dev = direction only.  Age: percentile within G5 (train) of the same 5-year age bin; age-matched AUROC +-2 y.
test_locked / official valid are never read."""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import auroc, matched_auc, fmt  # noqa: E402

W = "/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img"
V = W + "/verify_paracardiac"
AR = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel/atel3"
LOBES = ["LUL", "LLL", "RUL", "RML", "RLL"]
PAS = {"detail type＝passive_compressive", "字眼：被動／壓迫性"}
PARA = (r"paracardiac|pericardiac|cardiophrenic|middle lobe medial|medial segment of (?:the )?(?:right )?(?:lung )?middle lobe|"
        r"medial (?:segment )?(?:of the )?(?:right lung )?middle|lingul|adjacent to the heart|heart")
LING = r"(?:left lung )?(?:upper lobe )?(?:inferior |superior )?lingul\w*(?: segments?)?|(?:right lung )?middle lobe medial(?: segments?)?|medial segments? of (?:the )?(?:right )?(?:lung )?middle lobe|paracardiac(?: areas?)?"
OTHER = r"lower lob|basal|basilar|posterobasal|superior segment|dependent|posterior|apical|apex|lateral segment|anterior segment|upper lob|both lungs|bilateral"

L = pd.read_csv(AR + "/labels_atel3_v1.csv", index_col="volume")
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").reindex(L.index)
L["pe"] = M.y_pleural_effusion.values; L["quotes"] = M.quotes.fillna("").values
txt = (M.findings.fillna("") + " " + M.impression.fillna("")).str.lower()
q = L.quotes.str.lower()
nope = (L.pe != 1).values
a3 = L.atel3.values
pas = L.reason.isin(PAS).values
para = q.str.contains(PARA).values
q_rest = q.str.replace(LING, " ", regex=True)
other = q_rest.str.contains(OTHER).values
osteo = (q.str.contains("osteophyt") | txt.str.contains(r"osteophyt[^.]{0,150}atelect|atelect[^.]{0,150}osteophyt")).values

G = pd.Series("", index=L.index)
sev_np = (a3 == 2) & nope
G[sev_np & pas & para & ~other] = "G1a"
G[sev_np & pas & para & other] = "G1b"
G[sev_np & pas & ~para] = "G2"
G[sev_np & ~pas] = "G3"
G[(a3 == 1) & nope] = "G4"
G[(a3 == 0) & nope] = "G5"
L["G"] = G.values
L["G1"] = L.G.isin(["G1a", "G1b"])
L["osteo"] = osteo

# ------------------------------------------------------------------ features
rows = [json.loads(l) for l in open(W + "/work/lobe_feats.jsonl")]
F = pd.DataFrame([r for r in rows if "error" not in r]).set_index("volume").reindex(L.index)
vrows = []
for l in open(V + "/work/vp_feats.jsonl"):
    try:
        r = json.loads(l)
    except Exception:
        continue
    if "error" not in r:
        vrows.append(r)
VF = pd.DataFrame(vrows).set_index("volume").reindex(L.index)
trm = (L.split == "train").values; dvm = (L.split == "dev").values
vol = F[[f"{l}_vol" for l in LOBES]].values.astype(float)
tot = vol.sum(1); Lv = vol[:, :2].sum(1); Rv = vol[:, 2:].sum(1)
fr = vol / tot[:, None]
ips = np.c_[vol[:, :2] / Lv[:, None], vol[:, 2:] / Rv[:, None]]
rel = fr / np.nanmedian(fr[trm], 0); reli = ips / np.nanmedian(ips[trm], 0)   # same label-free normalisation as a_eval.py
fs = F[[f"{l}_fsolid" for l in LOBES]].values.astype(float)
X = pd.DataFrame(index=L.index)
X["RML_ipsfrac"] = ips[:, 3]; X["RML_frac"] = fr[:, 3]; X["RML_f500"] = F.RML_f500; X["RML_f100"] = F.RML_f100
X["LUL_ipsfrac"] = ips[:, 0]; X["LUL_frac"] = fr[:, 0]; X["LUL_f500"] = F.LUL_f500; X["LUL_f100"] = F.LUL_f100
X["RML_nh_f500"] = VF.RML_nh_f500; X["RML_nh_f100"] = VF.RML_nh_f100
X["LUL_nh_f500"] = VF.LUL_nh_f500; X["LUL_nh_f100"] = VF.LUL_nh_f100
X["LUL_lowant_f500"] = VF.LUL_lowant_f500; X["LUL_lowant_f100"] = VF.LUL_lowant_f100
X["LUL_low_f500"] = VF.LUL_low_f500
X["ipsrel_min"] = reli.min(1); X["rel_min"] = rel.min(1)
X["collapse_idx_max"] = np.nanmax(fs * np.clip(1.5 - rel, 0, None), 1)
X["max_f500"] = F[[f"{l}_f500" for l in LOBES]].max(1)
S = pd.read_csv(W + "/work/b_scores_p1.csv", index_col="volume").reindex(L.index)
A_ = pd.read_csv(W + "/work/a_scores.csv", index_col="volume").reindex(L.index)
X["score_v6"] = A_.s_old; X["score_R3_sev"] = A_.r3_p2; X["score_best_stack"] = S["stkSev_base+lobe(same rows)_sev"]
NAMES = {"RML_ipsfrac": "中葉佔右肺比例", "RML_frac": "中葉佔全肺比例", "RML_f500": "中葉 >−500 比例", "RML_f100": "中葉 >−100 比例",
         "LUL_ipsfrac": "左上葉佔左肺比例", "LUL_frac": "左上葉佔全肺比例", "LUL_f500": "左上葉 >−500 比例", "LUL_f100": "左上葉 >−100 比例",
         "RML_nh_f500": "中葉近心臟 15 mm >−500", "RML_nh_f100": "中葉近心臟 15 mm >−100",
         "LUL_nh_f500": "左上葉近心臟 15 mm >−500（舌葉近似）", "LUL_nh_f100": "左上葉近心臟 15 mm >−100（舌葉近似）",
         "LUL_lowant_f500": "左上葉下前 1/4 >−500（舌葉近似）", "LUL_lowant_f100": "左上葉下前 1/4 >−100（舌葉近似）",
         "LUL_low_f500": "左上葉下半 >−500", "ipsrel_min": "最小葉相對體積（同側）", "rel_min": "最小葉相對體積（全肺）",
         "collapse_idx_max": "collapse_idx_max", "max_f500": "最緻密葉 >−500 比例",
         "score_v6": "v6 分數 s", "score_R3_sev": "R3 P(嚴重)", "score_best_stack": "最佳堆疊分數"}
FEATS = list(NAMES)

# ------------------------------------------------------------------ age-adjusted percentile vs G5 (train) in the same 5-y bin
age = L.age.values.astype(float)
abin = np.floor(age / 5)
ref = trm & (L.G.values == "G5")
P = pd.DataFrame(index=L.index, columns=FEATS, dtype=float)
for c in FEATS:
    v = X[c].values.astype(float); out = np.full(len(v), np.nan)
    for b in np.unique(abin[~np.isnan(abin)]):
        rb = ref & (abin == b) & ~np.isnan(v)
        if rb.sum() < 30:   # small bins: widen to +-1 bin
            rb = ref & (np.abs(abin - b) <= 1) & ~np.isnan(v)
        srt = np.sort(v[rb]); m = (abin == b) & ~np.isnan(v)
        out[m] = (np.searchsorted(srt, v[m], "left") + np.searchsorted(srt, v[m], "right")) / 2 / len(srt) * 100
    P[c] = out

# ------------------------------------------------------------------ tables
GROUPS = [("G1", lambda d: d.G1), ("G1a", lambda d: d.G == "G1a"), ("G1b", lambda d: d.G == "G1b"), ("G2", lambda d: d.G == "G2"),
          ("G3", lambda d: d.G == "G3"), ("G4", lambda d: d.G == "G4"), ("G5", lambda d: d.G == "G5")]
G4SUB = ["線狀", "盤狀／帶狀", "亞節段", "只寫 atelectasis（未寫範圍）", "纖維性塌陷", "dependent／低通氣", "其他"]
for s_ in G4SUB:
    GROUPS.append((f"G4:{s_}", lambda d, s_=s_: (d.G == "G4") & (d.reason == s_)))


def mi(v):
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "–"
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    return f"{md:.3f} [{q1:.3f}, {q3:.3f}]"


cnt = []
for split, msk in (("train", trm), ("dev", dvm)):
    d = L[msk]
    for g, fn in GROUPS:
        m = fn(d).values
        cnt.append({"split": split, "組": g, "n": int(m.sum()), "年齡中位數": float(np.nanmedian(d.age.values[m])) if m.any() else np.nan,
                    "骨刺字眼": int((m & d.osteo.values).sum())})
C = pd.DataFrame(cnt); C.to_csv(V + "/tables/t1_group_counts.csv", index=False)
print(C.to_string())
ost = []
for split, msk in (("train", trm), ("dev", dvm)):
    d = L[msk]
    for g in ["G1a", "G1b", "G2", "G3"]:
        ost.append({"split": split, "組": g, "骨刺字眼例數": int(((d.G == g) & d.osteo).sum())})
    ost.append({"split": split, "組": "全部嚴重（含積液）", "骨刺字眼例數": int(((d.atel3 == 2) & d.osteo).sum())})
pd.DataFrame(ost).to_csv(V + "/tables/t1b_osteophyte.csv", index=False)
print(pd.DataFrame(ost).to_string())

med = []; pct = []
for split, msk in (("train", trm), ("dev", dvm)):
    d = L[msk]; Xd = X[msk]; Pd = P[msk]
    for c in FEATS:
        r = {"split": split, "特徵": NAMES[c]}; rp = {"split": split, "特徵": NAMES[c]}
        for g, fn in GROUPS:
            m = fn(d).values
            r[g] = mi(Xd[c].values[m].astype(float))
            rp[g] = float(np.nanmedian(Pd[c].values[m])) if m.any() else np.nan
        med.append(r); pct.append(rp)
MED = pd.DataFrame(med); MED.to_csv(V + "/tables/t2_feature_median_iqr.csv", index=False)
PCT = pd.DataFrame(pct); PCT.to_csv(V + "/tables/t3_age_adjusted_percentile.csv", index=False, float_format="%.1f")

# AUROC: first group as 'positive' (value higher in first group -> > .5), raw direction; age-matched +-2 y between the two groups
COMP = [("G1", "G3"), ("G1", "G4"), ("G1", "G5"), ("G3", "G5"), ("G4", "G5"), ("G1a", "G4"), ("G1a", "G3"), ("G1b", "G4"), ("G1b", "G3"),
        ("G2", "G4"), ("G2", "G3")]
gm = dict(GROUPS)
au = []
for split, msk in (("train", trm), ("dev", dvm)):
    d = L[msk]; Xd = X[msk]
    for a, b in COMP:
        ma, mb = gm[a](d).values, gm[b](d).values
        y = np.where(ma, 1, np.where(mb, 0, np.nan))
        for c in FEATS:
            v = Xd[c].values.astype(float)
            au.append({"split": split, "比較": f"{a} 對 {b}", "特徵": NAMES[c], "n1": int(ma.sum()), "n0": int(mb.sum()),
                       "AUROC": auroc(y, v), "年齡配對": matched_auc(y, v, d.age.values) if split == "train" else np.nan})
AU = pd.DataFrame(au); AU.to_csv(V + "/tables/t4_auroc.csv", index=False, float_format="%.3f")

# position of G1 between G4 (0) and G3 (1) on the age-adjusted percentile scale
KEY = ["RML_ipsfrac", "RML_f500", "RML_f100", "LUL_ipsfrac", "LUL_f500", "LUL_nh_f500", "LUL_lowant_f500", "RML_nh_f500", "ipsrel_min",
       "collapse_idx_max", "max_f500"]
pos = []
for g in ["G1", "G1a", "G1b", "G2"]:
    for c in KEY:
        r = PCT[(PCT.split == "train") & (PCT["特徵"] == NAMES[c])].iloc[0]
        den = r["G3"] - r["G4"]
        pos.append({"組": g, "特徵": NAMES[c], "G4 百分位": r["G4"], g + " 百分位": r[g], "G3 百分位": r["G3"],
                    "位置（0＝像 G4，1＝像 G3）": (r[g] - r["G4"]) / den if abs(den) > 3 else np.nan})
POS = pd.DataFrame(pos); POS.to_csv(V + "/tables/t5_position_G4_to_G3.csv", index=False, float_format="%.2f")

# random 10 G1 quotes (train)
g1 = L[trm & L.G1.values]
smp = g1.sample(10, random_state=0)
smp[["G", "age", "reason", "quotes"]].assign(quotes=smp.quotes.str.slice(0, 400)).to_csv(V + "/tables/t6_G1_random10_quotes.csv")
# also G2 osteophyte examples
g2o = L[trm & (L.G.values == "G2") & L.osteo.values]
g2o[["G", "age", "reason", "quotes"]].assign(quotes=g2o.quotes.str.slice(0, 300)).to_csv(V + "/tables/t7_osteophyte_quotes.csv")
X.assign(G=L.G, split=L.split, osteo=L.osteo).loc[L.G != ""].to_csv(V + "/work/vp_group_features.csv", float_format="%.5f")

pd.set_option("display.width", 250)
print(MED[MED.split == "train"][["特徵", "G1", "G1a", "G1b", "G2", "G3", "G4", "G5"]].to_string())
print(PCT[PCT.split == "train"][["特徵", "G1", "G1a", "G1b", "G2", "G3", "G4", "G5"]].round(1).to_string())
print(AU[(AU.split == "train") & AU["比較"].isin(["G1 對 G3", "G1 對 G4", "G1 對 G5", "G3 對 G5", "G4 對 G5"])].pivot(index="特徵", columns="比較", values="AUROC").round(3).to_string())
print(AU[(AU.split == "train") & AU["比較"].isin(["G1 對 G3", "G1 對 G4", "G1 對 G5"])].pivot(index="特徵", columns="比較", values="年齡配對").round(3).to_string())
print(POS.groupby("組")["位置（0＝像 G4，1＝像 G3）"].median())
print(POS[POS["組"] == "G1"].round(2).to_string())
print(AU[(AU.split == "dev") & AU["比較"].isin(["G1 對 G3", "G1 對 G4", "G1 對 G5"])].pivot(index="特徵", columns="比較", values="AUROC").round(3).to_string())
for _, r in smp.iterrows():
    print(r.G, int(r.age), "|", r.quotes[:300])
print("osteophyte G2 examples:")
for _, r in g2o.head(8).iterrows():
    print(r.G, int(r.age), "|", r.quotes[:250])
