"""Blind-reader set for 食道裂孔疝氣: suspected missed negatives (same rule as hh_audit group C, all of them) + 30 reported
positives (CNN near the subgroup median) + 30 low-score silent negatives; excludes the 43 audit-page cases (and their
patients).  Train only.  Same rendering as hh_audit.py but with NO case id in the image.  Writes audit/blind/img/B###.png,
audit/blind/key.csv (server only), audit/blind/batch_{1..5}.csv.  Labels are never changed."""
import sys, re, os, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *
from hh_quant import load

BL = FA + "/audit/blind/"; os.makedirs(BL + "img", exist_ok=True)
M = pd.read_pickle(FA + "/work/master.pkl").join(pd.read_pickle(FA + "/work/derived.pkl")[["rstyle"]])
M = M.join(pd.read_pickle(FA + "/work/quant_all.pkl")[["q_eso_distal_max_mm2"]])
cnn = pd.Series(np.nan, index=M.index)
for f in glob.glob(FA + "/work/cnn/scores_f*.pkl"):
    cnn = cnn.fillna(pd.read_pickle(f).oof)
M["cnn"] = cnn
tr = M[(M.split == "train") & M.cnn.notna() & M.q_eso_distal_max_mm2.notna()].copy()
cl = pd.read_csv(FA + "/tables/q3b_report_style_clusters.csv").set_index("文字風格群")
tr["oe"] = tr.rstyle.map(cl["觀察／預期"])
N = tr[tr.y == 0]
pct = lambda s, ref: np.searchsorted(np.sort(ref.values), s.values) / len(ref)
tr["cnn_pct_neg"] = pct(tr.cnn, N.cnn); tr["eso_pct_neg"] = pct(tr.q_eso_distal_max_mm2, N.q_eso_distal_max_mm2)
NEGW = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural|naturally)\b"
DIFF = [r"esophagectom|gastric pull|gastric tube|fundoplication|nissen|gastrectom|anastomo|gastric transposition|interposition",
        r"(esophag\w*|cardia)[^.]{0,80}(mass|tumou?r|malignan|neoplas|carcinoma|lesion|thicken)|(mass|tumou?r|carcinoma|lesion|thicken\w*)[^.]{0,60}(esophag|cardia)",
        r"achalasia|(esophag\w*)[^.]{0,60}(dilat|ectasi|enlarg|widen|distend|fluid|air[- ]fluid)",
        r"diaphragmatic hernia|bochdalek|morgagni|eventration|diaphragm[^.]{0,40}(elevat|high|defect)|elevat[^.]{0,40}diaphragm",
        r"nasogastric|ng tube|ng probe|feeding tube|gastrostomy"]
def has_dx(r):
    t = " ".join(x for x in re.split(r"(?<=[.;])\s+", (r.findings + " " + r.impression).lower()) if not re.search(NEGW, x))
    return any(re.search(p, t) for p in DIFF)
tr["dx"] = tr.apply(has_dx, axis=1)

used = pd.read_csv(FA + "/audit/cases.csv").volume
used_pat = set(M.loc[used, "patient_id"])
ok = ~tr.index.isin(used) & ~tr.patient_id.isin(used_pat)

# suspected missed: identical rule to hh_audit group C
dxpat = set(tr[tr.dx].patient_id)
C = tr[(tr.y == 0) & (tr.status == "unmentioned") & (tr.cnn_pct_neg >= .98) & (tr.eso_pct_neg >= .98) & ~tr.dx & ~tr.patient_id.isin(dxpat)]
C = C.assign(rk=C.cnn_pct_neg + C.eso_pct_neg).sort_values("rk", ascending=False).drop_duplicates("patient_id")
print("suspected pool", len(C), "after excluding audit-page cases", int(ok[C.index].sum()))
C = C[ok[C.index]]
taken = set(C.patient_id)

# positives: 10 per subgroup, CNN closest to the subgroup median (one scan per patient)
P = tr[(tr.y == 1) & ok]
pos = []
for nm, m in [("大型／混合型", (P.sizeg == "large") | (P.typeg == "parae")),
              ("滑動型或未寫大小", (P.sizeg == "nosize") & (P.typeg != "parae")),
              ("小型", (P.sizeg == "small") & (P.typeg != "parae"))]:
    G = P[m & ~P.patient_id.isin(taken)]
    G = G.assign(d=(G.cnn - G.cnn.median()).abs()).sort_values("d").drop_duplicates("patient_id").head(10)
    taken |= set(G.patient_id); pos.append(G.assign(sub=nm))
A = pd.concat(pos)
# low-score silent negatives, age >= 50 so age is not a give-away (suspected group median age ~66)
L = tr[(tr.y == 0) & (tr.status == "unmentioned") & (tr.cnn_pct_neg < .5) & (tr.eso_pct_neg < .5) & ~tr.dx & ok
       & ~tr.patient_id.isin(taken) & (tr.age >= 50)].drop_duplicates("patient_id").sample(30, random_state=0)

K = pd.concat([C.assign(group="suspected_missed", sub="報告沒提；CNN 與截面積皆在陰性前 2%"),
               A.assign(group="reported_positive"), L.assign(group="silent_low_negative", sub="報告沒提；CNN 與截面積皆在陰性後 50%（≥50 歲）")])
rng = np.random.default_rng(20261119)
K = K.iloc[rng.permutation(len(K))]
K["blind_id"] = [f"B{i + 1:03d}" for i in range(len(K))]
# batches: deal each group round-robin so every batch mixes all three
K["batch"] = 0
for g, d in K.groupby("group"):
    K.loc[d.index, "batch"] = (np.arange(len(d)) + rng.integers(5)) % 5 + 1
K["img"] = "img/" + K.blind_id + ".png"
key = K.reset_index().rename(columns={"volume": "case_id", "s": "current_score", "cnn": "cnn_oof", "q_eso_distal_max_mm2": "eso_distal_max_mm2"})
key[["blind_id", "batch", "case_id", "group", "sub", "cnn_oof", "current_score", "eso_distal_max_mm2", "cnn_pct_neg", "eso_pct_neg",
     "age", "sex", "fold", "status", "quotes"]].to_csv(BL + "key.csv", index=False)
for b in range(1, 6):
    key[key.batch == b].sort_values("blind_id")[["blind_id", "img"]].to_csv(BL + f"batch_{b}.csv", index=False)
print(pd.crosstab(key.batch, key.group, margins=True))


def wl(a):
    from scipy.ndimage import gaussian_filter
    a = gaussian_filter(a.astype(np.float32), 0.8)
    return np.clip((a - (40 - 200)) / 400, 0, 1)


def render(args):
    v, bid = args
    path = BL + "img/" + bid + ".png"
    if os.path.exists(path):
        return
    A_, Mk = load(v)
    eso = Mk == 15; sto = Mk == 6
    eb = int(np.where(eso.any((1, 2)))[0].min())
    zc = eb + int(np.argmax(eso[eb:eb + 20].sum((1, 2))))
    yy, xx = np.where(eso[zc]); cy, cx = int(round(yy.mean())), int(round(xx.mean()))
    H = 25
    def cut(arr, ax):
        if ax == "ax":
            sl = arr[zc][max(cy - H, 0):cy + H, max(cx - H, 0):cx + H]
        elif ax == "cor":
            sl = arr[:, cy, :][max(zc - H, 0):zc + H, max(cx - H, 0):cx + H]
        else:
            sl = arr[:, :, cx][max(zc - H, 0):zc + H, max(cy - H, 0):cy + H]
        return sl[::-1, ::-1]
    fig, axs = plt.subplots(2, 3, figsize=(9, 6.2), facecolor="black")
    for j, (ax, nm) in enumerate([("ax", "axial"), ("cor", "coronal"), ("sag", "sagittal")]):
        im = wl(cut(A_, ax)); e = cut(eso, ax); s = cut(sto, ax)
        for i in range(2):
            a = axs[i, j]; a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="bilinear"); a.axis("off")
            if i == 1:
                if e.any(): a.contour(e, levels=[.5], colors="#ff5a4e", linewidths=1.2)
                if s.any(): a.contour(s, levels=[.5], colors="#3ddc84", linewidths=1.2)
            a.set_title(f"{nm}{' + mask' if i else ''}", color="white", fontsize=9)
    fig.text(.01, .005, f"{bid}   red = TS esophagus, green = TS stomach   W400/L40, 3 mm, display smoothing sigma 0.8 voxel   "
                        f"axial/coronal: patient right on viewer left; sagittal: anterior on left", color="#bbbbbb", fontsize=7.5)
    fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(path, dpi=80, facecolor="black"); plt.close(fig)


with Pool(4) as p:
    p.map(render, list(zip(key.case_id, key.blind_id)), chunksize=4)
print("rendered", len(glob.glob(BL + "img/*.png")))
