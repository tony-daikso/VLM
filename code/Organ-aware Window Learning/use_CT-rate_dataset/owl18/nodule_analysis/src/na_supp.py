"""Supplementary: (a) rule-based composition of the detector-positive / label-negative pools + residual listing,
(b) listing of reported >=10 mm nodules with no detection, (c) small-model retraining experiments (label handling), train OOF + dev."""
import re, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
O = Path("/media/daikso/Tony/CT-rate/owl18"); A = O / "nodule_analysis"; W = A / "work"; TB = A / "tables"
M = pd.read_pickle(W / "master_det.pkl"); C = pd.read_pickle(W / "comps.pkl")
L = C[(C.src == "comps") & (C.lobe > 0)]
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
OPAC = r"consolidat|ground[- ]glass|ground glass|frosted|atelecta|pneumon|infiltrat|crazy|covid|effusion|opacit|density increase|densities"
NOD = r"nodul|mass|lesion|granulom|metasta|tumou?r"
txt = lambda d: (d.findings + " " + d.impression).str.lower()

# (a) pools
rows = []
for nm, d in (("absent", tr[tr.status == "absent"]), ("unmentioned", tr[tr.status == "unmentioned"]),
              ("present", tr[tr.status == "present"])):
    for g, m in (("全部", np.ones(len(d), bool)), ("偵測器 ≥8 mm 高信心", (d.d_hc8 > 0).values), ("偵測器無 ≥3 mm", (d.d_n3 == 0).values)):
        s = d[m]
        rows.append(dict(label=nm, det_group=g, n=len(s), opacity_words=txt(s).str.contains(OPAC).mean(),
                         consolid_ggo=txt(s).str.contains(r"consolidat|ground[- ]glass|frosted|crazy|pneumon|infiltrat").mean(),
                         atelect_effusion=txt(s).str.contains(r"atelecta|effusion").mean(),
                         mean_comps_ge3=s.d_n3.mean()))
P = pd.DataFrame(rows); P.to_csv(TB / "q2_pool_composition.csv", index=False)
print(P.round(3).to_string())
res = tr[tr.status.isin(["absent", "unmentioned"]) & (tr.d_hc8 > 0) & ~txt(tr).str.contains(OPAC)]
print("\n## residual det>=8mm, label-negative, NO opacity words:", len(res))
KW = r"nodul|mass|lesion|opacit|granulom|calcif|plaque|lymph|atelect|consolid|ground|densit|metasta|scar|fibro|band|cyst|bulla|bronch|emphys"
sents = lambda t: [x.strip() for x in re.split(r"(?<=[.;])\s+", t) if re.search(KW, x, re.I)]
def dump(df, n):
    for i, r in df.head(n).iterrows():
        cc = L[L.id == i].sort_values("eqd_mm", ascending=False).head(3)
        print(f"\n=== {i} | {r.status} {r.size_bin} rep_mm={r.rep_mm} atten={r.atten} lobes={r.rep_lobes} k={r.kcat} R3={r.s_R3:.2f}")
        print("  Q:", r.quotes[:300])
        for _, c in cc.iterrows():
            print(f"  COMP eqd={c.eqd_mm:.1f} ext={c.ext_max_mm:.1f} pmean={c.pmean:.2f} hu={c.hu_mean:.0f}/{c.hu_max:.0f} {c.lobe_name}")
        print("  F:", " | ".join(sents(r.findings))[:900])
        print("  I:", " | ".join(sents(r.impression))[:400])
dump(res.sample(min(12, len(res)), random_state=1), 12)
# (b) reported >=10 mm, no detection >=3 mm (train)
b = tr[(tr.status == "present") & (tr.rep_mm >= 10) & (tr.d_n3 == 0)]
print("\n## reported >=10 mm but detector nothing >=3 mm:", len(b), "of", int(((tr.status == "present") & (tr.rep_mm >= 10)).sum()))
dump(b, 20)
b5 = tr[(tr.status == "present") & (tr.rep_mm >= 5) & (tr.rep_mm < 10) & (tr.d_n3 == 0)]
print("\n## reported 5-9 mm, detector nothing >=3 mm:", len(b5))

# (c) retraining experiments
F = pd.read_csv(O / "nodule_feats/features_pilot.csv", index_col=0).reindex(M.index)
sn = [c for c in F.columns if c.startswith(("nod_", "n03_", "nx_"))]
st = pd.concat([pd.read_csv(O / "owl_probe/full/calibrated/scores_train_oof_prob.csv", index_col=0),
                pd.read_csv(O / "owl_probe/full/calibrated/scores_dev_prob.csv", index_col=0)]).reindex(M.index)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
XA = pd.concat([pd.Series(lg(st.lung_nodule), index=M.index, name="r3_nod"), F[sn]], axis=1)
XB = XA.assign(r3_opac=lg(st.lung_opacity), r3_cons=lg(st.consolidation), r3_atel=lg(st.atelectasis), r3_peff=lg(st.pleural_effusion))
for X in (XA, XB):
    for c in X.columns:
        v = X[c].astype(float).values
        if np.nanmin(v) >= 0 and np.nanpercentile(v, 99) > 20 * (np.nanmedian(v) + 1e-6):
            X[c] = np.log1p(v)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
istr = (M.split == "train").values
fold = M.fold.values
pres = (M.status == "present").values
small = (pres & ((M.rep_mm < 5) | (M.rep_mm.isna() & M.millimetric))).values
unm = (M.status == "unmentioned").values
y = pres.astype(int)
SCHEMES = {"T0 現行標籤": (np.ones(len(M), bool), np.ones(len(M))),
           "T1 訓練時剔除 ≤4mm/微小陽性": (~small, np.ones(len(M))),
           "T2 ≤4mm/微小陽性降權 0.3": (np.ones(len(M), bool), np.where(small, 0.3, 1.0)),
           "T3 訓練時剔除 unmentioned 陰性": (~unm, np.ones(len(M))),
           "T4 T2 + unmentioned 降權 0.5": (np.ones(len(M), bool), np.where(small, 0.3, np.where(unm, 0.5, 1.0)))}
def mk(kind, h):
    if kind == "LR":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=h, max_iter=5000))
    return HistGradientBoostingClassifier(min_samples_leaf=40, l2_regularization=1.0, random_state=0, max_depth=3,
                                          learning_rate=0.05, max_iter=h)
HP = {"LR": (0.003, 0.03), "GBM": (150, 300)}
def evaldefs(d, s):
    out = {}
    p = (d.status == "present").values; sm = (p & ((d.rep_mm < 5) | (d.rep_mm.isna() & d.millimetric))).values
    ng = d.status.isin(["absent", "unmentioned"]).values; ab = (d.status == "absent").values
    for nm, keep in (("D0", p | ng), ("D2", (p & ~sm) | ng), ("D3", (p & (d.rep_mm >= 5).values) | ng),
                     ("D3b", (p & (d.rep_mm >= 5).values) | ab)):
        out[nm] = roc_auc_score(p[keep], s[keep])
    return out
rows = []
for xn, X in (("A：R3 + Sn", XA), ("B：A + R3 浸潤/實質化/塌陷/積液", XB)):
    Xv = X.values.astype(float)
    for kind in ("LR", "GBM"):
        for sn_, (keep, w) in SCHEMES.items():
            best = None
            for h in HP[kind]:
                oof = np.zeros(istr.sum())
                Xt, yt, ft, kt, wt = Xv[istr], y[istr], fold[istr], keep[istr], w[istr]
                for f in np.unique(ft):
                    trm = (ft != f) & kt
                    m = mk(kind, h)
                    if kind == "LR":
                        m.fit(Xt[trm], yt[trm], logisticregression__sample_weight=wt[trm])
                        oof[ft == f] = m.decision_function(Xt[ft == f])
                    else:
                        m.fit(Xt[trm], yt[trm], sample_weight=wt[trm]); oof[ft == f] = m.decision_function(Xt[ft == f])
                a0 = roc_auc_score(yt, oof)       # hyper-parameter chosen on OOF D0 (current labels) only
                if best is None or a0 > best[0]:
                    best = (a0, h, oof)
            m = mk(kind, best[1])
            kt = keep[istr]
            if kind == "LR":
                m.fit(Xv[istr][kt], y[istr][kt], logisticregression__sample_weight=w[istr][kt])
            else:
                m.fit(Xv[istr][kt], y[istr][kt], sample_weight=w[istr][kt])
            sd = m.decision_function(Xv[~istr])
            eo, ed = evaldefs(tr, best[2]), evaldefs(dv, sd)
            rows.append(dict(features=xn, model=kind, scheme=sn_, hp=best[1], **{f"oof_{k}": v for k, v in eo.items()},
                             **{f"dev_{k}": v for k, v in ed.items()}))
            print(rows[-1])
R = pd.DataFrame(rows); R.to_csv(TB / "q5_retrain_label_handling.csv", index=False)
ref = dict(features="參照", model="R3", scheme="—", **{f"oof_{k}": v for k, v in evaldefs(tr, tr.s_R3.values).items()},
           **{f"dev_{k}": v for k, v in evaldefs(dv, dv.s_R3.values).items()})
ref2 = dict(features="參照", model="R3+Sn (F2)", scheme="—", **{f"oof_{k}": v for k, v in evaldefs(tr, tr.s_R3Sn.values).items()},
            **{f"dev_{k}": v for k, v in evaldefs(dv, dv.s_R3Sn.values).items()})
R = pd.concat([pd.DataFrame([ref, ref2]), R]); R.to_csv(TB / "q5_retrain_label_handling.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.round(3).to_string())
