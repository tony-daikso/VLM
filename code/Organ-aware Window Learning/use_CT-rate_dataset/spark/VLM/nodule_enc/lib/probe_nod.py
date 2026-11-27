"""Pilot probe: explicit lung features (TS lung_nodules + densitometry [+ airways]) vs OWL B1, and late fusion with
the existing full-scale OWL+RADAR stack (calibrated OOF / dev scores).

Same cases / protocol as fine_lung_pilot: train pilot 3000 (split.csv patient-grouped fold -> 5-fold OOF),
dev pilot 500 (refit on all train pilot, scored once). Hyper-parameters and fusion weights chosen on OOF only.
Uncertain labels (NaN) dropped per disease. CI = patient bootstrap 1000x; delta = paired bootstrap.
test_locked: never read.

usage: python probe_nod.py feats | run
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

O = Path("/media/daikso/Tony/CT-rate/owl18")
P = O / "nodule_feats"
FP = O / "fine_lung_pilot"
R = P / "results"
DIS = ["lung_nodule", "emphysema", "bronchiectasis", "peribronchial_thickening", "pulmonary_fibrotic_sequela", "atelectasis",
       "lung_opacity", "consolidation", "mosaic_attenuation_pattern", "interlobular_septal_thickening", "pleural_effusion",
       "pericardial_effusion", "cardiomegaly", "coronary_artery_wall_calcification", "arterial_wall_calcification",
       "medical_material", "hiatal_hernia", "lymphadenopathy"]
EXTRA_DIS = []
ZH = {"lung_nodule": "肺結節", "emphysema": "肺氣腫", "bronchiectasis": "支氣管擴張", "pulmonary_fibrotic_sequela": "纖維化後遺症",
      "atelectasis": "肺塌陷", "lung_opacity": "肺部混濁", "consolidation": "肺實質化", "mosaic_attenuation_pattern": "馬賽克灌注",
      "peribronchial_thickening": "支氣管周圍增厚", "interlobular_septal_thickening": "小葉間隔增厚", "pleural_effusion": "肋膜積液",
      "pericardial_effusion": "心包膜積液", "cardiomegaly": "心臟肥大", "coronary_artery_wall_calcification": "冠狀動脈鈣化",
      "arterial_wall_calcification": "動脈壁鈣化", "medical_material": "醫療器材", "hiatal_hernia": "食道裂孔疝氣",
      "lymphadenopathy": "淋巴結腫大"}
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
COLS = ["k", "vol_mm3", "eqd_mm", "pmax", "pmean", "hu_mean", "hu_max", "lobe", "ext_max_mm", "cx", "cy", "cz"]


def labels():
    d = pd.read_csv(FP / "labels_pilot.csv", index_col=0)
    sp = pd.read_csv(O / "split.csv", usecols=["volume", "split"]).set_index("volume").split
    assert set(sp.loc[d.index]) <= {"train", "dev"}
    return d


def nod_feats(c, pre):
    c = c.reshape(-1, len(COLS))
    f = {}
    eq = c[:, 2]
    f[pre + "n"] = len(c)
    f[pre + "n_ge3"] = int((eq >= 3).sum())
    f[pre + "n_lt5"] = int((eq < 5).sum())
    f[pre + "n_3_5"] = int(((eq >= 3) & (eq < 5)).sum())
    f[pre + "n_5_10"] = int(((eq >= 5) & (eq < 10)).sum())
    f[pre + "n_10_20"] = int(((eq >= 10) & (eq < 20)).sum())
    f[pre + "n_gt20"] = int((eq >= 20).sum())
    f[pre + "n_ge5"] = int((eq >= 5).sum())
    f[pre + "maxd"] = float(eq.max()) if len(c) else 0.0
    f[pre + "maxvol"] = float(c[:, 1].max()) if len(c) else 0.0
    f[pre + "totvol"] = float(c[:, 1].sum())
    f[pre + "maxext"] = float(c[:, 8].max()) if len(c) else 0.0
    f[pre + "top_pmax"] = float(c[:, 3].max()) if len(c) else 0.0
    f[pre + "mean_pmax"] = float(c[:, 3].mean()) if len(c) else 0.0
    f[pre + "n_p90"] = int((c[:, 3] >= 0.9).sum())
    f[pre + "n_p90_ge3"] = int(((c[:, 3] >= 0.9) & (eq >= 3)).sum())
    if len(c):
        j = int(eq.argmax())
        f[pre + "big_pmean"], f[pre + "big_hu"] = float(c[j, 4]), float(c[j, 5])
    else:
        f[pre + "big_pmean"], f[pre + "big_hu"] = 0.0, np.nan
    f[pre + "n_solid"] = int(((c[:, 5] > -300) & (eq >= 3)).sum())
    f[pre + "n_subsolid"] = int(((c[:, 5] <= -300) & (eq >= 3)).sum())
    f[pre + "sum_pmax_vol"] = float((c[:, 3] * c[:, 1]).sum())
    lob = c[:, 7].astype(int)
    for j, nm in enumerate(LOB, 1):
        m = lob == j
        f[f"{pre}n_{nm}"] = int(m.sum())
        f[f"{pre}maxd_{nm}"] = float(eq[m].max()) if m.any() else 0.0
    f[pre + "n_lobes"] = int(sum(f[f"{pre}n_{nm}"] > 0 for nm in LOB))
    f[pre + "bilateral"] = int((f[pre + "n_LUL"] + f[pre + "n_LLL"] > 0) and (f[pre + "n_RUL"] + f[pre + "n_RML"] + f[pre + "n_RLL"] > 0))
    return f


def case_npz(cid, cheap=False):
    """full case file (cases/) or, in cheap mode, cheap/ (densitometry + HU pack only)."""
    if not cheap and (P / "cases" / f"{cid}.npz").exists():
        return np.load(P / "cases" / f"{cid}.npz")
    for d in ((P / "cases", P / "cheap") if cheap else ()):
        if (d / f"{cid}.npz").exists():
            return np.load(d / f"{cid}.npz")
    return None


def case_feats(z, cheap=False):
    f = {}
    if cheap or "comps" not in z.files:
        return dens_hup_feats(z, f)
    f.update(nod_feats(z["comps"], "nod_"))
    f.update(nod_feats(z["comps_p03"], "n03_"))
    c = z["comps"].reshape(-1, len(COLS))
    c5 = c[c[:, 2] >= 5]
    g5 = nod_feats(c5, "n5_")
    f.update({k: v for k, v in g5.items() if not k.startswith(("n5_n_lt5", "n5_n_3_5", "n5_n_ge3", "n5_n_ge5"))})
    ex = json.loads(str(z["extra"]))
    for k in ("pmax_lung", "pmax_all", "psum", "psum_lung", "tsl_lung_ml", "lobe15_ml"):
        f["nx_" + k] = ex[k]
    dens_hup_feats(z, f)
    if "aw" in z.files:
        aw_feats(z, f)
    return f


def dens_hup_feats(z, f):
    if "hup" in z.files:
        for k, v in json.loads(str(z["hup"])).items():
            if k != "error":
                f["h_" + k] = v
    d = json.loads(str(z["dens"]))
    f["sp_xy"], f["sp_z"] = d["zooms"][0], d["zooms"][2]
    for g in ["lung", "left", "right", "upper", "lower"] + LOB + ["zlow", "zmid", "zup", "L_zlow", "L_zmid", "L_zup", "R_zlow", "R_zmid", "R_zup"]:
        if g not in d:
            continue
        for k in ("vol_ml", "mean", "sd", "laa950", "laa910", "laa856", "haa", "dense250", "p5", "p15", "p50", "p85", "p95"):
            if g.startswith(("L_", "R_")) and k not in ("laa950", "p15", "haa", "dense250", "mean"):
                continue
            f[f"d_{g}_{k}"] = d[g].get(k, np.nan)
    lv = max(d["lung"]["vol_ml"], 1e-3)
    for g in LOB + ["left", "right", "upper", "lower"]:
        f[f"d_{g}_frac"] = d[g]["vol_ml"] / lv
    f["d_ul_laa950_ratio"] = (d["upper"].get("laa950", np.nan) + 1e-3) / (d["lower"].get("laa950", np.nan) + 1e-3)
    lobe_dense = [d[g].get("dense250", np.nan) for g in LOB]
    lobe_laa = [d[g].get("laa950", np.nan) for g in LOB]
    lobe_fr = [d[g]["vol_ml"] / lv for g in LOB]
    f["d_lobe_dense_max"], f["d_lobe_laa_max"] = np.nanmax(lobe_dense), np.nanmax(lobe_laa)
    f["d_lobe_frac_min"] = min(lobe_fr)
    f["d_tr_mean"] = d.get("trachea", {}).get("mean", np.nan)
    f["d_tr_sd"] = d.get("trachea", {}).get("sd", np.nan)
    return f


def aw_feats(z, f):
    if True:
        a = json.loads(str(z["aw"]))
        for k, v in a.items():
            f["a_" + k] = v
        L = max(sum(a[f"lobe_{nm}_ml"] for nm in LOB), 1e-3)
        f["a_aw_frac"] = a["aw_inlung_ml"] / L
        f["a_wall_frac"] = a["awwall_inlung_ml"] / L
        f["a_art_frac"] = a["art_inlung_ml"] / L
        f["a_aw_art"] = (a["aw_inlung_ml"] + 1e-3) / (a["art_inlung_ml"] + 1e-3)
        f["a_wall_aw"] = (a["awwall_inlung_ml"] + 1e-3) / (a["aw_inlung_ml"] + 1e-3)
        for mm in (10, 20, 30):
            f[f"a_aw_shell{mm}_frac"] = a[f"aw_shell{mm}_ml"] / max(a[f"shell{mm}_ml"], 1e-3)
            f[f"a_wall_shell{mm}_frac"] = a[f"awwall_shell{mm}_ml"] / max(a[f"shell{mm}_ml"], 1e-3)
            f[f"a_aw_art_shell{mm}"] = (a[f"aw_shell{mm}_ml"] + 1e-3) / (a[f"art_shell{mm}_ml"] + 1e-3)
        for nm in LOB:
            f[f"a_aw_{nm}_frac"] = a[f"aw_{nm}_ml"] / max(a[f"lobe_{nm}_ml"], 1e-3)
            f[f"a_aw_art_{nm}"] = (a[f"aw_{nm}_ml"] + 1e-3) / (a[f"art_{nm}_ml"] + 1e-3)
        f["a_aw_frac_lobe_max"] = max(f[f"a_aw_{nm}_frac"] for nm in LOB)
        f["a_aw_art_lobe_max"] = max(f[f"a_aw_art_{nm}"] for nm in LOB)
    return f


def kernel_cat(k):
    k = str(k)
    for key, nm in [("YA", "YA"), ("Br40", "Br40"), ("Bl56", "Bl56"), ("Bl57", "Bl57"), ("EA", "EA")]:
        if key in k:
            return nm
    if k == "A":
        return "A"
    if k == "B":
        return "B"
    return "other"


SHARP = {"YA", "Bl56", "Bl57", "EA"}


def meta(ids):
    """CT-RATE scanner metadata (train_metadata.csv; pilot ids are all official-train volumes). No labels / reports."""
    m = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                    usecols=["VolumeName", "ConvolutionKernel", "Manufacturer", "CTDIvol", "SliceThickness"] if False else
                    ["VolumeName", "ConvolutionKernel", "Manufacturer", "CTDIvol"])
    m["id"] = m.VolumeName.str.replace(".nii.gz", "", regex=False)
    m = m.set_index("id").reindex(ids)
    kc = m.ConvolutionKernel.map(kernel_cat).fillna("other")
    out = pd.DataFrame(index=ids)
    for c in ["YA", "Br40", "Bl56", "Bl57", "EA", "A", "B", "other"]:
        out["k_" + c] = (kc == c).astype(float).values
    out["k_sharp"] = kc.isin(SHARP).astype(float).values
    out["k_ctdi"] = pd.to_numeric(m.CTDIvol, errors="coerce").values
    out["kcat"] = kc.values
    return out


def feats(ids=None, out=None, cheap=False):
    d = labels()
    ids = ids or list(d.index)
    rows, miss = [], []
    for i in ids:
        z = case_npz(i, cheap)
        if z is not None:
            rows.append(dict(id=i, **case_feats(z, cheap)))
        else:
            miss.append(i)
    F = pd.DataFrame(rows).set_index("id")
    F = F.join(meta(list(F.index)))
    F.to_csv(out or (P / ("features_cheap.csv" if cheap else "features_pilot.csv")))
    print("features", F.shape, "missing", len(miss))
    return F


# ---------------------------------------------------------------- metrics (same as fine_lung_pilot)
def auc(y, s, w=None):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s, sample_weight=w)


def boot_w(groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    W = np.zeros((n, len(groups)))
    for b in range(n):
        W[b] = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv]
    return W


def ci(y, s, BW, s0=None):
    pt = auc(y, s)
    v = np.array([auc(y, s, w) for w in BW])
    out = dict(auc=pt, lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5))
    if s0 is not None:
        v0 = np.array([auc(y, s0, w) for w in BW])
        dv = v - v0
        out.update(d=pt - auc(y, s0), dlo=np.percentile(dv, 2.5), dhi=np.percentile(dv, 97.5))
    return out


def prep_X(F, cols):
    X = F[cols].astype(float).copy()
    for c in cols:   # heavy-tailed non-negative features -> log1p
        v = X[c].values
        if np.nanmin(v) >= 0 and np.nanpercentile(v, 99) > 20 * (np.nanmedian(v) + 1e-6):
            X[c] = np.log1p(v)
    return X.values


def lr_cv(X, y, fold, Xd, Cs=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0)):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mk = lambda c: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=c, max_iter=5000))
    best = None
    for c in Cs:
        oof = np.zeros(len(y))
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            oof[te] = mk(c).fit(X[tr], y[tr]).decision_function(X[te])
        a = auc(y, oof)
        if best is None or a > best[0]:
            best = (a, c, oof)
    m = mk(best[1]).fit(X, y)
    return best[2], m.decision_function(Xd), {"C": best[1]}


def gbm_cv(X, y, fold, Xd):
    from sklearn.ensemble import HistGradientBoostingClassifier
    grid = [dict(max_depth=2, learning_rate=0.05, max_iter=200), dict(max_depth=3, learning_rate=0.05, max_iter=200),
            dict(max_depth=3, learning_rate=0.03, max_iter=400), dict(max_depth=4, learning_rate=0.03, max_iter=300)]
    mk = lambda g: HistGradientBoostingClassifier(min_samples_leaf=40, l2_regularization=1.0, random_state=0, **g)
    best = None
    for g in grid:
        oof = np.zeros(len(y))
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            oof[te] = mk(g).fit(X[tr], y[tr]).decision_function(X[te])
        a = auc(y, oof)
        if best is None or a > best[0]:
            best = (a, g, oof)
    m = mk(best[1]).fit(X, y)
    return best[2], m.decision_function(Xd), best[1]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fuse(ao, ad, bo, bd, y):
    """late fusion w*z(a) + (1-w)*z(b); z uses OOF mean/sd; w chosen on OOF AUROC only."""
    za = lambda v: (v - ao.mean()) / ao.std()
    zb = lambda v: (v - bo.mean()) / bo.std()
    ws = np.linspace(0, 1, 21)
    w = max(ws, key=lambda w: auc(y, w * za(ao) + (1 - w) * zb(bo)))
    return w * za(ao) + (1 - w) * zb(bo), w * za(ad) + (1 - w) * zb(bd), {"w": round(float(w), 2)}


def run(dis_list, cheap=False):
    global R
    if cheap:
        R = P / "results_cheap"
    R.mkdir(exist_ok=True)
    d = labels()
    F = pd.read_csv(P / ("features_cheap.csv" if cheap else "features_pilot.csv"), index_col=0)
    d = d.loc[d.index.intersection(F.index)]
    F = F.loc[d.index]
    ids = list(d.index)
    is_tr = (d.split == "train").values
    print("cases with features", len(ids), "train", is_tr.sum(), "dev", (~is_tr).sum())
    em = np.load(FP / "cache" / "emb_owl.npz")
    pos = {k: j for j, k in enumerate(em["ids"])}
    jj = [pos[i] for i in ids]
    E, pres = em["E"][jj], em["pres"][jj]
    B1 = (E[:, 1] * pres[..., None]).sum(1) / np.maximum(pres.sum(1, keepdims=True), 1)
    st = pd.concat([pd.read_csv(O / "owl_probe/full/calibrated/scores_train_oof_prob.csv", index_col=0),
                    pd.read_csv(O / "owl_probe/full/calibrated/scores_dev_prob.csv", index_col=0)])
    # per-kernel standardisation of density features (label-free; stats from train-pilot rows of the same kernel)
    kc = F.pop("kcat").fillna("other")
    trk = kc[is_tr].value_counts()
    kc = kc.where(kc.map(trk).fillna(0) >= 30, "other")
    dcols = [c for c in F.columns if c.startswith("d_")]
    DK = pd.DataFrame(index=F.index)
    for c in dcols:
        v = F[c].astype(float)
        mu = v[is_tr].groupby(kc[is_tr]).mean()
        sd = v[is_tr].groupby(kc[is_tr]).std()
        DK["dk_" + c[2:]] = (v - kc.map(mu)) / kc.map(sd).replace(0, np.nan)
    F = pd.concat([F, DK], axis=1)
    cols_all = [c for c in F.columns]
    pre = lambda *p: [c for c in cols_all if c.startswith(p)]
    groups = {
        "Sn 結節（全部）": pre("nod_", "n03_", "nx_"),
        "Sn5 結節 ≥5mm": pre("n5_"),
        "Sd 密度 + kernel 共變量": pre("d_", "sp_", "k_"),
        "Sdk 密度 per-kernel 標準化 + kernel": pre("dk_", "sp_", "k_"),
        "Sh HU 定量包（鈣化/積液/金屬/心胸比）": pre("h_", "k_"),
        "S 全部結構化特徵": [c for c in cols_all if not c.startswith("dk_")] + pre("dk_"),
    }
    if any(c.startswith("a_") for c in cols_all):
        groups["Sa 氣道／血管"] = pre("a_", "sp_", "k_")
    groups = {k: v for k, v in groups.items() if any(not c.startswith(("sp_", "k_")) for c in v)}
    print({k: len(v) for k, v in groups.items()}, flush=True)
    rows, allsc = [], {}
    for dz in dis_list:
        y_all = d[dz].values
        ok = ~np.isnan(y_all)
        tr, dv = np.where(is_tr & ok)[0], np.where(~is_tr & ok)[0]
        y, yd = y_all[tr].astype(int), y_all[dv].astype(int)
        fold = d.fold.values[tr]
        BWt, BWd = boot_w(d.patient_id.values[tr], seed=1), boot_w(d.patient_id.values[dv], seed=2)
        print(f"== {dz}: train {len(tr)} (pos {y.mean():.3f}) dev {len(dv)} (pos {yd.mean():.3f})", flush=True)
        S = {}
        t0 = time.time()
        S["B1 OWL 單 token（肺窗 5 葉平均，448）LR"] = lr_cv(B1[tr], y, fold, B1[dv], Cs=(0.001, 0.003, 0.01, 0.03, 0.1))
        gsc = {}
        for gn, cols in groups.items():
            X = prep_X(F, cols)
            k1 = f"{gn}｜LR（{len(cols)}）"
            S[k1] = lr_cv(X[tr], y, fold, X[dv])
            cand = [k1]
            if gn.startswith(("S ", "Sd ", "Sh ")):
                Xg = F[cols].values.astype(float)
                k2 = f"{gn}｜GBM（{len(cols)}）"
                S[k2] = gbm_cv(Xg[tr], y, fold, Xg[dv])
                cand.append(k2)
            gsc[gn] = max(cand, key=lambda k: auc(y, S[k][0]))
        bo, bd = S["B1 OWL 單 token（肺窗 5 葉平均，448）LR"][:2]
        sb = gsc["S 全部結構化特徵"]
        S["F1 晚期融合 B1 + S 全部（" + sb.split("｜")[1][:3] + "）"] = fuse(S[sb][0], S[sb][1], bo, bd, y)
        has_stack = dz in st.columns
        if has_stack:
            ro, rd = logit(st.loc[[ids[i] for i in tr], dz].values), logit(st.loc[[ids[i] for i in dv], dz].values)
            S["R3 既有全量堆疊 RADAR5+OWL（21k 訓練，參照）"] = (ro, rd, {})
            for gn, kb in gsc.items():
                S[f"F2 融合 R3 + {gn.split(' ')[0]}（{kb.split('｜')[1][:3]}）"] = fuse(S[kb][0], S[kb][1], ro, rd, y)
            X = np.column_stack([ro.tolist() + rd.tolist(), prep_X(F, groups["S 全部結構化特徵"])[np.r_[tr, dv]]])
            S["F3 LR（R3 logit + 全部結構化特徵）"] = lr_cv(X[:len(tr)], y, fold, X[len(tr):])
        print(f"  ({time.time() - t0:.0f}s) " + "; ".join(f"{k[:14]} {auc(y, v[0]):.3f}/{auc(yd, v[1]):.3f}" for k, v in S.items()), flush=True)
        base = S["B1 OWL 單 token（肺窗 5 葉平均，448）LR"]
        ref = S.get("R3 既有全量堆疊 RADAR5+OWL（21k 訓練，參照）")
        for name, (oof, dvs, hp) in S.items():
            o, dd_ = ci(y, oof, BWt, base[0]), ci(yd, dvs, BWd, base[1])
            r = dict(disease=dz, method=name, n_tr=len(tr), pos_tr=int(y.sum()), n_dev=len(dv), pos_dev=int(yd.sum()),
                     hp=json.dumps(hp, ensure_ascii=False, default=float),
                     oof=o["auc"], oof_lo=o["lo"], oof_hi=o["hi"], oof_d_b1=o["d"], oof_d_b1_lo=o["dlo"], oof_d_b1_hi=o["dhi"],
                     dev=dd_["auc"], dev_lo=dd_["lo"], dev_hi=dd_["hi"], dev_d_b1=dd_["d"], dev_d_b1_lo=dd_["dlo"], dev_d_b1_hi=dd_["dhi"])
            if ref is not None:
                o3, d3 = ci(y, oof, BWt, ref[0]), ci(yd, dvs, BWd, ref[1])
                r.update(oof_d_r3=o3["d"], oof_d_r3_lo=o3["dlo"], oof_d_r3_hi=o3["dhi"], dev_d_r3=d3["d"], dev_d_r3_lo=d3["dlo"], dev_d_r3_hi=d3["dhi"])
            rows.append(r)
            allsc[f"{dz}|{name}|oof"] = pd.Series(oof, index=[ids[i] for i in tr])
            allsc[f"{dz}|{name}|dev"] = pd.Series(dvs, index=[ids[i] for i in dv])
        pd.DataFrame(rows).to_csv(R / "results.csv", index=False)
    pd.DataFrame(allsc).to_csv(R / "scores_pilot.csv")
    write_md(pd.DataFrame(rows))


def write_md(df):
    f3 = lambda x: "—" if pd.isna(x) else (f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else f"-{-x:.3f}".replace("0.", ".", 1))
    sg = lambda x: ("+" if x >= 0 else "") + f3(x)
    st = lambda a, lo, hi: "—" if pd.isna(a) else f"{sg(a)} [{sg(lo)}, {sg(hi)}]" + ("＊" if lo > 0 or hi < 0 else "")
    L = ["# 明確特徵 pilot（TS lung_nodules + 密度/LAA + 氣道 + HU 定量包）", "",
         "同 fine_lung_pilot：train pilot 3000 例 patient-grouped 5-fold OOF；dev pilot 500 例（全 train pilot 重訓，評一次）。"
         "超參數與融合權重只依 OOF 選。CI＝病人 bootstrap 1000 次；Δ＝配對 bootstrap，＊＝95% CI 不含 0。test_locked 未讀。",
         "R3＝既有全量堆疊（21k train 訓練）在同批例子的校正分數；F2/F3 為與 R3 融合。", ""]
    # summary: fused (R3 + group) gain vs R3, per disease and macro
    fz = df[df.method.str.startswith(("F2", "F3"))].copy()
    if len(fz):
        fz["grp"] = fz.method.str.replace(r"（.*", "", regex=True)
        grps = list(dict.fromkeys(fz.grp))
        L += ["## 總表：與 R3 堆疊晚期融合後的增益（Δ vs R3；OOF / dev，＊＝dev 95% CI 不含 0）", "",
              "| 類別 | R3 OOF / dev | " + " | ".join(grps) + " |", "|---|---|" + "---|" * len(grps)]
        r3 = df[df.method.str.startswith("R3")].set_index("disease")
        for dz in fz.disease.unique():
            g = fz[fz.disease == dz].set_index("grp")
            cells = []
            for gg in grps:
                if gg not in g.index:
                    cells.append("—")
                    continue
                r = g.loc[gg]
                star = "＊" if (r.dev_d_r3_lo > 0 or r.dev_d_r3_hi < 0) else ""
                cells.append(f"{sg(r.oof_d_r3)} / {sg(r.dev_d_r3)}{star}")
            L.append(f"| {ZH.get(dz, dz)} | {f3(r3.loc[dz, 'oof'])} / {f3(r3.loc[dz, 'dev'])} | " + " | ".join(cells) + " |")
        mac = fz.groupby("grp", sort=False)[["oof_d_r3", "dev_d_r3"]].mean()
        L.append("| **macro（平均 Δ）** | " + f"{f3(r3.oof.mean())} / {f3(r3.dev.mean())} | " +
                 " | ".join(f"{sg(mac.loc[gg, 'oof_d_r3'])} / {sg(mac.loc[gg, 'dev_d_r3'])}" for gg in grps) + " |")
        L.append("")
    for dz, g in df.groupby("disease", sort=False):
        r0 = g.iloc[0]
        L += [f"## {ZH.get(dz, dz)}（train n={r0.n_tr}，陽性 {r0.pos_tr}；dev n={r0.n_dev}，陽性 {r0.pos_dev}）", "",
              "| 方法 | 選定 | OOF [95% CI] | OOF Δ vs B1 | OOF Δ vs R3 | dev [95% CI] | dev Δ vs B1 | dev Δ vs R3 |", "|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            L.append(f"| {r.method} | `{r.hp}` | {f3(r.oof)} [{f3(r.oof_lo)}, {f3(r.oof_hi)}] | {st(r.oof_d_b1, r.oof_d_b1_lo, r.oof_d_b1_hi)} | "
                     f"{st(r.get('oof_d_r3'), r.get('oof_d_r3_lo'), r.get('oof_d_r3_hi'))} | {f3(r.dev)} [{f3(r.dev_lo)}, {f3(r.dev_hi)}] | "
                     f"{st(r.dev_d_b1, r.dev_d_b1_lo, r.dev_d_b1_hi)} | {st(r.get('dev_d_r3'), r.get('dev_d_r3_lo'), r.get('dev_d_r3_hi'))} |")
        L.append("")
    (R / "results.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "feats":
        feats()
    elif cmd == "feats_cheap":
        feats(cheap=True)
    elif cmd == "run":
        run(DIS)
    elif cmd == "run_cheap":
        run(DIS, cheap=True)
