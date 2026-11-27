#!/usr/bin/env python3
"""atel3 v2 (user-approved 2026-11-19): paracardiac passive atelectasis without effusion (G1a + G1b) and osteophyte-compression
atelectasis without effusion are moved from 2 (嚴重) to 1 (不嚴重).  Everything else = labels_atel3_v1.csv (v1 is not touched).
Then, with the SAME recipes as v1:
  R3      multinomial LR (StandardScaler, balanced, C=0.1) on the 27-d v7 atelectasis stacker inputs, grey rows masked (b),
          split.csv 5-fold OOF, dev = full refit                                    (atel3_train.load_feats / fit_mn reused)
  lobe    HistGB 3-class on lobe features + HistGB no-effusion severe-vs-negative  (a_eval.py feature block + params reused)
  stack   stkSev_base+lobe = binary LR (balanced, C=1) severe vs negative on [log R3 p0,p1,p2, logit v6 s, logit lobe scores]
v1 versions are recomputed with the same code (reproduction check vs the saved v1 scores) so v1 vs v2 deltas are paired.
Metrics on the v2 labels (main) and on the v1 labels (reference): S1, S1a, S1b, no-effusion lobar, S2, S3; patient bootstrap 1000,
age-matched +-2 y.  OOF main, dev direction only.  test_locked / official valid never read."""
import json, os, pickle, re, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
AT = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel/atel3"
sys.path.insert(0, AT + "/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
import atel3_train as A3  # noqa: E402  (module-level code only reads v1 labels / scores; main() not run)
from at_common import auroc, boot_counts, fmt, logit  # noqa: E402

OUT = AT + "/v2"
SI = "/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img"
for d in ("models", "work", "tables", "logs"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
NB = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ 1. labels v2
L1 = pd.read_csv(AT + "/labels_atel3_v1.csv", index_col="volume")
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").reindex(L1.index)
PAS = {"detail type＝passive_compressive", "字眼：被動／壓迫性"}
PARA = (r"paracardiac|pericardiac|cardiophrenic|middle lobe medial|medial segment of (?:the )?(?:right )?(?:lung )?middle lobe|"
        r"medial (?:segment )?(?:of the )?(?:right lung )?middle|lingul|adjacent to the heart|heart")
LING = (r"(?:left lung )?(?:upper lobe )?(?:inferior |superior )?lingul\w*(?: segments?)?|(?:right lung )?middle lobe medial(?: segments?)?|"
        r"medial segments? of (?:the )?(?:right )?(?:lung )?middle lobe|paracardiac(?: areas?)?")
OTHER = r"lower lob|basal|basilar|posterobasal|superior segment|dependent|posterior|apical|apex|lateral segment|anterior segment|upper lob|both lungs|bilateral"
q = M.quotes.fillna("").str.lower()
txt = (M.findings.fillna("") + " " + M.impression.fillna("")).str.lower()
nope = (M.y_pleural_effusion != 1).values
pas = L1.reason.isin(PAS).values
para = q.str.contains(PARA).values
other = q.str.replace(LING, " ", regex=True).str.contains(OTHER).values
osteo = (q.str.contains("osteophyt") | txt.str.contains(r"osteophyt[^.]{0,150}atelect|atelect[^.]{0,150}osteophyt")).values
sev1 = (L1.atel3.values == 2)
g1a = sev1 & nope & pas & para & ~other
g1b = sev1 & nope & pas & para & other
gos = sev1 & nope & osteo & ~(g1a | g1b)
chg = g1a | g1b | gos
L2 = L1.copy()
L2.loc[chg, "atel3"] = 1.0
why = np.where(g1a, "G1a 只寫心旁被動性（無積液）", np.where(g1b, "G1b 心旁＋其他位置被動性（無積液）", np.where(gos, "骨刺壓迫局部塌陷（無積液）", "")))
L2["v2_change"] = why
L2.to_csv(AT + "/labels_atel3_v2.csv")
CH = pd.DataFrame({"volume": L1.index[chg], "text_id": M.text_id.values[chg], "split": L1.split.values[chg],
                   "原類別": "2 嚴重", "新類別": "1 不嚴重", "原因": why[chg], "v1 歸類理由": L1.reason.values[chg],
                   "骨刺字眼": osteo[chg], "引句": q.values[chg]})
CH["引句"] = M.quotes.fillna("").values[chg]
CH["引句"] = CH["引句"].str.slice(0, 300)
CH.to_csv(OUT + "/changes_v2.csv", index=False)
cnt = []
for sp in ("train", "dev"):
    m = (L1.split == sp).values
    r = {"split": sp}
    for k, v in (("G1a", g1a), ("G1b", g1b), ("骨刺（不與 G1 重複）", gos), ("骨刺（含與 G1 重疊）", sev1 & nope & osteo), ("合計改動", chg)):
        r[k] = int((m & v).sum())
    r["骨刺但有積液（不改）"] = int((m & sev1 & ~nope & osteo).sum())
    cnt.append(r)
CC = pd.DataFrame(cnt); CC.to_csv(OUT + "/tables/v2_change_counts.csv", index=False)
lc = []
for nm, LL in (("v1", L1), ("v2", L2)):
    for sp in ("train", "dev"):
        d = LL[LL.split == sp]
        lc.append({"版本": nm, "split": sp, "嚴重": int((d.atel3 == 2).sum()), "不嚴重": int((d.atel3 == 1).sum()), "陰性": int((d.atel3 == 0).sum()),
                   "其中灰區": int(((d.atel3 == 0) & (d.grey == 1)).sum()), "NaN": int(d.atel3.isna().sum()),
                   "無積液嚴重": int(((d.atel3 == 2) & (M.y_pleural_effusion.reindex(d.index) != 1)).sum())})
LC = pd.DataFrame(lc); LC.to_csv(OUT + "/tables/v2_label_counts.csv", index=False)
log("changes\n" + CC.to_string()); log("label counts\n" + LC.to_string())

# ------------------------------------------------------------------ 2. inputs
vols = L1.index
trm = (L1.split == "train").values; dvm = (L1.split == "dev").values
fold = L1.fold.values.astype(float); foldi = np.where(np.isnan(fold), -1, fold).astype(int)
X27, names27, dirs27 = A3.load_feats(A3.R7, vols)
s_old = M.s.values
# lobe features: identical derivation to atelectasis_severe_img/src/a_eval.py (code block executed verbatim)
rows = [json.loads(l) for l in open(SI + "/work/lobe_feats.jsonl")]
F = pd.DataFrame([r for r in rows if "error" not in r]).set_index("volume").drop(columns=["sec"], errors="ignore").astype(float).reindex(vols)
src = open(SI + "/src/a_eval.py").read()
blk = src[src.index("# ------------------------------------------------------------------ derived features"):src.index("FEATS = list(D.columns)")]
ns = {"np": np, "pd": pd, "F": F, "trm": trm, "LOBES": ["LUL", "LLL", "RUL", "RML", "RLL"]}
exec(blk, ns)
D = ns["D"]; Xlobe = D.values.astype(np.float32)
log("inputs", X27.shape, Xlobe.shape)


def gbm():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=.04, max_depth=3, min_samples_leaf=40, l2_regularization=2.0,
                                          class_weight="balanced", random_state=0)


def run_version(LL, tag):
    y = LL.atel3.values.astype(float)
    # R3 (grey masked)
    lab = trm & ~np.isnan(y) & ~(LL.grey.values == 1)
    folds = sorted(set(foldi[trm]))
    ms = Parallel(n_jobs=5)(delayed(A3.fit_mn)(X27[lab & (foldi != k)], y[lab & (foldi != k)].astype(int)) for k in folds)
    P = np.full((len(LL), 3), np.nan)
    for k, m in zip(folds, ms):
        sel = trm & (foldi == k); P[sel] = m.predict_proba(X27[sel])
    full = A3.fit_mn(X27[lab], y[lab].astype(int)); P[dvm] = full.predict_proba(X27[dvm])
    pickle.dump({"fold_models": dict(zip(folds, ms)), "full_model": full, "feature_names": names27, "base_dirs": dirs27,
                 "extras_dir": A3.R7 + "/opt6/runs", "classes": {0: "陰性", 1: "不嚴重", 2: "嚴重"},
                 "config": {"model": "StandardScaler + LogisticRegression(multinomial, lbfgs)", "C": A3.C_R3, "class_weight": "balanced",
                            "max_iter": 5000, "grey": "b", "folds": "split.csv fold", "n_fit_full": int(lab.sum()),
                            "labels": AT + f"/labels_atel3_{tag}.csv"}}, open(f"{OUT}/models/atel3_{tag}_v7_greyb.pkl", "wb"))
    # lobe GBMs (3-class on all labelled incl. grey as 0, as in a_eval; no-effusion severe vs negative)
    lab3 = ~np.isnan(y); sb = np.isin(y, [0, 2]) & nope

    def fit_lobe(sel):
        return (gbm().fit(Xlobe[sel & lab3], y[sel & lab3].astype(int)), gbm().fit(Xlobe[sel & sb], (y[sel & sb] == 2).astype(int)))
    jobs = [trm & (foldi != k) for k in folds] + [trm]
    lm = Parallel(n_jobs=6)(delayed(fit_lobe)(s) for s in jobs)
    LOB = np.full((len(LL), 3), np.nan)
    for i, rr in enumerate([trm & (foldi == k) for k in folds] + [dvm]):
        g3, g2 = lm[i]; p3 = g3.predict_proba(Xlobe[rr]); p2 = g2.predict_proba(Xlobe[rr])[:, 1]
        LOB[rr] = np.c_[logit(p3[:, 2]), logit(p3[:, 1] + p3[:, 2]), logit(p2)]
    # stacker stkSev_base+lobe
    Xs = np.c_[np.log(P + 1e-6), logit(s_old), LOB]
    sn = np.isin(y, [0, 2])
    st = np.full(len(LL), np.nan); sms = {}
    for k in folds:
        fr = trm & (foldi != k) & sn; rr = trm & (foldi == k)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000)).fit(Xs[fr], (y[fr] == 2).astype(int))
        st[rr] = m.predict_proba(Xs[rr])[:, 1]; sms[k] = m
    fr = trm & sn
    mfull = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000)).fit(Xs[fr], (y[fr] == 2).astype(int))
    st[dvm] = mfull.predict_proba(Xs[dvm])[:, 1]
    pickle.dump({"lobe_models": {"folds": dict(zip(folds, lm[:5])), "full": lm[5]}, "lobe_feature_names": list(D.columns),
                 "lobe_feature_code": SI + "/src/a_eval.py (derived features block) on work/lobe_feats.jsonl",
                 "stacker": {"folds": sms, "full": mfull},
                 "stacker_inputs": ["log R3 p0", "log R3 p1", "log R3 p2", "logit v6 s", "logit lobeG3 P(sev)", "logit lobeG3 P(any)", "logit lobeG2 noPE P(sev)"],
                 "R3_model": f"{OUT}/models/atel3_{tag}_v7_greyb.pkl", "labels": AT + f"/labels_atel3_{tag}.csv"},
                open(f"{OUT}/models/stkSev_lobe_{tag}.pkl", "wb"))
    S = pd.DataFrame({"r3_p0": P[:, 0], "r3_p1": P[:, 1], "r3_p2": P[:, 2], "stack_sev": st}, index=vols)
    S["split"] = LL.split.values
    S.loc[trm | dvm].to_csv(f"{OUT}/work/scores_{tag}.csv", float_format="%.6f")
    return S


t = time.time()
S1v = run_version(L1, "v1"); log("v1 done", round(time.time() - t))
S2v = run_version(L2, "v2"); log("v2 done", round(time.time() - t))
# reproduction checks vs the saved v1 outputs
old_r3 = pd.read_csv(AT + "/work/probs_v7_greyb.csv", index_col="volume").reindex(vols)
old_st = pd.read_csv(SI + "/work/b_scores_p1.csv", index_col="volume").reindex(vols)["stkSev_base+lobe(same rows)_sev"]
mm = trm | dvm
log("repro R3 v1 max|diff|", float(np.nanmax(np.abs(old_r3.p2_severe.values[mm] - S1v.r3_p2.values[mm]))),
    "stack v1 corr", float(pd.Series(old_st.values[mm]).corr(pd.Series(S1v.stack_sev.values[mm]))))

# ------------------------------------------------------------------ 3. metrics


class AgeM(A3.AgeM):
    pass


def targets(LL):
    a = LL.atel3.values; npe = (M.y_pleural_effusion.reindex(LL.index) != 1).values
    lob = ~LL.reason.isin(PAS).values & ~(LL.get("v2_change", pd.Series("", index=LL.index)).fillna("").values != "")
    st = M.status.reindex(LL.index).values
    return [("S1", "嚴重 對 陰性【主】", "sev", np.where(a == 2, 1, np.where(a == 0, 0, np.nan))),
            ("S1a", "嚴重 對 明確正常", "sev", np.where(a == 2, 1, np.where((a == 0) & (st == "absent"), 0, np.nan))),
            ("S1b", "嚴重 對 陰性，排除有積液", "sev", np.where((a == 2) & npe, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("lobar", "無積液肺葉性 對 無積液陰性", "sev", np.where((a == 2) & npe & lob, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("S2", "不嚴重 對 陰性", "any", np.where(a == 1, 1, np.where(a == 0, 0, np.nan))),
            ("S3", "嚴重 對 不嚴重", "sev", np.where(a == 2, 1, np.where(a == 1, 0, np.nan)))]


SC = {"v6 s": (s_old, s_old), "R3 v1": (S1v.r3_p2.values, (S1v.r3_p1 + S1v.r3_p2).values), "R3 v2": (S2v.r3_p2.values, (S2v.r3_p1 + S2v.r3_p2).values),
      "堆疊 v1": (S1v.stack_sev.values, S1v.stack_sev.values), "堆疊 v2": (S2v.stack_sev.values, S2v.stack_sev.values)}
PAIRS = [("R3 v2", "R3 v1"), ("堆疊 v2", "堆疊 v1"), ("R3 v2", "v6 s"), ("堆疊 v2", "v6 s"), ("堆疊 v2", "R3 v2")]
out = []
for lname, LL in (("v2 標籤", L2), ("v1 標籤", L1)):
    for split, msk, seed in (("OOF", trm, 0), ("dev", dvm, 1)):
        d = LL[msk]; age = d.age.values.astype(float); Wb = boot_counts(d.patient_id.values, NB, seed)
        for mid, nm, key, y in targets(d):
            boots = {}
            for mk, (ss, sa) in SC.items():
                s = (ss if key == "sev" else sa)[msk]
                am = AgeM(y, s, age); ba = np.array([auroc(y, s, w) for w in Wb]); bm = np.array([am(w) for w in Wb]); boots[mk] = (ba, bm)
                out.append({"標籤": lname, "split": split, "指標": mid, "名稱": nm, "陽性": int(np.nansum(y == 1)), "陰性": int(np.nansum(y == 0)),
                            "模型": mk, "AUROC": auroc(y, s), "CI": tuple(np.nanpercentile(ba, [2.5, 97.5])), "年齡配對": am(),
                            "年齡配對CI": tuple(np.nanpercentile(bm, [2.5, 97.5]))})
            for a_, b_ in PAIRS:
                for i, tg in ((0, ""), (1, " 年齡配對")):
                    dd = boots[a_][i] - boots[b_][i]
                    out.append({"標籤": lname, "split": split, "指標": mid, "模型": f"{a_} − {b_}{tg}", "Δ值": float(np.nanmean(dd)), "ΔCI": tuple(np.nanpercentile(dd, [2.5, 97.5]))})
            log("metrics", lname, split, mid)
R = pd.DataFrame(out); R.to_pickle(OUT + "/work/metrics_v2.pkl")


def ci(x):
    return f"[{fmt(x[0])}, {fmt(x[1])}]"


def dci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]".replace("0.", ".")


Ra = R[R["Δ值"].isna()].copy()
Ra["AUROC [CI]"] = [f"{fmt(a)} {ci(c)}" for a, c in zip(Ra.AUROC, Ra.CI)]
Ra["年齡配對 [CI]"] = [f"{fmt(a)} {ci(c)}" for a, c in zip(Ra["年齡配對"], Ra["年齡配對CI"])]
Ra[["標籤", "split", "指標", "名稱", "陽性", "陰性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_csv(OUT + "/tables/metrics_v1_vs_v2.csv", index=False)
Rd = R[R["Δ值"].notna()].copy()
Rd["Δ [CI]"] = [f"{a:+.3f} {dci(c)}".replace("0.", ".") for a, c in zip(Rd["Δ值"], Rd["ΔCI"])]
Rd[["標籤", "split", "指標", "模型", "Δ [CI]"]].to_csv(OUT + "/tables/deltas_v1_vs_v2.csv", index=False)
pd.set_option("display.width", 250)
print(Ra[Ra.split == "OOF"][["標籤", "指標", "陽性", "陰性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_string())
print(Rd[Rd.split == "OOF"][["標籤", "指標", "模型", "Δ [CI]"]].to_string())
print(Ra[Ra.split == "dev"][["標籤", "指標", "陽性", "模型", "AUROC [CI]"]].to_string())
log("done")
