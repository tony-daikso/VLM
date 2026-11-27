#!/usr/bin/env python3
"""Experiment C (CPU): fibrosis attention-MIL scores (fibrosis_mil/runs/full_c1, grey-zone variant A) as extra features for atelectasis.
Checks (written to tables/C_checks.json): OOF (fm_train cv mode: fold-k model trained on folds != k predicts fold k), fold column ==
split.csv fold, dev = final (full-train) model, coverage.  Labels: atel3 v2.  Features: logit P(明顯) (p2), logit P(輕微) (p1);
aux: attention max, normalised entropy, top-8 mass.  Missing MIL rows (fibrosis-uncertain train cases, dev 27): train-median
imputation + missing indicator.
Models: R3 v2 + fibMIL (multinomial LR C=0.1 balanced, grey masked) and stkSev_lobe_fibmil (stack v2 inputs + MIL; binary LR C=1),
both split.csv 5-fold OOF, dev = full refit; lobe logits from the saved stack v2 lobe GBMs (v2/models/stkSev_lobe_v2.pkl).
test_locked / official valid never read."""
import json, os, pickle, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
AT = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel/atel3"
SI = "/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img"
FM = "/media/daikso/Tony/CT-rate/owl18/fibrosis_mil"
sys.path.insert(0, AT + "/src"); sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
import atel3_train as A3  # noqa: E402
from at_common import auroc, boot_counts, fmt, logit  # noqa: E402

OUT = AT + "/distill"
for d in ("models", "work", "tables", "logs"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
NB = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


L = pd.read_csv(AT + "/labels_atel3_v2.csv", index_col="volume")
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").reindex(L.index)
SP = pd.read_csv("/media/daikso/Tony/CT-rate/owl18/split.csv", index_col="volume")
vols = L.index; N = len(L)
trm = (L.split == "train").values; dvm = (L.split == "dev").values
fold = np.where(L.fold.isna(), -1, L.fold).astype(int)
y = L.atel3.values.astype(float); grey = (L.grey.values == 1)
hard_ok = trm & ~np.isnan(y) & ~grey
nope = (M.y_pleural_effusion != 1).values
PAS = {"detail type＝passive_compressive", "字眼：被動／壓迫性"}
s_old = M.s.values

# ------------------------------------------------------------------ MIL scores + checks
oof = pd.read_csv(FM + "/runs/full_c1/oof.csv"); dev = pd.read_csv(FM + "/runs/full_c1/dev.csv")
args_cv = json.load(open(FM + "/runs/full_c1/args_cv.json"))
chk = {"source": FM + "/runs/full_c1 (oof.csv = concat of oof_fold{k}.csv; fm_train.py cv mode: fold-k model trained on cohort folds != k, "
       "predicts ALL fold-k cases; dev.csv = final model trained on all labelled cohort cases, E* = median CV best epoch)",
       "args_cv": args_cv,
       "oof_rows": len(oof), "oof_dup": int(oof.volume.duplicated().sum()),
       "oof_split_values": SP.reindex(oof.volume).split.value_counts().to_dict(),
       "oof_fold_mismatch_vs_split_csv": int((SP.reindex(oof.volume).fold.values != oof.fold.values).sum()),
       "dev_rows": len(dev), "dev_split_values": SP.reindex(dev.volume).split.value_counts().to_dict(),
       "atel_train": int(trm.sum()), "atel_train_with_mil": int(vols[trm].isin(oof.volume).sum()),
       "atel_dev": int(dvm.sum()), "atel_dev_with_mil": int(vols[dvm].isin(dev.volume).sum())}
chk["atel_train_missing"] = chk["atel_train"] - chk["atel_train_with_mil"]; chk["atel_dev_missing"] = chk["atel_dev"] - chk["atel_dev_with_mil"]
chk["missing_train_by_atel3_v2"] = {str(k): int(v) for k, v in L[trm & ~vols.isin(oof.volume)].atel3.value_counts(dropna=False).items()}
assert chk["oof_fold_mismatch_vs_split_csv"] == 0 and chk["oof_dup"] == 0 and set(chk["oof_split_values"]) == {"train"}
assert set(chk["dev_split_values"]) == {"dev"}
json.dump(chk, open(f"{OUT}/tables/C_checks.json", "w"), ensure_ascii=False, indent=1)
log("checks", json.dumps({k: v for k, v in chk.items() if k != "args_cv"}, ensure_ascii=False))
# attention aux (att_oof rows = train_full_index.csv order; att_dev rows = dev_index.csv order = dev.csv order)
idx_tr = pd.read_csv(FM + "/shards/train_full_index.csv").volume.values; idx_dv = pd.read_csv(FM + "/shards/dev_index.csv").volume.values
assert (idx_dv == dev.volume.values).all() and set(idx_tr) == set(oof.volume)
att = np.r_[np.load(FM + "/runs/full_c1/att_oof.npy").astype(np.float32), np.load(FM + "/runs/full_c1/att_dev.npy").astype(np.float32)]
att = att / att.sum(1, keepdims=True)
ent = -(att * np.log(att + 1e-12)).sum(1) / np.log(att.shape[1])
top8 = np.sort(att, 1)[:, -8:].sum(1)
A_ = pd.DataFrame({"att_max": att.max(1), "att_ent": ent, "att_top8": top8}, index=np.r_[idx_tr, idx_dv])
P = pd.concat([oof.set_index("volume")[["p0", "p1", "p2"]], dev.set_index("volume")[["p0", "p1", "p2"]]])
MIL = pd.DataFrame(index=vols)
MIL["fib_lp2"] = logit(P.p2.reindex(vols).values); MIL["fib_lp1"] = logit(P.p1.reindex(vols).values)
for c in A_.columns:
    MIL[c] = A_[c].reindex(vols).values
miss = MIL.fib_lp2.isna().values
for c in MIL.columns:
    MIL[c] = MIL[c].fillna(np.nanmedian(MIL[c].values[trm]))
MIL["fib_missing"] = miss.astype(float)
FIB = MIL[["fib_lp2", "fib_lp1", "fib_missing"]].values; FIBX = MIL.values

# ------------------------------------------------------------------ baseline inputs
X27, names27, dirs27 = A3.load_feats(A3.R7, vols)
S2v = pd.read_csv(AT + "/v2/work/scores_v2.csv", index_col="volume").reindex(vols)
r3 = S2v[["r3_p0", "r3_p1", "r3_p2"]].values; stack_v2 = S2v.stack_sev.values
SM = pickle.load(open(AT + "/v2/models/stkSev_lobe_v2.pkl", "rb"))
rows = [json.loads(l) for l in open(SI + "/work/lobe_feats.jsonl")]
F = pd.DataFrame([r for r in rows if "error" not in r]).set_index("volume").drop(columns=["sec"], errors="ignore").astype(float).reindex(vols)
src = open(SI + "/src/a_eval.py").read()
ns = {"np": np, "pd": pd, "F": F, "trm": trm, "LOBES": ["LUL", "LLL", "RUL", "RML", "RLL"]}
exec(src[src.index("# ------------------------------------------------------------------ derived features"):src.index("FEATS = list(D.columns)")], ns)
Xlobe = ns["D"].values.astype(np.float32)
LOB = np.full((N, 3), np.nan)
for k in range(5):
    rr = trm & (fold == k); g3, g2 = SM["lobe_models"]["folds"][k]
    p3 = g3.predict_proba(Xlobe[rr]); p2 = g2.predict_proba(Xlobe[rr])[:, 1]; LOB[rr] = np.c_[logit(p3[:, 2]), logit(p3[:, 1] + p3[:, 2]), logit(p2)]
g3, g2 = SM["lobe_models"]["full"]; p3 = g3.predict_proba(Xlobe[dvm]); p2 = g2.predict_proba(Xlobe[dvm])[:, 1]
LOB[dvm] = np.c_[logit(p3[:, 2]), logit(p3[:, 1] + p3[:, 2]), logit(p2)]


def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def cv_fit(X, fitmask, target, C):
    out = np.full((N, 3 if target == "3" else 2), np.nan); ms = {}
    yy = y if target == "3" else (y == 2).astype(float)
    for k in range(5):
        fr = trm & (fold != k) & fitmask; rr = trm & (fold == k)
        m = lr(C).fit(X[fr], yy[fr].astype(int)); out[rr] = m.predict_proba(X[rr]); ms[k] = m
    fr = trm & fitmask
    m = lr(C).fit(X[fr], yy[fr].astype(int)); out[dvm] = m.predict_proba(X[dvm]); ms["full"] = m
    return out, ms


sn = np.isin(y, [0, 2])
Xstk = np.c_[np.log(r3 + 1e-6), logit(s_old), LOB]
R_chk, _ = cv_fit(X27, hard_ok, "3", 0.1)
S_chk, _ = cv_fit(Xstk, sn, "2", 1.0)
log("repro R3 v2 max|diff|", float(np.nanmax(np.abs(R_chk[trm | dvm][:, 2] - r3[trm | dvm][:, 2]))),
    "stack v2 max|diff|", float(np.nanmax(np.abs(S_chk[trm | dvm][:, 1] - stack_v2[trm | dvm]))))
R3F, msR3F = cv_fit(np.c_[X27, FIB], hard_ok, "3", 0.1)
R3FX, msR3FX = cv_fit(np.c_[X27, FIBX], hard_ok, "3", 0.1)
STF, msSTF = cv_fit(np.c_[Xstk, FIB], sn, "2", 1.0)
STFX, msSTFX = cv_fit(np.c_[Xstk, FIBX], sn, "2", 1.0)
pickle.dump({"R3v2_fibmil": msR3F, "R3v2_fibmil_att": msR3FX, "stkSev_lobe_fibmil": msSTF, "stkSev_lobe_fibmil_att": msSTFX,
             "fib_cols": ["fib_lp2", "fib_lp1", "fib_missing"], "fibx_cols": list(MIL.columns),
             "impute_medians_train": {c: float(np.nanmedian(MIL[c].values[trm])) for c in MIL.columns},
             "inputs": "R3: X27 (atel3_train.load_feats(R7)) + MIL; stack: [log R3 v2 p0..2, logit v6 s, 3 lobe logits (stkSev_lobe_v2 lobe GBMs)] + MIL",
             "mil_source": FM + "/runs/full_c1"}, open(f"{OUT}/models/fibmil_C.pkl", "wb"))
SC = pd.DataFrame({"R3fib_p0": R3F[:, 0], "R3fib_p1": R3F[:, 1], "R3fib_p2": R3F[:, 2], "R3fibatt_p1": R3FX[:, 1], "R3fibatt_p2": R3FX[:, 2],
                   "stk_fib": STF[:, 1], "stk_fibatt": STFX[:, 1], "fib_missing": MIL.fib_missing.values, "split": L.split.values}, index=vols)
SC.loc[trm | dvm].to_csv(f"{OUT}/work/scores_C.csv", float_format="%.6f")

# ------------------------------------------------------------------ evaluation
LOBAR = (~L.reason.isin(PAS).values) & (L.v2_change.fillna("").values == "")
st_all = M.status.values


class AgeM(A3.AgeM):
    pass


def targets(msk):
    a = y[msk]; npe = nope[msk]; lob = LOBAR[msk]; st = st_all[msk]
    return [("S1", "sev", np.where(a == 2, 1, np.where(a == 0, 0, np.nan))),
            ("S1a", "sev", np.where(a == 2, 1, np.where((a == 0) & (st == "absent"), 0, np.nan))),
            ("S1b", "sev", np.where((a == 2) & npe, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("lobar", "sev", np.where((a == 2) & npe & lob, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("S2", "any", np.where(a == 1, 1, np.where(a == 0, 0, np.nan))),
            ("S3", "sev", np.where(a == 2, 1, np.where(a == 1, 0, np.nan)))]


SCO = {"v6 s": (s_old, s_old), "R3 v2": (r3[:, 2], r3[:, 1] + r3[:, 2]), "堆疊 v2": (stack_v2, stack_v2),
       "R3 v2＋fibMIL": (R3F[:, 2], R3F[:, 1] + R3F[:, 2]), "R3 v2＋fibMIL＋attention": (R3FX[:, 2], R3FX[:, 1] + R3FX[:, 2]),
       "stkSev_lobe_fibmil": (STF[:, 1], STF[:, 1]), "stkSev_lobe_fibmil＋attention": (STFX[:, 1], STFX[:, 1])}
PAIRS = [("R3 v2＋fibMIL", "R3 v2"), ("R3 v2＋fibMIL＋attention", "R3 v2"), ("stkSev_lobe_fibmil", "堆疊 v2"),
         ("stkSev_lobe_fibmil＋attention", "堆疊 v2"), ("stkSev_lobe_fibmil", "v6 s")]
out = []
for split, msk, seed in (("OOF", trm, 0), ("dev", dvm, 1)):
    age = L.age.values[msk].astype(float); Wb = boot_counts(L.patient_id.values[msk], NB, seed)
    for mid, key, yy in targets(msk):
        boots = {}
        for mk, (ss, sa) in SCO.items():
            s = (ss if key == "sev" else sa)[msk]
            am = AgeM(yy, s, age); ba = np.array([auroc(yy, s, w) for w in Wb]); bm = np.array([am(w) for w in Wb]); boots[mk] = (ba, bm)
            out.append({"split": split, "指標": mid, "陽性": int(np.nansum(yy == 1)), "陰性": int(np.nansum(yy == 0)), "模型": mk,
                        "AUROC": auroc(yy, s), "CI": tuple(np.nanpercentile(ba, [2.5, 97.5])), "年齡配對": am(),
                        "年齡配對CI": tuple(np.nanpercentile(bm, [2.5, 97.5]))})
        for a_, b_ in PAIRS:
            for i, tg in ((0, ""), (1, " 年齡配對")):
                dd = boots[a_][i] - boots[b_][i]
                out.append({"split": split, "指標": mid, "模型": f"{a_} − {b_}{tg}", "Δ值": float(np.nanmean(dd)),
                            "ΔCI": tuple(np.nanpercentile(dd, [2.5, 97.5]))})
        log("metrics", split, mid)
R = pd.DataFrame(out); R.to_pickle(f"{OUT}/work/metrics_C.pkl")
# mild sub-groups and grey zone: before / after MIL (any-positive score = P1 + P2)
sub = []
negm = (y == 0) & ~grey
for split, msk in (("OOF", trm), ("dev", dvm)):
    for nm, gm in [("線狀", L.reason == "線狀"), ("盤狀／帶狀", L.reason == "盤狀／帶狀"), ("亞節段", L.reason == "亞節段"),
                   ("纖維性塌陷", L.reason == "纖維性塌陷"), ("只寫 atelectasis", L.reason == "只寫 atelectasis（未寫範圍）"),
                   ("v2 改歸不嚴重（心旁／骨刺）", L.v2_change.fillna("") != "")]:
        g = msk & (y == 1) & gm.values
        yy = np.where(g, 1, np.where(msk & negm, 0, np.nan))
        r = {"split": split, "組": nm + " 對 非灰區陰性", "n": int(g.sum())}
        for mk, s in (("R3 v2", r3[:, 1] + r3[:, 2]), ("R3 v2＋fibMIL", R3F[:, 1] + R3F[:, 2])):
            r[mk] = auroc(yy, s); r[mk + " 年齡配對"] = A3.AgeM(yy, s, L.age.values.astype(float))()
        r["Δ"] = r["R3 v2＋fibMIL"] - r["R3 v2"]; r["Δ 年齡配對"] = r["R3 v2＋fibMIL 年齡配對"] - r["R3 v2 年齡配對"]
        sub.append(r)
    g = msk & grey
    for target_nm, yy in (("灰區 對 非灰區陰性（越高＝越被當成陽性）", np.where(g, 1, np.where(msk & negm, 0, np.nan))),
                          ("全部不嚴重 對 灰區（越高＝越能分開）", np.where(msk & (y == 1), 1, np.where(g, 0, np.nan)))):
        r = {"split": split, "組": target_nm, "n": int(g.sum())}
        for mk, s in (("R3 v2", r3[:, 1] + r3[:, 2]), ("R3 v2＋fibMIL", R3F[:, 1] + R3F[:, 2])):
            r[mk] = auroc(yy, s); r[mk + " 年齡配對"] = A3.AgeM(yy, s, L.age.values.astype(float))()
        r["Δ"] = r["R3 v2＋fibMIL"] - r["R3 v2"]; r["Δ 年齡配對"] = r["R3 v2＋fibMIL 年齡配對"] - r["R3 v2 年齡配對"]
        sub.append(r)
SUB = pd.DataFrame(sub); SUB.to_csv(f"{OUT}/tables/C_mild_subgroups.csv", index=False, float_format="%.4f")


def ci(x):
    return f"[{fmt(x[0])}, {fmt(x[1])}]"


def dci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]".replace("0.", ".")


Ra = R[R["Δ值"].isna()].copy()
Ra["AUROC [CI]"] = [f"{fmt(a)} {ci(c)}" for a, c in zip(Ra.AUROC, Ra.CI)]
Ra["年齡配對 [CI]"] = [f"{fmt(a)} {ci(c)}" for a, c in zip(Ra["年齡配對"], Ra["年齡配對CI"])]
Ra[["split", "指標", "陽性", "陰性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_csv(f"{OUT}/tables/C_metrics.csv", index=False)
Rd = R[R["Δ值"].notna()].copy()
Rd["Δ [CI]"] = [f"{a:+.3f} {dci(c)}".replace("0.", ".") for a, c in zip(Rd["Δ值"], Rd["ΔCI"])]
Rd[["split", "指標", "模型", "Δ [CI]"]].to_csv(f"{OUT}/tables/C_deltas.csv", index=False)
pd.set_option("display.width", 250)
print(Ra[Ra.split == "OOF"][["指標", "陽性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_string())
print(Rd[Rd.split == "OOF"][["指標", "模型", "Δ [CI]"]].to_string())
print(Ra[Ra.split == "dev"][["指標", "陽性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_string())
print(Rd[(Rd.split == "dev")][["指標", "模型", "Δ [CI]"]].to_string())
print(SUB.round(3).to_string())
log("done")
