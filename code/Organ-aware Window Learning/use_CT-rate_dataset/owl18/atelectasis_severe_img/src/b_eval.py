"""Step B evaluation (CT-rate CPU): 3D CNN scores alone and stacked with the baselines (+ step A lobe scores).
Inputs: runs/<cfg>/oof_f<k>.csv (OOF, train fold k) [+ dev.csv from the final model], work/a_scores.csv (step A OOF/dev scores).
Stacker: multinomial LR (C=1, balanced) on [log r3 p0,p1,p2, logit s_old, CNN logit p2 / logit p1+p2 / logit ppe (+ step A lobe logits)],
fit with the same 5 folds (CNN scores are OOF on the train folds; stacker OOF per fold, dev = refit on all train).
Only folds present are evaluated (pilot: fold 0 only -> metrics on fold 0 rows).
usage: python b_eval.py <cfg> [--nb 1000]"""
import sys, argparse, os, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import auroc, boot_counts, fmt, logit  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("cfg"); ap.add_argument("--nb", type=int, default=1000)
ap.add_argument("--runs", default="/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img/runs")
A = ap.parse_args()
W = "/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img"
AR = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel/atel3"
PASSIVE = {"detail type＝passive_compressive", "字眼：被動／壓迫性"}
RD = f"{A.runs}/{A.cfg}"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


L = pd.read_csv(AR + "/labels_atel3_v1.csv", index_col="volume")
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").reindex(L.index)
L["pe"] = M.y_pleural_effusion.values; L["s_old"] = M.s.values
S = pd.read_csv(W + "/work/a_scores.csv", index_col="volume").reindex(L.index)
for c in S.columns:
    if c != "split":
        L[c] = S[c].values
L["r3_any"] = L.r3_p1 + L.r3_p2
oofs = [pd.read_csv(f"{RD}/oof_f{k}.csv") for k in range(5) if os.path.exists(f"{RD}/oof_f{k}.csv")]
folds_done = [k for k in range(5) if os.path.exists(f"{RD}/oof_f{k}.csv")]
C = pd.concat(oofs + ([pd.read_csv(f"{RD}/dev.csv")] if os.path.exists(f"{RD}/dev.csv") else [])).set_index("volume")
for c in ["p0", "p1", "p2", "ppe"]:
    L["cnn_" + c] = C[c].reindex(L.index).values
L["cnn_any"] = L.cnn_p1 + L.cnn_p2
log("folds", folds_done, "cnn rows", C.shape[0])
trm = (L.split == "train").values & L.fold.isin(folds_done).values & L.cnn_p2.notna().values
dvm = (L.split == "dev").values & L.cnn_p2.notna().values
fold = L.fold.values.astype(int); a3 = L.atel3.values; lab3 = ~np.isnan(a3)


def X_of(cols):
    return np.column_stack([logit(L[c].values) if not c.startswith("log:") else np.log(L[c[4:]].values + 1e-6) for c in cols])


base = ["log:r3_p0", "log:r3_p1", "log:r3_p2", "s_old"]
cnn = ["cnn_p2", "cnn_any", "cnn_ppe"]
lobe = [c for c in ["m_lobeG3_sev_sev", "m_lobeG3_any_sev", "m_lobeG2_noPE_sev"] if c in L.columns]
STK = {"stk3_base+cnn": (base + cnn, "3"), "stkSev_base+cnn": (base + cnn, "sev")}
if lobe:
    STK["stk3_base+cnn+lobe"] = (base + cnn + lobe, "3")
    STK["stkSev_base+cnn+lobe"] = (base + cnn + lobe, "sev")
    STK["stkSev_base+lobe(same rows)"] = (base + lobe, "sev")
lab_sn = np.isin(a3, [0, 2])
SAVED = {}


def fitp(X, rows, kind):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000))
    if kind == "3":
        r = rows & lab3; return m.fit(X[r], a3[r].astype(int))
    r = rows & lab_sn; return m.fit(X[r], (a3[r] == 2).astype(int))


def pr(m, X, rows, kind):
    p = m.predict_proba(X[rows])
    return (p[:, 2], p[:, 1] + p[:, 2]) if kind == "3" else (p[:, 1], p[:, 1])


for nm, (cols, kind) in STK.items():
    X = X_of(cols); ps = np.full(len(L), np.nan); pa = np.full(len(L), np.nan)
    if len(folds_done) == 5:
        for k in range(5):
            rr = trm & (fold == k); ps[rr], pa[rr] = pr(fitp(X, trm & (fold != k), kind), X, rr, kind)
        full = fitp(X, trm, kind); SAVED[nm] = (cols, kind, full)
        if dvm.any():
            ps[dvm], pa[dvm] = pr(full, X, dvm, kind)
    else:   # fold-0 pilot: stacker evaluated by a 5-way patient-grouped split inside the OOF fold rows
        rows = np.where(trm)[0]
        pids = L.patient_id.values[rows]; up = np.unique(pids); rng = np.random.default_rng(0)
        g = dict(zip(up, rng.integers(0, 5, len(up)))); gg = np.array([g[q] for q in pids])
        for j in range(5):
            fr = np.zeros(len(L), bool); fr[rows[gg != j]] = True
            rr = np.zeros(len(L), bool); rr[rows[gg == j]] = True
            ps[rr], pa[rr] = pr(fitp(X, fr, kind), X, rr, kind)
    L[f"{nm}_sev"] = ps; L[f"{nm}_any"] = pa
if SAVED:
    import pickle
    pickle.dump({"stackers": SAVED, "note": "inputs: logit(score) except log:col = log(prob); cnn = runs/<cfg> final model; "
                 "lobe = step A lobe GBMs (models/a_fusion_models.pkl)"}, open(f"{W}/models/b_stackers_{A.cfg}.pkl", "wb"))

SC = {"old": ("s_old", "s_old"), "r3": ("r3_p2", "r3_any"), "cnn": ("cnn_p2", "cnn_any")}
if "m_stack_r3+lobeGBM_sev" in L.columns:
    SC["A_stack(lobe)"] = ("m_stack_r3+lobeGBM_sev", "m_stack_r3+lobeGBM_any")
for nm in STK:
    SC[nm] = (f"{nm}_sev", f"{nm}_any")
if "m_r3+lobe_gbm_sev_vs_neg_sev" in L.columns:
    SC["A_gbm_sev(lobe)"] = ("m_r3+lobe_gbm_sev_vs_neg_sev", "m_r3+lobe_gbm_sev_vs_neg_any")


class AgeM:
    def __init__(self, y, s, age, tol=2):
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age)
        self.idx = np.where(ok)[0]
        y, s, age = y[ok], s[ok], age[ok].astype(int)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.g = []
        for a in np.unique(age[pos]):
            p = pos[age[pos] == a]; n = neg[np.abs(age[neg] - a) <= tol]
            if len(n):
                n = n[np.argsort(s[n], kind="mergesort")]; sn = s[n]
                self.g.append((p, n, np.searchsorted(sn, s[p], "left"), np.searchsorted(sn, s[p], "right")))

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]
        num = den = 0.0
        for p, n, lo, hi in self.g:
            cw = np.r_[0.0, np.cumsum(w[n])]; wp = w[p]
            num += (wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += wp.sum() * cw[-1]
        return num / den if den else np.nan


def targets(d):
    a3 = d.atel3.values; nope = d.pe.values != 1; lobar = ~d.reason.isin(PASSIVE).values
    return {"S1": ("sev", np.where(a3 == 2, 1, np.where(a3 == 0, 0, np.nan))),
            "S1b": ("sev", np.where((a3 == 2) & nope, 1, np.where((a3 == 0) & nope, 0, np.nan))),
            "S1b_lobar": ("sev", np.where((a3 == 2) & nope & lobar, 1, np.where((a3 == 0) & nope, 0, np.nan))),
            "S1b_passive": ("sev", np.where((a3 == 2) & nope & ~lobar, 1, np.where((a3 == 0) & nope, 0, np.nan))),
            "S2": ("any", np.where(a3 == 1, 1, np.where(a3 == 0, 0, np.nan))),
            "S3": ("sev", np.where(a3 == 2, 1, np.where(a3 == 1, 0, np.nan)))}


out, rec = [], []
for split, msk, seed in (("OOF", trm, 0), ("dev", dvm, 1)):
    if not msk.any():
        continue
    d = L[msk]; age = d.age.values.astype(float); Wb = boot_counts(d.patient_id.values, A.nb, seed)
    for mid, (key, y) in targets(d).items():
        boots = {}
        for mk, (cs, ca) in SC.items():
            s = d[cs if key == "sev" else ca].values
            if np.isnan(s).all():
                continue
            am = AgeM(y, s, age); ba = np.array([auroc(y, s, w) for w in Wb]); bm = np.array([am(w) for w in Wb]); boots[mk] = (ba, bm)
            out.append({"split": split, "指標": mid, "陽性": int(np.nansum(y == 1)), "陰性": int(np.nansum(y == 0)), "模型": mk,
                        "AUROC": auroc(y, s), "CI": tuple(np.nanpercentile(ba, [2.5, 97.5])), "年齡配對": am(),
                        "年齡配對CI": tuple(np.nanpercentile(bm, [2.5, 97.5]))})
        for mk in boots:
            for ref in ("old", "r3"):
                if mk in ("old", "r3"):
                    continue
                for i, tag in ((0, ""), (1, "年齡配對")):
                    dd = boots[mk][i] - boots[ref][i]
                    out.append({"split": split, "指標": mid, "模型": mk, "Δ對": ref + tag, "Δ": np.nanmean(dd), "ΔCI": tuple(np.nanpercentile(dd, [2.5, 97.5]))})
    nope = d.pe.values != 1; negs = (d.atel3.values == 0) & nope
    for spec in (0.90, 0.95):
        for mk, (cs, ca) in SC.items():
            s = d[cs].values
            if np.isnan(s).all():
                continue
            thr = np.nanquantile(s[negs], spec)
            for g, gm in (("無積液嚴重（全部）", (d.atel3.values == 2) & nope),
                          ("無積液肺葉性嚴重", (d.atel3.values == 2) & nope & ~d.reason.isin(PASSIVE).values),
                          ("無積液被動／壓迫性嚴重", (d.atel3.values == 2) & nope & d.reason.isin(PASSIVE).values)):
                rec.append({"split": split, "特異度": spec, "模型": mk, "組": g, "n": int(gm.sum()), "召回": float((s[gm] > thr).mean()),
                            "召回例數": int((s[gm] > thr).sum())})
R = pd.DataFrame(out); R.to_pickle(f"{W}/work/b_metrics_{A.cfg}.pkl")
pd.DataFrame(rec).to_csv(f"{W}/tables/b3_recall_{A.cfg}.csv", index=False, float_format="%.4f")


def ci(x):
    return f"[{fmt(x[0])}, {fmt(x[1])}]"


def dci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]".replace("0.", ".")


Ra = R[R["Δ對"].isna()]
Ra = Ra.assign(**{"AUROC [CI]": [f"{fmt(a)} {ci(c)}" for a, c in zip(Ra.AUROC, Ra.CI)],
                  "年齡配對 [CI]": [f"{fmt(a)} {ci(c)}" for a, c in zip(Ra["年齡配對"], Ra["年齡配對CI"])]})
Ra[["split", "指標", "陽性", "陰性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_csv(f"{W}/tables/b2_metrics_{A.cfg}.csv", index=False)
Rd = R[R["Δ對"].notna()]
Rd = Rd.assign(Δs=[f"{a:+.3f} {dci(c)}".replace("0.", ".") for a, c in zip(Rd["Δ"], Rd["ΔCI"])])
Rd[["split", "指標", "模型", "Δ對", "Δs"]].to_csv(f"{W}/tables/b2_deltas_{A.cfg}.csv", index=False)
L.loc[trm | dvm].filter(regex="^cnn_|^stk").assign(split=L.split[trm | dvm]).to_csv(f"{W}/work/b_scores_{A.cfg}.csv", float_format="%.6f")
print(Ra[["split", "指標", "陽性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_string())
print(Rd[Rd["Δ對"].isin(["r3", "old", "r3年齡配對"])][["split", "指標", "模型", "Δ對", "Δs"]].to_string())
print(pd.DataFrame(rec).query("特異度==0.9").to_string())
