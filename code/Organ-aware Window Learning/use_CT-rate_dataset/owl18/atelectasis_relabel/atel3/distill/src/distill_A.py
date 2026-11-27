#!/usr/bin/env python3
"""Knowledge distillation, experiment A (CPU): three-class head student on the 27-d opt6 atelectasis features (R3 architecture),
loss = alpha * CE(hard, class-balanced) + (1 - alpha) * T^2 * KL(teacher_T || student_T), L2 as sklearn C = 0.1.
Labels: atel3 v2 only (labels_atel3_v2.csv); evaluation labels never changed.

Teacher (3-class soft target) = multinomial LR (balanced, C=1) on [log R3 v2 p0,p1,p2, logit v6 s, 3 lobe-GBM logits]
  = the 3-class version of stack v2 (same components: v6 s + R3 v2 + lobe GBMs).
NO LEAKAGE (nested):  a teacher fitted on train minus fold-set E builds its own stacker inputs by CV inside train\\E.
  outer fold k : soft targets for the training folds j != k come from teacher(E = {k, j}) (never sees fold k nor fold j);
                 the student is trained on folds != k and scored on fold k.  (alpha, T) chosen by inner CV over folds != k
                 (inner validation on HARD labels; inner soft targets are the same outer-k ones -> second-order effect on
                 selection only, never on the outer score.)
  dev          : student refit on all train with the standard OOF soft targets (teacher(E={k}) on fold k), teacher(E={}) for dev rows.
Variants: A1 = hard-labelled rows only (grey masked, as R3); A2 = A1 + rows with NaN hard label or grey rows, soft-only.
Also: student added to the stack (binary LR as stack v2).  Writes atel3/distill/.  test_locked / official valid never read."""
import itertools, json, os, pickle, sys, time, warnings
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
torch.set_num_threads(2)
AT = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel/atel3"
SI = "/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img"
sys.path.insert(0, AT + "/src"); sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
import atel3_train as A3  # noqa: E402
from at_common import auroc, boot_counts, fmt, logit  # noqa: E402

OUT = AT + "/distill"
for d in ("models", "work", "tables", "logs"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
GRID_A = [0.0, 0.3, 0.5, 0.7]; GRID_T = [1.0, 2.0, 4.0]
NB = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


L = pd.read_csv(AT + "/labels_atel3_v2.csv", index_col="volume")
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").reindex(L.index)
vols = L.index; N = len(L)
trm = (L.split == "train").values; dvm = (L.split == "dev").values
fold = np.where(L.fold.isna(), -1, L.fold).astype(int)
y = L.atel3.values.astype(float)
grey = (L.grey.values == 1)
hard_ok = trm & ~np.isnan(y) & ~grey           # R3 (b): grey masked
lab3 = ~np.isnan(y)                             # lobe GBM / teacher stacker: grey counted as 0 (as stack v2 / a_eval)
nope = (M.y_pleural_effusion != 1).values
PAS = {"detail type＝passive_compressive", "字眼：被動／壓迫性"}
s_old = M.s.values
X27, names27, dirs27 = A3.load_feats(A3.R7, vols)
rows = [json.loads(l) for l in open(SI + "/work/lobe_feats.jsonl")]
F = pd.DataFrame([r for r in rows if "error" not in r]).set_index("volume").drop(columns=["sec"], errors="ignore").astype(float).reindex(vols)
src = open(SI + "/src/a_eval.py").read()
ns = {"np": np, "pd": pd, "F": F, "trm": trm, "LOBES": ["LUL", "LLL", "RUL", "RML", "RLL"]}
exec(src[src.index("# ------------------------------------------------------------------ derived features"):src.index("FEATS = list(D.columns)")], ns)
Xlobe = ns["D"].values.astype(np.float32)
FOLDS = [0, 1, 2, 3, 4]
log("data", X27.shape, Xlobe.shape, "train", trm.sum(), "dev", dvm.sum())


def gbm():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=.04, max_depth=3, min_samples_leaf=40, l2_regularization=2.0,
                                          class_weight="balanced", random_state=0)


def S_of(E):
    return trm & ~np.isin(fold, list(E))


def fit_base(E):
    """R3 v2 + two lobe GBMs fitted on train minus folds E."""
    S = S_of(E)
    r3 = A3.fit_mn(X27[S & hard_ok], y[S & hard_ok].astype(int))
    g3 = gbm().fit(Xlobe[S & lab3], y[S & lab3].astype(int))
    sb = S & np.isin(y, [0, 2]) & nope
    g2 = gbm().fit(Xlobe[sb], (y[sb] == 2).astype(int))
    return tuple(sorted(E)), (r3, g3, g2)


def base_feats(models, rr):
    r3, g3, g2 = models
    p = r3.predict_proba(X27[rr]); p3 = g3.predict_proba(Xlobe[rr]); p2 = g2.predict_proba(Xlobe[rr])[:, 1]
    return np.c_[np.log(p + 1e-6), logit(s_old[rr]), logit(p3[:, 2]), logit(p3[:, 1] + p3[:, 2]), logit(p2)]


# all base fits needed: E of size 0..3 (teacher(E) needs E and E+{j})
Es = [()] + [c for r in (1, 2, 3) for c in itertools.combinations(FOLDS, r)]
t0 = time.time()
BASE = dict(Parallel(n_jobs=6)(delayed(fit_base)(E) for E in Es))
log("base fits", len(BASE), round(time.time() - t0), "s")


def teacher(E):
    """3-class teacher fitted on train \\ E; stacker trained on CV-within-(train \\ E) base predictions. returns predict-logits fn."""
    S = S_of(E); ks = [j for j in FOLDS if j not in E]
    Z = np.full((N, 7), np.nan)
    for j in ks:
        rr = S & (fold == j); Z[rr] = base_feats(BASE[tuple(sorted(set(E) | {j}))], rr)
    fr = S & lab3
    st = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000)).fit(Z[fr], y[fr].astype(int))
    allm = BASE[tuple(sorted(E))]

    def predict(rr):
        return st.decision_function(base_feats(allm, rr))
    return predict, st


# soft-target logits
soft_outer = np.full((5, N, 3), np.nan)    # [k] = soft logits for train rows in folds != k (teacher(E={k,j}) on fold j)
for k in FOLDS:
    for j in FOLDS:
        if j == k:
            continue
        pr, _ = teacher((k, j)); rr = trm & (fold == j); soft_outer[k][rr] = pr(rr)
soft_full = np.full((N, 3), np.nan)        # standard OOF teacher (for evaluation of the teacher, final student, CNN final)
TEACH = {}
for k in FOLDS:
    pr, st = teacher((k,)); rr = trm & (fold == k); soft_full[rr] = pr(rr); TEACH[k] = st
pr, st = teacher(()); soft_full[dvm] = pr(dvm); TEACH["full"] = st
log("soft targets done", round(time.time() - t0), "s")


def softmax(z, T=1.0):
    z = z / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


# ------------------------------------------------------------------ student
def train_student(tr_rows, soft_logits, alpha, T, variant, C=0.1):
    """returns (scaler mean, sd, W, b).  tr_rows: candidate train rows; hard part on hard_ok rows; soft part on hard_ok rows (A1)
    or additionally on NaN / grey rows (A2)."""
    hard = tr_rows & hard_ok
    soft = hard.copy() if variant == "A1" else (tr_rows & (hard_ok | np.isnan(y) | grey))
    use = hard | soft
    Xu = X27[use]; mu = Xu.mean(0); sd = Xu.std(0) + 1e-9
    Xt = torch.tensor((Xu - mu) / sd, dtype=torch.float64)
    yh = y[use]; hm = hard[use]; sm = soft[use]
    cnt = np.bincount(y[hard].astype(int), minlength=3).astype(float); cw = cnt.sum() / (3 * cnt)
    wh = np.where(hm, cw[np.nan_to_num(yh, nan=0).astype(int)], 0.0)
    ws = np.where(sm, np.where(hm, cw[np.nan_to_num(yh, nan=0).astype(int)], 1.0), 0.0)
    Nn = float(hm.sum())
    yt = torch.tensor(np.nan_to_num(yh, nan=0).astype(int)); wht = torch.tensor(wh); wst = torch.tensor(ws)
    pt = torch.tensor(softmax(np.nan_to_num(soft_logits[use]), T)) if alpha < 1 else None
    W = torch.zeros(27, 3, dtype=torch.float64, requires_grad=True); b = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=500, tolerance_grad=1e-8, tolerance_change=1e-11, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xt @ W + b
        loss = (W ** 2).sum() / (2 * C * Nn)
        if alpha > 0:
            ce = torch.nn.functional.cross_entropy(z, yt, reduction="none")
            loss = loss + alpha * (wht * ce).sum() / Nn
        if alpha < 1:
            lq = torch.log_softmax(z / T, 1)
            kl = (pt * (torch.log(pt + 1e-12) - lq)).sum(1)
            loss = loss + (1 - alpha) * T * T * (wst * kl).sum() / Nn
        loss.backward(); return loss
    opt.step(closure)
    return mu, sd, W.detach().numpy(), b.detach().numpy()


def predict_student(m, rr):
    mu, sd, W, b = m
    return softmax(((X27[rr] - mu) / sd) @ W + b)


class AgeM(A3.AgeM):
    pass


def sel_metric(P, rr):
    a = y[rr]; age = L.age.values[rr].astype(float)
    s1 = np.where(a == 2, 1, np.where(a == 0, 0, np.nan)); s2 = np.where(a == 1, 1, np.where(a == 0, 0, np.nan))
    return 0.5 * (AgeM(s1, P[:, 2], age)() + AgeM(s2, P[:, 1] + P[:, 2], age)())


def select(rows_pool, soft_logits, variant):
    """inner CV over the folds present in rows_pool; returns best (alpha, T) and the grid table."""
    ks = sorted(set(fold[rows_pool]))
    res = []
    for a_, T_ in itertools.product(GRID_A, GRID_T):
        sc = []
        for j in ks:
            m = train_student(rows_pool & (fold != j), soft_logits, a_, T_, variant)
            rr = rows_pool & (fold == j); sc.append(sel_metric(predict_student(m, rr), rr))
        res.append({"alpha": a_, "T": T_, "inner": float(np.mean(sc))})
    R = pd.DataFrame(res)
    b = R.loc[R.inner.idxmax()]
    return (float(b.alpha), float(b["T"])), R


STU = {}; SEL = []
P_st = {v: np.full((N, 3), np.nan) for v in ("A1", "A2")}
for v in ("A1", "A2"):
    for k in FOLDS:
        pool = trm & (fold != k)
        (a_, T_), R = select(pool, soft_outer[k], v)
        SEL.append({"variant": v, "outer_fold": k, "alpha": a_, "T": T_, "inner_best": R.inner.max(),
                    "inner_alpha1_ref": None})
        R.assign(variant=v, outer_fold=k).to_csv(f"{OUT}/work/grid_{v}_f{k}.csv", index=False)
        m = train_student(pool, soft_outer[k], a_, T_, v); rr = trm & (fold == k); P_st[v][rr] = predict_student(m, rr)
        STU[(v, k)] = m
        log(v, "fold", k, "alpha", a_, "T", T_, "inner", round(R.inner.max(), 4))
    (a_, T_), R = select(trm, soft_full, v)
    R.assign(variant=v, outer_fold="full").to_csv(f"{OUT}/work/grid_{v}_full.csv", index=False)
    m = train_student(trm, soft_full, a_, T_, v); P_st[v][dvm] = predict_student(m, dvm); STU[(v, "full")] = m
    SEL.append({"variant": v, "outer_fold": "full(dev)", "alpha": a_, "T": T_, "inner_best": R.inner.max()})
    log(v, "full alpha", a_, "T", T_)
# alpha = 1 reference student (pure hard CE, torch) -> must reproduce R3 v2
P_ref = np.full((N, 3), np.nan)
for k in FOLDS:
    m = train_student(trm & (fold != k), soft_outer[k], 1.0, 1.0, "A1"); rr = trm & (fold == k); P_ref[rr] = predict_student(m, rr)
pd.DataFrame(SEL).to_csv(f"{OUT}/tables/A_selection.csv", index=False)

# ------------------------------------------------------------------ references + student-in-stack
S2v = pd.read_csv(AT + "/v2/work/scores_v2.csv", index_col="volume").reindex(vols)
r3 = S2v[["r3_p0", "r3_p1", "r3_p2"]].values; stack_v2 = S2v.stack_sev.values
log("alpha=1 torch student vs R3 v2 (sklearn) max|diff| p2:", float(np.nanmax(np.abs(P_ref[trm][:, 2] - r3[trm][:, 2]))))
LOB = np.full((N, 3), np.nan)   # lobe logits as used in stack v2 (OOF from base fits E={k}; dev E={})
for k in FOLDS:
    rr = trm & (fold == k); LOB[rr] = base_feats(BASE[(k,)], rr)[:, 4:]
LOB[dvm] = base_feats(BASE[()], dvm)[:, 4:]
TP = softmax(soft_full)     # teacher probs (OOF)


def stack_bin(extra):
    Xs = np.c_[np.log(r3 + 1e-6), logit(s_old), LOB, extra]
    sn = np.isin(y, [0, 2]); out = np.full(N, np.nan); ms = {}
    for k in FOLDS:
        fr = trm & (fold != k) & sn; rr = trm & (fold == k)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000)).fit(Xs[fr], (y[fr] == 2).astype(int))
        out[rr] = m.predict_proba(Xs[rr])[:, 1]; ms[k] = m
    fr = trm & sn
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000)).fit(Xs[fr], (y[fr] == 2).astype(int))
    out[dvm] = m.predict_proba(Xs[dvm])[:, 1]; ms["full"] = m
    return out, ms


st_A1, ms_A1 = stack_bin(np.log(P_st["A1"] + 1e-6)); st_A2, ms_A2 = stack_bin(np.log(P_st["A2"] + 1e-6))
pickle.dump({"teachers_standard_OOF": TEACH, "base_models": BASE, "students": STU, "selection": SEL,
             "stack_plus_student": {"A1": ms_A1, "A2": ms_A2},
             "notes": "student = (mu, sd, W, b) on X27 (atel3_train.load_feats(R7)); softmax(((x-mu)/sd)@W+b). "
                      "teacher = LR on [log R3 p0..2, logit v6 s, 3 lobe logits]; base_models keyed by excluded folds."},
            open(f"{OUT}/models/distill_A.pkl", "wb"))
np.savez_compressed(f"{OUT}/work/soft_targets.npz", volumes=np.array(vols), soft_outer=soft_outer, soft_full=soft_full)
SC = pd.DataFrame({"teacher_p0": TP[:, 0], "teacher_p1": TP[:, 1], "teacher_p2": TP[:, 2],
                   "A1_p0": P_st["A1"][:, 0], "A1_p1": P_st["A1"][:, 1], "A1_p2": P_st["A1"][:, 2],
                   "A2_p0": P_st["A2"][:, 0], "A2_p1": P_st["A2"][:, 1], "A2_p2": P_st["A2"][:, 2],
                   "stack_A1": st_A1, "stack_A2": st_A2, "split": L.split.values}, index=vols)
SC.loc[trm | dvm].to_csv(f"{OUT}/work/scores_A.csv", float_format="%.6f")

# ------------------------------------------------------------------ evaluation
LOBAR = (~L.reason.isin(PAS).values) & (L.v2_change.fillna("").values == "")
st_all = M.status.values


def targets(msk):
    a = y[msk]; npe = nope[msk]; lob = LOBAR[msk]; st = st_all[msk]
    return [("S1", "sev", np.where(a == 2, 1, np.where(a == 0, 0, np.nan))),
            ("S1a", "sev", np.where(a == 2, 1, np.where((a == 0) & (st == "absent"), 0, np.nan))),
            ("S1b", "sev", np.where((a == 2) & npe, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("lobar", "sev", np.where((a == 2) & npe & lob, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("S2", "any", np.where(a == 1, 1, np.where(a == 0, 0, np.nan))),
            ("S3", "sev", np.where(a == 2, 1, np.where(a == 1, 0, np.nan)))]


SCO = {"v6 s": (s_old, s_old), "R3 v2": (r3[:, 2], r3[:, 1] + r3[:, 2]), "堆疊 v2": (stack_v2, stack_v2),
       "teacher（三類）": (TP[:, 2], TP[:, 1] + TP[:, 2]),
       "student A1": (P_st["A1"][:, 2], P_st["A1"][:, 1] + P_st["A1"][:, 2]),
       "student A2（含 NaN soft）": (P_st["A2"][:, 2], P_st["A2"][:, 1] + P_st["A2"][:, 2]),
       "堆疊＋student A1": (st_A1, st_A1), "堆疊＋student A2": (st_A2, st_A2)}
PAIRS = [("student A1", "R3 v2"), ("student A2（含 NaN soft）", "R3 v2"), ("堆疊＋student A1", "堆疊 v2"), ("堆疊＋student A2", "堆疊 v2"),
         ("student A1", "堆疊 v2"), ("teacher（三類）", "R3 v2"), ("teacher（三類）", "堆疊 v2"), ("堆疊＋student A2", "v6 s")]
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
R = pd.DataFrame(out); R.to_pickle(f"{OUT}/work/metrics_A.pkl")


def ci(x):
    return f"[{fmt(x[0])}, {fmt(x[1])}]"


def dci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]".replace("0.", ".")


Ra = R[R["Δ值"].isna()].copy()
Ra["AUROC [CI]"] = [f"{fmt(a)} {ci(c)}" for a, c in zip(Ra.AUROC, Ra.CI)]
Ra["年齡配對 [CI]"] = [f"{fmt(a)} {ci(c)}" for a, c in zip(Ra["年齡配對"], Ra["年齡配對CI"])]
Ra[["split", "指標", "陽性", "陰性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_csv(f"{OUT}/tables/A_metrics.csv", index=False)
Rd = R[R["Δ值"].notna()].copy()
Rd["Δ [CI]"] = [f"{a:+.3f} {dci(c)}".replace("0.", ".") for a, c in zip(Rd["Δ值"], Rd["ΔCI"])]
Rd[["split", "指標", "模型", "Δ [CI]"]].to_csv(f"{OUT}/tables/A_deltas.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(SEL).to_string())
print(Ra[Ra.split == "OOF"][["指標", "陽性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_string())
print(Rd[Rd.split == "OOF"][["指標", "模型", "Δ [CI]"]].to_string())
print(Ra[Ra.split == "dev"][["指標", "陽性", "模型", "AUROC [CI]", "年齡配對 [CI]"]].to_string())
print(Rd[(Rd.split == "dev") & Rd["模型"].str.contains("年齡配對")][["指標", "模型", "Δ [CI]"]].to_string())
log("done")
