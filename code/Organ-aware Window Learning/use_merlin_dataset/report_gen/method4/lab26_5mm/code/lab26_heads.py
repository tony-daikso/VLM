#!/usr/bin/env python3
"""lab26_5mm heads (CPU).  One 'arm' = one target.  26 new-label keys (Qwen3-32B four-state labels25) + 'osteo_hu' (L1 HU<=110 image label) + 'fracture_ycs' (old y_cs, reference).
Uniform candidate family; selection ONLY by train 5-fold OOF AUROC (folds = oof5/folds.csv).  val scores = full-train refit (never used for selection).
Only 5 mm derived inputs: S5 (oof5/s5feat), Q (oof5_25/qfeat), RADAR+ (fracture_improve/r4/cpu/radar_mat.npz; weights include Merlin fine-tune), S3 measures (feat5/*.csv, old-14 T1 only),
fracture B_unit tokens (fracture_improve/head/tok from feat5/main).  Test split never opened (whitelist train/val only).  Existing files are only read."""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); sys.path.insert(0, str(M5 / "code/m5mm"))
from s5b_heads import Head  # noqa
from s5_common import whitelist, SPEC  # noqa
warnings.filterwarnings("ignore")
OUT = M5 / "lab26_5mm"
NEW12 = ["hepatomegaly", "pancreatic_atrophy", "renal_cyst", "submucosal_edema", "pleural_effusion", "atelectasis", "cardiomegaly",
         "coronary_artery_calcification", "aortic_valve_calcification", "prostate_enlargement", "hiatal_hernia", "generalized_edema"]
OLD14 = ["hepatic_steatosis", "surgically_absent_gallbladder", "splenomegaly", "hydronephrosis", "abdominal_aortic_aneurysm", "atherosclerosis", "osteopenia",
         "bowel_obstruction", "appendicitis", "ascites", "free_air", "gallstones", "biliary_ductal_dilation", "fracture"]
KEYS = NEW12 + OLD14
ARMS = KEYS + ["osteo_hu", "fracture_ycs"]
BL = dict(hepatomegaly=["o_liver", "o_spleen", "o_stomach"], pancreatic_atrophy=["o_pancreas", "o_liver"],
          renal_cyst=["o_kidney_left", "o_kidney_right", "u_hydronephrosis"], submucosal_edema=["o_small_bowel", "o_colon", "u_bowel"],
          pleural_effusion=["b_ribs", "r_all", "o_liver", "o_spleen", "o_aorta", "u_ascites"], atelectasis=["b_ribs", "r_all", "o_liver", "o_spleen", "o_aorta", "u_ascites"],
          cardiomegaly=["o_aorta", "r_all", "b_ribs", "o_liver"], coronary_artery_calcification=["o_aorta", "u_atherosclerosis", "r_all"],
          aortic_valve_calcification=["o_aorta", "u_atherosclerosis", "r_all"], prostate_enlargement=["u_pelvis_fx", "u_rlq", "b_all"],
          hiatal_hernia=["o_stomach", "o_liver", "o_aorta", "r_all", "b_ribs"], generalized_edema=["o_liver", "u_ascites", "r_all"])
for k in OLD14: BL[k] = SPEC[k]["blocks"]
BL["osteo_hu"] = SPEC["osteopenia"]["blocks"]; BL["fracture_ycs"] = SPEC["fracture"]["blocks"]
# RADAR organ indices (RADAR ORGANS order): 1 aorta 5 large_bowel 6 duodenum 9 femur 10 gallbladder 12 heart 13 hip 15 iliac_artery 19 kidney 20 liver 21 lung 22 pancreas
# 23 portal 25 rib 26 sacrum 28 small_bowel 29 spleen 30 stomach 32 bladder 34 lumbar 35 thoracic
RO = dict(hepatomegaly=[20, 29], pancreatic_atrophy=[22, 20], renal_cyst=[19], submucosal_edema=[28, 5], pleural_effusion=[21, 12, 25], atelectasis=[21],
          cardiomegaly=[12, 21, 1], coronary_artery_calcification=[12, 1], aortic_valve_calcification=[12, 1], prostate_enlargement=[32],
          hiatal_hernia=[30, 7, 12, 20], generalized_edema=[2, 11, 17],
          hepatic_steatosis=[20, 29], surgically_absent_gallbladder=[10, 20], splenomegaly=[29], hydronephrosis=[19, 32], abdominal_aortic_aneurysm=[1, 15],
          atherosclerosis=[1, 15], osteopenia=[34, 35, 26], bowel_obstruction=[28, 5], appendicitis=[5, 28], ascites=[20, 29, 28], free_air=[28, 5, 30],
          gallstones=[10, 20], biliary_ductal_dilation=[20, 22, 10, 6, 23], fracture=[25, 34, 35, 26, 13, 9])
RO["osteo_hu"] = RO["osteopenia"]; RO["fracture_ycs"] = RO["fracture"]
SRC = {a: (a if a in KEYS else ("osteopenia" if a == "osteo_hu" else "fracture")) for a in ARMS}   # spec key
POS, NEGS = "present", {"absent", "not_mentioned"}


def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def load_labels(arm, ids):
    if arm in KEYS:
        st = {}
        for line in open(M5 / "runs5/labels25/labels25_all.jsonl"):
            r = json.loads(line)
            if r["split"] in ("train", "val"): st[r["case_id"]] = r["items"][arm]["status"]
        s = pd.Series(st).reindex(ids)
        y = np.where(s == POS, 1.0, np.where(s.isin(NEGS), 0.0, np.nan)); return y, s.values
    if arm == "osteo_hu":
        y = pd.read_csv(M5 / "osteoporosis_5mm/labels_5mm_trval.csv").set_index("study_id")["y110"].reindex(ids).values.astype(float)
    else:
        y = pd.read_csv(M5 / "oof5_split/labels/labels_cs_fracture_trval.csv").set_index("study_id")["y_cs"].reindex(ids).values.astype(float)
    st = np.where(np.isnan(y), "excluded", np.where(y == 1, "present", "absent")); return y, st


def get_s5(ids, blocks):
    fd = M5 / "oof5/s5feat"; lay = json.load(open(fd / "blocks.json"))["blocks"]
    Xs, Ps, pid = [], [], []
    for p in sorted(fd.glob("part_*of*.npz")):
        if ".tmp" in p.name: continue
        z = np.load(p); pid += list(z["ids"])
        xs = [z["X"][:, lay[b]["start"]:lay[b]["start"] + lay[b]["n"]].astype(np.float32) for b in blocks]
        ps = [z["present"][:, lay[b]["start"]:lay[b]["start"] + lay[b]["n"]] for b in blocks]
        Xs.append(np.concatenate([x.reshape(len(x), -1) for x in xs], 1)); Ps.append(np.concatenate([np.repeat(pp, 448, 1) for pp in ps], 1))
    X = np.concatenate(Xs); P = np.concatenate(Ps); o = pd.Series(np.arange(len(pid)), index=pid).reindex(ids).values
    X = X[o]; P = P[o]; X[~P] = np.nan
    return X


def get_q(ids):
    q = pd.concat([pd.read_csv(f) for f in sorted((M5 / "oof5_25/qfeat").glob("part_*of40.csv"))]).drop_duplicates("study_id").set_index("study_id").reindex(ids)
    q = q.drop(columns=[c for c in q.columns if c.startswith("_")]).astype(float); q = q.loc[:, q.std() > 0]
    for c in q.columns:
        if any(t in c for t in ("_vol", "_ml", "_zext", "_xext", "_yext", "_area", "ccal", "avc_", "kid_", "_vox")): q[c] = np.sign(q[c]) * np.log1p(np.abs(q[c]))
    return q


def get_meas(ids, spec):
    import re
    ms = []
    for fn, c in spec.get("measure", []):
        df = pd.read_csv(M5 / "feat5" / fn).drop_duplicates("study_id").set_index("study_id")
        sel = [x for x in df.columns if x != "study_id" and (re.search(c, x) if isinstance(c, str) else x in c)]
        ms.append(df.reindex(ids)[sel].apply(pd.to_numeric, errors="coerce"))
    if not ms: return None
    Mx = pd.concat(ms, axis=1)
    for a_, b_ in spec.get("diff", []):
        if a_ in Mx and b_ in Mx: Mx[f"{a_}-{b_}"] = Mx[a_] - Mx[b_]
    Mx = Mx.loc[:, ~Mx.columns.duplicated()].replace([np.inf, -np.inf], np.nan)
    return Mx.values.astype(np.float32) if Mx.shape[1] else None


def get_radar(ids, d, ret_all=False):
    z = np.load(M5 / "fracture_improve/r4/cpu/radar_mat.npz", allow_pickle=True)
    o = pd.Series(np.arange(len(z["ids"])), index=z["ids"]).reindex(ids).values; assert not np.isnan(o).any(); o = o.astype(int)
    W = z["W"][o]; Og = z["Og"][o].astype(np.float32); P = z["P"][o]
    if ret_all: return W, Og, P
    return np.concatenate([W] + [np.where(P[:, [k]], Og[:, k], np.nan) for k in RO[d]], 1).astype(np.float32)


def auc(y, s):
    k = ~np.isnan(y) & ~np.isnan(s)
    return roc_auc_score(y[k], s[k]) if k.sum() and y[k].min() != y[k].max() else np.nan


class HGB:
    def __init__(s): s.m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, min_samples_leaf=40, class_weight="balanced", random_state=0)
    def fit(s, X, M, y, rows): s.m.fit(M[rows], y[rows].astype(int)); return s
    def score(s, X, M, rows): return s.m.decision_function(M[rows])


def run_cand(mk, X, M, y, split, fold, scope, nj=1):
    n = len(y); s = np.full(n, np.nan); trl = (split == "train") & ~np.isnan(y) & scope
    jobs = [(np.where(trl & (fold != k))[0], np.where((split == "train") & (fold == k) & scope)[0]) for k in range(5)] + [(np.where(trl)[0], np.where((split == "val") & scope)[0])]
    res = Parallel(n_jobs=nj)(delayed(lambda f, e: mk().fit(X, M, y, f).score(X, M, e))(f, e) for f, e in jobs) if nj > 1 else [mk().fit(X, M, y, f).score(X, M, e) for f, e in jobs]
    for (f, e), r in zip(jobs, res): s[e] = r
    return s


def stack_scores(cols, y, split, fold, scope, C=0.1):
    """LR stacker on train-OOF logits (z-scored by train stats): train = cross-fit over folds, val = fit on all train OOF."""
    F = np.c_[tuple(cols)].astype(float); tr = (split == "train") & scope; ok = tr & ~np.isnan(y) & ~np.isnan(F).any(1)
    mu, sd = np.nanmean(F[tr], 0), np.nanstd(F[tr], 0) + 1e-6; F = (F - mu) / sd
    mk = lambda: LogisticRegression(C=C, class_weight="balanced", max_iter=300)
    out = np.full(len(y), np.nan)
    for k in range(5):
        m = mk().fit(F[ok & (fold != k)], y[ok & (fold != k)].astype(int)); e = tr & (fold == k); out[e] = m.decision_function(F[e])
    m = mk().fit(F[ok], y[ok].astype(int)); v = (split == "val") & scope & ~np.isnan(F).any(1); out[v] = m.decision_function(F[v])
    return out


def fracture_extras(ids, y, split, fold, scope, S, nj):
    """B_unit (40 per-unit LR on feat5/main tokens, z-mean), RADAR+ probe (W / BONE / ALL, C by train OOF), stacks."""
    H = M5 / "fracture_improve/head"; I, X, Mk = [], [], []
    for p in sorted((H / "tok").glob("p*.npz")):
        z = np.load(p, allow_pickle=True); I += [str(i) for i in z["ids"]]; X.append(z["X"]); Mk.append(z["M"]); sel = z["sel"]
    X = np.concatenate(X); Mk = np.concatenate(Mk); o = pd.Series(np.arange(len(I)), index=I).reindex(ids).values.astype(int); X = X[o]; Mk = Mk[o]
    tm = pd.read_csv(M5 / "feat5/token_meta.csv").set_index("tok").loc[sel].reset_index(); N = len(ids)
    units = [("bone3", u) for u in pd.unique(tm[tm.group == "bone3"].unit)] + [("rib3", u) for u in pd.unique(tm[tm.group == "rib3"].unit)] + \
            [("ru_pelvis_fx", u) for u in pd.unique(tm[tm.group == "ru_pelvis_fx"].unit)] + [("organ3", "lumbar_spine")]
    def flat(g, u):
        ix = np.where((tm.group == g) & (tm.unit == u))[0]; x = X[:, ix].astype(np.float32); x[~Mk[:, ix]] = np.nan; return x.reshape(N, -1)
    def one(g, u): return run_cand(lambda: Head(0.01, "balanced"), flat(g, u), None, y, split, fold, scope)
    SU = Parallel(n_jobs=nj)(delayed(one)(g, u) for g, u in units); log("B_unit units done", len(units))
    tr = (split == "train") & scope
    zs = lambda s: (s - np.nanmean(s[tr])) / (np.nanstd(s[tr]) + 1e-9)
    S["B_unit"] = np.nanmean(np.stack([zs(s) for s in SU], 1), 1)
    W, Og, P = get_radar(ids, None, ret_all=True); BONE = [4, 9, 13, 14, 25, 26, 27, 33, 34, 35]
    best = None
    for name in ("W", "BONE", "ALL"):
        org = [] if name == "W" else (list(range(36)) if name == "ALL" else BONE)
        XR = np.concatenate([W] + [np.where(P[:, [k]], Og[:, k], np.nan) for k in org], 1).astype(np.float32)
        for C in (0.0003, 0.001, 0.003, 0.01):
            s = run_cand(lambda: Head(C, "balanced"), XR, None, y, split, fold, scope, nj=min(nj, 6)); a = auc(y[tr], s[tr]); log("radar", name, C, f"{a:.4f}")
            if best is None or a > best[0]: best = (a, name, C, s)
    S["R_cs"] = best[3]; S["_R_cs_choice"] = np.array([best[0]]); log("RADAR probe best", best[1], best[2])
    S["stk_S5_R"] = stack_scores([S["A_lr"], S["R_cs"]], y, split, fold, scope)
    S["stk_B_R"] = stack_scores([S["B_unit"], S["R_cs"]], y, split, fold, scope)
    S["stk_B_S5_R"] = stack_scores([S["B_unit"], S["A_lr"], S["R_cs"]], y, split, fold, scope)
    S["stk_B_S5"] = stack_scores([S["B_unit"], S["A_lr"]], y, split, fold, scope)
    return best[1:3]


def main():
    global T0
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tag", default="")
    ap.add_argument("--nj", type=int, default=1); a = ap.parse_args(); d = a.arm; assert d in ARMS; T0 = time.time()
    ids, _ = whitelist(M5); ids = np.array(ids)
    fo = pd.read_csv(M5 / "oof5/folds.csv").set_index("study_id").reindex(ids); fold = fo.fold.values.astype(int); split = fo.split.values
    assert set(split) <= {"train", "val"}
    y, status = load_labels(d, ids); q = get_q(ids); scope = np.ones(len(ids), bool)
    if d == "prostate_enlargement":
        md = pd.read_csv(M5 / "m4_5mm/inputs/metadata.csv").drop_duplicates("study id").set_index("study id").Gender.reindex(ids)
        scope = np.where(md == "Male", True, np.where(md == "Female", False, q["prostate_vol"].values > 0)); y = np.where(scope, y, np.nan)
    if d == "generalized_edema":
        for nm, f, col in (("stack_ascites_s5", "ascites", "logit"), ("stack_pleural_oof", "pleural_effusion", "logit")):
            p = OUT / "scores" / f"{f}.csv"; assert p.exists(), f"run {f} first"
            q[nm] = pd.read_csv(p).set_index("study_id").reindex(ids)[col].values
    if a.limit:
        keep = np.zeros(len(ids), bool); keep[np.random.RandomState(0).permutation(len(ids))[:a.limit]] = True; y = np.where(keep, y, np.nan); scope = scope & keep
    use = ~np.isnan(y) & scope; spec = SPEC.get(SRC[d], {})
    X_A = get_s5(ids, BL[d]); Qm = q.values.astype(np.float32); Xr = get_radar(ids, d)
    Mt = get_meas(ids, spec) if SRC[d] in OLD14 else None
    X_C = np.concatenate([X_A, Xr], 1); Z = np.zeros((len(ids), 1), np.float32); nj = a.nj
    H = lambda C: (lambda: Head(C, "balanced"))
    cands = {"A_lr": (H(0.01), X_A, None), "Q_lr": (H(0.1), Z, Qm), "B_lr": (H(0.01), X_A, Qm), "C_lr": (H(0.01), X_C, Qm), "Q_hgb": (HGB, Z, Qm),
             "R_lr": (H(0.01), Xr, None)}
    if Mt is not None: cands["T1_lr"] = (H(0.01), X_A, Mt)      # old-14 original T1 head (S5 blocks + S3 measures)
    S, rows = {}, []; tr = (split == "train") & use; va = (split == "val") & use
    for nm, (mk, X, M) in cands.items():
        t1 = time.time(); S[nm] = run_cand(mk, X, M, y, split, fold, scope, nj=1)
        rows.append(dict(cand=nm, train_oof_auc=auc(y[tr], S[nm][tr]), val_auc_report_only=auc(y[va], S[nm][va]), sec=round(time.time() - t1))); log(rows[-1])
    fx = None
    if d in ("fracture", "fracture_ycs"):
        fx = fracture_extras(ids, y, split, fold, scope, S, max(a.nj, 1))
    def z(s):
        t = (split == "train") & ~np.isnan(s); return (s - s[t].mean()) / (s[t].std() + 1e-9)
    bl = [("blend_A_Qhgb", ("A_lr", "Q_hgb")), ("blend_B_Qhgb", ("B_lr", "Q_hgb")), ("blend_C_Qhgb", ("C_lr", "Q_hgb")), ("blend_A_R_Qhgb", ("A_lr", "R_lr", "Q_hgb"))]
    if Mt is not None: bl.append(("blend_T1_Qhgb", ("T1_lr", "Q_hgb")))
    if fx is not None: bl += [("blend_B_S5_R_Qhgb", ("B_unit", "A_lr", "R_cs", "Q_hgb")), ("blend_stkBS5R_Qhgb", ("stk_B_S5_R", "Q_hgb"))]
    for nm, parts in bl: S[nm] = np.mean([z(S[p]) for p in parts], 0)
    done = {r["cand"] for r in rows}
    for nm in S:
        if nm.startswith("_") or nm in done: continue
        rows.append(dict(cand=nm, train_oof_auc=auc(y[tr], S[nm][tr]), val_auc_report_only=auc(y[va], S[nm][va]), sec=0))
    cdf = pd.DataFrame(rows); sel = cdf.loc[cdf.train_oof_auc.idxmax(), "cand"]; cdf["selected"] = cdf.cand == sel
    sfx = a.tag; (OUT / "cand").mkdir(exist_ok=True, parents=True); (OUT / "scores").mkdir(exist_ok=True)
    cdf.to_csv(OUT / "cand" / f"{d}{sfx}.csv", index=False)
    pd.DataFrame({"study_id": ids, "split": split, "kind": np.where(split == "train", "oof", "val_refit"), "logit": S[sel], "status": status, "y": y, "fold": fold, "in_scope": scope}
                 ).to_csv(OUT / "scores" / f"{d}{sfx}.csv", index=False, float_format="%.6f")
    np.savez_compressed(OUT / "cand" / f"{d}{sfx}_allscores.npz", **{k: v.astype(np.float32) for k, v in S.items()})
    if fx: json.dump(dict(radar_probe_set=fx[0], C=fx[1], note="RADAR weights include Merlin fine-tune"), open(OUT / "cand" / f"{d}{sfx}_radar_choice.json", "w"))
    print(d, "selected", sel, f"total {time.time()-T0:.0f}s"); print(cdf.to_string())


if __name__ == "__main__":
    main()
