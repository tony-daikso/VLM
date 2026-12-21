#!/usr/bin/env python3
"""Method-2 (thin, no RADAR) inference from SAVED weights only: lab26_thin_best/models_m2/<arm>/ (manifest.json + *.npz / *.joblib) + feature files.
No training.  Default rows = val split of the whitelist (test never read).  Writes models_m2/infer/<arm>_val.csv (study_id, logit, prob) and,
with --verify, compares against the original saved candidate scores (cand/<arm>_allscores.npz) and the refit run (refit_scores.npz).
usage: python m2_infer.py [--arms a,b,...] [--verify]"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); TB = M5 / "lab26_thin_best"; MD = TB / "models_m2"; B14 = M5 / "lab26_bench14"
sys.path.insert(0, str(TB / "code"))
import heads as H  # noqa  (feature-file loaders only: get_s5 / get_meas / get_radar)
warnings.filterwarnings("ignore")


def load_q(ids, man):
    q = pd.concat([pd.read_csv(f) for f in sorted(H.QDIR.glob("part_*of40.csv"))]).drop_duplicates("study_id").set_index("study_id").reindex(ids)
    q = q[man["q_base_columns"]].astype(float)
    for c in q.columns:
        if any(t in c for t in man["q_log1p_tokens"]): q[c] = np.sign(q[c]) * np.log1p(np.abs(q[c]))
    return q


def head_score(f, X, M):
    z = np.load(f); Z = np.nan_to_num(np.clip((X - z["mu"]) / z["sd"], -8, 8), nan=0.0).astype(np.float32)
    if M is not None:
        miss = np.isnan(M); Mz = np.clip((np.where(miss, z["mm"], M) - z["mm"]) / z["msd"], -8, 8)
        Z = np.concatenate([Z, Mz.astype(np.float32), miss.any(1, keepdims=True).astype(np.float32)], 1)
    return Z.astype(np.float64) @ z["coef"].astype(np.float64) + float(z["intercept"][0])


class Feats:
    def __init__(s, ids, arm, q): s.ids, s.arm, s.q, s.c = ids, arm, q, {}

    def get(s, desc):
        if desc is None: return None
        src = desc["source"]
        if src == "q": return s.q[desc["columns"]].values.astype(np.float32)
        key = (src, tuple(desc.get("blocks", desc.get("organs", []))), desc.get("spec_key"))
        if key not in s.c:
            if src == "s5": s.c[key] = H.get_s5(s.ids, desc["blocks"])
            elif src == "meas":
                v = H.get_meas(s.ids, H.SPEC[desc["spec_key"]]); assert v.shape[1] == len(desc["columns"]); s.c[key] = v
            elif src == "radar":
                z = np.load(H.RADAR, allow_pickle=True); o = pd.Series(np.arange(len(z["ids"])), index=z["ids"]).reindex(s.ids).values.astype(int)
                W, Og, P = z["W"][o], z["Og"][o].astype(np.float32), z["P"][o]
                s.c[key] = np.concatenate([W] + [np.where(P[:, [k]], Og[:, k], np.nan) for k in desc["organs"]], 1).astype(np.float32)
        return s.c[key]


def comp_score(md, cm, F, n):
    if cm["file"].endswith(".joblib"):
        return joblib.load(md / cm["file"]).decision_function(F.get(cm["M"]))
    X = F.get(cm["X"]); return head_score(md / cm["file"], X, F.get(cm["M"]))


def scope_mask(arm, ids, q):
    if arm != "prostate_enlargement": return np.ones(len(ids), bool)
    md = pd.read_csv(M5 / "m4_5mm/inputs/metadata.csv").drop_duplicates("study id").set_index("study id").Gender.reindex(ids)
    return np.where(md == "Male", True, np.where(md == "Female", False, q["prostate_vol"].values > 0))


def infer(folder, ids):
    md = MD / folder; man = json.load(open(md / "manifest.json")); arm = man["arm"]; q = load_q(ids, man); sc = scope_mask(arm, ids, q)
    for col, up in man.get("upstream", {}).items():           # generalized_edema: upstream stacks (contain RADAR+) -> Q columns
        Fu = Feats(ids, up["arm"], q)
        cols = [comp_score(md, up["component_models"][nm], Fu, len(ids)) for nm in up["components"]]
        st = np.load(md / up["stacker"]); Fm = (np.c_[tuple(cols)] - st["mu"]) / st["sd"]
        q[col] = np.round(Fm @ st["coef"] + float(st["intercept"][0]), up.get("rounding") and 6 or 12)
    F = Feats(ids, arm, q); m = man["model"]
    S = {nm: comp_score(md, m["component_models"][nm], F, len(ids)) for nm in m["components"]}
    if m["type"] == "blend":
        logit = np.mean([(S[nm] - m["component_models"][nm]["z_mean"]) / m["component_models"][nm]["z_sd"] for nm in m["components"]], 0)
    else: logit = S[m["components"][0]]
    logit = np.where(sc, logit, np.nan); p = man["platt"]
    return logit, 1 / (1 + np.exp(-(p["a"] * logit + p["b"]))), man


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", default=""); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    arms = a.arms.split(",") if a.arms else sorted(p.name for p in MD.iterdir() if (p / "manifest.json").exists()
                                                    and "q_base_columns" in json.load(open(p / "manifest.json")))   # only this script family (fracture folders belong to another run)
    ids_all, _ = H.whitelist(M5); ids_all = np.array(ids_all)
    fo = pd.read_csv(M5 / "oof5/folds.csv").set_index("study_id").reindex(ids_all); split = fo.split.values; assert set(split) <= {"train", "val"}
    va = split == "val"; ids = ids_all[va]; (MD / "infer").mkdir(exist_ok=True); rows = []
    for folder in arms:
        logit, prob, man = infer(folder, ids); arm = man["arm"]
        pd.DataFrame({"study_id": ids, "logit": logit, "prob": prob}).to_csv(MD / "infer" / f"{folder}_val.csv", index=False, float_format="%.6f")
        if not a.verify: print(arm, "written"); continue
        ref = np.load(TB / "cand" / f"{arm}_allscores.npz")[man["method2_cand"]].astype(float)[va]
        rf = np.load(MD / folder / "refit_scores.npz")["final"].astype(float)[va]
        if man["eval_labels"] == "bench14": y = pd.read_csv(B14 / "labels/labels_bench14_trval.csv").set_index("study_id")[arm].reindex(ids).values.astype(float)
        else: y = H.load_labels(arm, ids_all)[0][va]   # training labels (32B) = new12 eval labels
        if arm == "prostate_enlargement": y = np.where(scope_mask(arm, ids, load_q(ids, man)), y, np.nan)
        k = ~np.isnan(ref) & ~np.isnan(logit); kk = k & ~np.isnan(y)
        r = dict(arm=folder, cand=man["method2_cand"], notion_auc=man["notion_m2_auc"], infer_auc=roc_auc_score(y[kk], logit[kk]),
                 saved_auc=roc_auc_score(y[kk], ref[kk]), max_abs_vs_saved=np.abs(ref[k] - logit[k]).max(), spearman_vs_saved=spearmanr(ref[k], logit[k])[0],
                 max_abs_vs_refit=np.nanmax(np.abs(rf - logit)), n_val=int(kk.sum()), nan_mismatch=int((np.isnan(ref) != np.isnan(logit)).sum()))
        r["diff_vs_notion"] = r["infer_auc"] - r["notion_auc"]; rows.append(r); print(r, flush=True)
    if rows: pd.DataFrame(rows).to_csv(MD / "infer" / "verify_m2.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
