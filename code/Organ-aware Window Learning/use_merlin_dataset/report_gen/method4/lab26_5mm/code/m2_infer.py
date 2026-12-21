#!/usr/bin/env python3
"""Method 2 inference from saved weights only (lab26_5mm/models_m2/<arm>/): reads manifest + weights + 5 mm feature files, outputs logit / Platt prob / F1-threshold call.
usage: python m2_infer.py --arm splenomegaly [--split val | --ids ids.txt] [--out f.csv] [--verify]
--verify (val only): compare to stored lab26_5mm/cand/<arm>_allscores.npz val scores and compute val AUC with 32B labels and benchmark labels.  Test split refused."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4"); OUT = M5 / "lab26_5mm"; MD = OUT / "models_m2"
QLOG = ("_vol", "_ml", "_zext", "_xext", "_yext", "_area", "ccal", "avc_", "kid_", "_vox")


def load_s5(ids, f):
    fd = M5 / f["dir"]; Xs, Ps, pid = [], [], []
    for p in sorted(fd.glob(f["parts_glob"])):
        if ".tmp" in p.name: continue
        z = np.load(p); pid += list(z["ids"]); L = f["layout"]
        Xs.append(np.concatenate([z["X"][:, L[b]["start"]:L[b]["start"] + L[b]["n"]].astype(np.float32).reshape(len(z["ids"]), -1) for b in f["blocks"]], 1))
        Ps.append(np.concatenate([np.repeat(z["present"][:, L[b]["start"]:L[b]["start"] + L[b]["n"]], 448, 1) for b in f["blocks"]], 1))
    X = np.concatenate(Xs); P = np.concatenate(Ps); o = pd.Series(np.arange(len(pid)), index=pid).reindex(ids).values
    assert not np.isnan(o).any(), "ids missing in S5 features"; o = o.astype(int); X = X[o]; X[~P[o]] = np.nan; return X


def load_q(ids, f):
    q = pd.concat([pd.read_csv(p) for p in sorted((M5 / "oof5_25/qfeat").glob("part_*of40.csv"))]).drop_duplicates("study_id").set_index("study_id").reindex(ids)
    ex = {e["col"]: e for e in f["extra_columns"]}; base = [c for c in f["columns"] if c not in ex]
    q = q[base].astype(float)
    for c in base:
        if any(t in c for t in QLOG): q[c] = np.sign(q[c]) * np.log1p(np.abs(q[c]))
    for c, e in ex.items(): q[c] = pd.read_csv(M5 / e["file"]).set_index("study_id").reindex(ids)[e["field"]].values
    return q[f["columns"]]


def load_meas(ids, f):
    ms = []
    for fn, c in f["spec"]:
        df = pd.read_csv(M5 / "feat5" / fn).drop_duplicates("study_id").set_index("study_id")
        sel = [x for x in df.columns if x != "study_id" and (re.search(c, x) if isinstance(c, str) else x in c)]
        ms.append(df.reindex(ids)[sel].apply(pd.to_numeric, errors="coerce"))
    Mx = pd.concat(ms, axis=1)
    for a_, b_ in f["diff"]:
        if a_ in Mx and b_ in Mx: Mx[f"{a_}-{b_}"] = Mx[a_] - Mx[b_]
    Mx = Mx.loc[:, ~Mx.columns.duplicated()].replace([np.inf, -np.inf], np.nan)
    return Mx[f["columns"]].values.astype(np.float32)


def head_score(w, X, M):
    Z = np.nan_to_num(np.clip((X - w["mu"]) / w["sd"], -8, 8), nan=0.0).astype(np.float32)
    if M is not None:
        miss = np.isnan(M); Mz = np.clip((np.where(miss, w["mm"], M) - w["mm"]) / w["msd"], -8, 8)
        Z = np.concatenate([Z, Mz.astype(np.float32), miss.any(1, keepdims=True).astype(np.float32)], 1)
    return Z @ w["coef"][0] + w["intercept"][0]


def infer(arm, ids):
    man = json.load(open(MD / arm / "manifest.json")); F = man["features"]; n = len(ids)
    need = {v for p in man["parts"].values() for v in (p["X"], p["M"]) if v}
    X = load_s5(ids, F["S5"]) if "S5" in need else None
    Q = load_q(ids, F["Q"]) if "Q" in need else None
    Mt = load_meas(ids, F["MEAS"]) if "MEAS" in need else None
    scope = np.ones(n, bool)
    if arm == "prostate_enlargement":
        md = pd.read_csv(M5 / "m4_5mm/inputs/metadata.csv").drop_duplicates("study id").set_index("study id").Gender.reindex(ids)
        scope = np.where(md == "Male", True, np.where(md == "Female", False, Q["prostate_vol"].values > 0))
    S = {}
    for p, info in man["parts"].items():
        if info["kind"] == "hgb": s = joblib.load(MD / arm / "Q_hgb.joblib").decision_function(Q.values.astype(np.float32))
        else:
            w = np.load(MD / arm / f"{p}.npz"); M = {"Q": None if Q is None else Q.values.astype(np.float32), "MEAS": Mt, None: None}[info["M"]]
            s = head_score(w, X, M)
        S[p] = np.where(scope, s, np.nan)
    if len(S) > 1: logit = np.mean([(S[p] - i["train_oof_mean"]) / (i["train_oof_std"] + i["z_eps"]) for p, i in man["parts"].items()], 0)
    else: logit = next(iter(S.values()))
    pl = man["platt"]; prob = 1 / (1 + np.exp(-(pl["a"] * logit + pl["b"])))
    return pd.DataFrame({"study_id": ids, "logit": logit, "prob": prob, "pred_f1": (prob >= man["threshold"]["t_f1"]).astype(float)}), man


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); ap.add_argument("--split", default="val"); ap.add_argument("--ids")
    ap.add_argument("--out"); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    sp = pd.read_csv(M5 / "lists/split_trval.csv").set_index("study_id").split
    if a.ids: ids = np.array([l.strip() for l in open(a.ids) if l.strip()])
    else:
        assert a.split in ("train", "val"), "test split locked"; ids = np.array([i for i in open(M5 / "lists/ids_trval.txt").read().split() if sp.get(i) == a.split])
    df, man = infer(a.arm, ids); out = Path(a.out or MD / a.arm / f"infer_{a.split}.csv"); df.to_csv(out, index=False, float_format="%.6f"); print("wrote", out, len(df))
    if not a.verify: return
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    sys.path.insert(0, str(OUT / "code")); from lab26_heads import load_labels  # noqa
    allids = np.array([l.strip() for l in open(M5 / "lists/ids_trval.txt") if l.strip()]); pos = pd.Series(np.arange(len(allids)), index=allids).reindex(ids).values.astype(int)
    old = np.load(OUT / "cand" / f"{a.arm}_allscores.npz")[man["selected"]].astype(float)[pos]; new = df.logit.values
    k = ~np.isnan(old) & ~np.isnan(new); assert (np.isnan(old) == np.isnan(new)).all()
    y32, _ = load_labels(a.arm, allids); y32 = y32[pos]
    if a.arm == "prostate_enlargement": y32 = np.where(np.isnan(new), np.nan, y32)
    def A(y, s):
        m = ~np.isnan(y) & ~np.isnan(s); return float(roc_auc_score(y[m].astype(int), s[m]))
    vm = pd.read_csv(OUT / "out/val_metrics26.csv").set_index("arm"); r = dict(arm=a.arm, selected=man["selected"], n=int(k.sum()),
        max_abs_diff=float(np.abs(old[k] - new[k]).max()), spearman=float(spearmanr(old[k], new[k]).correlation),
        auc32_new=A(y32, new), auc32_old=A(y32, old), notion32=float(vm.loc[a.arm, "norad_val_auc"]))
    LB = pd.read_csv(M5 / "lab26_bench14/labels/labels_bench14_trval.csv").set_index("study_id")
    if a.arm in LB.columns and a.arm != "fracture":
        yb = LB[a.arm].reindex(ids).values.astype(float); io = pd.read_csv(M5 / "lab26_bench14/out/infer_only_5mm.csv").set_index("arm")
        r.update(aucB_new=A(yb, new), aucB_old=A(yb, old), notionB=float(io.loc[a.arm, "m2_auc"]) if a.arm in io.index else np.nan)
    json.dump(r, open(MD / a.arm / "verify_val.json", "w"), indent=1); print(json.dumps(r))


if __name__ == "__main__":
    main()
