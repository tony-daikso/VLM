"""Tier-A diseases (integrated_best stack over unit-matrix heads + handcrafted features): copy the saved stack, write
manifest.json, then RELOAD everything from models/ through live_loader and reproduce Merlin val:
  each head vs the analysis val csv, the stack vs integrated_best/scores/<fd>_val.csv and vs scores_trval.csv (val rows).
usage: verify_tierA.py <disease> [...]"""
import os, sys, json, shutil, subprocess, numpy as np, pandas as pd
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/"; OF = BK + "mw_exp/outputs_final/"; IB = OF + "integrated_best/"
LIVE = "/media/daikso/Tony/owl_live/"; MODELS = LIVE + "models/"
MAT = OF + "results/emb_matrix_baseline+soft_tissue_L40_W400+liver_L60_W150+narrow_abd_L40_W250+bone_L400_W1800+bones_emb_notest.npz"
TRVAL = LIVE + "refit_work/ref/scores_trval.csv"
sys.path.insert(0, LIVE + "code/refit")
os.environ["OWL_LIVE_MODELS"] = MODELS

# disease -> analysis dir, stacked head columns -> (head file key, stored val csv, stored column)
TA = {
    "hepatic_steatosis": ("steatosis", {"E3_late": ("hs__E3_late", "scores_val_descriptive.csv", "E3_late"),
                                         "E3_late_concat_diff": ("hs_cd__E3_late_concat_diff", "scores_val_concat_diff.csv", "E3_late_concat_diff")}),
    "surgically_absent_gallbladder": ("absent_gb", {"E3_late": ("ag__E3_late", "scores_val_descriptive.csv", "E3_late")}),
    "splenomegaly": ("splenomegaly", {"E3_late": ("sp__E3_late", "scores_val.csv", "E3_late")}),
    "abdominal_aortic_aneurysm": ("aaa", {"E3_late": ("aaa__E3_late", "scores_val_descriptive.csv", "E3_late")}),
    "bowel_obstruction": ("bowel_obstruction", {"E3_late": ("sbo__E3_late", "scores_val_descriptive.csv", "E3_late"),
                                                "E3_late_st": ("sbo__E3_late_st", "scores_val_descriptive.csv", "E3_late_st")}),
}


def ib_feats(fd):
    """the same feature frame ib_stack.load_feats / infer_best.valcheck feed to ib_apply (raw columns, before derive)."""
    sys.argv = [sys.argv[0], IB]; sys.path.insert(0, IB + "scripts"); import ib_stack
    c = ib_stack.CFG[fd]
    parts = []
    for f in c["feats"]:
        p = IB + "features/" + f[1:] if f.startswith("+") else OF + f"analysis_{c['an']}/{f}"
        if os.path.exists(p):
            d = pd.read_csv(p)
            if "err" in d: d = d[d.err.fillna(0) == 0]
            parts.append(d)
    blocks = {}
    for d in parts: blocks.setdefault(tuple(sorted(d.columns)), []).append(d)
    F = None
    for ds in blocks.values():
        b = pd.concat(ds).drop_duplicates("study_id", keep="first")
        F = b if F is None else F.merge(b, on="study_id", how="outer", suffixes=("", "_dup"))
    F = F[[x for x in F.columns if not x.endswith("_dup")]]
    F = F[["study_id"] + [x for x in F.columns if x not in ib_stack.DROP and x not in ib_stack.META_COLS and pd.api.types.is_numeric_dtype(F[x])]]
    return F, c


def units_rows(ids):
    z = np.load(MAT, mmap_mode="r"); pos = {s: i for i, s in enumerate(z["ids"])}
    ix = np.array([pos[s] for s in ids]); o = np.argsort(ix)
    E = np.empty((len(ids),) + z["E"].shape[1:], np.float16); P = np.empty((len(ids), z["P"].shape[1]), bool)
    E[o] = z["E"][ix[o]]; P[o] = z["P"][ix[o]]
    return dict(E=E, P=P, units=[str(u) for u in z["units"]])


def git_rev():
    try: return subprocess.run(["git", "-C", "/media/daikso/Tony/owl_live/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except Exception: return None


def main(fd):
    import live_loader as L
    an, heads = TA[fd]
    d = MODELS + fd + "/"; os.makedirs(d, exist_ok=True)
    shutil.copy(IB + f"models/{fd}.joblib", d + "stack.joblib"); shutil.copy(IB + f"models/{fd}_features.json", d + "stack_features.json")
    M = L._load(f"{fd}/stack.joblib")
    hcols = [c for c in M["cols"] if c in heads]
    assert set(hcols) == set(heads), (fd, hcols)
    man = dict(disease=fd, kind="tierA", score_scale="integrated_best stack score (ib_core.score: GBM predict_proba[:,1] or LR decision_function) -> calib.json Platt",
               heads=[dict(column=c, key=heads[c][0], file=f"{fd}/heads/{heads[c][0]}.pt" if not heads[c][0].startswith("ag__") or fd == "surgically_absent_gallbladder" else None) for c in hcols],
               stack=dict(file=f"{fd}/stack.joblib", source=IB + f"models/{fd}.joblib", cols=M["cols"], cand=M.get("cand"), featset=M.get("featset")),
               inputs=dict(units="features['units'] (OWL unit matrix row, 29 units x 5 windows x 448; cast float16)",
                           feat=f"features['feat'] = raw columns of the feature scripts for '{an}' (ib_stack.CFG['{fd}']['feats']), derived columns are rebuilt by the loader",
                           feat_columns_used=[c for c in M["cols"] if c not in heads]),
               refit=dict(script="refit_heads.py (patched original analysis *_oof.py, hook refit_hook.py)", code_dir="/media/daikso/Tony/owl_live/code/refit", code_rev=git_rev()))
    for h in man["heads"]:
        h["file"] = f"{fd}/heads/{h['key']}.pt"
    json.dump(man, open(d + "manifest.json", "w"), indent=1, ensure_ascii=False)
    L._CACHE.clear()
    # ---- val reproduction from disk
    sv = pd.read_csv(IB + f"scores/{fd}_val.csv")                         # study_id, y, stack, ...
    ids = list(sv.study_id)
    F, _ = ib_feats(fd)
    feat = pd.DataFrame({"study_id": ids}).merge(F, on="study_id", how="left").drop(columns=["study_id"])
    Fd = dict(units=units_rows(ids), feat=feat)
    r = L.score_batch(fd, Fd)
    rep = dict(n_val=len(ids), heads={})
    for c in hcols:
        key, f, col = heads[c]
        o = pd.read_csv(OF + f"analysis_{an}/{f}")[["study_id", col]].set_index("study_id")[col].reindex(ids).values
        rep["heads"][c] = float(np.nanmax(np.abs(o - r["heads"][c].values)))
    rep["stack_vs_ib_val"] = float(np.max(np.abs(sv["stack"].values - r["raw"])))
    tv = pd.read_csv(TRVAL); tv = tv[tv.split == "val"].set_index("study_id")[fd].reindex(ids).values
    ok = ~np.isnan(tv); rep["stack_vs_scores_trval_val"] = float(np.max(np.abs(tv[ok] - r["raw"][ok]))); rep["n_trval_val"] = int(ok.sum())
    dd = np.abs(sv["stack"].values - r["raw"]); rep["n_stack_rows_gt_1e-4"] = int((dd > 1e-4).sum())
    from ib_core import auc as _auc
    rep["auroc_stored"] = float(_auc(sv.y.values, sv["stack"].values)); rep["auroc_from_disk"] = float(_auc(sv.y.values, r["raw"]))
    # diagnosis: same saved stack fed the STORED (6-decimal csv) head values instead of the refit heads
    Hs = pd.DataFrame({c: pd.read_csv(OF + f"analysis_{an}/{heads[c][1]}")[["study_id", heads[c][2]]].set_index("study_id")[heads[c][2]].reindex(ids).values for c in hcols})
    s2 = L.ib_stack_score(f"{fd}/stack.joblib", fd, Hs, feat)
    rep["stack_with_stored_csv_heads_max_abs_diff"] = float(np.max(np.abs(sv["stack"].values - s2)))
    rep["pass"] = bool(max([rep["stack_vs_ib_val"], rep["stack_vs_scores_trval_val"]] + list(rep["heads"].values())) < 1e-4)
    man["val_reproduction"] = rep
    json.dump(man, open(d + "manifest.json", "w"), indent=1, ensure_ascii=False)
    print(fd, json.dumps(rep), flush=True)


if __name__ == "__main__":
    for fd in sys.argv[1:]: main(fd)
