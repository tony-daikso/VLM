"""Region-unit diseases (Exp M ru_stack.py / Exp N nu_stack.py selected stacks): refit the SELECTED stack exactly (same T
frame, columns, candidate, fill/log rules; = cg10k_best/bstack_apply.py without CG rows), check the val scores against the
stored region_units/<unit>/stack/scores_val.csv, save models/<disease>/stack.joblib.
Unit-head set = the heads that existed when the stack was selected (results.csv rows): free_air had only U, U_org
(U_noair was added to out/ later, which is why the CG10k refit of free_air did not reproduce: max|d| 0.455).
usage: refit_rstack.py <disease> [...]"""
import sys, os, json, joblib, numpy as np, pandas as pd
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/"; RU = BK + "mw_exp/outputs_final/region_units/"
IBS = BK + "mw_exp/outputs_final/integrated_best/"; IB = RU + "ibroot/"; MODELS = "/media/daikso/Tony/owl_live/models/"
CFGS = {"hydronephrosis": ("hydronephrosis", "REF＋全部單元頭", ["U_mil", "U_mean", "U_org_mil"], None),
        "free_air": ("free_air", "REF＋全部單元頭", ["U", "U_org"], None),
        "ascites": ("ascites", "REF＋U_org", ["U", "U_org"], None),
        "atherosclerosis": ("atherosclerosis", "REF＋全部單元頭＋HU", ["U", "U_org", "U_std5"], RU + "atherosclerosis/hu_feats.csv")}
sys.argv_ = list(sys.argv); sys.argv = [sys.argv[0], IB]; sys.path.insert(0, IBS + "scripts")
import ib_stack as ibs
from ib_core import CANDS, Prep, score, auc


def main(FD):
    UNIT, SEL, UH0, HUF = CFGS[FD]; UD = RU + UNIT + "/"
    r = pd.read_csv(UD + "stack/results.csv")
    have = {m.split(" ")[0] for m in r.model if m.endswith("單獨")}
    assert have == set(UH0), (FD, have, UH0)                         # head set at selection time
    c = ibs.CFG[FD]; A = IB + f"an/{c['an']}/"
    lab = pd.read_csv(IB + "base/labels14_trval.csv")[["study_id", "split", FD]].rename(columns={FD: "y"})
    oof = pd.read_csv(A + "oof_train.csv"); sv = pd.read_csv(A + "scores_val_descriptive.csv").drop(columns=["y_sp"], errors="ignore")
    F, fcols = ibs.load_feats(c)
    ren = {x: "ru_" + x for x in UH0}; UH = list(ren.values())
    uo = pd.read_csv(UD + "out/oof_train.csv")[["study_id"] + UH0].rename(columns=ren)
    uv = pd.read_csv(UD + "out/val_scores.csv")[["study_id"] + UH0].rename(columns=ren)
    T = lab[lab.split == "train"].merge(oof, on="study_id").merge(F, on="study_id", how="left").merge(uo, on="study_id", how="left")
    T = T[T.y.notna()].reset_index(drop=True)
    V = lab[lab.split == "val"].merge(sv, on="study_id").merge(F, on="study_id", how="left").merge(uv, on="study_id", how="left")
    V = V[V.y.notna()].reset_index(drop=True)
    HC = []; med = {}
    if HUF:
        hf = pd.read_csv(HUF).drop_duplicates("study_id"); HC = [x for x in hf.columns if x != "study_id"]
        T = T.merge(hf, on="study_id", how="left"); V = V.merge(hf, on="study_id", how="left")
    for h in UH:
        med[h] = T[h].median(); T[h] = T[h].fillna(med[h]); V[h] = V[h].fillna(med[h])
    for h in HC:
        lg = h.endswith(("_n300", "_n130"))
        for D in (T, V):
            D[h] = np.log1p(D[h].clip(lower=0)) if lg else D[h]
        med[h] = T[h].median()
        for D in (T, V): D[h] = D[h].fillna(med[h])
    ref = json.load(open(IBS + f"models/{FD}_features.json")); RC = ref["columns"]
    row = r[r.model == SEL].iloc[0]; cn = row.cand
    cols = {"REF": RC, "REF＋全部單元頭": RC + UH, "REF＋HU": RC + HC, "REF＋全部單元頭＋HU": RC + UH + HC}.get(SEL) or RC + ["ru_" + SEL.split("＋", 1)[1]]
    y = T.y.values.astype(int)
    pr = Prep().fit(T[cols]); m = CANDS[cn]().fit(pr.transform(T[cols]).values, y)
    v = score(m, pr.transform(V[cols]).values)
    st = pd.read_csv(UD + "stack/scores_val.csv")[["study_id", SEL]].merge(pd.DataFrame({"study_id": V.study_id, "new": v}), on="study_id")
    d = float(np.abs(st[SEL] - st.new).max())
    out = MODELS + FD + "/"; os.makedirs(out, exist_ok=True)
    joblib.dump(dict(finding=FD, model=m, prep=pr, cols=cols, cand=cn, selected=SEL, unit_fill=med, unit_heads=UH, hu_cols=HC,
                     ref_cols=RC, hu_log_rule="log1p(clip>=0) for HU cols ending _n300/_n130, then fill unit_fill; unit heads fill unit_fill",
                     ib_cfg=dict(an=c["an"], lr_pairs=bool(c.get("lr_pairs")), feats=c["feats"])), out + "stack.joblib")
    print(f"{FD} {SEL} {cn}: val AUROC {auc(V.y.values.astype(int), v):.6f} stored {row.val:.6f} | n {len(st)} max|d| {d:.2e}", flush=True)
    json.dump(dict(max_abs_diff_vs_stored_val=d, n_val=len(st), auroc_refit=float(auc(V.y.values.astype(int), v)), auroc_stored=float(row.val)),
              open(out + "stack_refit_check.json", "w"), indent=1)


if __name__ == "__main__":
    for fd in sys.argv_[1:]: main(fd)
