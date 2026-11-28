"""Non-tier-A diseases: assemble models/<disease>/ (copy the saved original stacks), write manifest.json, then RELOAD
everything from models/ through live_loader.score_batch and reproduce the stored Merlin val scores.
diseases: hydronephrosis atherosclerosis ascites free_air appendicitis gallstones_N_U biliary_ductal_dilation osteopenia
usage: verify_other.py <disease> [...]"""
import os, sys, json, shutil, numpy as np, pandas as pd
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/"; OF = BK + "mw_exp/outputs_final/"; IBS = OF + "integrated_best/"
RU = OF + "region_units/"; G = OF + "gallstones_improve/"; BI = OF + "biliary_improve/"; U = OF + "appendicitis_rlq_unit/"
LIVE = "/media/daikso/Tony/owl_live/"; MODELS = LIVE + "models/"; CODE = LIVE + "code/refit/"
MAT = OF + "results/emb_matrix_baseline+soft_tissue_L40_W400+liver_L60_W150+narrow_abd_L40_W250+bone_L400_W1800+bones_emb_notest.npz"
TRVAL = LIVE + "refit_work/ref/scores_trval.csv"
os.environ["OWL_LIVE_MODELS"] = MODELS
sys.path.insert(0, CODE)
shutil.copy(CODE + "gs_feats.py", MODELS + "lib/gs_feats.py"); shutil.copy(CODE + "live_loader.py", MODELS + "live_loader.py")
import live_loader as L
from verify_tierA import units_rows, git_rev

CROPDIR = {"hn": RU + "hydronephrosis/emb/", "fa": RU + "free_air/emb/", "asc": RU + "ascites/emb/", "ath": RU + "atherosclerosis/emb/",
           "gs": RU + "gallstones/emb/"}


def crop_rows(d, ids):
    e0 = None
    for s in ids:
        if os.path.exists(d + s + ".npz"):
            q = np.load(d + s + ".npz")
            if "emb" in q.files: e0 = q; break
    shp = e0["emb"].shape; vs = e0["region_vox"].shape; ps = np.asarray(e0["present"]).shape
    E = np.zeros((len(ids),) + shp, np.float16); RV = np.zeros((len(ids),) + vs, np.int64); P = np.zeros((len(ids),) + ps, bool)
    for i, s in enumerate(ids):
        f = d + s + ".npz"
        if os.path.exists(f):
            q = np.load(f); P[i] = q["present"]                 # files of absent crops hold only present=False
            if "emb" in q.files: E[i] = q["emb"]; RV[i] = q["region_vox"]
    return dict(emb=E, region_vox=RV, present=P)


def ib_frame(fd, root):
    sys.argv = [sys.argv[0], root]; sys.path.insert(0, IBS + "scripts")
    import importlib, ib_stack; importlib.reload(ib_stack)
    F, _ = ib_stack.load_feats(ib_stack.CFG[fd]); return F


def build(dis):
    """-> ids, F (features dict, batch), ref (stored val score), man (manifest skeleton)"""
    if dis in L.REGION:
        code, refh = L.REGION[dis]; M = L._load(f"{dis}/stack.joblib"); UD = RU + {"hn": "hydronephrosis", "ath": "atherosclerosis", "asc": "ascites", "fa": "free_air"}[code] + "/"
        sv = pd.read_csv(UD + "stack/scores_val.csv"); ids = list(sv.study_id); ref = sv[M["selected"]].values
        F = ib_frame(dis, RU + "ibroot/")
        if M["hu_cols"]:
            F = F.merge(pd.read_csv(RU + "atherosclerosis/hu_feats.csv").drop_duplicates("study_id"), on="study_id", how="left")
        feat = pd.DataFrame({"study_id": ids}).merge(F, on="study_id", how="left").drop(columns="study_id")
        Fd = dict(units=units_rows(ids), feat=feat, crop={code: crop_rows(CROPDIR[code], ids)})
        comps = [dict(name=c, file=f"{dis}/heads/{k}.pt", kind="unit-matrix probe head") for c, k in refh.items() if c in M["cols"]] + \
                [dict(name=c, file=f"{dis}/heads/{code}__{c[3:]}.pt", kind=f"region-unit probe head ({'nu' if code == 'ath' else 'ru'}_probe.py {code})") for c in M["unit_heads"]] + \
                [dict(name="stack", file=f"{dis}/stack.joblib", kind=f"{M['selected']} {M['cand']} (refit_rstack.py; region_units/{UD.split('/')[-2]}/stack)")]
        inputs = dict(units="features['units']", feat=f"ib_stack.CFG['{dis}'] feature-script columns (ibroot/an/{M['ib_cfg']['an']}: {M['ib_cfg']['feats']})" +
                      (" + nu_hufeat.py 12 columns (region_units/atherosclerosis/hu_feats.csv)" if M["hu_cols"] else ""),
                      crop=f"features['crop']['{code}'] = ru_extract/nu_extract npz of the {code} crops: emb [K,R,W,896] f16, present [K], region_vox [K,R] (same as region_units/*/emb/<id>.npz)",
                      feat_columns_used=[c for c in M["cols"] if c not in M["unit_heads"] and c not in refh])
        return ids, Fd, ref, dict(components=comps, inputs=inputs, score_scale="region stack score (GBM predict_proba[:,1] / LR decision_function)")
    if dis == "appendicitis":
        M = L._load("appendicitis/stack_appendicitis.joblib")
        tv = pd.read_csv(TRVAL); tv = tv[(tv.split == "val") & tv.appendicitis.notna()]; ids = list(tv.study_id); ref = tv.appendicitis.values
        hu = pd.concat([pd.read_csv(OF + "analysis_appendicitis/hu_a6.csv"), pd.read_csv(OF + "analysis_appendicitis/hu_ct.csv")]).drop_duplicates("study_id")
        feat = pd.DataFrame({"study_id": ids}).merge(hu, on="study_id", how="left").drop(columns="study_id")
        Fd = dict(units=units_rows(ids), feat=feat, rlq=crop_rows(U + "emb_rlq/", ids))
        comps = [dict(name=f"y_ap__{v}", file=f"appendicitis/heads/rlq__y_ap__{v}.pt", kind="rlq_probe.py head") for v in ("E3_late", "E3cs", "U_rlq_cs")] + \
                [dict(name="stack", file="appendicitis/stack_appendicitis.joblib", kind="LR C=0.1 balanced, median fill (cg10k_best/bprobe/rlq, = assemble_scores appendicitis())")]
        return ids, Fd, ref, dict(components=comps, inputs=dict(units="features['units']", rlq="features['rlq'] = rlq_extract.py npz: emb [4,W,896] f16, present bool, region_vox [4]",
                                                                 feat="appendicitis/ap_hu.py columns (dlr_*, dglob_*, rlq_r15/r30_*, rlq_wall_p50/p90)", feat_columns_used=M["cols"][3:]),
                                       score_scale="LR decision_function")
    if dis == "gallstones_N_U":
        M = L._load("gallstones/N_U/stack_N_U.joblib")
        sv = pd.read_csv(RU + "gallstones/stack/val_scores.csv"); ids = list(sv.study_id); ref = sv.N_U.values
        hu0 = pd.concat([pd.read_csv(OF + f"analysis_gallstones/{f}") for f in ("hu_a6.csv", "hu_ct.csv")]).drop_duplicates("study_id")
        ag0 = pd.concat([pd.read_csv(OF + f"analysis_absent_gb/{f}") for f in ("feat_a6.csv", "feat_ct.csv")]).drop_duplicates("study_id").drop(columns=["gb_vox"])
        ag0 = ag0.rename(columns={c: "ag_" + c for c in ag0.columns if c != "study_id"}); g10 = pd.read_csv(G + "gs1_feat3mm.csv").drop_duplicates("study_id")
        feat = pd.DataFrame({"study_id": ids}).merge(hu0, on="study_id", how="left").merge(ag0, on="study_id", how="left").merge(g10, on="study_id", how="left").drop(columns="study_id")
        Fd = dict(units=units_rows(ids), feat=feat, crop={"gs": crop_rows(CROPDIR["gs"], ids)}, gs5=crop_rows(G + "gs5/emb/", ids))
        comps = [dict(name="chole_logit", file="gallstones/N_U/heads/ag__E3_late.pt", kind="absent_gb ag_oof E3_late out[1]"),
                 dict(name="E3_late", file="gallstones/N_U/heads/gs__E3_late.pt", kind="gs_oof E3_late"),
                 dict(name="g3b_livfb", file="gallstones/N_U/heads/g3b__g3b_livfb.pt", kind="gs3b_oof g3b_livfb (needs feat g1_vox)"),
                 *[dict(name=c, file=f"gallstones/N_U/heads/gbx__{c}.pt", kind="gs5_probe") for c in ("gbx_r0", "gbx_r1", "gbx_cat")],
                 dict(name="gbn_U", file="gallstones/N_U/heads/gs__U.pt", kind="nu_probe.py gs U"),
                 dict(name="stack", file="gallstones/N_U/stack_N_U.joblib", kind=f"original region_units/gallstones/stack/stack_N_U.joblib ({M['cand']}), features via lib/gs_feats.py")]
        return ids, Fd, ref, dict(components=comps, inputs=dict(units="features['units']", crop="features['crop']['gs'] = nu_extract npz of the Exp N GB/GB-fossa crops (GS6 centring when GB<100 vox)",
                                                                 gs5="features['gs5'] = gs5_extract npz: emb [3,5,896], present, region_vox [3]",
                                                                 feat="gs_hu.py columns + absent_gb ag_feat.py columns prefixed 'ag_' (its gb_vox dropped) + gs1_feat.py g1_* columns"),
                                       score_scale="stack_N_U GBM predict_proba[:,1]", note="gallstones production = gs15_ft (separate agent owns gallstones/manifest.json); this is N_U only")
    if dis == "biliary_ductal_dilation":
        M = L._load("biliary_ductal_dilation/stack_bd5.joblib"); col = M["config"]
        sv = pd.read_csv(BI + "stack_bd5/stack_val.csv"); ids = list(sv.study_id); ref = sv[col].values
        feats = [pd.read_csv(BI + f"work/{f}").drop_duplicates("study_id") for f in ("hu_all.csv", "bd3_all.csv")]
        F = feats[0].merge(feats[1][[c for c in feats[1].columns if c == "study_id" or c not in feats[0].columns]], on="study_id", how="outer")
        feat = pd.DataFrame({"study_id": ids}).merge(F, on="study_id", how="left").drop(columns="study_id")
        Fd = dict(units=units_rows(ids), feat=feat, porta=crop_rows(BI + "emb_porta/", ids))
        comps = [dict(name=c, file=f"biliary_ductal_dilation/heads/bd__{c}.pt", kind="bd_oof.py head") for c in ("E0", "E3_late", "E3late_cat_+gb_duod")] + \
                [dict(name=c, file=f"biliary_ductal_dilation/heads/bd5__{c}.pt", kind="bd5_probe.py head") for c in ("P5_porta", "P5_cat4_porta")] + \
                [dict(name="stack", file="biliary_ductal_dilation/stack_bd5.joblib", kind=col + " (bd_stack.py patched to save; refit_bdstack.py)")]
        return ids, Fd, ref, dict(components=comps, inputs=dict(units="features['units']", porta="features['porta'] = bd5_extract.py npz: emb [4,W,896], present, region_vox [4]",
                                                                 feat="bd_hu.py (hu_all) + bd3_feat.py (tube_*, hdl_*, duct_lp_*, phd_fl_*) columns", feat_columns_used=M["cols"][5:]),
                                       score_scale="BD5 GBM predict_proba[:,1]")
    if dis == "osteopenia":
        sv = pd.read_csv(OF + "osteopenia_v15/stack_val.csv"); ids = list(sv.study_id); ref = sv["5win+v15"].values
        z = np.load(BK + "cg10k_best/osteo_v15/data/merlin_ov.npz"); z = {k: z[k] for k in ("ids", "E", "P")}   # load once (npz access re-reads)
        pos = {s: i for i, s in enumerate(z["ids"])}
        E = np.zeros((len(ids), 4, 3, 448), np.float16); P = np.zeros((len(ids), 4), bool)
        for i, s in enumerate(ids):
            if s in pos: E[i] = z["E"][pos[s]]; P[i] = z["P"][pos[s]]
        Fd = dict(units=units_rows(ids), v15=dict(E=E, P=P))
        comps = [dict(name=c, file=f"osteopenia/heads/op__{c}.pt", kind="op_oof.py head (lumbar_spine unit)") for c in L.OP_WIN] + \
                [dict(name="v15_LR_levelcat", file="osteopenia/v15_lr_levelcat.joblib", kind="ov_run.py LR per-level concat + stdz stats"),
                 dict(name="stack", file="osteopenia/stack_5win_v15.joblib", kind="ov_run.py 5win+v15 LR (ib_core Prep)")]
        return ids, Fd, ref, dict(components=comps, inputs=dict(units="features['units']", v15="features['v15'] = dict(E [4,3,448] f16 = Dataset292 vert15 emb (mean pool) of L1..L4, windows baseline|soft|bone; P [4] present) (ov_build.py slicing)"),
                                  score_scale="LR decision_function")
    raise KeyError(dis)


def main(dis):
    if dis == "appendicitis":
        os.makedirs(MODELS + "appendicitis", exist_ok=True)
        shutil.copy(BK + "cg10k_best/bprobe/rlq/stack_appendicitis.joblib", MODELS + "appendicitis/stack_appendicitis.joblib")
    if dis == "gallstones_N_U":
        os.makedirs(MODELS + "gallstones/N_U/heads", exist_ok=True)
        shutil.copy(RU + "gallstones/stack/stack_N_U.joblib", MODELS + "gallstones/N_U/stack_N_U.joblib")
        shutil.copy(MODELS + "surgically_absent_gallbladder/heads/ag__E3_late.pt", MODELS + "gallstones/N_U/heads/ag__E3_late.pt")
    L._CACHE.clear()
    ids, Fd, ref, man = build(dis)
    r = L.score_batch(dis if dis != "gallstones_N_U" else "gallstones_N_U", Fd)
    d = np.abs(np.asarray(ref, float) - r["raw"]); ok = ~np.isnan(d)
    rep = dict(n_val=int(ok.sum()), max_abs_diff_vs_stored=float(d[ok].max())); rep["n_rows_gt_1e-4"] = int((d[ok] > 1e-4).sum())
    key = "gallstones" if dis == "gallstones_N_U" else dis
    if dis != "gallstones_N_U":
        tv = pd.read_csv(TRVAL); tv = tv[tv.split == "val"].set_index("study_id")[key].reindex(ids).values; k = ~np.isnan(tv)
        rep["max_abs_diff_vs_scores_trval_val"] = float(np.max(np.abs(tv[k] - r["raw"][k]))); rep["n_trval_val"] = int(k.sum())
    rep["pass"] = bool(rep["max_abs_diff_vs_stored"] < 1e-4 and rep.get("max_abs_diff_vs_scores_trval_val", 0) < 1e-4)
    outdir = MODELS + ("gallstones/N_U/" if dis == "gallstones_N_U" else dis + "/")
    man = dict(disease=dis, kind="scorer:" + dis, **man, loader="live_loader.score(disease, features) / score_batch", calib="calib.json[%s] Platt" % key,
               refit=dict(code_dir=CODE, code_rev=git_rev(), scripts=["refit_heads.py", "refit_bprobe.py", "refit_crop.py", "refit_rstack.py", "refit_bdstack.py", "refit_osteo.py"]),
               val_reproduction=rep)
    json.dump(man, open(outdir + "manifest.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(dis, json.dumps(rep), flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]: main(d)
