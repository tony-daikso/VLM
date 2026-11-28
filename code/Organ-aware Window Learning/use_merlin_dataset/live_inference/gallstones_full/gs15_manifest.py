"""Write models/gallstones/manifest.json (production 膽結石 = gs15_ft full-train L2_h15cnn) from the saved files and the
WORK summaries (l2_final_summary.json, verify_reload.json, ft_full/summary.json, calib/thresholds.json).
usage: gs15_manifest.py WORK MODELS_GALLSTONES"""
import sys, os, glob, json, hashlib
W, M = sys.argv[1:3]
R = json.load(open(f"{W}/l2_final_summary.json")); V = json.load(open(f"{W}/verify_reload.json"))
FT = json.load(open(f"{W}/ft_full/summary.json")); CAL = json.load(open(f"{M}/calib.json")); TH = json.load(open(f"{M}/thresholds.json"))
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
rel = lambda f: "gallstones/" + os.path.relpath(f, M)
ft_fin = sorted(glob.glob(f"{M}/ft/final_seed*.pt")); ft_fold = sorted(glob.glob(f"{M}/ft/fold*_seed*.pt"))
pr_fin = sorted(glob.glob(f"{M}/h15_probe/*_final_seed*.pt"))
ok = V["max_abs_diff_final"] < 1e-4
man = {
 "disease": "gallstones",
 "kind": "scorer:gallstones",
 "production_model": "gs15_ft full-train L2_h15cnn (11-28): LR(C=%s) on [Exp N N_U score, h15_U, h15_U_org, h15_U_gb3, cnn]" % R["selected_cand"][4:],
 "components": [
  {"name": "N_U", "file": "gallstones/N_U/manifest.json", "kind": "Exp N N_U stack (7 heads + original stack_N_U.joblib); live_loader.score('gallstones_N_U')", "column": "nu_off"},
  {"name": "h15_probe", "files": [rel(f) for f in pr_fin] + ["gallstones/h15_probe/standardize_stats.npz"],
   "kind": "gs15 frozen-TS297 1.5 mm GB crop unit probe heads U / U_org / U_gb3 (gs15_probe_full.py, mean of 2 final seeds 42/43); fold models kept for provenance",
   "columns": ["h15_U", "h15_U_org", "h15_U_gb3"]},
  {"name": "ft", "files": [rel(f) for f in ft_fin], "fold_files": [rel(f) for f in ft_fold],
   "kind": "gs15_ft fine-tuned TS Dataset297 encoder (stages>=2) + GB-masked head on the central 64^3 of the 96^3 x 1.5 mm crop, 3 windows; mean of 2 final seeds (gs15_ft_full.py); GPU, bf16 autocast",
   "column": "cnn", "md5": {os.path.basename(f): md5(f) for f in ft_fin}},
  {"name": "l2", "file": "gallstones/l2/l2_final.joblib", "fold_files": [f"gallstones/l2/l2_fold{k}.joblib" for k in range(5)],
   "kind": "StandardScaler + LogisticRegression(balanced) decision_function; NaN -> train medians stored in the joblib", "md5": md5(f"{M}/l2/l2_final.joblib")},
  {"name": "scorer", "file": "gallstones/score_case.py", "kind": "Scorer (probe heads + L2 combine; FT on GPU) + `ft` CLI used by live_features.gs15_unit"},
 ],
 "inputs": {
  "units": "features['units'] (N_U heads; gallbladder + liver main units for h15_U_org)",
  "feat": "gs_hu.py + absent_gb ag_feat.py (prefixed 'ag_', its gb_vox dropped) + gs1_feat.py g1_* (N_U)",
  "crop": "features['crop']['gs'] = nu_crop gs (GS6_SEG when 3 mm GB < 100 vox) -> nu_extract --extra stone:60:250 calc:300:800 (N_U gbn_U)",
  "gs5": "features['gs5'] = gs5_crop.py -> gs5_extract.py (N_U gbx heads)",
  "gs15": "features['gs15'] = dict(emb [1,5,6,896] f16, present [1], region_vox [1,5], emb_ok, ft): gs15_crop.py (96^3 x 1.5 mm from the original CT; centre 3 mm GB / GS6 GB / liver-fossa point) -> gs15_extract.py (gs15_windows.yaml 6 windows) + score_case.py ft (FT logit)",
  "producer": "live_inference/live_features.py features_for(job, 'gallstones') (gs6, gs15_unit, single_crop gs5, crop_emb gs)"
 },
 "score_scale": "L2 LR decision_function (raw); prob = calib.json Platt",
 "loader": "live_loader.score('gallstones', features) / score_batch",
 "calib": "gallstones/calib.json (Platt on L2 train OOF, calibrate.py rule) - overrides calib.json[gallstones] (that one is N_U)",
 "thresholds": "gallstones/thresholds.json (method-1 pick() on the calibrated train-OOF prob) - overrides _shared/thresholds.csv gallstones (N_U)",
 "calib_values": {k: CAL[k] for k in ("a", "b", "brier_val", "mean_p_val", "prev_val")},
 "threshold_values": {k: TH[k] for k in ("t_neg", "t_pos", "t_f1", "train_f1_at_tf1", "val_sens_at_t_neg", "val_spec_at_t_pos")},
 "training": {
  "code_dir": "/media/daikso/Tony/owl_live/code/gallstones_full/",
  "work_dir": W,
  "scripts": ["gs15_pack_mm.py", "gs15_probe_full.py", "gs15_ft_full.py", "gs15_stack.py", "gs15_l2_final.py", "gs15_calib.py", "score_case.py", "gs15_manifest.py"],
  "ft_args": FT["args"], "ft_train_oof": FT["oof"], "ft_val": FT["val"],
  "folds": "GS1 5-fold (analysis_absent_gb/oof_train.csv), train only; final = all train; val predicted once; test never read",
  "n_train": R["n_train"], "pos_train": R["pos_train"], "missing_tr_val": R["missing"]
 },
 "val_metrics": {
  "n_val": R["n_val"], "pos_val": R["pos_val"], "train_oof": R["train_oof"],
  "val": R["val"], "val_ci": R["val_ci"], "val_age_matched": R["val_age"], "val_age_ci": R["val_age_ci"],
  "val_sens_at_spec90": R["val_sens90"], "val_sens_at_spec90_train_thr": R["val_sens90_trthr"],
  "expN_val": R["expN_val"], "tier0_val": R["tier0_val"],
  "d_vs_expN": R["d_vs_expN"], "d_age_vs_expN": R["d_age_vs_expN"], "d_vs_tier0": R["d_vs_tier0"], "d_age_vs_tier0": R["d_age_vs_tier0"],
  "heads_val": R["heads_val"], "heads_oof": R["heads_oof"]
 },
 "val_reproduction": {
  "n_val": V["n"], "max_abs_diff_vs_stored": V["max_abs_diff_final"], "max_abs_diff_ft": V["max_abs_diff_ft"],
  "max_abs_diff_h15": V["max_abs_diff_h15"], "auc_reload": V["auc_reload"], "auc_pipeline": V["auc_pipeline"],
  "nu_off": "stored Exp N N_U val scores (N_U component reproduced separately: gallstones/N_U/manifest.json)",
  "n_rows_gt_1e-4": V.get("n_rows_final_gt_1e4"), "n_rows_ft_diff": V.get("n_rows_ft_diff"), "max_abs_diff_prob": V.get("max_abs_diff_prob"),
  "pass": bool(ok), "status": "pass" if ok else ("pass_with_note" if V.get("n_rows_final_gt_1e4", 99) <= 10 and abs(V["auc_reload"] - V["auc_pipeline"]) < 1e-4 else "check"),
  "note": ("FT encoder logits are bf16 (autocast) and cuDNN conv algorithms are not bit-deterministic across processes/batch "
           "compositions: rows whose FT logit lands one bf16 ulp away (0.0078-0.0625 at |logit| 2-8) move the L2 score by <= 0.4 x that. "
           "Reload run 1 (11-28 05:2x): final max|d| 0.0122; run 2 (verify_reload.json): %s rows > 1e-4, max|d| %.4g (prob %.2g), "
           "AUROC identical; probe heads <= 2.2e-6; N_U input = stored Exp N val scores. Replaying the training predict() batching "
           "(bs 16, label order) gives ~18%% rows at 1 ulp per seed (logs/ft_repro_diag.py) - the stored val FT scores carry the same "
           "bf16 quantisation noise. Live single-case FT logits for AC421364e / AC4215006 equal the stored ones exactly."
           % (V.get("n_rows_final_gt_1e4"), V["max_abs_diff_final"], V.get("max_abs_diff_prob", float("nan"))))
 }
}
json.dump(man, open(f"{M}/manifest.json", "w"), indent=1, ensure_ascii=False)
print("manifest written; reload pass", ok)
