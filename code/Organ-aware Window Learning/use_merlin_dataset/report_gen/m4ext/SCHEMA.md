# m4ext_trval.csv (train+val only, 20,364 rows; test never read) — built 2026-11-11 by scripts/m4ext_units.py + m4ext_merge.py
Deterministic measurements, nothing fitted -> OOF-safe for train and val alike.

- study_id, split
- bmd_*  (osteoporosis, 1.5 mm trabecular ROI median HU, image-only level choice)
  - bmd_hu: L1 ROI HU; L2 if L1 invalid / geom fracture (g15 loss_m>=.25) / image sclerosis; NaN if both fail or HU-cement
  - bmd_level (L1/L2/empty), bmd_cat3 (osteoporosis_le110 / osteopenia_110_160 / normal_gt160), bmd_L1_roi_hu, bmd_L2_roi_hu, bmd_cement_hu, bmd_roi_src
  - osteo_hu_label: official HU label (uses REPORT flags) -> reference only, never put in prompts
- per unit u in {kidney_l, kidney_r, liver, spleen, aorta, sacrum, T8..L5} (3 mm TS total mask, RAS):
  u_vox, u_ml, u_zlo, u_zhi (3 mm slice index, k=0 = most inferior), u_zlo_mm, u_zhi_mm (world z), u_cut (touches FOV edge), u_hu_mean, u_hu_med
  (vertebra HU = whole vertebra incl. cortex/posterior elements)
- kidneys (kidney_l = patient left): u_hu_p10, u_lowhu_ml, u_lowhu_frac (-10..25 HU inside mask), u_cyst_ml,
  from hn_hu: u_fl_in, u_sinus_vox, u_sinus_fl, u_sinus_fl_ml, u_shell_fl, u_flcc (vox), u_flcc_ml, u_flcc_out, u_flcc_ap_mm, u_flcc_tr_mm, u_flcc_z_mm, u_n300_in, u_sinus_n300, u_shell_n1000
  (flcc = largest -10..25 HU connected component touching kidney/sinus = renal pelvis / collecting-system fluid proxy)
- vertebrae v in T8..L5: v_zext (n 3 mm slices), v_ml_nb, v_zext_nb (ratio to mean of valid uncut neighbours),
  1.5 mm geom15: v_g15_{Ha,Hm,Hp,vol_ml,hu_body,wedge,bicon,crush,loss_a,loss_m,loss_p,loss,vol_ratio} (heights mm; loss = height loss vs neighbour reference)
- vert_levels_present: comma list of T8..L5 fully in FOV (>=20 vox, not cut)
- case: n_z, z0_mm, dz_mm (3 mm grid); aorta_hu_med_phase (contrast phase proxy); bladder_n200
Files: coverage.json (non-null fraction per column per split), sanity_train.json (train AUROCs).
