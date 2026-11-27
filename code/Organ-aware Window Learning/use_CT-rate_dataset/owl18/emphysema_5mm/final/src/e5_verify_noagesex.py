#!/usr/bin/env python3
"""Verify the 2026-11-24 switch of the official 肺氣腫 5 mm D0 model to F_D_nk (no age/sex).
Reload models/emph5_official.joblib, predict dev WITHOUT age/sex, compare with scores/emph5_scores_dev.csv; check the old
age/sex model is kept and still reproduces the archived official scores; check unchanged columns vs the archive.
Reads train/dev rows only (meta.csv split in {train, dev}); test_locked / official valid never opened."""
import os, sys, json
import numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e5_lib import Hist, predict

FN = "/media/daikso/Tony/CT-rate/owl18/emphysema_5mm/final"; B = FN + "/../B_quant"
AR = FN + "/archive_F_Da_nk_with_agesex_20261124"
M = pd.read_csv(B + "/work/meta.csv", index_col=0); ids = M.index.values
dv = (M.split == "dev").values
Xb = pd.read_csv(B + "/work/features_5mm.csv.gz", index_col=0).reindex(ids)
z = np.load(FN + "/work/hist4.npz", allow_pickle=True)
Hd = Hist(z["hw"][dv], z["hs"][dv], z["hu"][dv], z["hsu"][dv])
kern, manu, s5 = M.kernel.to_numpy(object)[dv], M.manu.to_numpy(object)[dv], M.s5.values.astype(float)[dv]
out = {}

new = joblib.load(FN + "/models/emph5_official.joblib")
out["new_official"] = new["official"]
out["new_gbm_heads"] = list(map(str, new["gbm"]))
out["new_any_head_uses_age"] = bool(any(s["use_age"] for s in new["gbm"].values()))
out["new_any_age_column"] = bool(any(c in ("age", "sexM") for s in new["gbm"].values() for c in s["columns"]))
r = predict(new, Xb[dv], Hd, kern, manu, s5)                      # no age / sex
S = pd.read_csv(FN + "/scores/emph5_scores_dev.csv", index_col=0).reindex(ids[dv])
out["dev_maxabs_official_D0"] = float(np.abs(r.official_D0.values - S.official_D0.values).max())
out["dev_maxabs_official_severe"] = float(np.abs(r.official_severe.values - S.official_severe.values).max())
out["dev_maxabs_fallback_simple"] = float(np.abs(r.fallback_simple_D0.values - S.simple_D0.values).max())
out["dev_official_D0_equals_F_D_nk_col"] = float(np.abs(S.official_D0.values - S.F_D_nk.values).max())
T = pd.read_csv(FN + "/scores/emph5_scores_train_oof.csv", index_col=0)
out["train_official_D0_equals_F_D_nk_col"] = float(np.abs(T.official_D0.values - T.F_D_nk.values).max())

# unchanged columns vs archive (only official_D0 should differ)
for spl, f in (("dev", "emph5_scores_dev.csv"), ("train_oof", "emph5_scores_train_oof.csv")):
    a = pd.read_csv(AR + "/scores/" + f, index_col=0); b = pd.read_csv(FN + "/scores/" + f, index_col=0).reindex(a.index)
    num = [c for c in a.columns if a[c].dtype.kind == "f" and c in b.columns]
    diff = {c: float(np.nanmax(np.abs(a[c].values - b[c].values))) for c in num}
    out[f"{spl}_changed_cols_vs_archive"] = {c: v for c, v in diff.items() if v > 0}
    out[f"{spl}_old_official_D0_equals_F_Da_nk"] = float(np.abs(a.official_D0.values - a.F_Da_nk.values).max())
    for g in ("18class_with_emph_quant_" + spl + ".csv",):
        a2 = pd.read_csv(AR + "/scores/" + g, index_col=0); b2 = pd.read_csv(FN + "/scores/" + g, index_col=0).reindex(a2.index)
        out[f"{g}_changed_cols"] = [c for c in a2.columns if np.nanmax(np.abs(a2[c].values - b2[c].values)) > 0]
        out[f"{g}_emphysema_vs_F_D_nk_maxabs"] = float(np.abs(b2.emphysema.values - b.loc[b2.index, "F_D_nk"].values).max())

# old (age/sex) official kept, reproduces archived official, and refuses to run without age/sex
old = joblib.load(FN + "/models/emph5_official_with_agesex.joblib")
out["old_official"] = old["official"]
ro = predict(old, Xb[dv], Hd, kern, manu, s5, M.age.values.astype(float)[dv], M.sex.to_numpy(object)[dv])
Sa = pd.read_csv(AR + "/scores/emph5_scores_dev.csv", index_col=0).reindex(ids[dv])
out["old_model_dev_maxabs_vs_archive"] = float(np.abs(ro.official_D0.values - Sa.official_D0.values).max())
try:
    predict(old, Xb[dv], Hd, kern, manu, s5); out["old_model_without_age_raises"] = False
except ValueError:
    out["old_model_without_age_raises"] = True
out["test_locked_opened"] = False; out["official_valid_opened"] = False
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(FN + "/tables/repro_check_noagesex_1124.json", "w"), ensure_ascii=False, indent=1)
