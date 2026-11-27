#!/usr/bin/env python3
"""emphysema_balmil5 step 4 (CT-rate CPU, nice 10, under hdd.lock): promote 肺氣腫 official model D0 -> D0 + balanced MIL (user approved 2026-11-27).

Stacker = exactly the e_eval.py "best+MIL" fusion: make_pipeline(StandardScaler, LogisticRegression(C=1, max_iter=1000)) on
  [lbest = logit(clip(D0 official_D0 prob, 1e-6)), mil = MIL logit], label = official 肺氣腫 D0 label (uncertain rows excluded).
  * refit on ALL train rows (train OOF base scores: D0 F_D_nk OOF + MIL 5-fold OOF)  -> models/D0_plus_MIL_refit_full_train.joblib
  * train OOF of the stack = cross-fit over cohort folds (same as e_eval) -> must equal scores/full_train_oof.csv best_plus_mil
  * dev = refit model applied to D0 final-model dev score + MIL final.pt dev logit -> must equal scores/full_dev.csv best_plus_mil
Inference: lbest from emphysema_5mm/final/models/emph5_official.joblib (official_D0), mil from runs/full/final.pt (e_train.py model);
  a scan without MIL input (no 5 mm lineage patches) falls back to D0 prob.
Also writes official/ 18-class score files + macro18 table (new versions; emphysema_5mm/final originals untouched).
Pure 5 mm lineage; test_locked / official valid never opened (guards installed)."""
import hashlib
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/shared")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ma5_common as M  # noqa: E402
import e_common as C  # noqa: E402

C.guard(); M.guard()
R = C.ROOT; O = C.O
D0F = O + "/emphysema_5mm/final"
D0_MODEL = D0F + "/models/emph5_official.joblib"
MIL_FINAL = R + "/runs/full/final.pt"
MIL_FOLDS = [R + f"/runs/full/fold{k}.pt" for k in range(5)]
OUTM = R + "/models"; OUTO = R + "/official"
os.makedirs(OUTM, exist_ok=True); os.makedirs(OUTO, exist_ok=True)
FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
            "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
            "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
ZH = {"medical_material": "醫療器材", "arterial_wall_calcification": "動脈壁鈣化", "cardiomegaly": "心臟肥大",
      "pericardial_effusion": "心包膜積液", "coronary_artery_wall_calcification": "冠狀動脈鈣化", "hiatal_hernia": "食道裂孔疝氣",
      "lymphadenopathy": "淋巴結腫大", "emphysema": "肺氣腫", "atelectasis": "肺塌陷", "lung_nodule": "肺結節",
      "lung_opacity": "肺部混濁", "pulmonary_fibrotic_sequela": "肺纖維化後遺症", "pleural_effusion": "肋膜積液",
      "mosaic_attenuation_pattern": "馬賽克灌注", "peribronchial_thickening": "支氣管周圍增厚", "consolidation": "肺實質化",
      "bronchiectasis": "支氣管擴張", "interlobular_septal_thickening": "小葉間隔增厚"}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731

# ------------------------------------------------------------------ inputs (all train/dev only)
E = pd.concat([pd.read_csv(D0F + f"/scores/emph5_scores_{p}.csv") for p in ("train_oof", "dev")]).set_index("volume")
mil = pd.concat([pd.read_csv(R + "/runs/full/oof.csv"), pd.read_csv(R + "/runs/full/dev.csv")]).set_index("volume").logit
assert set(E.split) == {"train", "dev"} and E.index.str.startswith("train_").all()
d = E[["patient_id", "split", "fold", "emph_binary", "official_D0"]].copy()
d["lbest"] = M.logit(d.official_D0)
d["mil"] = mil.reindex(d.index)
co = pd.read_csv(R + "/work/cohort.csv").set_index("volume")
assert np.allclose(co.best.values, E.official_D0.reindex(co.index).values, atol=1e-9), "cohort best != D0 official_D0"
X = ["lbest", "mil"]
has = d.mil.notna().values
tr = (d.split == "train").values; dv = (d.split == "dev").values
lab = d.emph_binary.notna().values
fit = tr & lab & has
print("rows", dict(train=int(tr.sum()), dev=int(dv.sum()), fit=int(fit.sum()), no_mil_train=int((tr & ~has).sum()),
                   no_mil_dev=int((dv & ~has).sum()), uncertain_train=int((tr & ~lab).sum()), uncertain_dev=int((dv & ~lab).sum())))

# ------------------------------------------------------------------ refit on full train
y = d.emph_binary.values
model = lr().fit(d.loc[fit, X].values, y[fit].astype(int))
dec = np.full(len(d), np.nan)
dec[dv & has] = model.decision_function(d.loc[dv & has, X].values)
# train OOF stack: cross-fit over folds (fit on labeled train rows of other folds), also scores uncertain rows
fo = d.fold.values
for k in sorted(np.unique(fo[tr])):
    te = tr & has & (fo == k); f_ = fit & (fo != k)
    dec[te] = lr().fit(d.loc[f_, X].values, y[f_].astype(int)).decision_function(d.loc[te, X].values)

# ------------------------------------------------------------------ reproduce I3 scores
chk = {}
for nm, fn, m in (("train_oof", "full_train_oof.csv", tr), ("dev", "full_dev.csv", dv)):
    ref = pd.read_csv(f"{R}/scores/{fn}").set_index("volume").best_plus_mil
    mine = pd.Series(dec, d.index).reindex(ref.index)
    chk[nm] = dict(n=len(ref), max_abs_diff=float(np.abs(mine.values - ref.values).max()))
yd = y[dv & lab]; auc = {}
for nm, m in (("train_oof", tr & lab), ("dev", dv & lab)):
    auc[nm] = dict(D0=M.auroc(y[m], d.lbest.values[m]), D0_plus_MIL=M.auroc(y[m], np.where(has[m], dec[m], d.lbest.values[m])),
                   n_pos=int(y[m].sum()), n_neg=int((y[m] == 0).sum()))
print("repro", chk); print("auc", auc)
assert all(v["max_abs_diff"] < 1e-9 for v in chk.values()), chk

# ------------------------------------------------------------------ save model + config
sc = model.named_steps["standardscaler"]; lg = model.named_steps["logisticregression"]
w = lg.coef_[0] / sc.scale_; b = float(lg.intercept_[0] - (lg.coef_[0] * sc.mean_ / sc.scale_).sum())
art = {"name": "CT-RATE 肺氣腫 OFFICIAL 5 mm model v2 = D0 (emph5_official F_D_nk) + 平衡抽樣 MIL (emphysema_balmil5 full)",
       "created": time.strftime("%Y-%m-%d %H:%M"), "official_since": "2026-11-27",
       "stacker": model, "inputs": X,
       "input_transform": {"lbest": "logit(clip(official_D0 prob, 1e-6, 1-1e-6)) from emph5_official.joblib (e5_lib.predict)",
                           "mil": "raw logit of runs/full/final.pt (e_train.py attention-MIL on 5 mm lung patches [128,3,64,64])"},
       "output": "decision = stacker.decision_function([lbest, mil]); prob = sigmoid(decision)",
       "raw_space_linear": {"coef_lbest": float(w[0]), "coef_mil": float(w[1]), "intercept": b},
       "fallback_no_mil": "scan without 5 mm MIL patches -> D0 official_D0 prob",
       "d0_model": D0_MODEL, "d0_model_md5": md5(D0_MODEL), "mil_final": MIL_FINAL, "mil_final_md5": md5(MIL_FINAL),
       "train_rows": int(fit.sum()), "sklearn": sklearn.__version__}
joblib.dump(art, OUTM + "/D0_plus_MIL_refit_full_train.joblib", compress=3)
re = joblib.load(OUTM + "/D0_plus_MIL_refit_full_train.joblib")
reload_diff = float(np.abs(re["stacker"].decision_function(d.loc[dv & has, X].values) - dec[dv & has]).max())
lin_diff = float(np.abs(d.loc[dv & has, X].values @ w + b - dec[dv & has]).max())
assert reload_diff < 1e-12 and lin_diff < 1e-8

# ------------------------------------------------------------------ 18-class score files + macro18 (new versions)
S18 = {p: pd.read_csv(D0F + f"/scores/18class_with_emph_quant_{p}.csv", index_col=0) for p in ("train_oof", "dev")}
L18 = pd.read_csv(O + "/labels_disease18.csv", index_col="volume")
OPT6 = O + "/redo5mm/atelectasis/opt6_5mm/final"
S5 = {"train_oof": pd.read_csv(OPT6 + "/scores_train_oof_prob.csv", index_col=0), "dev": pd.read_csv(OPT6 + "/scores_dev_prob.csv", index_col=0)}
newp = pd.Series(np.where(has, sig(dec), d.official_D0.values), d.index)
rows = []; rng = np.random.default_rng(20261127); NB = 1000
for p, spl in (("train_oof", "train 5-fold OOF"), ("dev", "dev")):
    s_old = S18[p]; s_new = s_old.copy(); s_new["emphysema"] = newp.reindex(s_new.index).round(6)
    assert s_new.emphysema.notna().all()
    s_new.to_csv(f"{OUTO}/18class_with_emph_D0_plus_MIL_{p}.csv", index_label="volume", float_format="%.6f")
    ids = s_old.index; pid = E.patient_id.reindex(ids).values
    _, inv = np.unique(pid, return_inverse=True); ng = inv.max() + 1
    Wb = np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng) for _ in range(NB)]).astype(np.float32)[:, inv]
    per = {"s5": [], "D0": [], "new": []}; pb = {"s5": [], "D0": [], "new": []}
    for f in FINDINGS:
        yy = L18[f].reindex(ids).values.astype(float); m = ~np.isnan(yy)
        r = {"split": spl, "疾病": ZH[f], "key": f, "n 陽": int(np.nansum(yy[m]))}
        for tag, S in (("s5", S5[p].reindex(ids)), ("D0", s_old), ("new", s_new)):
            s = S[f].values[m]; per[tag].append(M.auroc(yy[m], s))
            pb[tag].append(np.array([M.auroc(yy[m], s, Wb[i, m]) for i in range(NB)]) if f == "emphysema" or tag == "s5" else None)
        r.update({"AUROC 原 s5": per["s5"][-1], "AUROC D0 (前一版官方)": per["D0"][-1], "AUROC D0+MIL (新官方)": per["new"][-1],
                  "Δ 新 vs D0": per["new"][-1] - per["D0"][-1]})
        rows.append(r)
    # macro bootstrap: only emphysema differs between D0 and new; others identical -> Δmacro = Δemph / 18
    other = [i for i, f in enumerate(FINDINGS) if f != "emphysema"]; ie = FINDINGS.index("emphysema")
    so = np.mean([pb["s5"][i] for i in other], 0)
    # D0/new non-emphysema columns: use s5 boot if identical to s5 (checked), else recompute
    for i in other:
        f = FINDINGS[i]; yy = L18[f].reindex(ids).values.astype(float); m = ~np.isnan(yy)
        assert np.allclose(S18[p][f].values, S5[p].reindex(ids)[f].values, atol=2e-6), f
    bD0 = (so * 17 + pb["D0"][ie]) / 18; bN = (so * 17 + pb["new"][ie]) / 18; bS = (so * 17 + pb["s5"][ie]) / 18
    ci = lambda a: f"[{np.percentile(a, 2.5):+.4f}, {np.percentile(a, 97.5):+.4f}]"  # noqa: E731
    rows.append({"split": spl, "疾病": "18 類 macro", "key": "macro", "AUROC 原 s5": np.mean(per["s5"]),
                 "AUROC D0 (前一版官方)": np.mean(per["D0"]), "AUROC D0+MIL (新官方)": np.mean(per["new"]),
                 "Δ 新 vs D0": np.mean(per["new"]) - np.mean(per["D0"]), "新 CI": ci(bN).replace("+", ""),
                 "Δ 新 vs D0 CI": ci(bN - bD0), "Δ 新 vs s5 CI": ci(bN - bS),
                 "Δ 肺氣腫 新 vs D0 CI": ci(pb["new"][ie] - pb["D0"][ie])})
MAC = pd.DataFrame(rows)
MAC.to_csv(OUTO + "/macro18_D0_plus_MIL_20261127.csv", index=False)
print(MAC[MAC.key.isin(["emphysema", "macro"])].round(4).to_string())

cfg = {"task": "CT-RATE 肺氣腫 OFFICIAL 5 mm model (v2, 2026-11-27) = D0 + 平衡抽樣 MIL", "official_since": "2026-11-27",
       "decision": "user approved 2026-11-27: replace official D0 (F_D_nk, 2026-11-24) with D0 + balanced-sampling attention MIL stack",
       "five_mm_only": "D0 = s5 + 5 mm lung-density quant (emphysema_5mm/final); MIL patches from all5mm vol5 + 5 mm TS mask (lineage asserted in e_cohort.py)",
       "model": OUTM + "/D0_plus_MIL_refit_full_train.joblib",
       "model_md5": md5(OUTM + "/D0_plus_MIL_refit_full_train.joblib"),
       "stacker": "StandardScaler + LogisticRegression(C=1, max_iter=1000) on [logit(D0 prob), MIL logit]; fit on all train rows (train OOF base scores)",
       "raw_space_linear": art["raw_space_linear"], "train_rows": int(fit.sum()),
       "d0_model": D0_MODEL, "d0_model_md5": art["d0_model_md5"], "d0_config": D0F + "/final_config.json",
       "mil_final_weights": MIL_FINAL, "mil_final_md5": art["mil_final_md5"], "mil_config": R + "/runs/full/config_final.json",
       "mil_fold_weights": {p: md5(p) for p in MIL_FOLDS}, "mil_code": R + "/src/e_train.py",
       "fallback_no_mil": art["fallback_no_mil"], "fallback_rows": {"train": int((tr & ~has).sum()), "dev": int((dv & ~has).sum())},
       "repro_check_vs_I3_scores": chk, "reload_max_abs_diff_dev": reload_diff, "raw_linear_max_abs_diff_dev": lin_diff,
       "auroc": auc, "i3_metrics": R + "/scores/metrics_full.csv",
       "scores": {"18class_train_oof": OUTO + "/18class_with_emph_D0_plus_MIL_train_oof.csv",
                  "18class_dev": OUTO + "/18class_with_emph_D0_plus_MIL_dev.csv", "macro18": OUTO + "/macro18_D0_plus_MIL_20261127.csv",
                  "emph_train_oof_stack": R + "/scores/full_train_oof.csv", "emph_dev_stack": R + "/scores/full_dev.csv"},
       "macro18": MAC[MAC.key == "macro"].to_dict("records"),
       "previous_official": {"name": "D0 F_D_nk (2026-11-24)", "model": D0_MODEL, "config": D0F + "/final_config.json",
                             "status": "前一版 (superseded 2026-11-27); kept, not deleted; still used as the D0 input of v2"},
       "test_locked_opened": False, "official_valid_opened": False, "opened_dirs": C.opened_dirs(), "sklearn": sklearn.__version__}
json.dump(cfg, open(OUTM + "/config.json", "w"), indent=1, ensure_ascii=False, default=float)
json.dump(cfg, open(OUTO + "/OFFICIAL_emphysema_20261127.json", "w"), indent=1, ensure_ascii=False, default=float)
json.dump({"status": "前一版 (superseded)", "superseded_on": "2026-11-27",
           "superseded_by": "D0 + 平衡抽樣 MIL", "new_official_record": OUTO + "/OFFICIAL_emphysema_20261127.json",
           "new_model": OUTM + "/D0_plus_MIL_refit_full_train.joblib",
           "note": "this folder's emph5_official.joblib (D0 F_D_nk) is kept unchanged and is still the D0 input of the new official stack; "
                   "final_config.json / scores / macro18_before_after.csv here are NOT overwritten"},
          open(D0F + "/SUPERSEDED_20261127.json", "w"), indent=1, ensure_ascii=False)
print("done")
