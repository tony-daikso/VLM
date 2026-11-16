"""Negative-side label quality: positives vs specific-denial absent / blanket absent / unmentioned, raw and age-matched.
Upper-bound estimate of hidden positives among unmentioned negatives. train OOF main, dev confirm (aggregate)."""
import sys, os, json, re
import numpy as np, pandas as pd
sys.argv += [""] * 0
D, LOC = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.dirname(__file__))
import importlib.util
from sklearn.metrics import roc_auc_score
F = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
     "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
     "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
     "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
# reuse KW from ea_compute without running it
src = open(os.path.join(os.path.dirname(__file__), "ea_compute.py")).read()
KW = eval(re.search(r"KW = (\{.*?\n\})", src, re.S).group(1))
ZH = eval(re.search(r"ZH = dict\(zip\(F, (\[.*?\])\)\)", src, re.S).group(1)); ZH = dict(zip(F, ZH))
split = pd.read_csv(os.path.join(LOC, "split.csv")); split = split[split.split.isin(["train", "dev"])]
lab = pd.read_csv(os.path.join(LOC, "labels_disease18.csv")).set_index("volume")
v6 = {}
for line in open(os.path.join(D, "v6_train_compact.jsonl")):
    r = json.loads(line); v6[r["text_id"]] = r["ans"]
def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5); return np.log(p / (1 - p))
def amauc(y, s, a):
    d = pd.DataFrame({"y": y, "s": s, "a": a // 5}).dropna(); num = w = 0
    for _, g in d.groupby("a"):
        if g.y.nunique() < 2: continue
        n = min(g.y.sum(), (1 - g.y).sum()); num += roc_auc_score(g.y, g.s) * n; w += n
    return num / w if w else np.nan
rows = []
for nm, path in (("oof", "scores_train_oof_prob.csv"), ("dev", "scores_dev_prob.csv")):
    sc = pd.read_csv(os.path.join(D, "scores/cal", path)).merge(split[["volume", "text_id", "age"]], on="volume")
    for f in F:
        st = sc.text_id.map(lambda t: v6[t][f]["s"] if t in v6 else "missing"); q = sc.text_id.map(lambda t: " ".join(v6[t][f]["q"]) if t in v6 else "")
        spec = q.str.contains(KW[f], case=False, regex=True)
        y = lab.loc[sc.volume, f].values
        s = sc[f].values; a = sc.age.values
        pos = (y == 1); grp = {"absent_specific": (st == "absent") & spec, "absent_blanket": (st == "absent") & ~spec, "unmentioned": st == "unmentioned"}
        r = dict(split=nm, f=f, zh=ZH[f], npos=int(pos.sum()))
        for g, mk in grp.items():
            mk = mk.values & (y == 0)
            r["n_" + g] = int(mk.sum())
            if mk.sum() >= 15 and pos.sum() >= 15:
                yy = np.r_[np.ones(pos.sum()), np.zeros(mk.sum())]; ss = np.r_[s[pos], s[mk]]; aa = np.r_[a[pos], a[mk]]
                r["auc_" + g] = roc_auc_score(yy, ss); r["amauc_" + g] = amauc(yy, ss, aa)
                r["mlogit_" + g] = float(logit(s[mk]).mean()); r["age_" + g] = float(np.nanmean(a[mk]))
        r["mlogit_pos"] = float(logit(s[pos]).mean()); r["age_pos"] = float(np.nanmean(a[pos]))
        ref = "absent_specific" if r["n_absent_specific"] >= 50 else "absent_blanket"
        if "mlogit_" + ref in r and "mlogit_unmentioned" in r:
            r["ref"] = ref
            r["pi_upper"] = max(0.0, (r["mlogit_unmentioned"] - r["mlogit_" + ref]) / (r["mlogit_pos"] - r["mlogit_" + ref]))
            r["hidden_pos_upper"] = int(r["pi_upper"] * r["n_unmentioned"])
        rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(LOC, "error_analysis", "tables", "negatives_quality.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
cols = ["split", "zh", "npos", "n_absent_specific", "n_absent_blanket", "n_unmentioned", "auc_absent_specific", "amauc_absent_specific",
        "auc_absent_blanket", "amauc_absent_blanket", "auc_unmentioned", "amauc_unmentioned", "age_pos", "age_absent_specific", "age_unmentioned", "pi_upper", "hidden_pos_upper"]
print(out[cols].round(3).to_string())
