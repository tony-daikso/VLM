"""Part A: 5 mm baseline for 食道裂孔疝氣 + per-case master table.
= hiatal_hernia_analysis/src/hh_build.py with ONLY the text / label / metadata parts kept, and every score swapped to the pure 5 mm
lineage (redo5mm/atelectasis/opt6_5mm/final; all5mm U3/U4 5 mm bases).  Dropped (thin lineage, never read): old opt6 final v6,
old owl_probe stack + bases (A6000 backup), owl18/patches/*.json geometry (3 mm canonical, thin TS), ctrate_radar.h5 (thin TS),
ft_cache, old master.pkl / derived.pkl / quant / CNN outputs.
Score = opt6 final 5 mm Platt-calibrated hiatal_hernia (hiatal_hernia is not in choice_v1, so it is Platt(stack_radar5_owl3 5 mm),
rank-identical to the stack).  test_locked / official valid never opened.
Writes work/master5.pkl, baseline_scores.csv, tables/b*.csv, models/hh_stack5mm.pkl"""
import json, os, pickle, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/A_baseline/src")
from a_common import *

sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"}
ids = sp.index
M = sp[["patient_id", "text_id", "split", "fold", "age", "sex", "region_combo"]].copy()
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
M["y"] = lab[F]
M["status"] = st[F]
# label used to train the 5 mm heads must equal labels_disease18 (v6)
L5 = pd.read_csv(A5 + "/heads/U5_opt6/data5mm/labels_traindev.csv", index_col="volume").reindex(ids)
same = ((L5[F] == M.y) | (L5[F].isna() & M.y.isna())).all()
print("labels_traindev (5 mm heads) == labels_disease18 for hiatal_hernia:", same); assert same

# ---- v6 raw answers (train/dev text ids only)
need = set(M.text_id)
v6 = {}
pat = re.compile(r'"text_id": "([0-9a-f]+)"')
with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
    for line in fh:
        m = pat.search(line[:80])
        if not m or m.group(1) not in need:
            continue
        r = json.loads(line)
        a = r["answer"][F]
        v6[r["text_id"]] = dict(st=a["status"], q=a["quotes"], why=a.get("why", ""), d=a["detail"])
print("v6 found", len(v6), "of", len(need))
g = lambda t, k, dflt=None: v6.get(t, {}).get(k, dflt)
M["st_json"] = M.text_id.map(lambda t: g(t, "st"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & M.text_id.isin(v6)).sum()))
M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", [])))
M["dsize"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("size", "not_stated"))
M["dtype"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("type", "not_stated"))

# ---- reports + metadata (official TRAIN files only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv", usecols=["VolumeName", "PatientSex", "Manufacturer"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(ids)].set_index("volume").reindex(ids)
M["sex"] = M.sex.fillna(md.PatientSex)
M["manu"] = md.Manufacturer.replace({"SIEMENS": "Siemens Healthineers"}).fillna("NA")

# ---- positive sub-groups from quotes (identical rules to hh_build.py)
q = M.quotes.str.lower()
R = {
    "large": r"\b(large|giant|massive|huge|big|significant|marked|prominent|considerable|wide)\b|intrathoracic stomach|upside[- ]down|most of the stomach|large part of the stomach|whole stomach|entire stomach",
    "moderate": r"\bmoderate|\bmoderately",
    "parae": r"para-?o?esophageal|rolling|mixed[- ]type|mixed type|type (ii|iii|2|3)\b",
    "sliding": r"sliding|axial|type (i|1)\b",
    "small": r"\b(small|mild|mildly|minimal|minimally|slight|slightly|tiny|minor|little|limited|incipient|early)\b",
}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)


def size_grp(row):
    if row.y != 1:
        return None
    if row.kw_large or row.dsize == "large":
        return "large"
    if row.kw_moderate or row.dsize == "moderate":
        return "moderate"
    if row.kw_small or row.dsize == "small":
        return "small"
    return "nosize"


def type_grp(row):
    if row.y != 1:
        return None
    if row.kw_parae or row.dtype == "paraesophageal":
        return "parae"
    if row.kw_sliding or row.dtype == "sliding":
        return "sliding"
    return "notype"


M["sizeg"] = M.apply(size_grp, axis=1)
M["typeg"] = M.apply(type_grp, axis=1)
spec = q.str.contains(r"hiat|hernia")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec,
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_明確否認", "absent_其他否認句", "unmentioned", "uncertain"], default="")
txt = M.findings + " " + M.impression
M["eso_mentioned"] = txt.str.contains(r"esophag|oesophag", case=False)
M["rep_hh_any"] = txt.str.contains(r"hiat", case=False)

# ---- 5 mm scores (lineage-guarded paths)
SRC = {"final_oof": R5F + "/scores_train_oof_prob.csv", "final_dev": R5F + "/scores_dev_prob.csv",
       "stk_oof": R5F + "/stack_radar5_owl3_oof_scores.csv", "stk_dev": R5F + "/stack_radar5_owl3_dev_scores.csv"}
BASES = {"radar_lin_gate": A5 + "/heads/U3_radar_base/out5mm/lin_gate", "radar_mlp_gate": A5 + "/heads/U3_radar_base/out5mm/mlp_gate",
         "radar_shared_mlp": A5 + "/heads/U3_radar_base/out5mm/shared_mlp", "radar_organ_attn": A5 + "/heads/U3_radar_base/out5mm/organ_attn",
         "radar_xgb": A5 + "/heads/U3_radar_base/out5mm/xgb", "owl_E0": A5 + "/heads/U4_owl_probe/out5mm/E0__sel__stdunit",
         "owl_E2": A5 + "/heads/U4_owl_probe/out5mm/E2__sel__stdunit", "owl_E3_late": A5 + "/heads/U4_owl_probe/out5mm/E3_late__sel__stdunit"}
for p in list(SRC.values()) + list(BASES.values()):
    assert ("/redo5mm/atelectasis/opt6_5mm/final" in p or "/out5mm/" in p) and not any(b in p for b in ("Tony_backup", "ft_cache", "deprecated", "out_thin", "runs_thin", "A6000")), p


def load(oof, dev, col=F):
    a = pd.read_csv(oof, index_col="volume"); b = pd.read_csv(dev, index_col="volume")
    assert set(a.index) == set(ids[M.split == "train"]) and set(b.index) == set(ids[M.split == "dev"]), oof
    return pd.concat([a[col], b[col]]).reindex(ids), (a["fold"].reindex(ids[M.split == "train"]) if "fold" in a else None)


M["s"], _ = load(SRC["final_oof"], SRC["final_dev"])
M["s_stack"], fstk = load(SRC["stk_oof"], SRC["stk_dev"])
assert (fstk.values == M.loc[M.split == "train", "fold"].values).all()
for k, d in BASES.items():
    M["b_" + k], fb = load(d + "/oof_scores.csv", d + "/dev_scores.csv")
    assert (fb.values == M.loc[M.split == "train", "fold"].values).all(), k
assert M.s.notna().all()
M.to_pickle(FA + "/work/master5.pkl")

# ---- baseline_scores.csv (for B / C fusion)
out = M[["split", "fold", "y", "s", "age", "sex"]].rename(columns={"y": "label", "s": "score"}).copy()
out.insert(0, "case_id", out.index)
out["fold"] = out.fold.where(out.split == "train").astype("Int64")
out["score_stack_raw"] = M.s_stack
out.to_csv(FA + "/baseline_scores.csv", index=False, float_format="%.6f")

# ---- HH-specific model extract (weights already trained on 5 mm; copied out for B / C)
stk = pickle.load(open(O + "/redo5mm/atelectasis/models/stack_radar5_owl3_5mm.pkl", "rb"))
fin = pickle.load(open(O + "/redo5mm/atelectasis/models/opt6_final_5mm.pkl", "rb"))
fi = FINDINGS.index(F)
assert F not in fin["choice"] and F not in fin["stackers_6"]
pickle.dump({"finding": F, "setting": stk["setting"], "bases": stk["bases"],
             "fold_models": {k: m for (k, f), m in stk["fold_models"].items() if f == fi}, "full_model": stk["full_models"][F],
             "platt": fin["platt"][F], "note": "input = logit of the 8 5 mm base scores (kind same: [N,8] HH column; kind all: [N,8*18] row-major base x finding)"},
            open(FA + "/models/hh_stack5mm.pkl", "wb"))
print("stack setting", stk["setting"], "platt", fin["platt"][F])

# ---- baseline metrics
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)


def mboot(D, s, W, n=200):
    """patient-bootstrap CI for matched AUC (n resamples; rows duplicated by weight)."""
    v = []
    for w in W[:n]:
        idx = np.repeat(np.arange(len(D)), w.astype(int))
        v.append(matched_auc(D.y.values[idx], D[s].values[idx], D.age.values[idx]))
    return np.nanpercentile(v, [2.5, 97.5])


rows = []
for nm, col in [("現行 5 mm（opt6 final 5 mm＝Platt(stack_radar5_owl3 5 mm)）", "s")] + [(f"組成 base：{k}", "b_" + k) for k in BASES]:
    r = {"模型": nm, "OOF": auroc(tr.y, tr[col]), "OOF 95% CI": "[{}, {}]".format(*[fmt(x) for x in boot_ci(tr.y.values, tr[col].values, Wtr)]),
         "OOF 年齡配對": matched_auc(tr.y, tr[col], tr.age), "dev": auroc(dv.y, dv[col]),
         "dev 95% CI": "[{}, {}]".format(*[fmt(x) for x in boot_ci(dv.y.values, dv[col].values, Wdv)]), "dev 年齡配對": matched_auc(dv.y, dv[col], dv.age)}
    if col == "s":
        r["OOF 年齡配對 95% CI"] = "[{}, {}]".format(*[fmt(x) for x in mboot(tr, col, Wtr)])
        r["dev 年齡配對 95% CI"] = "[{}, {}]".format(*[fmt(x) for x in mboot(dv, col, Wdv)])
        r["stack raw OOF"] = auroc(tr.y, tr.s_stack); r["stack raw dev"] = auroc(dv.y, dv.s_stack)
    rows.append(r)
B1 = pd.DataFrame(rows); B1.to_csv(FA + "/tables/b1_baseline_5mm.csv", index=False)
print(md_table(B1), flush=True)

rows = []
for k in sorted(tr.fold.unique()):
    D = tr[tr.fold == k]
    rows.append({"fold": int(k), "n": len(D), "陽性": int(D.y.sum()), "AUROC": auroc(D.y, D.s), "年齡配對": matched_auc(D.y, D.s, D.age)})
B2 = pd.DataFrame(rows); B2.to_csv(FA + "/tables/b2_baseline_by_fold.csv", index=False)
print(md_table(B2))
print("train n", len(tr), "pos", int(tr.y.sum()), "labelled", int(tr.y.notna().sum()), "| dev n", len(dv), "pos", int(dv.y.sum()))
print(pd.crosstab(tr.status, tr.y.fillna(-1)))
print(tr[tr.y == 1].sizeg.value_counts().to_dict(), tr[tr.y == 1].typeg.value_counts().to_dict())
print(tr.neg_type.value_counts().to_dict())
print("DONE")
