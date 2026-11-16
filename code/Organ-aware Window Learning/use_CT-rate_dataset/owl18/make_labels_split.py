#!/usr/bin/env python3
"""Step 0 of the CT-RATE 18-class classifier (OWL main line): label files and the split file.

Unit = scan (the `_1` reconstruction, 25,692 rows = rows of ctrate_region.csv / ctrate_radar.h5).
patient_id = scan id without the study letter (train_123_a -> train_123).

Outputs (in --out, default /media/daikso/Tony/CT-rate/owl18):
  labels_disease18.csv         ids + 18 v6 binary columns (1 / 0 / empty = uncertain, masked) + 18 official columns (off_*)
  labels_disease18_status.csv  ids + 18 v6 five-level status columns
  split.csv                    ids + base_split, split, fold, exclude_reason, age, sex
  split_report.md              counts, leakage checks, per-finding positive / mask rates (Chinese names)

Split design (chest design doc, section 3.1):
  official valid                       -> test_locked (never used for model selection; labels not read by the probes)
  official train, ~10% of the patients -> dev   (role of Merlin's val)
  official train, the other patients   -> train, 5 folds by patient (fold 0-4)
  SEED = 42 for both the dev draw and the fold assignment (numpy default_rng on the sorted patient list).
base_split / fold are assigned per patient BEFORE exclusion, so an excluded scan keeps its patient's group;
split = 'exclude' overrides base_split for scans that must not be used:
  head_only          region combo == 頭部 (264 scans)
  non_chest_series   region 胸部 == False and not head (coronal reformats, shoulder, pelvis, extremity series)
  ct_missing         the CT file is not on disk
  no_label           no v6 label row for the scan's text_id
"""
import argparse
import os

import numpy as np
import pandas as pd

SEED = 42
DEV_FRAC = 0.10
N_FOLD = 5

ZH = {
    "medical_material": "醫療器材",
    "arterial_wall_calcification": "動脈壁鈣化",
    "cardiomegaly": "心臟肥大",
    "pericardial_effusion": "心包膜積液",
    "coronary_artery_wall_calcification": "冠狀動脈鈣化",
    "hiatal_hernia": "食道裂孔疝氣",
    "lymphadenopathy": "淋巴結腫大",
    "emphysema": "肺氣腫",
    "atelectasis": "肺塌陷",
    "lung_nodule": "肺結節",
    "lung_opacity": "肺浸潤",
    "pulmonary_fibrotic_sequela": "纖維化後遺症",
    "pleural_effusion": "肋膜積液",
    "mosaic_attenuation_pattern": "馬賽克衰減",
    "peribronchial_thickening": "支氣管周圍增厚",
    "consolidation": "實質化",
    "bronchiectasis": "支氣管擴張",
    "interlobular_septal_thickening": "小葉間隔增厚",
}
FINDINGS = list(ZH)
OFFICIAL_COL = {f: f.replace("_", " ").capitalize() for f in FINDINGS}  # e.g. 'Arterial wall calcification'


def stem(s):
    return s.str.replace(".nii.gz", "", regex=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="/media/daikso/Tony/CT-rate/disease18/text_id_map.csv")
    ap.add_argument("--region", default="/media/daikso/Tony/CT-rate/ctrate_region.csv")
    ap.add_argument("--v6-dir", default="/media/daikso/Tony/CT-rate/disease18/full_v6")
    ap.add_argument("--official-dir", default="/media/daikso/CTDATA/CT-RATE/dataset")
    ap.add_argument("--ct-root", default="/media/daikso/CTDATA/CT-RATE/dataset")
    ap.add_argument("--out", default="/media/daikso/Tony/CT-rate/owl18")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = []
    P = lambda *x: (print(*x), rep.append(" ".join(str(i) for i in x)))

    # ---- scans
    reg = pd.read_csv(a.region)
    df = pd.DataFrame({"volume": stem(reg["VolumeName"])})
    df["scan_id"] = df["volume"].str.rsplit("_", n=1).str[0]
    df["patient_id"] = df["scan_id"].str.rsplit("_", n=1).str[0]
    df["official_split"] = reg["split"].values
    assert df["volume"].is_unique and (df["official_split"] == df["volume"].str.split("_").str[0]).all()
    m = pd.read_csv(a.map)
    m["volume"] = stem(m["VolumeName"])
    df["text_id"] = df["volume"].map(m.set_index("volume")["text_id"])
    assert df["text_id"].notna().all()
    # one text per scan across all reconstructions
    assert (m.groupby("scan_id")["text_id"].nunique() == 1).all()

    # ---- labels
    b = pd.read_csv(os.path.join(a.v6_dir, "full_v6_labels_binary.csv")).set_index("text_id")
    s = pd.read_csv(os.path.join(a.v6_dir, "full_v6_labels.csv")).set_index("text_id")
    off = pd.concat([pd.read_csv(os.path.join(a.official_dir, "multi_abnormality_labels", f))
                     for f in ("train_predicted_labels.csv", "valid_predicted_labels.csv")])
    off["volume"] = stem(off["VolumeName"].str.strip())
    off = off.set_index("volume")
    ids = df[["volume", "scan_id", "patient_id", "text_id", "official_split"]]
    lab = ids.copy()
    for f in FINDINGS:
        lab[f] = b[f].reindex(df["text_id"]).values
    for f in FINDINGS:
        lab["off_" + f] = off[OFFICIAL_COL[f]].reindex(df["volume"]).values
    sta = ids.copy()
    for f in FINDINGS:
        sta[f] = s[f].reindex(df["text_id"]).values
    has_v6 = df["text_id"].isin(b.index).values
    lab[FINDINGS + ["off_" + f for f in FINDINGS]] = lab[FINDINGS + ["off_" + f for f in FINDINGS]].astype("Int64")
    lab.to_csv(os.path.join(a.out, "labels_disease18.csv"), index=False)
    sta.to_csv(os.path.join(a.out, "labels_disease18_status.csv"), index=False)

    # ---- metadata (age / sex), per volume
    md = pd.concat([pd.read_csv(os.path.join(a.official_dir, "metadata", f), low_memory=False)
                    for f in ("train_metadata.csv", "validation_metadata.csv")])
    md["volume"] = stem(md["VolumeName"].str.strip())
    md = md.drop_duplicates("volume").set_index("volume")
    age = pd.to_numeric(md["PatientAge"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    df["age"] = age.reindex(df["volume"]).values
    df["sex"] = md["PatientSex"].reindex(df["volume"]).values

    # ---- split by patient
    rng = np.random.default_rng(SEED)
    pats = np.array(sorted(df.loc[df["official_split"] == "train", "patient_id"].unique()))
    perm = rng.permutation(len(pats))
    n_dev = int(round(DEV_FRAC * len(pats)))
    dev_p = set(pats[perm[:n_dev]])
    tr_p = pats[perm[n_dev:]]
    fold_of = {p: i % N_FOLD for i, p in enumerate(tr_p)}   # tr_p is already in random order
    df["base_split"] = np.where(df["official_split"] == "valid", "test_locked",
                                np.where(df["patient_id"].isin(dev_p), "dev", "train"))
    df["fold"] = df["patient_id"].map(fold_of).fillna(-1).astype(int)

    # ---- exclusions
    sub = {"train": "train_fixed", "valid": "valid_fixed"}
    ct_ok = np.array([os.path.exists(os.path.join(a.ct_root, sub[sp], p, sc, v + ".nii.gz"))
                      for sp, p, sc, v in zip(df["official_split"], df["patient_id"], df["scan_id"], df["volume"])])
    reason = np.full(len(df), "", dtype=object)
    reason[~has_v6] = "no_label"
    reason[~ct_ok] = "ct_missing"
    nonchest = (~reg["胸部"].values) & (~reg["頭部"].values)
    reason[nonchest] = "non_chest_series"
    reason[(reg["combo"] == "頭部").values] = "head_only"
    df["exclude_reason"] = reason
    df["split"] = np.where(reason != "", "exclude", df["base_split"])
    df.loc[df["split"] != "train", "fold"] = -1
    df["region_combo"] = reg["combo"].values
    cols = ["volume", "scan_id", "patient_id", "text_id", "official_split", "base_split", "split", "fold",
            "exclude_reason", "region_combo", "age", "sex"]
    with open(os.path.join(a.out, "split.csv"), "w", encoding="utf-8") as f:
        df[cols].to_csv(f, index=False)

    # ---- report
    P(f"# CT-RATE owl18 split report\n\nseed={SEED}, dev_frac={DEV_FRAC} of official-train patients, {N_FOLD} folds by patient "
      f"(numpy default_rng({SEED}).permutation of the sorted patient ids; first {n_dev} -> dev, rest -> fold = rank % {N_FOLD}).\n")
    P("## scans / patients / texts per split\n\n| split | scans | patients | text_ids |\n|---|---|---|---|")
    for sp in ["train", "dev", "test_locked", "exclude"]:
        d = df[df["split"] == sp]
        P(f"| {sp} | {len(d)} | {d['patient_id'].nunique()} | {d['text_id'].nunique()} |")
    P(f"| all | {len(df)} | {df['patient_id'].nunique()} | {df['text_id'].nunique()} |")
    P("\ntrain folds (scans / patients): " + ", ".join(
        f"fold{k}: {(df['fold'] == k).sum()} / {df.loc[df['fold'] == k, 'patient_id'].nunique()}" for k in range(N_FOLD)))
    P("\n## exclusions\n\n| reason | scans | base_split train | dev | test_locked |\n|---|---|---|---|---|")
    for r, d in df[df["split"] == "exclude"].groupby("exclude_reason"):
        c = d["base_split"].value_counts()
        P(f"| {r} | {len(d)} | {c.get('train', 0)} | {c.get('dev', 0)} | {c.get('test_locked', 0)} |")
    P("ct_missing scans: " + ", ".join(df.loc[df["exclude_reason"] == "ct_missing", "volume"]))

    P("\n## leakage checks\n")
    g = df.groupby("patient_id")["base_split"].nunique()
    P(f"- patients in more than one of train/dev/test_locked (base_split): {(g > 1).sum()}")
    gf = df[df["split"] == "train"].groupby("patient_id")["fold"].nunique()
    P(f"- train patients in more than one fold: {(gf > 1).sum()}")
    used = df[df["split"] != "exclude"]
    gt = used.groupby("text_id")["split"].agg(lambda x: tuple(sorted(set(x))))
    P("- text_ids shared between splits (identical report text on different scans; used scans only): "
      + ", ".join(f"{'+'.join(k)}: {v}" for k, v in gt[gt.map(len) > 1].value_counts().items()))
    go = df.groupby("text_id")["official_split"].nunique()
    both = go[go > 1].index
    d = df[df["text_id"].isin(both)]
    P(f"- text_ids present in official train AND valid: {len(both)}; scans carrying them: {len(d)} "
      f"({d['split'].value_counts().to_dict()}); patients: {d['patient_id'].nunique()}")
    # are the train-side and valid-side scans of a shared text plausibly the same person / study?
    mdv = md.reindex(d["volume"])
    d = d.assign(study_date=mdv["StudyDate"].values, manuf=mdv["ManufacturerModelName"].values,
                 nslice=mdv["NumberofSlices"].values)
    same = {"age": 0, "sex": 0, "study_date": 0, "age+sex+study_date": 0, "age+sex+date+model+nslice": 0}
    n_norm = 0
    for t, dd in d.groupby("text_id"):
        tr, va = dd[dd["official_split"] == "train"], dd[dd["official_split"] == "valid"]
        ok = lambda cs: any((tr[cs].astype(str).values == r).all(1).any() for r in va[cs].astype(str).values)
        same["age"] += ok(["age"]); same["sex"] += ok(["sex"]); same["study_date"] += ok(["study_date"])
        same["age+sex+study_date"] += ok(["age", "sex", "study_date"])
        same["age+sex+date+model+nslice"] += ok(["age", "sex", "study_date", "manuf", "nslice"])
        n_norm += int(lab.loc[dd.index, FINDINGS].fillna(0).values.sum() == 0)
    P(f"  - of these {len(both)} texts, a train-side and a valid-side scan agree on: "
      + ", ".join(f"{k}: {v}" for k, v in same.items()) + f"; texts with all 18 v6 labels negative: {n_norm}")
    P("  - CT-RATE has no patient key shared between official train and valid (ids are train_N / valid_N), so a "
      "same-patient overlap can only be screened through metadata (line above), not proven.")
    gp = df.groupby("text_id")["patient_id"].nunique()
    P(f"- text_ids used by more than one patient (template reports): {(gp > 1).sum()} texts, "
      f"max {gp.max()} patients for one text")

    P("\n## v6 labels: positive rate (masked excluded) and mask rate per split, used scans only\n")
    P("| 疾病 | train 陽性數 | train 陽性率 | train 遮罩率 | dev 陽性數 | dev 陽性率 | dev 遮罩率 | test_locked 陽性數 | test_locked 陽性率 | test_locked 遮罩率 |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for f in FINDINGS:
        row = [ZH[f]]
        for sp in ["train", "dev", "test_locked"]:
            y = lab.loc[df["split"] == sp, f]
            row += [int(y.sum()), f"{y.mean():.3f}", f"{y.isna().mean():.4f}"]
        P("| " + " | ".join(map(str, row)) + " |")
    P("\n## official labels: positive rate per split, used scans only; agreement with v6 where v6 is not masked\n")
    P("| 疾病 | train | dev | test_locked | 與 v6 一致率（全部未遮罩） |\n|---|---|---|---|---|")
    for f in FINDINGS:
        row = [ZH[f]] + [f"{lab.loc[df['split'] == sp, 'off_' + f].mean():.3f}" for sp in ["train", "dev", "test_locked"]]
        u = (df["split"] != "exclude") & lab[f].notna() & lab["off_" + f].notna()
        row.append(f"{(lab.loc[u, f] == lab.loc[u, 'off_' + f]).mean():.3f}")
        P("| " + " | ".join(row) + " |")
    P(f"\nage missing: {df['age'].isna().sum()} scans; sex missing: {df['sex'].isna().sum()} scans; "
      f"official label missing: {lab['off_' + FINDINGS[0]].isna().sum()} scans")
    open(os.path.join(a.out, "split_report.md"), "w", encoding="utf-8").write("\n".join(rep) + "\n")


if __name__ == "__main__":
    main()
