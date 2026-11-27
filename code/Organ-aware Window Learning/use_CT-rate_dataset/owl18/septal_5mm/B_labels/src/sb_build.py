"""小葉間隔增厚 (interlobular_septal_thickening) label audit — REPORT TEXT + LABELS ONLY.
No model score of any kind is loaded (CT-RATE 5 mm rule: thin-slice-derived scores are void).
Label-parsing regexes adapted from septal_thickening_analysis/src/st_build.py (11-18); all numbers recomputed here.
Inputs: split.csv (train/dev rows only), labels_disease18(.csv/_status.csv) reindexed to train/dev,
full_v6_merged.jsonl (text_id filtered BEFORE json parsing), official CT-RATE TRAIN reports + TRAIN predicted labels.
test_locked / official valid files are never opened.  Writes work/master.pkl"""
import json, re
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
OUT = O + "/septal_5mm/B_labels"
F = "interlobular_septal_thickening"
FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
            "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
            "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
OFF = ["Medical material", "Arterial wall calcification", "Cardiomegaly", "Pericardial effusion",
       "Coronary artery wall calcification", "Hiatal hernia", "Lymphadenopathy", "Emphysema", "Atelectasis", "Lung nodule",
       "Lung opacity", "Pulmonary fibrotic sequela", "Pleural effusion", "Mosaic attenuation pattern",
       "Peribronchial thickening", "Consolidation", "Bronchiectasis", "Interlobular septal thickening"]

if __name__ == "__main__":
    sp = pd.read_csv(O + "/split.csv")
    sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
    assert set(sp.official_split) == {"train"}
    ids = sp.index
    M = sp[["scan_id", "patient_id", "text_id", "split", "fold", "age", "sex"]].copy()
    lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
    st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
    for f in FINDINGS:
        M["y_" + f] = lab[f]; M["st_" + f] = st[f]
    M["y"] = M["y_" + F]; M["status"] = M["st_" + F]

    need = set(M.text_id)
    v6 = {}
    pat = re.compile(r'"text_id": "([0-9a-f]+)"')
    with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
        for line in fh:
            m = pat.search(line[:80])
            if not m or m.group(1) not in need:
                continue
            r = json.loads(line)
            v6[r["text_id"]] = {f: dict(st=r["answer"][f]["status"], q=r["answer"][f]["quotes"], why=r["answer"][f].get("why", ""),
                                        d=r["answer"][f].get("detail") or {}, flag=f in (r.get("review_flags") or []))
                                for f in (F, "lung_opacity", "consolidation", "pulmonary_fibrotic_sequela")}
    print("v6 found", len(v6), "of", len(need), flush=True)
    M["v6_missing"] = ~M.text_id.isin(v6)
    g = lambda t, k, dflt=None, f=F: v6.get(t, {}).get(f, {}).get(k, dflt)
    M["st_json"] = M.text_id.map(lambda t: g(t, "st"))
    M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", []) or []))
    M["why"] = M.text_id.map(lambda t: g(t, "why", ""))
    M["side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
    M["detail"] = M.text_id.map(lambda t: json.dumps(g(t, "d", {}) or {}, ensure_ascii=False))
    M["review_flag"] = M.text_id.map(lambda t: bool(g(t, "flag", False)))
    M["op_pattern"] = M.text_id.map(lambda t: (g(t, "d", {}, "lung_opacity") or {}).get("pattern", "not_stated"))
    M["op_quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", [], "lung_opacity") or []))
    print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()), flush=True)

    rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                      usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
    rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
    rep = rep[rep.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
    M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
    ofl = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/multi_abnormality_labels/train_predicted_labels.csv")
    ofl["volume"] = ofl.VolumeName.str.replace(".nii.gz", "", regex=False)
    ofl = ofl[ofl.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
    for f, o in zip(FINDINGS, OFF):
        M["off_" + f] = ofl[o]
    M["y_official"] = M["off_" + F]
    M.to_pickle(OUT + "/work/master.pkl")
    print(M.shape, M.split.value_counts().to_dict(), "reports missing:", int((M.findings == "").sum()),
          "official missing:", int(M.y_official.isna().sum()))
