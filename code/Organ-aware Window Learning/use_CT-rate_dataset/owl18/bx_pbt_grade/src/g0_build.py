"""g0_build: base table for bx_pbt_grade (支氣管擴張 / 支氣管周圍增厚 分級標籤).
train + dev only (split.csv split in {train, dev}; all official train).  Reads:
  owl18/split.csv, labels_traindev.csv (U5_opt6/data5mm, v6 binary used by the current pipeline),
  owl18/labels_disease18_status.csv (v6 five-level status, train/dev rows only),
  disease18/full_v6/full_v6_merged.jsonl (lines filtered by train/dev text_id BEFORE json parsing),
  CT-RATE official TRAIN reports (train_reports.csv) and TRAIN metadata only.
The official validation reports / metadata (= test_locked) are never opened.  Writes work/base.pkl"""
import json, re
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
G = O + "/bx_pbt_grade"
DS = "/media/daikso/CTDATA/CT-RATE/dataset"
F2 = ["bronchiectasis", "peribronchial_thickening"]

sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"} and sp.index.str.startswith("train_").all()
ids = sp.index
M = sp[["patient_id", "scan_id", "text_id", "split", "fold", "age", "sex"]].copy()

lt = pd.read_csv(O + "/all5mm/heads/U5_opt6/data5mm/labels_traindev.csv", index_col="volume")
assert lt.index.str.startswith("train_").all()
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume")
st = st[st.official_split == "train"].reindex(ids)
ld = pd.read_csv(O + "/labels_disease18.csv", index_col="volume")
ld = ld[ld.official_split == "train"].reindex(ids)
for f in F2:
    M["v6_" + f] = lt[f].reindex(ids)          # NaN = not in labels_traindev or masked
    M["v6st_" + f] = st[f]
    M["v6ld_" + f] = ld[f]
M["in_labels_traindev"] = ids.isin(lt.index)

need = set(M.text_id)
pat = re.compile(r'"text_id": "([0-9a-f]+)"')
v6 = {}
with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
    for line in fh:
        m = pat.search(line[:80])
        if not m or m.group(1) not in need:      # official-valid-only texts are skipped unparsed
            continue
        r = json.loads(line)
        assert r["text_id"] in need
        v6[r["text_id"]] = {f: r["answer"][f] for f in F2}
print("v6 json found", len(v6), "of", len(need))
for f, pre in (("bronchiectasis", "bx"), ("peribronchial_thickening", "pbt")):
    M[pre + "_v6status_json"] = M.text_id.map(lambda t: (v6.get(t, {}).get(f) or {}).get("status"))
    M[pre + "_v6quotes"] = M.text_id.map(lambda t: " || ".join((v6.get(t, {}).get(f) or {}).get("quotes") or []))
    M[pre + "_v6detail"] = M.text_id.map(lambda t: json.dumps((v6.get(t, {}).get(f) or {}).get("detail") or {}))

rep = pd.read_csv(DS + "/radiology_text_reports/train_reports.csv", usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
assert rep.volume.str.startswith("train_").all()
rep = rep[rep.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna("").astype(str)
M["impression"] = rep.Impressions_EN.fillna("").astype(str)
print("missing report", int((M.findings.str.len() + M.impression.str.len() == 0).sum()))
M.to_pickle(G + "/work/base.pkl")
print(M.split.value_counts().to_dict(), M.in_labels_traindev.sum())
for f in F2:
    print(f, pd.crosstab(M["v6st_" + f], M["v6_" + f].fillna(-1)).to_string())
    print(" v6 binary vs labels_disease18 agree:", int((M["v6_" + f].fillna(-1) == M["v6ld_" + f].fillna(-1)).sum()), "/", len(M))
