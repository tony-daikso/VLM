#!/usr/bin/env python3
"""opt6 auxiliary table (runs on the CT-rate host): per train/dev volume -> 5-level status of the 18 findings,
detail-derived flags for the label/weight rules, and scanner kernel group. Only train/dev rows are read
(split.csv filters BEFORE the status / detail / metadata rows are parsed); test_locked rows are skipped unread."""
import ast, json, re, sys
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
spl = pd.read_csv(f"{O}/split.csv")
td = spl[spl["split"].isin(["train", "dev"])].reset_index(drop=True)
keepv, keept = set(td["volume"]), set(td["text_id"])
vcol = pd.read_csv(f"{O}/labels_disease18_status.csv", usecols=["volume"])["volume"]
st = pd.read_csv(f"{O}/labels_disease18_status.csv", skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keepv])
assert set(st["volume"]) == keepv
st = st.set_index("volume").loc[td["volume"]]
F = [c for c in st.columns if c not in ("scan_id", "patient_id", "text_id", "official_split")]
out = pd.DataFrame({"volume": td["volume"].values, "text_id": td["text_id"].values, "split": td["split"].values})
for f in F:
    out["st_" + f] = st[f].values

det = {}
MM = re.compile(r"milli?met(?:ric|er[- ]sized|ric[- ]sized)|millimetric|mm[- ]sized|punctate|tiny", re.I)
for line in open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl"):
    d = json.loads(line)
    if d["split"] != "train" or d["text_id"] not in keept:        # official train only (train/dev rows)
        continue
    a = d["answer"]
    ln, pe, at, fs = a["lung_nodule"], a["pleural_effusion"], a["atelectasis"], a["pulmonary_fibrotic_sequela"]
    q = " ".join(ln.get("quotes") or [])
    det[d["text_id"]] = dict(
        nod_mm=ln["detail"].get("largest_mm"), nod_att=ln["detail"].get("attenuation"),
        nod_millimetric=int(bool(MM.search(q))),
        nod_mass_only=int(ln["status"] == "absent" and bool(re.search(r"\bmass", q, re.I)) and not re.search(r"nodul", q, re.I)),
        pe_amount=pe["detail"].get("amount"), pe_status=pe["status"],
        at_type=at["detail"].get("type"), at_side=at["detail"].get("side"),
        fs_side=fs["detail"].get("side"), fs_type=fs["detail"].get("type"))
dd = pd.DataFrame.from_dict(det, orient="index")
out = out.join(dd, on="text_id")

m = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                usecols=["VolumeName", "Manufacturer", "ManufacturerModelName", "ConvolutionKernel"])
m["volume"] = m["VolumeName"].str.replace(".nii.gz", "", regex=False)
m = m[m["volume"].isin(keepv)].drop_duplicates("volume").set_index("volume")


def kern(x):
    try:
        v = ast.literal_eval(x)
        return str(v[0]) if isinstance(v, list) else str(v)
    except Exception:
        return str(x)


man = m["Manufacturer"].replace({"SIEMENS": "Siemens", "Siemens Healthineers": "Siemens"})
k = man + ":" + m["ConvolutionKernel"].map(kern)
out["manufacturer"] = man.reindex(out["volume"]).values
out["kernel"] = k.reindex(out["volume"]).values
tr = out["split"] == "train"
cnt = out.loc[tr, "kernel"].value_counts()
big = set(cnt[cnt >= 300].index)
out["kgroup"] = [kk if kk in big else (f"{mm}:other" if isinstance(mm, str) else "unknown") for kk, mm in zip(out["kernel"], out["manufacturer"])]
out.to_csv(f"{O}/opt6_aux_traindev.csv", index=False)
print(len(out), "rows; detail matched", out["pe_status"].notna().sum(), "; kgroups (train):")
print(out.loc[tr, "kgroup"].value_counts().to_string())
print("nodule present mm<=4", ((out.st_lung_nodule == "present") & (out.nod_mm <= 4)).sum(),
      "millimetric", ((out.st_lung_nodule == "present") & (out.nod_millimetric == 1)).sum(),
      "mass-only absent", out.nod_mass_only.sum())
print("atel unmentioned & PE moderate/large", ((out.st_atelectasis == "unmentioned") & out.pe_amount.isin(["moderate", "large"])).sum())
