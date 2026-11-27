#!/usr/bin/env python3
"""B_quant meta table (CT-rate, CPU, seconds).  Text / metadata / 5 mm score only — no image, no thin-slice product.
  labels   : owl18/emphysema_severity/emphysema_severity_labels.csv (report-text rule A: 陰性 / 輕微 / 未寫程度 / 嚴重), split, fold,
             patient, age, sex.
  neg_type : emphysema_analysis/work/master.pkl column neg_type ONLY (report-text: absent + emphysem/bull/bleb word = 明確否認,
             absent otherwise = 整體正常句; em_build.py L139).  No score column of master.pkl is read.
  metadata : official CT-RATE train_metadata.csv (train/dev rows only; dev is a split of official train) -> Manufacturer, kernel,
             source ZSpacing, XYSpacing, CTDIvol, model.  Read under owl18/hdd.lock (CTDATA HDD).
  s5       : redo5mm/atelectasis/opt6_5mm/final/scores_{train_oof,dev}_prob.csv column emphysema = opt6 final 18-class 5 mm
             calibrated score (atel5_pure.py; inputs all5mm 5 mm bases + 5 mm opt6 heads; lineage verified there, tables/lineage.csv).
Writes B_quant/work/meta.csv.  test_locked / official valid never opened (asserted)."""
import fcntl, io, re
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
B = O + "/emphysema_5mm/B_quant"
L = pd.read_csv(O + "/emphysema_severity/emphysema_severity_labels.csv").set_index("volume")
assert set(L.split) == {"train", "dev"} and len(L) == 23868
nt = pd.read_pickle(O + "/emphysema_analysis/work/master.pkl")[["neg_type", "status"]]
assert (nt.status.reindex(L.index) == L.status).all()
with open(O + "/hdd.lock", "a") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    try:
        raw = open("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv", "rb").read()
    finally:
        fcntl.flock(lk, fcntl.LOCK_UN)
md = pd.read_csv(io.BytesIO(raw), usecols=["VolumeName", "Manufacturer", "ManufacturerModelName", "ConvolutionKernel", "ZSpacing",
                                            "XYSpacing", "CTDIvol"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md.drop_duplicates("volume").set_index("volume").reindex(L.index)
assert md.Manufacturer.notna().mean() > 0.99
kern = md.ConvolutionKernel.astype(str).str.extract(r"^\['?([A-Za-z0-9]+)")[0].fillna(md.ConvolutionKernel.astype(str))
SHARP = re.compile(r"^(L|LungB|YA|YB|YC|YD|D|E|EA|Bl5\d\w*|Br5\d\w*|Br6\d\w*|B70\w*|B60\w*)$")   # = em_build.py
M = pd.DataFrame(index=L.index)
for c in ["patient_id", "split", "fold", "status", "emph_binary", "severity", "age", "sex"]:
    M[c] = L[c]
M["neg_type"] = nt.neg_type.reindex(L.index)
M["manu"] = md.Manufacturer.replace({"SIEMENS": "Siemens Healthineers"}).fillna("NA")
M["model"] = md.ManufacturerModelName.fillna("NA")
M["kernel"] = kern.fillna("NA")
vc = M.kernel.value_counts()
M["kgroup"] = M.kernel.where(M.kernel.map(vc) >= 100, "其他")
M["kern_sharp"] = M.kernel.map(lambda k: bool(SHARP.match(str(k))))
M["src_zsp"] = pd.to_numeric(md.ZSpacing, errors="coerce")
M["xysp"] = pd.to_numeric(md.XYSpacing.astype(str).str.extract(r"([0-9.]+)")[0], errors="coerce")
M["ctdi"] = pd.to_numeric(md.CTDIvol, errors="coerce")
F = O + "/redo5mm/atelectasis/opt6_5mm/final"
so = pd.read_csv(F + "/scores_train_oof_prob.csv", index_col=0)["emphysema"]
sd = pd.read_csv(F + "/scores_dev_prob.csv", index_col=0)["emphysema"]
assert set(so.index) == set(M.index[M.split == "train"]) and set(sd.index) == set(M.index[M.split == "dev"])
M["s5"] = pd.concat([so, sd]).reindex(M.index)
assert M.s5.notna().all()
M.to_csv(B + "/work/meta.csv")
print(M.kgroup.value_counts(), M.neg_type.value_counts(), M.manu.value_counts(), M.src_zsp.describe(), sep="\n")
