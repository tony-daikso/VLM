#!/usr/bin/env python3
"""馬賽克衰減 5 mm A 組: per-case master table (train + dev only).
Text/label part adapted from mosaic_attenuation_analysis/src/ma_build.py (report-text parsing only; that folder's image,
mask and score products are VOID and are not read — guarded).
Inputs
  split.csv, labels_disease18.csv / _status.csv (v6), disease18/full_v6/full_v6_merged.jsonl (filtered to train/dev text ids
  before parsing), official TRAIN reports + TRAIN metadata (CTDATA, read under hdd.lock).
  model scores: ONLY redo5mm/atelectasis/opt6_5mm/final (opt6 final 5 mm calibrated 18-class + stack_radar5_owl3 5 mm).
  lung volume / whole-lung density: emphysema_5mm/B_quant/work/feat_*.jsonl = all5mm vol5 (5 mm boxcar) + all5mm 5 mm TS mask
  (or its md5-identical Spark copy nod5/masks5); per-row lineage asserted here (z spacing 5.0, path roots).
Writes work/master.pkl, tables/lineage_rows.csv."""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/A_labels_age/src")
from ma5_common import *
guard()

sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"} and len(sp) == 23868
ids = sp.index
M = sp[["patient_id", "text_id", "split", "fold", "age", "sex"]].copy()
M["fold"] = M.fold.fillna(-1).astype(int)
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
M["y"] = lab[F]; M["status"] = st[F]
for f in FINDINGS:
    if f != F:
        M["y_" + f] = lab[f]; M["st_" + f] = st[f]

need = set(M.text_id)
REL = ["lung_opacity", "peribronchial_thickening", "bronchiectasis", "emphysema", "interlobular_septal_thickening"]
v6 = {}
pat = re.compile(r'"text_id": "([0-9a-f]+)"')
with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
    for line in fh:
        m = pat.search(line[:80])
        if not m or m.group(1) not in need:
            continue
        r = json.loads(line)
        a = r["answer"][F]
        v6[r["text_id"]] = dict(st=a["status"], q=a["quotes"], why=a.get("why", ""), d=a.get("detail") or {},
                                relq={k: " || ".join(r["answer"][k]["quotes"]) for k in REL})
print("v6 found", len(v6), "of", len(need))
g = lambda t, k, dflt=None: v6.get(t, {}).get(k, dflt)
M["st_json"] = M.text_id.map(lambda t: g(t, "st"))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & M.st_json.notna()).sum()))
M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", [])))
M["why"] = M.text_id.map(lambda t: g(t, "why", ""))
M["detail"] = M.text_id.map(lambda t: json.dumps(g(t, "d", {}), ensure_ascii=False))
M["side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
for k in REL:
    M["q_" + k] = M.text_id.map(lambda t: (g(t, "relq", {}) or {}).get(k, ""))

rep = pd.read_csv(io.BytesIO(read_locked("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv")),
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
md = pd.read_csv(io.BytesIO(read_locked("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv")),
                 usecols=["VolumeName", "Manufacturer", "ConvolutionKernel", "ZSpacing", "CTDIvol"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["manufacturer"] = md.Manufacturer.astype(str)
M["kernel"] = md.ConvolutionKernel.astype(str).str.replace(r"\[\s*'([^']+)'.*", r"\1", regex=True)
M["src_slice_mm"] = pd.to_numeric(md.ZSpacing, errors="coerce")   # metadata only (scanner protocol descriptor), no image

# ---- wording (positives) from the mosaic quotes
q = M.quotes.str.lower()
M["kw_mosaic"] = q.str.contains(r"mosaic")
M["kw_perfusion"] = q.str.contains(r"perfusion")
M["kw_airtrap"] = q.str.contains(r"air[- ]?trap|trapping|air retention")
M["kw_smallairway"] = q.str.contains(r"small airway|bronchiol")
M["grp"] = np.select([M.y != 1, M.kw_mosaic & M.kw_airtrap, M.kw_mosaic & M.kw_perfusion, M.kw_mosaic, M.kw_airtrap],
                     [None, "mosaic+air trapping", "mosaic+perfusion", "mosaic only", "air trapping only"], "other")
MILD = r"\b(minimal|mild|mildly|slight|slightly|small|few|tiny|focal|faint|minimally|subtle|partial|in places|areas? of|some|patchy|occasional)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|widespread|severe|marked|prominent|significant|advanced|evident|remarkable|throughout)\b"
mi, se = q.str.contains(MILD), q.str.contains(SEVERE)
M["sev"] = np.select([mi & ~se, se & ~mi, mi & se], ["輕度／局部字眼", "瀰漫／重度字眼", "兩者皆有"], "無程度字眼")
M["loc_both"] = q.str.contains(r"both lung|bilateral|both hemithora|lung parenchyma|\blungs\b") | (M.side == "bilateral")
M["loc_lobar"] = q.str.contains(r"upper|lower|middle|lingul|apex|apical|basal|base|lobe|segment")
# boilerplate: normalised quote (lower, punctuation / spaces collapsed); template = normalised quote shared by >= 20 train positives
nq = q.str.replace(r"[^a-z ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
M["nquote"] = nq
cnt = nq[(M.y == 1) & (M.split == "train")].value_counts()
TPL = set(cnt[cnt >= 20].index)
M["template"] = nq.isin(TPL) & (M.y == 1)

# ---- negatives
spec = q.str.contains(r"mosaic|perfusion|air[- ]?trap|trapping")
M["neg_type"] = np.select([(M.status == "absent") & spec, (M.status == "absent") & ~spec, M.status == "unmentioned",
                           M.status == "uncertain"], ["明確否認", "整體正常句", "未提及", "不確定"], "")
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
KWF = r"mosaic|air[- ]?trap|trapping|perfusion difference|heterogene|inhomogene|non-?homogene|density difference|" \
      r"attenuation difference|hypoattenuat|hyperlucen|small airway|bronchiolit"


def kw_sent(t):
    return " || ".join(s.strip() for s in re.split(r"(?<=[.;])\s+", str(t))
                       if re.search(KWF, s, re.I) and not re.search(NEG, s, re.I))


txt = M.findings + " " + M.impression
M["rep_kw"] = txt.map(kw_sent)
M["rep_kw_strong"] = M.rep_kw.str.contains(r"(?i)mosaic|air[- ]?trap|trapping")
M["rep_covid"] = txt.str.lower().str.contains(r"covid|corona|viral pneumon|pandemic")
M["rep_ggo"] = txt.str.lower().str.contains(r"ground[- ]?glass")

# ---- 5 mm scores (ONLY source: redo5mm opt6_5mm/final)
def two(a, b, cols):
    x = pd.read_csv(f"{R5F}/{a}", index_col="volume"); z = pd.read_csv(f"{R5F}/{b}", index_col="volume")
    assert len(x) == 21484 and len(z) == 2384
    return pd.concat([x[cols], z[cols]]).reindex(ids)
S = two("scores_train_oof_prob.csv", "scores_dev_prob.csv", FINDINGS)
K = two("stack_radar5_owl3_oof_scores.csv", "stack_radar5_owl3_dev_scores.csv", [F])
assert S.notna().all().all()
M["s5"] = S[F]; M["s5_stack"] = K[F]
for f in FINDINGS:
    if f != F:
        M["s5_" + f] = S[f]

# ---- 5 mm lung volume + whole-lung density (per-row lineage asserted)
IMG_OK = ("/media/daikso/Tony/CT-rate/owl18/all5mm/vol5/", "/home/daikso_spark/Desktop/Tony/all5mm/vol5/",
          "/home/daikso_spark/Desktop/Tony/all5mm/vol5_redo/", "/home/daikso_spark/Desktop/Tony/all5mm/vol5_rerun/")
MSK_OK = ("/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks/", "/home/daikso_spark/Desktop/Tony/nod5/masks5/")
KEEP = ["lung_raw_ml", "lung_ml", "whole_mean", "whole_p15", "whole_p50", "whole_p05", "whole_p25", "whole_laa950", "whole_laa910",
        "upper_mean", "lower_mean", "trach_med"]
rows, lin = [], []
for fn in ("feat_ct.jsonl", "feat_spark.jsonl", "feat_spark_remote.jsonl"):
    for l in open(f"{EQ5}/{fn}"):
        r = json.loads(l); L = r["lineage"]
        ok = (any(L["img"].startswith(p) for p in IMG_OK) and any(L["mask"].startswith(p) for p in MSK_OK)
              and abs(L["img_zooms"][2] - 5.0) < 1e-6 and abs(L["mask_zooms"][2] - 5.0) < 1e-6
              and np.allclose(L["img_zooms"], L["mask_zooms"]) and L.get("sim_T_mm") in (5.0, None)
              and abs(r["sz"] - 5.0) < 1e-6 and r["volume"] in L["img"] and r["volume"] in L["mask"])
        assert ok, (fn, r["volume"], L)
        rows.append({"volume": r["volume"], **{k: r.get(k, np.nan) for k in KEEP}})
        lin.append({"volume": r["volume"], "file": fn, "img": L["img"], "mask": L["mask"], "img_z": L["img_zooms"][2],
                    "mask_z": L["mask_zooms"][2], "sim_T_mm": L.get("sim_T_mm")})
Q = pd.DataFrame(rows).drop_duplicates("volume").set_index("volume").reindex(ids)
assert Q.lung_raw_ml.notna().all()
for k in KEEP:
    M[k] = Q[k]
M["mask_qc_bad"] = (M.whole_p50 > -500) | (M.lung_raw_ml < 1000) | (M.lung_raw_ml > 9500)   # = emphysema_5mm final mask_qc rule
pd.DataFrame(lin).to_csv(A + "/tables/lineage_rows.csv.gz", index=False)
M.to_pickle(A + "/work/master.pkl")

tr = M[M.split == "train"]
print(M.shape, "train pos", int(tr.y.sum()), "OOF", round(auroc(tr.y, tr.s5), 4), "stack", round(auroc(tr.y, tr.s5_stack), 4))
dv = M[M.split == "dev"]; print("dev", round(auroc(dv.y, dv.s5), 4))
print(tr[tr.y == 1].grp.value_counts()); print(tr[tr.y == 1].sev.value_counts()); print(tr.neg_type.value_counts())
print("templates", len(TPL)); print(cnt.head(25))
print("template share of train pos", tr[tr.y == 1].template.mean())
print("mask_qc_bad", M.mask_qc_bad.sum())
print(tr.groupby("y")[["age", "lung_raw_ml", "whole_mean", "whole_p15", "whole_laa950"]].median())
for s_ in tr[tr.status == "uncertain"].quotes.head(15):
    print(" ?", s_[:200])
