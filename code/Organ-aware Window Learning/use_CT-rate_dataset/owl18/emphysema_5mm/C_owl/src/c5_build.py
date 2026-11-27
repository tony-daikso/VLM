"""Part C step 1: per-case master for emphysema 5 mm (train + dev only).
TEXT parts reuse emphysema_analysis/src/em_build.py logic verbatim (v6 quotes / detail.side / lobe parsing / grey-zone keyword scan
on the official TRAIN reports file).  NO thin-derived score is read: the image score is opt6 final 5 mm
(redo5mm/atelectasis/opt6_5mm/final, all 18 classes, Platt-calibrated on train OOF).  Severity = rule A (text only).
Also caches the 5 lobe units of the 5 mm OWL emb matrix (all5mm U4 out5mm/cache/emb_matrix.npz) as work/owl5_lobeE.npy.
test_locked / official valid never opened.  Writes work/master5.pkl, work/owl5_lobeE.npy (+ P / vol), tables/c0_inputs.csv"""
import json, os, re, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c5_common import *

t0 = time.time()
for d in ("work", "tables", "logs"):
    os.makedirs(f"{C5}/{d}", exist_ok=True)
sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"} and len(sp) == 23868
ids = sp.index
M = sp[["patient_id", "text_id", "split", "fold", "age", "sex"]].copy()
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
M["y"] = lab[F]; M["status"] = st[F]

# ---- v6 raw answers (train/dev text ids only) -- em_build.py
need = set(M.text_id); v6 = {}
pat = re.compile(r'"text_id": "([0-9a-f]+)"')
with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
    for line in fh:
        m = pat.search(line[:80])
        if not m or m.group(1) not in need:
            continue
        r = json.loads(line); a = r["answer"][F]
        v6[r["text_id"]] = dict(st=a["status"], q=a["quotes"], d=a["detail"])
g = lambda t, k, dflt=None: v6.get(t, {}).get(k, dflt)
print("v6 found", len(v6), "of", len(need), flush=True)
M["quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", [])))
M["side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))

# ---- reports (official TRAIN file only, train/dev rows)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].set_index("volume").reindex(ids)
txt = rep.Findings_EN.fillna("") + " " + rep.Impressions_EN.fillna("")

q = M.quotes.str.lower()
M["loc_upper"] = q.str.contains(r"upper|apex|apical|apic")
M["loc_lower"] = q.str.contains(r"lower|basal|base")
M["loc_middle"] = q.str.contains(r"middle|lingul")


def lobes_from_quote(t):
    s = set()
    if re.search(r"right upper|upper lobe of the right|right lung upper|right apex|right apical|apex of the right", t): s.add("RUL")
    if re.search(r"left upper|upper lobe of the left|left lung upper|left apex|left apical|apex of the left|lingul", t): s.add("LUL")
    if re.search(r"upper lobes|both upper|bilateral upper|upper zones|bilateral apical|both apices|apices|apical segments of both", t): s |= {"RUL", "LUL"}
    if re.search(r"right middle|middle lobe", t): s.add("RML")
    if re.search(r"right lower|lower lobe of the right|right lung lower|right basal", t): s.add("RLL")
    if re.search(r"left lower|lower lobe of the left|left lung lower|left basal", t): s.add("LLL")
    if re.search(r"lower lobes|both lower|bilateral lower|basal segments of both|lower zones|bases", t): s |= {"RLL", "LLL"}
    return ",".join(sorted(s))


M["lobes"] = q.map(lobes_from_quote).where(M.y == 1, "")
M["zone"] = np.where(M.loc_upper & ~M.loc_lower & ~M.loc_middle, "只寫上葉／肺尖",
                     np.where(M.loc_lower & ~M.loc_upper, "只寫下葉／基底",
                              np.where(M.loc_upper & M.loc_lower, "上下葉都寫", "未寫區域")))

# ---- grey-zone keyword scan (em_build.py KW / kw_sent, non-negated sentences) -> T3 grey negatives
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
KW = {"emph": (r"emphysem", r"subcutaneous|mediastin|soft tissue|chest wall|interstitial emphysem"),
      "bulla": (r"\bbull(a|ae|ous)\b|\bbleb|pneumatocel", None),
      "cyst": (r"(air|thin[- ]walled|parenchymal|lung|pulmonary|subpleural)\s+cysts?\b|cysts? (in|of|within) the (lung|parenchyma|\w+ lobe)|cystic (lesion|area|change)s? (in|of) the (lung|\w+ lobe)|lung cyst|cystic lung", None),
      "hyperinf": (r"hyperinfl|hyperaer|aeration increase|increased aeration|over-?inflat|hyperlucen|increased (radio)?lucen", None),
      "airtrap": (r"air[- ]trapping", None)}


def kw_hit(t, pat, excl):
    for s in re.split(r"(?<=[.;])\s+", str(t)):
        if re.search(pat, s, re.I) and not re.search(NEG, s, re.I) and not (excl and re.search(excl, s, re.I)):
            return True
    return False


for k, (p, ex) in KW.items():
    M["rep_" + k] = txt.map(lambda t, p=p, ex=ex: kw_hit(t, p, ex))
M["grey_neg"] = (M.y == 0) & M[["rep_" + k for k in KW]].any(axis=1)

# ---- severity rule A (text only)
S = pd.read_csv(SEV, index_col="volume").reindex(ids)
assert ((S.emph_binary.fillna(-1) == M.y.fillna(-1)).all()), "severity file binary != labels_disease18"
M["sev"] = S.severity
M["sexM"] = (M.sex == "M").astype(float); M.loc[M.sex.isna(), "sexM"] = np.nan

# ---- 5 mm opt6 final scores (all 18)
a = pd.read_csv(OPT6_5MM + "/scores_train_oof_prob.csv", index_col="volume")
b = pd.read_csv(OPT6_5MM + "/scores_dev_prob.csv", index_col="volume")
assert set(a.index) == set(M.index[M.split == "train"]) and set(b.index) == set(M.index[M.split == "dev"])
S5 = pd.concat([a[FINDINGS], b[FINDINGS]]).reindex(ids)
assert S5.notna().all().all()
for f in FINDINGS:
    M["s5_" + f] = S5[f]
M["s5"] = S5[F]
M.to_pickle(C5 + "/work/master5.pkl")

# ---- 5 mm OWL lobe units cache
if not os.path.exists(C5 + "/work/owl5_lobeE.npy"):
    z = np.load(OWL5_MATRIX)
    units = list(z["units"])
    assert units[:5] == ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
    vol = z["vol"]; P = z["P"]
    E = z["E"]
    print("matrix", E.shape, E.dtype, time.time() - t0, flush=True)
    np.save(C5 + "/work/owl5_lobeE.npy", np.ascontiguousarray(E[:, :5]))
    np.save(C5 + "/work/owl5_P.npy", P); np.save(C5 + "/work/owl5_vol.npy", vol)
    del E, z

tr = M[M.split == "train"]; dv = M[M.split == "dev"]
print(pd.crosstab(M.sev.fillna("NA"), M.split))
print(pd.crosstab(M.status, M.y.fillna(-1)))
print("grey_neg train", int(tr.grey_neg.sum()), {k: int((tr.y.eq(0) & tr["rep_" + k]).sum()) for k in KW})
print("zone", tr[tr.y == 1].zone.value_counts().to_dict()); print("side", tr[tr.y == 1].side.value_counts().to_dict())
print("named lobes", int((tr[tr.y == 1].lobes != "").sum()))
print("s5 OOF AUROC", auroc(tr.y, tr.s5), "dev", auroc(dv.y, dv.s5), time.time() - t0)
pd.DataFrame([
    {"輸入": "5 mm OWL emb matrix", "路徑": OWL5_MATRIX, "血統": "all5mm a5_gpu: vol5(5 mm boxcar) -> TS total fast on 5 mm -> frozen OWL TS297, 4 windows; U4 cache"},
    {"輸入": "opt6 final 5 mm", "路徑": OPT6_5MM, "血統": "atel5_pure.py: 8 all5mm 5 mm bases + 5 mm opt6 heads -> stack/final/Platt"},
    {"輸入": "severity rule A", "路徑": SEV, "血統": "report text only"},
    {"輸入": "lobe/side/zone", "路徑": "full_v6_merged.jsonl", "血統": "v6 LLM quotes (text)"},
    {"輸入": "grey-zone kw", "路徑": "train_reports.csv", "血統": "official TRAIN report text, train/dev rows"},
]).to_csv(C5 + "/tables/c0_inputs.csv", index=False)
