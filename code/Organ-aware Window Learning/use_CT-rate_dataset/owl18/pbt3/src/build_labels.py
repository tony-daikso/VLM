"""Build pbt3 3-class labels (支氣管周圍增厚 確定/可能/陰性) for train+dev from the report.
Inputs: peribronchial_thickening_analysis/work/master.pkl (train/dev only; built by pt_build.py from split.csv,
labels_disease18*, full_v6 answers, official TRAIN reports), neg_wording/work/airway_sentences_classified.csv.
test_locked is never read.  Writes labels/pbt3_labels.csv, labels/DONE.json, tables/*.csv."""
import json, re, sys, time
import numpy as np, pandas as pd

P = "/media/daikso/Tony/CT-rate/owl18/pbt3"
FA = "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis"
sys.path.insert(0, P + "/labels")
import rules as R

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
NOTE = sys.argv[2] if len(sys.argv) > 2 else ""
t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
assert set(M.split) == {"train", "dev"}
TXT = (M.findings + " " + M.impression)
q = M.quotes.fillna("").str.lower()

# ---------------- positives ----------------
pos = M.status == "present"
assert (pos == (M.y == 1)).all()
thick = q.str.contains(R.THICKQ, regex=True)
dil = q.str.contains(R.DILQ, regex=True); loc = q.str.contains(R.LOCQ, regex=True)
mild_w = q.str.contains(R.MILD, regex=True); sev_w = q.str.contains(R.SEVERE, regex=True)
sev = np.where(mild_w & ~sev_w, "mild_only", np.where(sev_w & ~mild_w, "severe_only", np.where(mild_w & sev_w, "both", "none")))
nlobes = M.lobes.fillna("").map(lambda s: 0 if s == "" else len(s.split(",")))
diffuse = q.str.contains(R.DIFFUSE, regex=True); cuff = q.str.contains(R.CUFF, regex=True)
thickq = pos & thick
clear = thickq & (sev != "mild_only") & (diffuse | (nlobes >= 2) | (sev == "severe_only") | cuff)
qtype = np.where(~pos, "", np.where(thick, "thick", np.where(dil, "pos_caliber", np.where(loc, "pos_loc_only", "pos_other"))))

# ---------------- negatives: type ----------------
spec = q.str.contains(R.SPEC, regex=True)
neg_type = np.select([pos, M.status == "uncertain", (M.status == "absent") & spec, (M.status == "absent") & ~spec,
                      M.status == "unmentioned"], ["present", "uncertain", "absent_明確否認", "absent_整體正常句", "unmentioned"], "")
assert (neg_type != "").all()
retype = (neg_type == "absent_明確否認") & q.str.contains(R.TRACHEA_ONLY, regex=True) & ~q.str.contains(R.TRACHEA_EXCL, regex=True)
print("re-typed trachea-only denials:", int(retype.sum()), list(M.index[retype]), flush=True)
neg_type = np.where(retype, "unmentioned", neg_type)
unm = pd.Series(neg_type == "unmentioned", index=M.index)

# ---------------- reasons (computed for every case; used for unmentioned) ----------------
def col(pat, post=None):
    return TXT.map(lambda t: " || ".join(R.hit_sents(t, pat, post)))


ev = pd.DataFrame(index=M.index)
ev["tib_centrilobular"] = col(R.TIB, R.tib_post)
ev["bronchitis"] = col(R.BRONCHITIS)
ev["sad"] = col(R.SAD, lambda s: not re.search(r"\b(open|patent|clear)\b", s, re.I))
ev["peri_infilt"] = col(R.PERI_INFILT)
ev["mucus"] = col(R.MUCUS, R.mucus_post)
aw = pd.read_csv(FA + "/neg_wording/work/airway_sentences_classified.csv")
aw = aw[aw.cls.str.startswith(R.IMPLICIT_CLS_PREFIX) & ~aw.sentence.str.contains(R.IMPLICIT_EXCL, case=False, regex=True)]
ev["implicit_wording"] = aw.groupby("volume").sentence.agg(lambda s: " || ".join(s)).reindex(M.index).fillna("")
# the 6 re-typed cases were 'absent' in neg_wording too, so their sentences are there as well (classified for absent+unmentioned)

F = pd.DataFrame(index=M.index)
F["bronchiectasis"] = M.y_bronchiectasis == 1
F["tib_centrilobular"] = ev.tib_centrilobular.str.len() > 0
F["bronchitis"] = ev.bronchitis.str.len() > 0
F["mosaic_or_sad"] = (M.y_mosaic_attenuation_pattern == 1) | (ev.sad.str.len() > 0)
F["peri_infilt"] = ev.peri_infilt.str.len() > 0
F["mucus"] = ev.mucus.str.len() > 0
F["implicit_wording"] = ev.implicit_wording.str.len() > 0
F["edema_pattern"] = (M.y_interlobular_septal_thickening == 1) & ((M.y_cardiomegaly == 1) | (M.y_pleural_effusion == 1))
assert list(F.columns) == R.REASONS_L1
emph = M.y_emphysema == 1

l1_unm = unm & F.any(axis=1)
y3_L1 = np.where(thickq, 2, np.where(pos | (M.status == "uncertain") | l1_unm, 1, 0))
y3_L2 = np.where((y3_L1 == 0) & unm & emph, 1, y3_L1)

# ---- L3: neg_comorbid '高' tier + centrilobular nodules (read-only from neg_comorbid; snapshot kept in labels/)
NCF = pd.read_pickle(FA + "/neg_comorbid/work/nc_flags.pkl")[["f_" + k for k in R.L3_KEYS]].reindex(M.index)
assert NCF.notna().all().all()
NCH = pd.read_pickle(FA + "/neg_comorbid/work/nc_hits.pkl")
NCH = NCH[NCH.key.isin(list(R.L3_HIT_FILTER)) & NCH.status.isin(["pos", "hedge"])].copy()
for k, fn in R.L3_HIT_FILTER.items():
    h = NCH[NCH.key == k]
    chk = pd.Series(1, index=h.volume.unique()).reindex(M.index).fillna(0).astype(int)
    assert (chk == NCF["f_" + k].astype(int)).all(), k          # hits table reproduces nc_flags
    keep = h[h.sentence.map(fn)].volume.unique()
    print(f"L3 filter {k}: flagged {int(NCF['f_' + k].sum())} -> kept {len(keep)}", flush=True)
    NCF["f_" + k] = M.index.isin(keep).astype(int)
NCH.to_csv(P + "/labels/nc_hits_L3filtered_snapshot.csv.gz", index=False)
NCF.astype(int).to_csv(P + "/labels/nc_flags_L3_snapshot.csv.gz")
F3 = NCF.astype(bool); F3.columns = R.L3_KEYS
l3_unm = unm & F3.any(axis=1)
y3_L3 = np.where(thickq, 2, np.where(pos | (M.status == "uncertain") | l3_unm, 1, 0))


def reasons(v):
    if pos[v] and not thickq[v]:
        return qtype[M.index.get_loc(v)]
    if M.status[v] == "uncertain":
        return R.REASON_UNC
    if unm[v]:
        r = [k for k in R.REASONS_L1 if F.at[v, k]]
        if emph[v]:
            r.append(R.REASON_L2)
        return ";".join(r)
    return ""


out = pd.DataFrame({"volume": M.index, "patient_id": M.patient_id.values, "split": M.split.values, "fold": M.fold.values,
                    "age": M.age.values, "sex": M.sex.values, "kernel": M.kernel.values, "v6_status": M.status.values,
                    "y_L0": M.y.values, "y3_L1": y3_L1, "y3_L2": y3_L2, "y3_L3": y3_L3,
                    "mild": (thickq & mild_w).astype(int).values, "clear": clear.astype(int).values,
                    "sev_words": np.where(thickq, sev, ""), "possible_reasons": [reasons(v) for v in M.index],
                    "neg_type": neg_type})
for k in R.REASONS_L1:
    out["r_" + k] = (unm & F[k]).astype(int).values
out["r_L2_emphysema"] = (unm & emph).astype(int).values
out["possible_reasons_L3"] = [(qtype[i] if (pos.iloc[i] and not thickq.iloc[i]) else R.REASON_UNC if M.status.iloc[i] == "uncertain"
                               else ";".join(k for k in R.L3_KEYS if F3.iat[i, R.L3_KEYS.index(k)]) if unm.iloc[i] else "")
                              for i in range(len(M))]
for k in R.L3_KEYS:
    out["r3_" + k] = (unm & F3[k]).astype(int).values
import os
STG = "" if os.environ.get("WRITE_DONE") == "1" else "staging_"     # dry runs never overwrite the published file
out.to_csv(P + f"/labels/{STG}pbt3_labels.csv", index=False)
ev.assign(neg_type=neg_type, y3_L1=y3_L1).to_csv(P + f"/labels/{STG}pbt3_evidence.csv.gz")   # matched sentences, for audit

# ---------------- counts ----------------
cnt = {}
for split in ["train", "dev"]:
    o = out[out.split == split]
    cnt[split] = {"n": int(len(o)),
                  "L0": {"pos": int((o.y_L0 == 1).sum()), "neg": int((o.y_L0 == 0).sum()), "nan_uncertain": int(o.y_L0.isna().sum())},
                  "L1": {str(k): int((o.y3_L1 == k).sum()) for k in (2, 1, 0)},
                  "L2": {str(k): int((o.y3_L2 == k).sum()) for k in (2, 1, 0)},
                  "L3": {str(k): int((o.y3_L3 == k).sum()) for k in (2, 1, 0)},
                  "mild_in_2": int(o.mild.sum()), "clear_in_2": int(o.clear.sum())}
done = {"version": VERSION, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "file": P + "/labels/pbt3_labels.csv",
        "rules": P + "/labels/rules.py", "label_codes": {"2": "確定", "1": "可能", "0": "陰性"},
        "primary": "y3_L1", "variants": {"y_L0": "original v6 binary (NaN = 3 uncertain)", "y3_L1": "main", "y3_L2": "L1 + unmentioned emphysema -> 1",
                     "y3_L3": "a/b as L1; unmentioned -> 1 if neg_comorbid 高-tier finding or centrilobular nodules (no mosaic/septal/emphysema)"},
        "counts": cnt, "note": NOTE, "test_locked": "never read"}
print(json.dumps(done, ensure_ascii=False, indent=1))
print("time", round(time.time() - t0, 1))
import os
json.dump(done, open(P + "/labels/counts_" + VERSION + ".json", "w"), ensure_ascii=False, indent=1)
if os.environ.get("WRITE_DONE") == "1":
    prev = []
    if os.path.exists(P + "/labels/DONE.json"):
        d0 = json.load(open(P + "/labels/DONE.json")); prev = d0.get("history", []) + [{k: d0[k] for k in ("version", "time", "note")}]
    done["history"] = prev
    json.dump(done, open(P + "/labels/DONE.json.tmp", "w"), ensure_ascii=False, indent=1)
    os.replace(P + "/labels/DONE.json.tmp", P + "/labels/DONE.json")
    print("DONE.json written", VERSION)
