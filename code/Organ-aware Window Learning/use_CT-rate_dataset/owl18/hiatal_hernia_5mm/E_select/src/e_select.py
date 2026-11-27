"""食道裂孔疝氣 5 mm 第二輪 E：用 5 mm 分數重新挑對照頁病例。
只用 5 mm 血統：C_cnn/cnn_oof.csv（5 mm CNN OOF，3 seed 平均）、B_quant/eso_csa_5mm.csv（5 mm 遠端食道最大截面積）、
A_baseline/baseline_scores.csv（5 mm baseline、label、年齡、性別、fold）、A_baseline/work/strata_cols.csv（大小／型態／報告寫法群）。
報告原文只做文字規則（鑑別旗標、引句），規則沿用舊 hh_audit.py。只用 split==train；dev／官方 valid／test_locked 不讀。標籤不改。"""
import re, os, json
import numpy as np, pandas as pd

R = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/"
E = R + "E_select/"
os.makedirs(E, exist_ok=True)
OLD = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/audit/cases.csv"  # 只讀 volume / grp 兩欄做 case_id 重疊
REP = "/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv"

b = pd.read_csv(R + "A_baseline/baseline_scores.csv")
b = b[b.split == "train"].set_index("case_id")
c = pd.read_csv(R + "C_cnn/cnn_oof.csv").set_index("case_id").score.rename("cnn_oof")
e = pd.read_csv(R + "B_quant/eso_csa_5mm.csv").set_index("case_id")
assert e.lineage_ok.all()
s = pd.read_csv(R + "A_baseline/work/strata_cols.csv").set_index("volume")
cl = pd.read_csv(R + "A_baseline/tables/s3_report_style_clusters.csv").set_index("文字風格群")["觀察／預期"]

tr = b.rename(columns={"score": "baseline_score"}).join(c).join(e[["eso_distal_max_mm2"]]).join(s)
tr = tr[tr.cnn_oof.notna()].copy()
assert set(tr.split) == {"train"}
tr["report_group"] = tr.rstyle
tr["report_group_oe"] = tr.rstyle.map(cl)
pid = lambda v: re.match(r"^(train_\d+)_", v).group(1)
tr["patient_id"] = [pid(v) for v in tr.index]

N = tr[tr.label == 0]
def pct(x, ref):
    ref = np.sort(ref.dropna().values)
    out = np.searchsorted(ref, x.values) / len(ref)
    return np.where(x.isna(), np.nan, out)
tr["cnn_pct_neg"] = pct(tr.cnn_oof, N.cnn_oof)
tr["eso_pct_neg"] = pct(tr.eso_distal_max_mm2, N.eso_distal_max_mm2)

# ---------- 報告文字（只讀）
rp = pd.read_csv(REP).fillna("")
rp["case_id"] = rp.VolumeName.str.replace(".nii.gz", "", regex=False)
rp["patient_id"] = [pid(v) for v in rp.case_id]
NEGW = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural|naturally)\b"
def pos_sents(t):
    return " ".join(x for x in re.split(r"(?<=[.;])\s+", t.lower()) if not re.search(NEGW, x))
DIFF = {"食道腫瘤／增厚": r"(esophag\w*|cardia)[^.]{0,80}(mass|tumou?r|malignan|neoplas|carcinoma|lesion|thicken)|(mass|tumou?r|carcinoma|lesion|thicken\w*)[^.]{0,60}(esophag|cardia)",
        "術後": r"esophagectom|gastric pull|gastric tube|fundoplication|nissen|gastrectom|anastomo|gastric transposition|interposition",
        "食道擴張": r"achalasia|(esophag\w*)[^.]{0,60}(dilat|ectasi|enlarg|widen|distend|fluid|air[- ]fluid)",
        "其他橫膈疝氣／抬高": r"diaphragmatic hernia|bochdalek|morgagni|eventration|diaphragm[^.]{0,40}(elevat|high|defect)|elevat[^.]{0,40}diaphragm",
        "管路": r"nasogastric|ng tube|ng probe|feeding tube|gastrostomy"}
def dx_types(t):
    p = pos_sents(t)
    return [k for k, v in DIFF.items() if re.search(v, p)]
rp["text"] = rp.Findings_EN + " " + rp.Impressions_EN
rp["dx_all"] = rp.text.map(dx_types)
rp["dx"] = rp.dx_all.map(lambda l: l[0] if l else "")
dx_pat = set(rp.loc[rp.dx != "", "patient_id"])           # 同病人任何一次掃描／重建有鑑別字眼
QRE = r"esophag|oesophag|stomach|gastr|diaphrag|hiat|hernia|mediastin|cardia|fundus"
def quotes(r):
    ss = re.split(r"(?<=[.;])\s+", r.Findings_EN.strip()) + re.split(r"(?<=[.;])\s+", r.Impressions_EN.strip())
    return [x.strip() for x in ss if re.search(QRE, x, re.I)]
rp["quotes"] = rp.apply(lambda r: " || ".join(quotes(r)), axis=1)
rp = rp.set_index("case_id")
tr = tr.join(rp[["dx", "quotes"]])
tr["dx_all"] = rp.dx_all.reindex(tr.index).map(lambda l: ";".join(l) if isinstance(l, list) else "")
tr["dx"] = tr.dx.fillna(""); tr["quotes"] = tr.quotes.fillna("")
pos_pat = set(tr.loc[tr.label == 1, "patient_id"])
tr["patient_other_scan_pos"] = [(p in pos_pat) and (l == 0) for p, l in zip(tr.patient_id, tr.label)]

# ---------- 挑選（每位病人全頁只出現一次）
used, sel = set(), []
def take(df, n, grp, sub, order):
    k = 0
    for v in df.index:
        if k >= n: break
        p = tr.loc[v, "patient_id"]
        if p in used: continue
        used.add(p); sel.append((v, grp, sub, order + k)); k += 1
    return k

# B 真陰性：報告否認 9 例先全部放（必收）
ab = tr[(tr.label == 0) & tr.neg_type.fillna("").str.startswith("absent")].sort_values("neg_type")
nab = take(ab, len(ab), "B", "報告否認", 0)
for v in ab.index:  # 標出是哪一種否認
    pass
# A 真陽性
P = tr[tr.label == 1]
big = P[P.tier.fillna("").str.startswith("T1")].sort_values("cnn_oof", ascending=False)
take(big, 4, "A", "大型／混合型（CNN 最高）", 0)
for t, sub, o in [("T2_", "滑動型或沒寫大小（CNN 近子群中位數）", 4), ("T3_", "小型（CNN 近子群中位數）", 7)]:
    G = P[P.tier.fillna("").str.startswith(t)]
    med = G.cnn_oof.median(); tr.loc[G.index, "subgroup_cnn_median"] = med
    take(G.assign(d=(G.cnn_oof - med).abs()).sort_values("d"), 3, "A", sub, o)
# B 補 1 例
lo = tr[(tr.label == 0) & (tr.neg_type == "unmentioned") & (tr.cnn_pct_neg < .3) & (tr.eso_pct_neg < .3)
        & (tr.report_group_oe >= 1.4) & (tr.age >= 50) & (tr.dx == "")]
print("B 補充候選數", len(lo))
take(lo.sample(frac=1, random_state=0), 10 - nab, "B", "補充：報告沒提＋CNN 與截面積皆陰性後 30%＋高通報群＋≥50 歲", nab)
# C 疑似漏標
pool = tr[(tr.label == 0) & (tr.neg_type == "unmentioned") & (tr.cnn_pct_neg >= .98) & (tr.eso_pct_neg >= .98)].copy()
n_raw = len(pool)
pool["excl_dx_self"] = pool.dx != ""
pool["excl_dx_patient"] = pool.patient_id.isin(dx_pat)
pool = pool[~pool.excl_dx_self & ~pool.excl_dx_patient].copy()
pool["rank_sum"] = pool.cnn_pct_neg + pool.eso_pct_neg
pool = pool.sort_values(["rank_sum", "cnn_oof"], ascending=False)
pool["first_scan_of_patient"] = ~pool.patient_id.duplicated()
print(f"C 原始（兩者前 2%）{n_raw}；排除鑑別後 {len(pool)} 次掃描 / {pool.patient_id.nunique()} 位病人")
take(pool, 18, "C", "疑似漏標：報告沒提；CNN 與 5 mm 截面積皆陰性前 2%", 0)
# D 鑑別 FP：每種類型 CNN 最高 1 例
k = 0
for t in DIFF:
    dd = tr[(tr.label == 0) & (tr.dx == t)].sort_values("cnn_oof", ascending=False)
    k += take(dd, 1, "D", "鑑別診斷：" + t, k)

S = pd.DataFrame(sel, columns=["case_id", "group", "subgroup", "order"])
GN = {"A": "真陽性", "B": "真陰性", "C": "疑似漏標陰性", "D": "鑑別診斷 FP"}
S["group_name"] = S.group.map(GN)
X = tr.loc[S.case_id]
for col in ["patient_id", "cnn_oof", "baseline_score", "eso_distal_max_mm2", "cnn_pct_neg", "eso_pct_neg", "age", "sex", "fold", "label",
            "tier", "sizeg", "typeg", "neg_type", "report_group", "report_group_oe", "subgroup_cnn_median", "dx", "dx_all",
            "patient_other_scan_pos", "quotes"]:
    S[col] = X[col].values
S.loc[S.group == "B", "subgroup"] = [("報告否認：" + n.split("_", 1)[1]) if str(n).startswith("absent") else sb
                                     for n, sb in zip(S[S.group == "B"].neg_type, S[S.group == "B"].subgroup)]
S = S.rename(columns={"quotes": "report_quotes_en"}).sort_values(["group", "order"])
assert S.patient_id.is_unique and S.case_id.is_unique
assert set(tr.loc[S.case_id, "split"]) == {"train"}
print(S.groupby(["group", "subgroup"]).size())
S.to_csv(E + "cases_all.csv", index=False)
pcols = ["patient_id", "cnn_oof", "baseline_score", "eso_distal_max_mm2", "cnn_pct_neg", "eso_pct_neg", "rank_sum", "first_scan_of_patient",
         "age", "sex", "fold", "report_group", "report_group_oe", "patient_other_scan_pos", "quotes"]
pool[pcols].rename(columns={"quotes": "report_quotes_en"}).rename_axis("case_id").to_csv(E + "suspected_missed_pool.csv")
meta = {"C_raw_top2pct_both": int(n_raw), "C_pool_scans": int(len(pool)), "C_pool_patients": int(pool.patient_id.nunique()),
        "C_pool_patient_other_scan_pos": int(pool.drop_duplicates("patient_id").patient_other_scan_pos.sum()),
        "B_filler_candidates": int(len(lo)), "n_train": int(len(tr)), "n_train_neg": int((tr.label == 0).sum()),
        "neg_median_eso_mm2": float(N.eso_distal_max_mm2.median()),
        "n_by_group": S.group.value_counts().sort_index().to_dict()}

# ---------- 和舊版薄切清單比對（只用 case_id / grp，不讀舊分數）
old = pd.read_csv(OLD, usecols=["volume", "grp"])
ov = []
for g in "ABCD":
    o = set(old.loc[old.grp == g, "volume"]); n = set(S.loc[S.group == g, "case_id"])
    ov.append({"比較": f"舊 {g} 組 vs 新 {g} 組", "舊例數": len(o), "新例數": len(n), "case_id 重疊": len(o & n)})
oC = set(old.loc[old.grp == "C", "volume"])
ov.append({"比較": "舊 C 18 例 vs 新疑似漏標候選池（全部掃描）", "舊例數": len(oC), "新例數": len(pool), "case_id 重疊": len(oC & set(pool.index))})
ov.append({"比較": "舊 C 18 例 vs 新原始兩者前 2%（排除鑑別前）", "舊例數": len(oC), "新例數": n_raw,
           "case_id 重疊": len(oC & set(tr[(tr.label == 0) & (tr.neg_type == "unmentioned") & (tr.cnn_pct_neg >= .98) & (tr.eso_pct_neg >= .98)].index))})
oa, na = set(old.volume), set(S.case_id)
ov.append({"比較": "舊全部 vs 新全部（不分組）", "舊例數": len(oa), "新例數": len(na), "case_id 重疊": len(oa & na)})
OV = pd.DataFrame(ov); OV.to_csv(E + "overlap_old_thin_list.csv", index=False); print(OV.to_string())
meta["overlap"] = OV.set_index("比較")["case_id 重疊"].to_dict()
json.dump(meta, open(E + "select_meta.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(meta, ensure_ascii=False, indent=1))
# CASES_READY 在人工檢查後才建立（見 README.txt）
