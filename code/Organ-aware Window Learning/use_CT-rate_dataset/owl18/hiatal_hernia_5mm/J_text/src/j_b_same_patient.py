#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm，J_text agent b：同病人跨掃描交叉線索 + 與 E_select 疑似漏標候選池比對 + 各群 5 mm 分數描述 + 拿掉後 AUROC 敏感度。
只做統計：不改標籤、不寫新標籤檔。test_locked／官方 validation 不碰（metadata 只讀 train_metadata.csv，報告只讀 train_reports.csv）。
分數只用 5 mm：A_baseline/baseline_scores.csv（score）、D_fusion/final_scores.csv（三方最終）、E_select/suspected_missed_pool.csv。
文字線索：J_text/a_hits.csv（另一 agent 產出）存在才合併；不存在就跳過，之後重跑本程式即可。
輸出 J_text/b_same_patient.csv、b_overlap.txt、b_scores.csv、b_sens_auroc.csv、b_report.txt。"""
import os, re, json, time
import numpy as np, pandas as pd

R = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm"
O = "/media/daikso/Tony/CT-rate/owl18"
J = R + "/J_text"
META = "/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv"
REP = "/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv"
NBOOT = 300
os.makedirs(J, exist_ok=True)
t0 = time.time()

# ---- AUROC / 年齡配對 AUROC / 病人 bootstrap：直接取 D_fusion/src/d_fusion.py 的函式定義（只 exec 到 load 之前）
src = open(R + "/D_fusion/src/d_fusion.py").read()
cut = src.index("# ---------------------------------------------------------------- load + checks")
ns = {}
exec(compile(src[:cut].replace('os.makedirs(D + "/tables", exist_ok=True); os.makedirs(D + "/models", exist_ok=True)', ""),
             "d_fusion_funcs", "exec"), ns)
auroc, matched_auc, boot_w, AGE_TOL = ns["auroc"], ns["matched_auc"], ns["boot_w"], ns["AGE_TOL"]

# ---- 讀資料
A = pd.read_csv(R + "/A_baseline/baseline_scores.csv")
F = pd.read_csv(R + "/D_fusion/final_scores.csv").set_index("case_id")
S = pd.read_csv(R + "/A_baseline/work/strata_cols.csv").set_index("volume")
AUX = pd.read_csv(O + "/all5mm/heads/U5_opt6/data5mm/opt6_aux_traindev.csv",
                  usecols=["volume", "split", "st_hiatal_hernia"]).set_index("volume")
SP = pd.read_csv(O + "/all5mm/lists/split_traindev.csv").set_index("volume")
POOL = pd.read_csv(R + "/E_select/suspected_missed_pool.csv")
locked = set(open(O + "/ids_test_locked.txt").read().split())
assert not (set(A.case_id) & locked)
assert set(A.split) == {"train", "dev"}
assert set(F.index) == set(A.case_id) and set(S.index) == set(A.case_id)

M = A.set_index("case_id")[["split", "fold", "label", "age", "sex", "score"]].rename(columns={"score": "base"})
M["final"] = F.score.reindex(M.index)
assert (F.label.reindex(M.index) == M.label).all() and (F.split.reindex(M.index) == M.split).all()
M = M.join(S[["tier", "sizeg", "typeg", "neg_type", "rstyle"]]).join(AUX[["st_hiatal_hernia"]])
assert (M.split == AUX.split.reindex(M.index)).all()
x = M.index.to_series().str.extract(r"^(train_\d+)_([a-z]+)_(\d+)$")
assert x.notna().all().all(), "case_id 格式"
M["pid"], M["scan"], M["rec"] = x[0].values, x[1].values, x[2].values
assert (SP.patient_id.reindex(M.index) == M.pid).all()
M["scan_id"] = M.pid + "_" + M.scan

meta = pd.read_csv(META, usecols=["VolumeName", "StudyDate", "SeriesDescription", "PatientAge"])
meta["case_id"] = meta.VolumeName.str.replace(".nii.gz", "", regex=False)
meta = meta.set_index("case_id")
M["study_date"] = pd.to_datetime(meta.StudyDate.reindex(M.index).astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
M["series_desc"] = meta.SeriesDescription.reindex(M.index)
print("metadata 缺日期", int(M.study_date.isna().sum()), flush=True)

rep = pd.read_csv(REP).set_index("VolumeName")
rep.index = rep.index.str.replace(".nii.gz", "", regex=False)
txt = (rep.Findings_EN.fillna("") + " || " + rep.Impressions_EN.fillna("")).str.strip()
M["rep_text"] = txt.reindex(M.index)

# ---- 1b. 同一掃描不同重建的標籤是否一致
rec_incons = M.groupby("scan_id").label.nunique()
rec_incons = rec_incons[rec_incons > 1]
rec_incons_rows = M[M.scan_id.isin(rec_incons.index)][["split", "label", "neg_type", "st_hiatal_hernia"]]
st_incons = M.groupby("scan_id").st_hiatal_hernia.nunique()
st_incons = st_incons[st_incons > 1]

# ---- 掃描層級表
SC = M.groupby("scan_id").agg(pid=("pid", "first"), scan=("scan", "first"), split=("split", "first"),
                              n_rec=("rec", "size"), label=("label", "max"), neg_type=("neg_type", "first"),
                              status=("st_hiatal_hernia", "first"), tier=("tier", "first"), sizeg=("sizeg", "first"),
                              typeg=("typeg", "first"), date=("study_date", "first"), ndate=("study_date", "nunique"),
                              series=("series_desc", "first"), text=("rep_text", "first"), age=("age", "first"))
assert (SC.ndate <= 1).all(), "同一掃描不同重建日期不同"
assert (M.groupby("pid").split.nunique() == 1).all(), "病人跨 split"
P = SC.groupby("pid").agg(n_scan=("scan", "size"), n_pos=("label", "sum"), split=("split", "first"))
SC = SC.join(P[["n_scan", "n_pos"]], on="pid")

# ---- 1. 同病人另一次陽性（G1）：陰性掃描，且同病人另有一次以上陽性掃描
SC["other_pos"] = (SC.n_pos - SC.label) > 0
neg_sc = SC[SC.label == 0]
G1all = neg_sc[neg_sc.other_pos]
G1 = G1all[G1all.neg_type == "unmentioned"]
G1abs = G1all[G1all.neg_type != "unmentioned"]

rows = []
for sid, r in G1all.iterrows():
    ps = SC[(SC.pid == r.pid) & (SC.label == 1)]
    gaps = (ps.date - r.date).dt.days
    j = gaps.abs().idxmin()
    p = ps.loc[j]
    rows.append(dict(
        neg_scan=sid, patient_id=r.pid, split=r.split, neg_type=r.neg_type, neg_status=r.status,
        neg_volumes=";".join(M.index[M.scan_id == sid]), n_scans_patient=int(r.n_scan), n_pos_scans_patient=int(r.n_pos),
        pos_scan_nearest=j, pos_scans_all=";".join(ps.index), pos_tier=p.tier, pos_sizeg=p.sizeg, pos_typeg=p.typeg,
        pos_status=p.status, neg_date=r.date.date() if pd.notna(r.date) else None,
        pos_date=p.date.date() if pd.notna(p.date) else None, gap_days_signed=int(gaps[j]) if pd.notna(gaps[j]) else None,
        same_day=bool(gaps.abs().min() == 0) if gaps.notna().any() else None,
        neg_before_pos=bool(gaps[j] > 0) if pd.notna(gaps[j]) else None,
        neg_series=r.series, pos_series=p.series, same_series_desc=bool(r.series == p.series),
        report_text_identical=bool(r.text == p.text),
        in_pool=bool(M.index[M.scan_id == sid].isin(POOL.case_id).any()),
    ))
B = pd.DataFrame(rows)

# 背景：多掃描且至少一次陽性的病人，一致 vs 不一致
multi_pos = P[(P.n_scan > 1) & (P.n_pos > 0)]
disc = multi_pos[multi_pos.n_pos < multi_pos.n_scan]
conc = multi_pos[multi_pos.n_pos == multi_pos.n_scan]
# 陽性掃描大小／型別：不一致病人的陽性掃描 vs 一致病人的陽性掃描 vs 全部陽性掃描
pos_sc = SC[SC.label == 1]
def dist(df, col):
    return df[col].fillna("NA").value_counts(normalize=False)
size_tab = pd.DataFrame({
    "不一致病人的陽性掃描": dist(pos_sc[pos_sc.pid.isin(disc.index)], "tier"),
    "一致（全陽）多掃描病人的陽性掃描": dist(pos_sc[pos_sc.pid.isin(conc.index)], "tier"),
    "全部陽性掃描": dist(pos_sc, "tier")}).fillna(0).astype(int)
type_tab = pd.DataFrame({
    "不一致病人的陽性掃描": dist(pos_sc[pos_sc.pid.isin(disc.index)], "typeg"),
    "一致（全陽）多掃描病人的陽性掃描": dist(pos_sc[pos_sc.pid.isin(conc.index)], "typeg"),
    "全部陽性掃描": dist(pos_sc, "typeg")}).fillna(0).astype(int)
sizeg_tab = pd.DataFrame({
    "不一致病人的陽性掃描": dist(pos_sc[pos_sc.pid.isin(disc.index)], "sizeg"),
    "一致（全陽）多掃描病人的陽性掃描": dist(pos_sc[pos_sc.pid.isin(conc.index)], "sizeg"),
    "全部陽性掃描": dist(pos_sc, "sizeg")}).fillna(0).astype(int)

# ---- 3. 文字線索（另一 agent）
TXT = None
hp = J + "/a_hits.csv"
if os.path.exists(hp):
    h = pd.read_csv(hp)
    idc = next(c for c in ("case_id", "volume", "VolumeName") if c in h.columns)
    h[idc] = h[idc].astype(str).str.replace(".nii.gz", "", regex=False)
    for hc in ("hit", "any_hit", "is_hit"):
        if hc in h.columns:
            h = h[h[hc].astype(str).str.lower().isin(["1", "true", "1.0"])]
            break
    TXT = set(h[idc]) & set(M.index)
    print("a_hits.csv 讀入", len(h), "列，對上", len(TXT), "volume", flush=True)
else:
    print("a_hits.csv 不存在，文字線索交集略過", flush=True)

# ---- 群（volume 層級旗標）
neg = M.label == 0
M["g_samepat"] = M.scan_id.isin(G1.index)
M["g_samepat_sameday"] = M.scan_id.isin(B[(B.neg_type == "unmentioned") & (B.same_day == True)].neg_scan)
M["g_samepat_diffday"] = M.scan_id.isin(B[(B.neg_type == "unmentioned") & (B.same_day == False)].neg_scan)
M["g_pool"] = M.index.isin(POOL.case_id)
assert (M.loc[M.g_pool, "label"] == 0).all() and (M.loc[M.g_pool, "split"] == "train").all()
M["g_text"] = M.index.isin(TXT) & neg if TXT is not None else False
M["g_any"] = M.g_samepat | M.g_pool | M.g_text
M["g_absent"] = neg & (M.neg_type != "unmentioned")

# 同一掃描另一重建若在池/文字裡，掃描層級也算（Venn 用掃描層級）
def scan_set(mask):
    return set(M.loc[mask, "scan_id"])
sG, sP = scan_set(M.g_samepat), scan_set(M.g_pool)
sT = scan_set(M.g_text) if TXT is not None else None

# ---- 4. 分數描述
def pct_in_neg(vals, ref):
    ref = np.sort(ref)
    return np.searchsorted(ref, vals, "left") / len(ref)

for sc in ("base", "final"):
    M["pct_" + sc] = np.nan
    for sp in ("train", "dev"):
        ix = M.split == sp
        M.loc[ix, "pct_" + sc] = pct_in_neg(M.loc[ix, sc].values, M.loc[ix & neg, sc].values)

GROUPS = [
    ("真陽性", M.label == 1),
    ("一般陰性（報告沒提，且不在任何線索群）", neg & (M.neg_type == "unmentioned") & ~M.g_any),
    ("報告明確否認的陰性", M.g_absent),
    ("G1 同病人另一次陽性（報告沒提）", M.g_samepat),
    ("G1a 其中同日", M.g_samepat_sameday),
    ("G1b 其中不同日", M.g_samepat_diffday),
    ("P 疑似漏標候選池", M.g_pool),
    ("G1 ∩ P", M.g_samepat & M.g_pool),
    ("G1 但不在 P", M.g_samepat & ~M.g_pool),
]
if TXT is not None:
    GROUPS += [("T 文字線索陰性", M.g_text), ("T ∩ G1", M.g_text & M.g_samepat), ("T ∩ P", M.g_text & M.g_pool),
               ("T ∩ G1 ∩ P", M.g_text & M.g_samepat & M.g_pool), ("T ∪ G1 ∪ P", M.g_any)]
sr = []
for g, mk in GROUPS:
    for sp in ("train", "dev"):
        X = M[mk & (M.split == sp)]
        for sc, nm in (("base", "5 mm 基準"), ("final", "三方最終")):
            d = dict(group=g, split=sp, score=nm, n_volume=len(X), n_scan=X.scan_id.nunique(), n_patient=X.pid.nunique())
            if len(X):
                q = X[sc].quantile([.25, .5, .75]).values; pq = X["pct_" + sc].quantile([.25, .5, .75]).values
                d.update(q1=q[0], median=q[1], q3=q[2], pct_neg_q1=pq[0], pct_neg_median=pq[1], pct_neg_q3=pq[2],
                         frac_ge_neg_p90=float((X["pct_" + sc] >= .90).mean()),
                         frac_ge_neg_p98=float((X["pct_" + sc] >= .98).mean()))
            sr.append(d)
BS = pd.DataFrame(sr)

# ---- 4b. 敏感度：把某群陰性拿掉後 AUROC（三方最終為主，5 mm 基準對照）
REMOVE = [("不拿", np.zeros(len(M), bool)), ("拿掉 G1 同病人另一次陽性", M.g_samepat.values),
          ("拿掉 G1a 同日", M.g_samepat_sameday.values), ("拿掉 G1b 不同日", M.g_samepat_diffday.values),
          ("拿掉 P 候選池", M.g_pool.values), ("拿掉 G1 ∪ P", (M.g_samepat | M.g_pool).values)]
if TXT is not None:
    REMOVE += [("拿掉 T 文字線索", M.g_text.values), ("拿掉 T ∪ G1 ∪ P", M.g_any.values)]
rng = np.random.default_rng(0)
ar = []
for sp, part in (("train", "OOF"), ("dev", "dev")):
    X = M[M.split == sp]
    W = boot_w(X.pid.values, NBOOT, 0 if sp == "train" else 1)
    y = X.label.values; ag = X.age.values
    for sc, nm in (("final", "三方最終"), ("base", "5 mm 基準")):
        s = X[sc].values
        a0 = auroc(y, s); m0 = matched_auc(y, s, ag)
        b0 = np.array([auroc(y, s, w) for w in W])
        bm0 = np.array([matched_auc(y, s, ag, w) for w in W[:100]])
        for rn, rm in REMOVE:
            keep = ~rm[(M.split == sp).values]
            nrem = int((~keep).sum())
            a = auroc(y[keep], s[keep]); m = matched_auc(y[keep], s[keep], ag[keep])
            bb = np.array([auroc(y, s, w * keep) for w in W]) - b0
            bbm = np.array([matched_auc(y, s, ag, w * keep) for w in W[:100]]) - bm0
            # 對照：拿掉同數量的隨機「一般陰性」
            pool_gen = np.where((y == 0) & keep)[0]
            rnd = []
            for _ in range(50 if nrem else 0):
                k2 = np.ones(len(y), bool); k2[rng.choice(pool_gen, nrem, replace=False)] = False
                rnd.append(auroc(y[k2], s[k2]) - a0)
            ar.append(dict(part=part, score=nm, removal=rn, n_removed_vol=nrem, n_neg_left=int(((y == 0) & keep).sum()),
                           n_pos=int(y.sum()), auroc=a, d_auroc=a - a0, d_lo=np.percentile(bb, 2.5), d_hi=np.percentile(bb, 97.5),
                           matched=m, d_matched=m - m0, dm_lo=np.percentile(bbm, 2.5), dm_hi=np.percentile(bbm, 97.5),
                           d_auroc_random_same_n=float(np.mean(rnd)) if rnd else 0.0))
    print("sens done", sp, round(time.time() - t0), flush=True)
AR = pd.DataFrame(ar)

# ---- 輸出 CSV
vol_scores = M.loc[M.scan_id.isin(G1all.index)].groupby("scan_id").agg(
    base_median=("base", "median"), final_median=("final", "median"),
    pct_base=("pct_base", "median"), pct_final=("pct_final", "median"))
B = B.join(vol_scores, on="neg_scan")
B.to_csv(J + "/b_same_patient.csv", index=False)
BS.to_csv(J + "/b_scores.csv", index=False)
AR.to_csv(J + "/b_sens_auroc.csv", index=False)

# ---- 報告文字
L = []
w = L.append
def f3(v): return "NA" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
w("食道裂孔疝氣 5 mm｜J_text agent b：同病人跨掃描線索、與疑似漏標候選池比對、分數描述、拿掉後 AUROC（2026-11-25）")
w("=" * 90)
w("程式：J_text/src/j_b_same_patient.py（CT-rate，radar env，OMP 2，純 CPU）。只統計，不改標籤、不寫新標籤檔。")
w("血統：只用 5 mm 分數（A_baseline/baseline_scores.csv score、D_fusion/final_scores.csv、E_select/suspected_missed_pool.csv）；"
  "大小／型別來自 A_baseline/work/strata_cols.csv；v6 狀態來自 U5 data5mm/opt6_aux_traindev.csv。")
w("metadata 只讀 train_metadata.csv（StudyDate、SeriesDescription），報告只讀 train_reports.csv；官方 validation、test_locked 沒讀。")
w("AUROC、年齡配對 AUROC（±%.0f 歲）、病人 bootstrap 權重直接取自 D_fusion/src/d_fusion.py。" % AGE_TOL)
w("名詞：case_id＝train_N_x_k，病人＝train_N，掃描＝_x，重建＝_k。下面「掃描」指 _x 層級（同一掃描的多個重建合併）。")
w("")
w("0. 基本盤")
w(f"- volume {len(M)}（train {int((M.split=='train').sum())}／dev {int((M.split=='dev').sum())}）、掃描 {len(SC)}、病人 {len(P)}。")
w(f"- 病人不跨 split（train／dev 以病人分組，已 assert），所以同病人的兩次掃描一定在同一 split。")
w(f"- 有 ≥2 次掃描的病人 {int((P.n_scan>1).sum())}；其中至少一次陽性 {len(multi_pos)}："
  f"全部掃描都陽性 {len(conc)}、陽陰不一致 {len(disc)}（不一致比例 {len(disc)/max(len(multi_pos),1):.1%}）。")
md = SC[SC.pid.isin(P.index[P.n_scan > 1])].groupby("pid").date.nunique()
nsc = P.n_scan[P.n_scan > 1]
w(f"- 多掃描病人裡，所有掃描都同一天的 {int((md==1).sum())} 位、日期互不相同的 {int((md==nsc.reindex(md.index)).sum())} 位"
  f"（StudyDate 來自 train_metadata.csv；同一掃描的各重建日期一致，已 assert）。CT-RATE 的 _a/_b 幾乎都是不同日的檢查，不是同一天的不同 series。")
w("")
w("1. 同一掃描不同重建（_1、_2）標籤是否一致")
w(f"- 二元標籤不一致的掃描：{len(rec_incons)}。v6 狀態（present/probable/absent/unmentioned）不一致的掃描：{len(st_incons)}。")
w(f"  （注意：本 5 mm 資料集每個掃描只收一個重建（_1 {int((M.rec=='1').sum())} 個），所以上面兩個 0 是必然。）")
offl = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/multi_abnormality_labels/train_predicted_labels.csv")
hcol = [k for k in offl.columns if "iatal" in k][0]
offl["sid"] = offl.VolumeName.str.replace(r"_\d+\.nii\.gz$", "", regex=True)
rep2 = rep.reset_index(); rep2["sid"] = rep2.VolumeName.str.replace(r"_\d+$", "", regex=True)
w(f"- 用 CT-RATE 官方 train 全部重建補查（train_predicted_labels.csv「{hcol}」＋ train_reports.csv）：多重建掃描 "
  f"{int((offl.groupby('sid').size()>1).sum())}，官方標籤跨重建不一致 {int((offl.groupby('sid')[hcol].nunique()>1).sum())}，"
  f"報告文字跨重建不同 {int((rep2.groupby('sid').rep_text_dummy.nunique()>1).sum()) if False else int((rep2.assign(t=rep2.Findings_EN.fillna('')+rep2.Impressions_EN.fillna('')).groupby('sid').t.nunique()>1).sum())}"
  f"（同一掃描的各重建共用同一份報告，所以不會不一致）。")
if len(rec_incons):
    w(rec_incons_rows.to_string())
if len(st_incons):
    w(M[M.scan_id.isin(st_incons.index)][["split", "label", "st_hiatal_hernia", "neg_type"]].to_string())
w("")
w("2. 同病人另一次陽性（G1）：本次陰性、同病人另一次掃描陽性")
for nm, X in (("報告沒提（unmentioned）", G1), ("報告否認（absent，列出但不算 G1）", G1abs)):
    w(f"- {nm}：陰性掃描 {len(X)}（volume {int(M.scan_id.isin(X.index).sum())}）、病人 {X.pid.nunique()}；"
      f"train {int((X.split=='train').sum())} 掃描／{X[X.split=='train'].pid.nunique()} 人，"
      f"dev {int((X.split=='dev').sum())} 掃描／{X[X.split=='dev'].pid.nunique()} 人。")
Bu = B[B.neg_type == "unmentioned"]
w(f"- G1 同日／不同日（和最近一次陽性掃描比 StudyDate）：同日 {int((Bu.same_day==True).sum())}、不同日 {int((Bu.same_day==False).sum())}、"
  f"日期缺 {int(Bu.same_day.isna().sum())}。")
for sp in ("train", "dev"):
    b = Bu[Bu.split == sp]
    w(f"    {sp}：同日 {int((b.same_day==True).sum())} 掃描／{b[b.same_day==True].patient_id.nunique()} 人；"
      f"不同日 {int((b.same_day==False).sum())} 掃描／{b[b.same_day==False].patient_id.nunique()} 人。")
g = Bu.gap_days_signed.abs()
w(f"- 與最近陽性掃描相隔天數：中位數 {g.median():.0f}，四分位 {g.quantile(.25):.0f}–{g.quantile(.75):.0f}，"
  f"≤30 天 {int((g<=30).sum())}、31–365 天 {int(((g>30)&(g<=365)).sum())}、>365 天 {int((g>365).sum())}。"
  f"陰性那次在陽性之前 {int((Bu.neg_before_pos==True).sum())}、之後 {int((Bu.neg_before_pos==False).sum())}。")
w(f"- SeriesDescription 與陽性那次相同 {int(Bu.same_series_desc.sum())}／{len(Bu)}；報告文字（Findings＋Impressions）與陽性那次完全相同 {int(Bu.report_text_identical.sum())}。")
w(f"- 陽性那次的 v6 狀態：{Bu.pos_status.value_counts().to_dict()}")
w("- 陽性掃描的大小分層（tier）：不一致病人 vs 一致（全陽）多掃描病人 vs 全部陽性掃描")
def pct_tab(t):
    t2 = t.copy().astype(object)
    for c in t.columns:
        tot = t[c].sum()
        t2[c] = [f"{v}（{v/tot:.0%}）" for v in t[c]]
    return t2.to_string()
w(pct_tab(size_tab)); w(""); w("- 大小（sizeg）："); w(pct_tab(sizeg_tab)); w(""); w("- 型別（typeg）："); w(pct_tab(type_tab))
w("")
w("3. 與 E_select 疑似漏標候選池（P，只有 train，160 volume）比對")
pool_sc = set(M.loc[M.g_pool, "scan_id"])
pool_pid = set(POOL.patient_id)
w(f"- P：{int(M.g_pool.sum())} volume、{len(pool_sc)} 掃描、{len(pool_pid)} 病人；P 內 patient_other_scan_pos＝True 的病人 "
  f"{POOL.loc[POOL.patient_other_scan_pos.astype(bool), 'patient_id'].nunique()}（E_select README 寫 22）。")
G1tr = set(G1[G1.split == "train"].index)
w(f"- G1（train）{len(G1tr)} 掃描／{G1[G1.split=='train'].pid.nunique()} 人；G1 ∩ P：{len(G1tr & sP)} 掃描／"
  f"{len({s.rsplit('_',1)[0] for s in G1tr & sP})} 人；G1 不在 P：{len(G1tr - sP)} 掃描；P 不在 G1：{len(sP - G1tr)} 掃描。")
w(f"- G1 的 train 掃描有 {len(G1tr & sP)/max(len(G1tr),1):.1%} 落在 P；P 掃描有 {len(G1tr & sP)/max(len(sP),1):.1%} 是 G1。")
inpool_other = POOL[POOL.patient_other_scan_pos.astype(bool)]
w(f"- 檢查：P 中標 patient_other_scan_pos 的 volume {len(inpool_other)}，其中被本程式判為 G1 {int(inpool_other.case_id.isin(M.index[M.g_samepat]).sum())}"
  f"（差異＝另一次陽性但本次為報告否認，或 E 以「任何一次掃描或重建」判定）。")
if sT is not None:
    sTtr = {s for s in sT if M.loc[M.scan_id == s, 'split'].iloc[0] == 'train'}
    sTdv = sT - sTtr
    w("- 文字線索（J_text/a_hits.csv）三者 Venn（掃描層級，只 train，因為 P 只有 train）：")
    Gs, Ps, Ts = G1tr, sP, sTtr
    w(f"    只 T {len(Ts-Gs-Ps)}、只 G1 {len(Gs-Ts-Ps)}、只 P {len(Ps-Ts-Gs)}、T∩G1 非P {len((Ts&Gs)-Ps)}、T∩P 非G1 {len((Ts&Ps)-Gs)}、"
      f"G1∩P 非T {len((Gs&Ps)-Ts)}、三者交集 {len(Ts&Gs&Ps)}；聯集 {len(Ts|Gs|Ps)}。")
    G1dv = set(G1[G1.split == 'dev'].index)
    w(f"    dev（沒有 P）：T {len(sTdv)}、G1 {len(G1dv)}、T∩G1 {len(sTdv & G1dv)}。")
else:
    w("- J_text/a_hits.csv 尚未出現：三者交集略過；檔案出現後重跑本程式即可（會自動合併）。")
w("")
w("4. 各群分數位置（中位數〔四分位〕；百分位＝在同 split 全部陰性中的位置；train 用 OOF，dev 用 dev 分數）")
for sp in ("train", "dev"):
    w(f"  [{sp}]")
    for g_, _ in GROUPS:
        r = BS[(BS.group == g_) & (BS.split == sp)]
        if r.n_volume.iloc[0] == 0:
            continue
        b_, f_ = r[r.score == "5 mm 基準"].iloc[0], r[r.score == "三方最終"].iloc[0]
        w(f"  - {g_}：{int(b_.n_volume)} vol／{int(b_.n_scan)} 掃描／{int(b_.n_patient)} 人｜"
          f"基準 {f3(b_['median'])}〔{f3(b_.q1)}–{f3(b_.q3)}〕百分位 {b_.pct_neg_median:.0%}｜"
          f"三方 {f3(f_['median'])}〔{f3(f_.q1)}–{f3(f_.q3)}〕百分位 {f_.pct_neg_median:.0%}"
          f"〔{f_.pct_neg_q1:.0%}–{f_.pct_neg_q3:.0%}〕，≥陰性 P90 {f_.frac_ge_neg_p90:.0%}")
w("  注意：P 是用 CNN 與截面積 ≥ 陰性 P98 挑出來的，分數高是定義使然；G1 的定義和模型分數無關，分數高低才有資訊。")
w("")
w("5. 敏感度：把該群陰性從評估中拿掉後的 AUROC（Δ 相對不拿；95% CI＝病人 bootstrap {NBOOT} 次（配對 100 次），拿掉的列權重歸零）".replace("{NBOOT}", str(NBOOT)))
w("   對照欄＝拿掉同數量隨機『報告沒提且不在線索群』陰性的平均 Δ（50 次）。")
for part in ("OOF", "dev"):
    for nm in ("三方最終", "5 mm 基準"):
        w(f"  [{part}｜{nm}]")
        for _, r in AR[(AR.part == part) & (AR.score == nm)].iterrows():
            w(f"  - {r.removal}：拿掉 {r.n_removed_vol} vol，AUROC {r.auroc:.4f}（Δ {r.d_auroc:+.4f} [{r.d_lo:+.4f}, {r.d_hi:+.4f}]），"
              f"年齡配對 {r.matched:.4f}（Δ {r.d_matched:+.4f} [{r.dm_lo:+.4f}, {r.dm_hi:+.4f}]），隨機同數對照 Δ {r.d_auroc_random_same_n:+.4f}")
w("")
w("檔案：b_same_patient.csv（每個『另一次陽性』的陰性掃描一列，含報告否認者，neg_type 區分）、b_scores.csv、b_sens_auroc.csv、b_overlap.txt、b_report.txt。")
open(J + "/b_report.txt", "w").write("\n".join(L) + "\n")
s3 = L[L.index("3. 與 E_select 疑似漏標候選池（P，只有 train，160 volume）比對"):L.index("4. 各群分數位置（中位數〔四分位〕；百分位＝在同 split 全部陰性中的位置；train 用 OOF，dev 用 dev 分數）")]
open(J + "/b_overlap.txt", "w").write("\n".join(s3) + "\n")
print("\n".join(L), flush=True)
print("done", round(time.time() - t0), "s", flush=True)
