"""肺浸潤 5 mm deep-dive, agent A: per-case master table (train + dev only).
TEXT part = verbatim logic of lung_opacity_analysis/src/lo_build.py (report text, v6 JSON answers, labels, metadata; no scores).
SCORE part = ONLY 5 mm lineage: redo5mm/atelectasis/opt6_5mm/final (opt6 final 5 mm, calibrated; lung_opacity column = Platt of the
5 mm stack_radar5_owl3, not in choice_v1) + the 8 all5mm 5 mm bases (U3 RADAR x5 on radar5.h5, U4 OWL x3 on emb_matrix_5mm.npz).
Old thin-slice scores (A6000 backup opt6/final/v6, owl_probe/full) and lung_opacity_analysis/work/*.pkl are NEVER read.
Lineage verified in code -> tables/A0_lineage.csv.  test_locked / official valid never opened.  Labels never changed.  Writes work/master5.pkl"""
import glob, hashlib, json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_5mm/A_labels/src")
from la_common import *

NB = ["consolidation", "lung_nodule"]          # definition neighbours
sp = pd.read_csv(O + "/split.csv")
sp = sp[sp.split.isin(["train", "dev"])].set_index("volume")
assert set(sp.official_split) == {"train"}
ids = sp.index
M = sp[["patient_id", "text_id", "split", "fold", "age", "sex"]].copy()
lab = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
st = pd.read_csv(O + "/labels_disease18_status.csv", index_col="volume").reindex(ids)
for f in FINDINGS:
    M["y_" + f] = lab[f]; M["st_" + f] = st[f]
M["y"] = M["y_" + F]; M["status"] = M["st_" + F]
# existing v6.1 re-judge (alternative label, evaluation only)
l61 = pd.read_csv(O + "/labels_disease18_v6_1.csv", index_col="volume").reindex(ids)
s61 = pd.read_csv(O + "/labels_disease18_status_v6_1.csv", index_col="volume").reindex(ids)
M["y61"] = l61[F]; M["status61"] = s61[F]
need = set(M.text_id)
cl = pd.read_csv("/media/daikso/Tony/CT-rate/disease18/full_v6_1/change_log.csv")
cl = cl[(cl.finding == F) & cl.text_id.isin(need)].drop_duplicates("text_id").set_index("text_id")
M["v61_src"] = M.text_id.map(cl.source).fillna("")

# ---- v6 raw answers (train/dev text ids only)
v6 = {}
pat = re.compile(r'"text_id": "([0-9a-f]+)"')
with open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl") as fh:
    for line in fh:
        m = pat.search(line[:80])
        if not m or m.group(1) not in need:
            continue
        r = json.loads(line)
        v6[r["text_id"]] = {f: dict(st=r["answer"][f]["status"], q=r["answer"][f]["quotes"], why=r["answer"][f].get("why", ""),
                                    d=r["answer"][f]["detail"], qbad=any(f in str(x) for x in (r.get("quotes_bad") or [])),
                                    flag=f in (r.get("review_flags") or []))
                            for f in [F] + NB}
print("v6 found", len(v6), "of", len(need), flush=True)
M["v6_missing"] = ~M.text_id.isin(v6)
for f, pre in ((F, ""), ("consolidation", "c_"), ("lung_nodule", "n_")):
    g = lambda t, k, dflt=None, f=f: v6.get(t, {}).get(f, {}).get(k, dflt)
    M[pre + "st_json"] = M.text_id.map(lambda t: g(t, "st"))
    M[pre + "quotes"] = M.text_id.map(lambda t: " || ".join(g(t, "q", []) or []))
    M[pre + "side"] = M.text_id.map(lambda t: (g(t, "d", {}) or {}).get("side", "not_stated"))
    M[pre + "review_flag"] = M.text_id.map(lambda t: bool(g(t, "flag", False)))
M["why"] = M.text_id.map(lambda t: v6.get(t, {}).get(F, {}).get("why", ""))
M["pattern"] = M.text_id.map(lambda t: (v6.get(t, {}).get(F, {}).get("d", {}) or {}).get("pattern", "not_stated"))
M["lobes"] = M.text_id.map(lambda t: ",".join((v6.get(t, {}).get(F, {}).get("d", {}) or {}).get("lobes", []) or []))
M["quotes_bad"] = M.text_id.map(lambda t: bool(v6.get(t, {}).get(F, {}).get("qbad", False)))
print("status mismatch json vs csv:", int(((M.st_json != M.status) & ~M.v6_missing).sum()), flush=True)

# ---- reports + metadata (official TRAIN files, train/dev rows only)
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep[rep.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["findings"] = rep.Findings_EN.fillna(""); M["impression"] = rep.Impressions_EN.fillna("")
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                 usecols=["VolumeName", "Manufacturer", "ConvolutionKernel", "ZSpacing", "XYSpacing", "CTDIvol"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md[md.volume.isin(ids)].drop_duplicates("volume").set_index("volume").reindex(ids)
M["vendor"] = md.Manufacturer.replace({"SIEMENS": "Siemens", "Siemens Healthineers": "Siemens"}).fillna("?")
M["kernel"] = md.ConvolutionKernel.astype(str).str.replace(r"\[\s*'([^']+)'.*", r"\1", regex=True)
M["zsp"] = pd.to_numeric(md.ZSpacing, errors="coerce")
M["ctdi"] = pd.to_numeric(md.CTDIvol, errors="coerce")
M["xysp"] = pd.to_numeric(md.XYSpacing.astype(str).str.extract(r"([0-9.]+)")[0], errors="coerce")

# ---- positive sub-groups from quotes (mutually exclusive, priority order)
TXT = (M.findings + " " + M.impression)
q = M.quotes.str.lower()
R = {
    "covid": r"covid|corona|viral pneumon|viral infect|sars|atypical pneumon",
    "crazy": r"crazy",
    "consol": r"consolid",
    "tib": r"tree.in.bud|budding|tree-like|centri?lobul|centri?acinar|bronchiolit|bronchocentric|branching",
    "nodular": r"nodular|nodule|micronodul|reticulonodul",
    "ggo": r"ground|frosted|glass",
    "pneumon": r"pneumon|infiltrat",
    "density": r"densit|opacit|attenuation",
}
ZHG = {"covid": "COVID／病毒性肺炎字眼", "crazy": "crazy paving", "consol": "含實質化（consolidation）", "tib": "樹芽／小葉中心（細支氣管炎型）",
       "nodular": "結節狀浸潤／毛玻璃（nodular）", "ggo": "毛玻璃（GGO，無實質化）", "pneumon": "浸潤／肺炎泛稱（infiltration）",
       "density": "密度增加／opacity 泛稱", "other": "其他"}
for k, r in R.items():
    M["kw_" + k] = q.str.contains(r, regex=True)


def group(row):
    if row.y != 1:
        return None
    for k in R:
        if row["kw_" + k]:
            return k
    return "other"


M["grp"] = M.apply(group, axis=1)
MILD = r"\b(minimal|mild|mildly|slight|slightly|small|minor|few|tiny|subtle|faint|focal|minimally|millimetric|subsegmental|limited|thin|vague|a few|several small)\b"
SEVERE = r"\b(extensive|diffuse|diffusely|large|severe|marked|massive|widespread|prominent|significant|advanced|multiple|numerous|multifocal|all lobes|both lungs)\b"
M["mild"] = q.str.contains(MILD, regex=True)
M["severe"] = q.str.contains(SEVERE, regex=True)
M["sev"] = np.where(M.mild & ~M.severe, "輕度字眼", np.where(M.severe & ~M.mild, "重度字眼",
                    np.where(M.mild & M.severe, "兩者皆有", "無程度字眼")))
M["nlobes"] = M.lobes.map(lambda s: 0 if s == "" else len(s.split(",")))
M["loc_lower"] = q.str.contains(r"lower|basal|base|posterior|dependent")
M["loc_upper"] = q.str.contains(r"upper|apex|apical")
M["loc_middle"] = q.str.contains(r"middle|lingul")
M["loc_periph"] = q.str.contains(r"subpleural|peripheral|periph")
M["dependent"] = q.str.contains(r"dependent|hypoventil|gravit|posterior (?:segment|part|region|basal)")
M["regress"] = q.str.contains(r"regress|decreas|resolv|improv|partial|reduc|resorb|sequel")
M["hedge_q"] = q.str.contains(r"\?|possible|may be|likely|suspicious|cannot be exclud|compatible|consistent")
M["imp_only"] = (M.y == 1) & ~M.findings.str.lower().str.contains(r"ground|infiltrat|consolid|opacit|densit|crazy|pneumon|glass", regex=True)

# ---- negatives
spec = q.str.contains(r"infiltrat|opacit|ground|glass|consolid|densit|pneumon|crazy")
blanket = q.str.contains(r"normal|natural|unremarkable|clear|aerat|ventilat")
massdeny = q.str.contains(r"mass|nodul|lesion")
resolved = q.str.contains(r"resol|disappear|no longer|regress\w* complete|completely")
M["neg_type"] = np.select([(M.status == "absent") & resolved,
                           (M.status == "absent") & spec & massdeny,
                           (M.status == "absent") & spec,
                           (M.status == "absent"),
                           M.status == "unmentioned", M.status == "uncertain"],
                          ["absent_已消退", "absent_腫塊或浸潤合併否認句", "absent_明確否認浸潤", "absent_整體正常句", "unmentioned", "uncertain"], default="")


def unc_type(t):
    for k, r in (("毛玻璃字眼（ground-glass）", r"ground|glass"), ("浸潤字眼（infiltration）", r"infiltrat|pneumon"),
                 ("實質化字眼", r"consolid"), ("樹芽／小葉中心", R["tib"]), ("密度／opacity 字眼", r"densit|opacit"),
                 ("結節或腫塊", r"nodul|mass"), ("肺塌陷", r"atelect")):
        if re.search(r, t):
            return k
    return "其他"


M["unc_type"] = np.where(M.status == "uncertain", q.map(unc_type), "")

# ---- unreported keyword check (sentence level) for negatives
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural)\b"
KWO = r"ground.glass|frosted|infiltrat|consolidat|opacit|density increase|increased density|crazy|pneumon|tree.in.bud|budding"
MTNEG = r"(?:active )?(?:infiltrat\w*|opacit\w*|consolidat\w*)[^.]*\bor\b[^.]*(?:mass|lesion|nodul\w*|effusion|pneumothorax)[^.]*\b(?:is|are|was|were)\s+(?:detected|observed|seen|found)"


def kw_sent(txt, kw=KWO):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(txt)):
        if re.search(kw, s, re.I) and not re.search(NEG, s, re.I):
            out.append(s.strip())
    return " || ".join(out)


M["rep_kw"] = TXT.map(kw_sent)
M["mtneg"] = TXT.map(lambda t: kw_sent(t, MTNEG) != "")          # sentence-level, no negation word in the sentence
M["mtneg_q"] = M.quotes.map(lambda t: kw_sent(t.replace(" || ", ". "), MTNEG) != "")
NEGC = NEG[:-3] + r"|atypical|exclud\w*|differential|rule out|pandemic)\b"
M["covid_rep"] = TXT.map(lambda t: any(re.search(r"covid|corona|viral pneumon", s_, re.I) and not re.search(NEGC, s_, re.I)
                                       for s_ in re.split(r"(?<=[.;])\s+", str(t))))
M["atel_kw"] = TXT.str.lower().str.contains(r"atelect")
M["seq_kw"] = TXT.str.lower().str.contains(r"sequel|fibrot|band")
M["mosaic_kw"] = TXT.str.lower().str.contains(r"mosaic")
M["emph_kw"] = TXT.str.lower().str.contains(r"emphysem")



# ---- report structure (lo_supp2 logic) + comparison-only follow-up
fl = M.findings.str.lower()
M["no_lung_desc"] = ~fl.str.contains(r"lung|parenchym|aeration|ventilation|pulmonary (?:nodule|parench)", regex=True)
M["comparison"] = TXT.str.lower().str.contains(r"previous|compar|prior exam|in the current exam|regress|progress|no significant (?:change|difference)", regex=True)
M["follow_scan"] = ~M.index.str.contains(r"_a_\d+$", regex=True)
M["flen"] = M.findings.str.len()
M["neg_type2"] = np.select([M.neg_type.str.startswith("absent"), (M.status == "unmentioned") & M.no_lung_desc,
                            (M.status == "unmentioned") & M.comparison, M.status == "unmentioned", M.status == "uncertain"],
                           [M.neg_type, "unmentioned_報告未描述肺實質", "unmentioned_比較型追蹤報告", "unmentioned_其餘", "uncertain"], default="")
M["side2"] = np.where(M.side == "bilateral", "雙側", np.where(M.side.isin(["left", "right"]), "單側", "未寫"))

# ---- lineage checks (5 mm only)
LIN = []
def lin(item, path, ok, why):
    LIN.append({"項目": item, "路徑": path, "驗證": "通過" if ok else "失敗", "依據": why}); assert ok, (item, why)

md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
fo, fd = R5 + "/scores_train_oof_prob.csv", R5 + "/scores_dev_prob.csv"
so, sd = R5 + "/stack_radar5_owl3_oof_scores.csv", R5 + "/stack_radar5_owl3_dev_scores.csv"
lin("opt6 final 5 mm 分數檔", fo, md5(fo) == "9ce18fc8c44031bfa6256671f8174387", "md5 9ce18fc8… 與 redo5mm/atelectasis README 所指檔案一致（atel5_pure.py 產生）")
CH = json.load(open("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18/opt6/stack_eval/choice_v1.json"))
lin("肺浸潤不在 choice_v1 重堆疊清單", "choice_v1.json（只讀設定）", F not in CH, "final 的肺浸潤欄＝5 mm stack_radar5_owl3 經 Platt，無 extras")
Fo = pd.read_csv(fo, index_col="volume"); Fd = pd.read_csv(fd, index_col="volume")
So = pd.read_csv(so, index_col="volume"); Sd = pd.read_csv(sd, index_col="volume")
rho = min(Fo[F].corr(So.reindex(Fo.index)[F], "spearman"), Fd[F].corr(Sd.reindex(Fd.index)[F], "spearman"))
lin("final 肺浸潤＝Platt(5 mm stack)", so, rho > .99999, f"Spearman(final, stack)＝{rho:.6f}（單調轉換）")
lin("分數列只含 train／dev", fo, set(Fo.index) == set(M.index[M.split == "train"]) and set(Fd.index) == set(M.index[M.split == "dev"]),
    f"OOF {len(Fo)}＝train、dev {len(Fd)}＝dev（split.csv）")
RAD_B = ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"]; OWL_B = ["E2__sel__stdunit", "E3_late__sel__stdunit", "E0__sel__stdunit"]
BASE = {"radar:" + b: f"{A5}/heads/U3_radar_base/out5mm/{b}" for b in RAD_B}
BASE.update({"owl:" + b: f"{A5}/heads/U4_owl_probe/out5mm/{b}" for b in OWL_B})
for b in RAD_B:
    t = open(f"{A5}/heads/U3_radar_base/out5mm/logs/{b}.log").read()[:3000]
    lin(f"base radar:{b} 輸入", f"U3_radar_base/out5mm/logs/{b}.log", "radar5.h5" in t, "args h5=radar5.h5（5 mm 影像＋5 mm mask 上萃取的 RADAR+）")
for b in ("E0", "E2", "E3_late"):
    t = open(f"{A5}/heads/U4_owl_probe/out5mm/v6/logs/probe_{b}_max_unit.log").read()[:3000]
    lin(f"base owl:{b} 輸入", f"U4_owl_probe/out5mm/v6/logs/probe_{b}_max_unit.log", "emb_matrix_5mm.npz" in t, "matrix=emb_matrix_5mm.npz（5 mm 影像＋5 mm mask 上的 OWL 單元特徵）")
L0 = pd.read_csv(O + "/redo5mm/atelectasis/tables/lineage.csv")
lin("redo5mm 既有血統表", O + "/redo5mm/atelectasis/tables/lineage.csv", (L0["驗證"] == "通過").all(), f"{len(L0)} 列全部通過（vol5＝a5_prep boxcar、TS 在 5 mm 重跑、U3/U4/U5 輸入）")
t = open(A5 + "/src/a5_prep.py").read()
lin("vol5 模擬", A5 + "/src/a5_prep.py", "thick_slab" in t and "ft_cache" not in t.split("import argparse")[1], "boxcar 5 mm slab（det5mm thick_slab）；程式主體不讀 ft_cache／mask")
import nibabel as nib
rng = np.random.default_rng(7)
v5 = sorted(glob.glob(A5 + "/vol5/*.nii.gz")); pick = [v5[i] for i in rng.choice(len(v5), 30, replace=False)]
zs, same = [], []
for p in pick:
    mh = nib.load(A5 + "/features/masks/" + p.split("/")[-1]).header; vh = nib.load(p).header
    zs.append(float(mh.get_zooms()[2])); a, b = mh.get_data_shape(), vh.get_data_shape(); same.append(a[2] == b[2] and (a[:2] == b[:2] or (a[0] * 2 == b[0] and a[1] * 2 == b[1])))
lin("5 mm mask 抽查 30 例", A5 + "/features/masks", all(abs(z - 5) < 1e-3 for z in zs) and all(same), f"mask z 間距全部＝5.0 mm（{min(zs)}–{max(zs)}），z 層數與 vol5 相同、平面＝vol5 或其 2×2 binning {sum(same)}/30（legacy vol5 .nii.gz 為未 binning 版本）")
lab6 = pd.read_csv(A5 + "/heads/U5_opt6/data5mm/labels_traindev.csv", index_col="volume").reindex(M.index)[F]
lin("評估標籤＝5 mm 模型訓練標籤", "labels_disease18.csv vs U5 data5mm labels_traindev.csv", bool((lab6.fillna(-1).values == M.y.fillna(-1).values).all()), "v6 報告文字標籤，逐例相同")
pd.DataFrame(LIN).to_csv(FA + "/tables/A0_lineage.csv", index=False)

# ---- 5 mm scores
ids_tr = M.index[M.split == "train"]; ids_dv = M.index[M.split == "dev"]
S = pd.concat([Fo[FINDINGS], Fd[FINDINGS]]).reindex(ids)
assert S.notna().all().all()
for f in FINDINGS:
    M["s_" + f] = S[f]
M["s"] = M["s_" + F]
M["s_stack"] = pd.concat([So[F], Sd[F]]).reindex(ids)
fam = {}
for k, p in BASE.items():
    a = pd.read_csv(p + "/oof_scores.csv", index_col="volume")[F]; b = pd.read_csv(p + "/dev_scores.csv", index_col="volume")[F]
    M["b_" + k] = pd.concat([a, b]).reindex(ids)
    assert M["b_" + k].notna().all(), k
M["s_radar5"] = np.mean([logit(M["b_radar:" + b]) for b in RAD_B], 0)
M["s_owl5"] = np.mean([logit(M["b_owl:" + b]) for b in OWL_B], 0)
M.to_pickle(FA + "/work/master5.pkl")
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
print(M.shape, tr.y.notna().sum(), int(tr.y.sum()), "dev", dv.y.notna().sum(), int(dv.y.sum()))
print("5mm OOF", auroc(tr.y, tr.s), "stack", auroc(tr.y, tr.s_stack), "radar5", auroc(tr.y, tr.s_radar5), "owl5", auroc(tr.y, tr.s_owl5),
      "| dev", auroc(dv.y, dv.s))
print(tr[tr.y == 1].grp.value_counts()); print(tr[tr.y == 1].pattern.value_counts()); print(tr[tr.y == 1].side2.value_counts())
print(tr.neg_type2.value_counts()); print(pd.crosstab(tr.status, tr.y.fillna(-1)))
print(M.kernel.value_counts().head(12)); print(M.vendor.value_counts())
print(pd.DataFrame(LIN).to_string())
