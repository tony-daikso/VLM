#!/usr/bin/env python3
"""RADAR-only, pure 5 mm reference for the HoloCT-8B zero-shot comparison (CT-RATE dev, 18 classes).  CPU only.

Models
  RADAR-5mm  = stack_radar5 (17 classes) + U6 R4-5mm (lung nodule).
     stack_radar5: per-finding nested LR stacker over the 5 all5mm U3 RADAR bases (lin_gate, mlp_gate, shared_mlp,
       organ_attn, xgb).  Code = redo5mm/atelectasis/src/atel5_pure.py step A (same GRID kind same/all x C .01/.1/1,
       StandardScaler + LR class-balanced, fold-nested OOF on split.csv folds, setting by nested-OOF macro AUROC, dev =
       full-train refit), with the 3 OWL bases removed.  Training labels = U5 data5mm/labels_traindev.csv (v6), the same
       as stack_radar5_owl3.  dev labels are never used for fitting or selection.
     R4-5mm: all5mm/heads/U6_stacks/out5mm/R4/dev_scores.csv; A = P(any nodule), B = P(definite nodule).
  opt6 final 5 mm (full-system reference) = redo5mm/atelectasis/opt6_5mm/final/scores_dev_prob.csv.
Metrics (dev 2,384): per-class AUROC (ties 0.5), patient-level bootstrap 95% CI, age-matched AUROC (|age diff| <= 2 y,
ties 0.5; = atel5_pure.py AgeM = holoct_eval.age_matched_auc) with CI; functions imported from holoct_eval.py.
Lineage of every input is asserted in code and written to lineage.csv.  test_locked / official valid never read.
"""
import json, os, pickle, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import holoct_eval as HE  # noqa: E402
import holoct_prompts as HP  # noqa: E402

O = "/media/daikso/Tony/CT-rate/owl18"
A5 = O + "/all5mm"
OUT = O + "/holoct_eval/ref_radar5mm"
sys.path.insert(0, O + "/atelectasis_analysis/src")
from at_common import auroc, logit, FINDINGS  # noqa: E402

assert set(FINDINGS) == set(HP.DISEASE_KEYS), "finding set differs"
NJ = int(os.environ.get("NJ", "2"))
NB, NB_AGE = 1000, 1000
RAD_B = ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"]
BASES = [("radar:" + b, f"{A5}/heads/U3_radar_base/out5mm/{b}") for b in RAD_B]
R4 = f"{A5}/heads/U6_stacks/out5mm/R4"
OPT6 = f"{O}/redo5mm/atelectasis/opt6_5mm/final/scores_dev_prob.csv"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


SP = pd.read_csv(O + "/split.csv", index_col="volume")
SP = SP[SP.split.isin(["train", "dev"])]
vols = SP.index.values
assert len(vols) == 23868
trm = (SP.split == "train").values; dvm = (SP.split == "dev").values
fold = np.where(trm, SP.fold.fillna(-1).values, -1).astype(int)
Y6 = pd.read_csv(f"{A5}/heads/U5_opt6/data5mm/labels_traindev.csv", index_col="volume").reindex(vols)[FINDINGS].values.astype(float)
dev_ids = [l.strip() for l in open(O + "/holoct_eval/ids_dev.txt") if l.strip()]
assert set(dev_ids) == set(vols[dvm]), "ids_dev.txt != split.csv dev"
for bad in ("test_locked", "valid_"):
    assert not any(bad in v for v in vols), bad

LIN = []


def lin(item, path, ok, note):
    LIN.append({"項目": item, "路徑": path, "驗證": "通過" if ok else "不通過", "依據": note})
    assert ok, f"lineage check failed: {item} {note}"


def grep_line(path, needle):
    for i, l in enumerate(open(path, errors="ignore"), 1):
        if needle in l:
            return i, l.strip()[:200]
    return None, None


# ------------------------------------------------------------------ lineage
pr = open(f"{A5}/src/a5_prep.py").read()
n, l = grep_line(f"{A5}/src/a5_prep.py", "def slab_matrix")
lin("vol5（唯一碰薄切的步驟）", f"all5mm/src/a5_prep.py:{n}", "ft_cache" not in pr and "slab_matrix" in pr and "T_MM, FINE = 5.0, 0.5" in pr,
    "原始 CT → 5 mm boxcar slab（T_MM=5.0）；檔案不含 ft_cache")
n, l = grep_line(f"{A5}/features/nano5_logs/logs/main_482364_s0.log", "thin=False")
lin("5 mm mask＋RADAR 特徵萃取", f"all5mm/features/nano5_logs/logs/main_482364_s0.log:{n}", n is not None, l or "")
lin("radar5.h5", "all5mm/features/radar5/ctrate_radar5.h5", os.path.realpath(f"{A5}/features/radar5/ctrate_radar5.h5") == os.path.realpath(f"{A5}/features/radar5.h5"),
    "ctrate_radar5.h5 是 ../radar5.h5 的 symlink（md5 0235ffb4…）")
for b, p in BASES:
    o = pd.read_csv(p + "/oof_scores.csv"); d = pd.read_csv(p + "/dev_scores.csv")
    ok = (set(o.volume) == set(vols[trm])) and (set(d.volume) == set(vols[dvm])) and (o.set_index("volume").reindex(vols[trm]).fold.values == fold[trm]).all()
    nm = b.split(":")[1]
    t = open(f"{A5}/heads/U3_radar_base/out5mm/logs/{nm}.log").read()[:3000]
    ok2 = "radar5.h5" in t and "'organs': 'rule'" in t
    lin(f"U3 base {nm}", f"U3_radar_base/out5mm/logs/{nm}.log:1", ok and ok2, f"args h5=radar5.h5、organs=rule；OOF {len(o)}/dev {len(d)}，fold＝split.csv")
cfg = json.load(open(f"{A5}/heads/U6_stacks/out5mm/u6_cfg.json"))
lin("U6 R4 設定", "U6_stacks/out5mm/u6_cfg.json", cfg["preset"] == "5mm" and cfg["radar_h5"].endswith("radar5/ctrate_radar5.h5")
    and cfg["radar_root"].endswith("U3_radar_base/out5mm") and cfg["opt6_runs"].endswith("U5_opt6/out5mm"),
    "preset 5mm；radar_h5＝radar5；radar_root＝U3 out5mm；opt6_runs＝U5 out5mm")
meta = json.load(open(R4 + "/meta.json"))
radar_only = all(f.startswith(("radar:", "nod_rflat", "lin_r_")) for f in meta["features"])
lin("U6 R4 特徵", "U6_stacks/out5mm/R4/meta.json", meta["blocks"] == "base_radar+opt6_radar+emb_radar" and radar_only,
    "18 個輸入：5 個 U3 RADAR base＋9 個 U5 nod_rflat*（head rflat＝只用 RADAR）＋lin_r（radar5 emb）")
for r in cfg["opt6_runs_used"]["opt6_radar"]:
    m = json.load(open(f"{A5}/heads/U5_opt6/out5mm/{r}/meta.json"))
    lin(f"U5 {r}", f"U5_opt6/out5mm/{r}/meta.json", m["head"] == "rflat" and m["tasks"] == ["lung_nodule"], "head=rflat（RADAR only）")
n, l = grep_line(f"{A5}/heads/U5_opt6/src/run5mm.sh", "RADAR5=${RADAR5:-")
lin("U5 RADAR 輸入", f"U5_opt6/src/run5mm.sh:{n}", n is not None and "features/radar5.h5" in l, l or "")
n, l = grep_line(f"{A5}/heads/U6_stacks/logs/5mm_emb.log", "ctrate_radar5.h5")
lin("U6 lin_r emb 輸入", f"U6_stacks/logs/5mm_emb.log:{n}", n is not None, "radar_h5=all5mm/features/radar5/ctrate_radar5.h5")
aux = pd.read_csv(f"{A5}/heads/U5_opt6/data5mm/opt6_aux_traindev.csv", nrows=1).columns.tolist()
lin("U5 aux", "U5_opt6/data5mm/opt6_aux_traindev.csv", not [c for c in aux if c.startswith(("d_", "a_", "q_", "feat"))],
    "status／nod_mm／pe／at／fs（報告衍生）＋廠牌／kernel，無影像特徵")
n, l = grep_line(f"{O}/nodule3/src/n3_labels.py", "report-based")
lin("R4 nodule3 標籤", f"nodule3/src/n3_labels.py:{n}", n is not None, "報告（v6 LLM 抽取）衍生的三類標籤")
r4d = pd.read_csv(R4 + "/dev_scores.csv"); r4o = pd.read_csv(R4 + "/oof_scores.csv")
lin("R4 列", R4, set(r4d.volume) == set(vols[dvm]) and set(r4o.volume) == set(vols[trm]), f"OOF {len(r4o)}/dev {len(r4d)}")
o6 = pd.read_csv(OPT6)
n, l = grep_line(f"{O}/redo5mm/atelectasis/README.md", "純 5 mm 血統")
lin("opt6 final 5 mm", "redo5mm/atelectasis/opt6_5mm/final/scores_dev_prob.csv", set(o6.volume) == set(vols[dvm]) and n is not None,
    "atel5_pure.py 產生；README 第 1 節逐項血統驗證（tables/lineage.csv）")
log("lineage ok", len(LIN))


# ------------------------------------------------------------------ stack_radar5 (atel5_pure step A, RADAR bases only)
def read_scores(p, cols):
    o = pd.read_csv(p + "/oof_scores.csv").drop(columns=["fold"], errors="ignore").set_index("volume")
    d = pd.read_csv(p + "/dev_scores.csv").set_index("volume")
    return pd.concat([o, d]).reindex(vols)[cols]


Z = np.stack([logit(read_scores(p, FINDINGS).values.astype(float)) for _, p in BASES], 1)    # [N, 5, 18]
assert not np.isnan(Z).any()
GRID = [dict(kind=k, C=c) for k in ("same", "all") for c in (0.01, 0.1, 1.0)]


def fit_lr(X, y, C):
    ok = ~np.isnan(y)
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[ok], y[ok])


def feats(Zr, f, kind):
    return Zr[:, :, f] if kind == "same" else Zr.reshape(len(Zr), -1)


def macro(Y, P):
    return float(np.nanmean([auroc(Y[:, f], P[:, f]) for f in range(Y.shape[1])]))


tr = np.where(trm)[0]; dv = np.where(dvm)[0]; F_tr = fold[tr]; folds = sorted(set(F_tr))
Zo, Zd, Yo = Z[tr], Z[dv], Y6[tr]
nested = {}; grid_rows = []
for si, c in enumerate(GRID):
    jobs = [(k, f) for k in folds for f in range(18)]
    fitted = Parallel(n_jobs=NJ)(delayed(fit_lr)(feats(Zo, f, c["kind"])[F_tr != k], Yo[F_tr != k, f], c["C"]) for k, f in jobs)
    Pn = np.full(Yo.shape, np.nan)
    for (k, f), m in zip(jobs, fitted):
        Pn[F_tr == k, f] = m.predict_proba(feats(Zo, f, c["kind"])[F_tr == k])[:, 1]
    nested[si] = (Pn, dict(zip(jobs, fitted))); grid_rows.append({**c, "nested_oof_macro": macro(Yo, Pn)})
    log("stack setting", c, round(grid_rows[-1]["nested_oof_macro"], 4))
si = int(np.argmax([r["nested_oof_macro"] for r in grid_rows])); c = GRID[si]
stk_o = nested[si][0]
full = Parallel(n_jobs=NJ)(delayed(fit_lr)(feats(Zo, f, c["kind"]), Yo[:, f], c["C"]) for f in range(18))
stk_d = np.stack([m.predict_proba(feats(Zd, f, c["kind"]))[:, 1] for f, m in enumerate(full)], 1)
os.makedirs(OUT + "/models", exist_ok=True)
pickle.dump({"setting": c, "grid": grid_rows, "fold_models": nested[si][1], "full_models": dict(zip(FINDINGS, full)), "bases": BASES,
             "train_labels": "U5_opt6/data5mm/labels_traindev.csv (v6)"}, open(OUT + "/models/stack_radar5_5mm.pkl", "wb"))
pd.DataFrame(grid_rows).to_csv(OUT + "/stack_radar5_grid.csv", index=False)
for nm, P, rows in (("oof", stk_o, tr), ("dev", stk_d, dv)):
    d = pd.DataFrame(P, columns=FINDINGS); d.insert(0, "volume", vols[rows])
    if nm == "oof":
        d.insert(1, "fold", F_tr)
    d.to_csv(f"{OUT}/stack_radar5_{nm}_scores.csv", index=False, float_format="%.6f")
log("stack_radar5 setting", c, "nested OOF macro", round(grid_rows[si]["nested_oof_macro"], 4))

# ------------------------------------------------------------------ ref files (holoct_eval --ref format: volume + disease keys)
dvv = vols[dvm]
R4d = r4d.set_index("volume").reindex(dvv)
ref = pd.DataFrame(stk_d, columns=FINDINGS, index=dvv)
ref["stack_lung_nodule"] = ref["lung_nodule"]
ref["lung_nodule"] = R4d["A"].values          # v6 binary nodule = any nodule -> R4 A
ref["R4_A"] = R4d["A"].values; ref["R4_B"] = R4d["B"].values
ref.index.name = "volume"
ref.reset_index().to_csv(OUT + "/ref_scores.csv", index=False, float_format="%.6f")
o6d = o6.set_index("volume").reindex(dvv)[FINDINGS]
o6d.index.name = "volume"
o6d.reset_index().to_csv(OUT + "/ref_opt6_final_5mm.csv", index=False, float_format="%.6f")

# ------------------------------------------------------------------ metrics on dev
V61 = pd.read_csv(O + "/labels_disease18_v6_1.csv", index_col="volume").reindex(dvv)[FINDINGS]
V6 = pd.read_csv(O + "/holoct_eval/data_dev5mm/dev_labels.csv", index_col="case_id").reindex(dvv)
age = SP.loc[dvv, "age"].values.astype(float); pid = SP.loc[dvv, "patient_id"].astype(str).values
boot = HE.Boot(pid, NB, seed=0)
ndiff = {f: int(((V61[f].values != V6[f].values) & ~(np.isnan(V61[f].values.astype(float)) & np.isnan(V6[f].values.astype(float)))).sum()) for f in FINDINGS}
log("v6_1 vs v6 dev label differences", ndiff)
MODELS = {"RADAR-5mm": ref, "opt6 final 5mm": o6d}
rows = []
for lab_name, LAB in (("v6_1", V61), ("v6", V6)):
    for f in FINDINGS:
        y = pd.to_numeric(LAB[f], errors="coerce").values.astype(float)
        y[~np.isin(y, [0, 1])] = np.nan
        cols = [("RADAR-5mm", f)] + ([("RADAR-5mm", "stack_lung_nodule"), ("RADAR-5mm", "R4_B")] if f == "lung_nodule" else []) + [("opt6 final 5mm", f)]
        for mn, col in cols:
            s = MODELS[mn][col].values.astype(float)
            r = HE.metric(y, s, age, boot, NB_AGE)
            rows.append({"labels": lab_name, "disease": f, "zh": HP.DISEASE_ZH[f], "model": mn, "col": col, **r})
        log(lab_name, f)
M = pd.DataFrame(rows)
M.to_csv(OUT + "/metrics_dev.csv", index=False)

# nodule tasks T1-T5 (holoct_eval definitions) with dev_labels.csv
cm = {"nodule_cls": "nod_cls_v3", "nodule_status": "nod_status_v6", "nodule_deny": "nod_absent_deny_nodule"}
L, found = HE.load_labels([O + "/holoct_eval/data_dev5mm/dev_labels.csv"], cm)
L = L.reindex(dvv)
Y = HE.nodule_targets(L)
nod = []
for tid, tname, kind in HE.NODULE_TASKS:
    for mn, col in (("R4-5mm", "R4_A"), ("R4-5mm", "R4_B"), ("stack_radar5", "stack_lung_nodule")):
        r = HE.metric(Y[tid].astype(float), ref[col].values.astype(float), age, boot, NB_AGE)
        nod.append({"task": tid, "task_name": tname, "model": f"{mn} ({col})", **r})
    r = HE.metric(Y[tid].astype(float), o6d["lung_nodule"].values.astype(float), age, boot, NB_AGE)
    nod.append({"task": tid, "task_name": tname, "model": "opt6 final 5mm (lung_nodule)", **r})
NOD = pd.DataFrame(nod); NOD.to_csv(OUT + "/metrics_nodule_dev.csv", index=False)
pd.DataFrame(LIN).to_csv(OUT + "/lineage.csv", index=False)


# ------------------------------------------------------------------ table.md
def f3(r, k="auroc", lo="lo", hi="hi"):
    return HE.fmt_ci(r, k, lo, hi)


md = ["# RADAR-only 純 5 mm 對照：CT-RATE dev 18 類 AUROC\n",
      f"日期 2026-11-23｜dev {len(dvv)} 例（= holoct_eval/ids_dev.txt）｜bootstrap 以病人為單位 {NB} 次（seed 0，同 holoct_eval.Boot）；"
      f"年齡配對＝陽性只和年齡差 ≤ 2 歲的陰性比、平手 0.5（同 atel5_pure.py AgeM / holoct_eval.age_matched_auc），CI {NB_AGE} 次。test_locked／官方 valid 未讀。\n",
      "- **RADAR-5mm**＝stack_radar5（5 個 U3 RADAR base 的巢狀 LR stacker，atel5_pure.py 步驟 A 邏輯去掉 3 個 OWL base）17 類＋**R4-5mm**（肺結節，A＝P(任何結節)）。",
      f"  - stack_radar5 選到的設定：{c}，train 巢狀 OOF macro {grid_rows[si]['nested_oof_macro']:.4f}（v6 標籤）。dev 只用來評估。",
      "- **opt6 final 5mm**＝redo5mm/atelectasis/opt6_5mm/final/scores_dev_prob.csv（RADAR＋OWL 全系統，校準後）。\n"]
for lab_name in ("v6_1", "v6"):
    S = M[M.labels == lab_name]
    md.append(f"## 18 類（{lab_name} 二元標籤）\n")
    md.append("| 疾病 | 陽/陰 | RADAR-5mm AUROC [95% CI] | RADAR-5mm 年齡配對 [95% CI] | opt6 final 5mm AUROC [95% CI] | opt6 final 5mm 年齡配對 [95% CI] |")
    md.append("|---|---|---|---|---|---|")
    for f in FINDINGS:
        a = S[(S.disease == f) & (S.model == "RADAR-5mm") & (S.col == f)].iloc[0]
        b = S[(S.disease == f) & (S.model == "opt6 final 5mm")].iloc[0]
        md.append(f"| {HP.DISEASE_ZH[f]}{'（R4 A）' if f == 'lung_nodule' else ''} | {a.n_pos}/{a.n_neg} | {f3(a)} | {f3(a, 'age_matched', 'am_lo', 'am_hi')} | {f3(b)} | {f3(b, 'age_matched', 'am_lo', 'am_hi')} |")
    ra = S[(S.model == "RADAR-5mm") & (S.col == S.disease)]
    ob = S[S.model == "opt6 final 5mm"]
    md.append(f"| **macro（18 類）** | | **{ra.auroc.mean():.3f}** | **{ra.age_matched.mean():.3f}** | **{ob.auroc.mean():.3f}** | **{ob.age_matched.mean():.3f}** |")
    for col, nm in (("stack_lung_nodule", "肺結節：stack_radar5 自己的欄"), ("R4_B", "肺結節：R4 B（P(確定)）")):
        x = S[S.col == col].iloc[0]
        md.append(f"| {nm} | {x.n_pos}/{x.n_neg} | {f3(x)} | {f3(x, 'age_matched', 'am_lo', 'am_hi')} | | |")
    md.append("")
md.append("## 肺結節任務（holoct_eval T1–T5 定義；dev_labels.csv）\n")
md.append("| 任務 | 模型 | 陽/陰 | AUROC [95% CI] | 年齡配對 [95% CI] |")
md.append("|---|---|---|---|---|")
for _, r in NOD.iterrows():
    md.append(f"| {r.task_name} | {r.model} | {r.n_pos}/{r.n_neg} | {f3(r)} | {f3(r, 'age_matched', 'am_lo', 'am_hi')} |")
md.append("\n## 血統驗證（程式內 assert，全部通過；lineage.csv）\n")
md.append("| 項目 | 位置 | 依據 |")
md.append("|---|---|---|")
for x in LIN:
    md.append(f"| {x['項目']} | {x['路徑']} | {x['依據'].replace('|', '/')} |")
md.append(f"\nv6_1 對 v6 的 dev 標籤差異（例數）：{json.dumps({HP.DISEASE_ZH[k]: v for k, v in ndiff.items() if v}, ensure_ascii=False)}\n")
open(OUT + "/table.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
log("done")
