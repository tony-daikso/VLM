#!/usr/bin/env python3
"""septal_5mm/E_combo（CPU，只用已存分數，不重訓任何元件）：小葉間隔增厚 3 類（陽性／灰區／陰性）組合堆疊。
元件（全部純 5 mm、已核對血統，唯讀）：
  列5 = D3_main arm C（D3_main/scores/oof_scores.csv、dev_scores.csv：C_p_*）
  列6 = D3_fusion e1_int_a_ALL（D3_fusion/work/pred_stack.pkl）
  MIL = E_MIL 選定 ens_imnet_opac+fib_opac（E_MIL/scores/E_MIL_scores_oof_dev.csv：mil_p_*；缺 patch 列 → 訓練折平均補＋缺失旗標，同 E_MIL）
  偵測頭 = E_dethead full5 held-out（train OOF）＋ refit_all dev（c1, c2, op；同 E_dethead e_eval.py 的堆疊輸入）
堆疊器：StandardScaler + multinomial LR(C=1)；輸入 = 每個機率元件的 log(P灰/P陰)、log(P陽/P陰)；偵測頭 = c1、c2、op（E_dethead 形式）；
  MIL 另加缺失旗標。train OOF = split.csv fold 巢狀 cross-fit（fold k 的堆疊器只用其他 fold 的 OOF 擬合），dev = 全部 train OOF 擬合一次。
  配方：class_weight ∈ {none（E_dethead）, balanced（E_MIL）}；形式 ∈ {plain, int（op 交互作用：X、s、X×s，s＝偵測頭 op 標準化）}。
  訓練標籤一律 G_full（D3_main 標準）；G_noCOVID 只重新標記評估（同 E_dethead / E_MIL）。
stages: sel（只用 train OOF；選擇規則：新設定 a/b/c 中 G_full OOF 陽 vs 陰 AUROC 最高）；dev（只一次，sentinel scores/dev_eval.done，所有預先指定設定都報）。
只寫 septal_5mm/E_combo/。test_locked、官方 valid 永不開啟。"""
import os, sys, json, glob, time, pickle
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
SEP = O + "/septal_5mm"
E = SEP + "/E_combo"
W, SCD, T, MD, LG = E + "/work", E + "/scores", E + "/tables", E + "/models", E + "/logs"
LABELS = SEP + "/D3_main/labels_septal_3class.csv"

sys.path.insert(0, SEP + "/D3_main/src")
import d3_common as D3C  # noqa: E402

FORBID = tuple(f for f in D3C.FORBID if f not in ("/septal_5mm/D3_greyvariants", "/septal_5mm/D3_fusion")) + (
    "/owl18/masks/", "quant_raw", "/thin", "_thin", "opt6/v6", "radar_probe", "owl_probe/full", "/ft_cache",
    "airway_emb_5mm", "airway_5mm_restack", "pbt_wall5", "septal_thickening_analysis", "/deprecated/", "q5p",
    "/fibrosis_mil/", "/fibrosis_mil_ts", "fibrosis_analysis", "/masks_thin", "test_locked", "valid_fixed")
# septal_5mm 內允許讀取的前綴（嚴格白名單：只讀列出的分數檔、標籤、評估工具）
READ_OK = tuple(SEP + p for p in (
    "/D3_main/labels_septal_3class.csv", "/D3_main/scores/oof_scores.csv", "/D3_main/scores/dev_scores.csv", "/D3_main/src/",
    "/D3_fusion/work/pred_stack.pkl", "/E_MIL/scores/E_MIL_scores_oof_dev.csv", "/E_MIL/tables/",
    "/E_dethead/models/full5/heldout_fold", "/E_dethead/models/refit_all/dev.csv", "/E_dethead/tables/",
    "/D3_greyvariants/src/", "/C_features/src/", "/C_features/work/master.pkl", "/B_labels/work/master_annot.pkl", "/E_combo"))
WRITE_OK = (E, "/tmp", "/dev", "/proc")


def install_guard():
    def _audit(ev, args):
        if ev != "open" or not args:
            return
        p = args[0]
        if isinstance(p, (bytes, os.PathLike)):
            p = os.fsdecode(p)
        if not isinstance(p, str):
            return
        for f in FORBID:
            if f in p:
                raise PermissionError(f"E_combo guard: forbidden path opened: {p}")
        ap = os.path.abspath(p)
        if ap.startswith(SEP) and not ap.startswith(READ_OK):
            raise PermissionError(f"E_combo guard: path outside read allowlist: {p}")
        mode = args[1] if len(args) > 1 else "r"
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(mode, int) and mode & (os.O_WRONLY | os.O_RDWR))
        if writing and ap.startswith(("/media/", os.path.expanduser("~"))) and not ap.startswith(WRITE_OK):
            raise PermissionError(f"E_combo guard: write outside E_combo refused: {p}")
    sys.addaudithook(_audit)


install_guard()
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
sys.path.insert(0, SEP + "/C_features/src")
import sc_common as sc  # noqa: E402
sys.path.insert(0, SEP + "/D3_greyvariants/src")
import gv_common as gv  # noqa: E402

stage = sys.argv[1]
NB = int(os.environ.get("EC_NB", 1000))
NJ = int(os.environ.get("EC_NJ", 6))
NEG, GREY, POS = 0, 1, 2
for d in (W, SCD, T, MD, LG):
    os.makedirs(d, exist_ok=True)


def lr(P, a, b, eps=1e-6):
    P = np.clip(P, eps, 1)
    return np.log(P[:, a]) - np.log(P[:, b])


def Z(P):
    return np.c_[lr(P, GREY, NEG), lr(P, POS, NEG)]


# ---------------- 資料（只取 train/dev 已標記列）
L = pd.read_csv(LABELS, index_col="volume")
L = L[L.split.isin(["train", "dev"]) & (L.y3_int >= 0)]
vols = L.index.values
y3 = L.y3_int.values.astype(float)
op = L.lung_opacity_v6.values.astype(float); age = L.age.values.astype(float)
pid = L.patient_id.values; fold = L.fold.values; split = L.split.values
TR, DV = split == "train", split == "dev"
Mg, Rg, Ag = gv.load_frame()
yG = pd.Series(gv.variant_labels(Mg, Rg, "G_noCOVID"), index=Mg.index).reindex(vols).values
yF = pd.Series(gv.variant_labels(Mg, Rg, "G_full"), index=Mg.index).reindex(vols).values
assert np.array_equal(yF, y3), "G_full (gv) != D3_main y3"
A = pd.read_pickle(SEP + "/B_labels/work/master_annot.pkl").reindex(vols)
assert (A.split.values == split).all()

D3 = pd.concat([pd.read_csv(SEP + "/D3_main/scores/oof_scores.csv", index_col="volume"),
                pd.read_csv(SEP + "/D3_main/scores/dev_scores.csv", index_col="volume")]).reindex(vols)
P5 = D3[["C_p_neg", "C_p_grey", "C_p_pos"]].values
PS = pd.read_pickle(SEP + "/D3_fusion/work/pred_stack.pkl")
P6 = PS["P"]["e1_int_a_ALL"][pd.Index(PS["vols"]).get_indexer(vols)]
EM = pd.read_csv(SEP + "/E_MIL/scores/E_MIL_scores_oof_dev.csv", index_col=0).reindex(vols)
PM = EM[["mil_p_neg", "mil_p_grey", "mil_p_pos"]].values
HF = []
for k in range(5):
    h = pd.read_csv(f"{SEP}/E_dethead/models/full5/heldout_fold{k}.csv", index_col="volume")
    assert (L.fold.reindex(h.index).values == k).all(), f"det fold mismatch {k}"
    HF.append(h)
HX = pd.concat(HF + [pd.read_csv(SEP + "/E_dethead/models/refit_all/dev.csv", index_col="volume")]).reindex(vols)[["c1", "c2", "op"]].values
assert np.isfinite(P5).all() and np.isfinite(P6).all() and np.isfinite(HX).all()
MISS = np.isnan(PM[:, 0])
INFO = {"n_train_lab": int(TR.sum()), "n_dev_lab": int(DV.sum()), "mil_missing_train": int((MISS & TR).sum()),
        "mil_missing_dev": int((MISS & DV).sum()), "counts_train": pd.Series(y3[TR]).value_counts().to_dict(),
        "counts_dev": pd.Series(y3[DV]).value_counts().to_dict(), "noCOVID_counts_train": pd.Series(yG[TR]).value_counts().to_dict()}
print(INFO, flush=True)

# ---------------- 設定
CFG = {  # name: (base, det, mil)
    "R1 列5＋偵測頭": ("5", True, False),
    "R2 列6＋MIL": ("6", False, True),
    "a 列6＋偵測頭": ("6", True, False),
    "b 列6＋MIL＋偵測頭": ("6", True, True),
    "c 列5＋偵測頭＋MIL": ("5", True, True),
}
VARIANTS = []
for n, (b, d, m) in CFG.items():
    for cw in ("none", "bal"):
        for form in (("plain", "int") if d else ("plain",)):
            VARIANTS.append((n, cw, form))
REF_R1 = "R1 列5＋偵測頭|none|plain"      # E_dethead 正式（目前最佳）
REF_R2 = "R2 列6＋MIL|bal|plain"          # E_MIL 正式
NEWCFG = ("a 列6＋偵測頭", "b 列6＋MIL＋偵測頭", "c 列5＋偵測頭＋MIL")


def key(v):
    return "|".join(v)


def build_X(cfg, trk):
    b, d, m = CFG[cfg[0]]
    parts = [Z(P5 if b == "5" else P6)]
    if m:
        fm = Z(PM); mu = np.nanmean(fm[trk], 0); fm[MISS] = mu
        parts += [fm, MISS[:, None].astype(float)]
    if d:
        parts.append(HX[:, :2])
    X = np.column_stack(parts)
    if d:
        if cfg[2] == "int":
            s = (HX[:, 2] - HX[trk, 2].mean()) / HX[trk, 2].std()
            X = np.column_stack([X, s, X * s[:, None]])
        else:
            X = np.column_stack([X, HX[:, 2]])
    return X


def fac(cw):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight=("balanced" if cw == "bal" else None), max_iter=5000))


def stack_oof(v):
    out = np.full((len(vols), 3), np.nan)
    for k in range(5):
        trk = TR & (fold != k); te = TR & (fold == k)
        X = build_X(v, trk)
        out[te] = fac(v[1]).fit(X[trk], y3[trk].astype(int)).predict_proba(X[te])
    return out


def stack_dev(v):
    X = build_X(v, TR)
    m = fac(v[1]).fit(X[TR], y3[TR].astype(int))
    return m, m.predict_proba(X)


def scores(P):
    return {"pn": lr(P, POS, NEG), "pg": lr(P, POS, GREY), "gn": lr(P, GREY, NEG),
            "pr": np.log(np.clip(P[:, 2], 1e-6, 1)) - np.log(np.clip(1 - P[:, 2], 1e-6, 1))}


def MET(yy):
    return [("M1", "陽性 vs 陰性（去灰區）【主】", "pn", (yy == 2), (yy == 0)),
            ("M1m", "M1 年齡配對 ±2 歲", "pn", (yy == 2), (yy == 0)),
            ("M2", "陽性 vs 灰區", "pg", (yy == 2), (yy == 1)),
            ("M3", "陽性 vs（灰區＋陰性）", "pr", (yy == 2), np.isin(yy, [0, 1])),
            ("M4", "灰區 vs 陰性", "gn", (yy == 1), (yy == 0)),
            ("M5", "肺浸潤陽性層：陽性 vs 陰性", "pn", (yy == 2) & (op == 1), (yy == 0) & (op == 1)),
            ("M6", "肺浸潤陰性層：陽性 vs 陰性", "pn", (yy == 2) & (op == 0), (yy == 0) & (op == 0))]


def subgroup_mets(yy):  # 定義同 E_MIL emil_eval.py
    P = yy == 2; N = yy == 0
    side = A.side.fillna("").values; sev = A.sev.fillna("").values; grp = A.grp.fillna("").values
    return [("S_focal", "局部字眼（focal）陽性 vs 全部陰性", "pn", P & A.focal.fillna(False).values.astype(bool), N),
            ("S_unilat", "單側（左或右）陽性 vs 全部陰性", "pn", P & np.isin(side, ["left", "right"]), N),
            ("S_bilat", "雙側陽性 vs 全部陰性", "pn", P & (side == "bilateral"), N),
            ("S_mild", "輕度字眼陽性 vs 全部陰性", "pn", P & (sev == "輕度字眼"), N),
            ("S_ggo", "間隔增厚＋同句 GGO 陽性 vs 全部陰性", "pn", P & (grp == "間隔增厚＋同句 GGO"), N),
            ("S_crazy", "碎石路徑陽性 vs 全部陰性", "pn", P & (grp == "碎石路徑"), N),
            ("S_pg_op", "肺浸潤陽性層：陽性 vs 灰區", "pg", P & (op == 1), (yy == 1) & (op == 1)),
            ("S_covidgrey", "陽性 vs COVID／病毒性灰區", "pg", P, (yy == 1) & Rg.reindex(vols)["C"].fillna(False).values.astype(bool))]


def evaluate(rows, models, refs, yy, tag, seed, mets):
    r_ = np.where(rows)[0]
    Wb = sc.boot_weights(pid[r_], NB, seed).astype(float)
    out = []
    for mid, mname, k, pr, nr in mets:
        y = np.where(pr[r_], 1.0, np.where(nr[r_], 0.0, np.nan))
        if mid == "M1m":
            f = lambda s, w: sc.matched_wauc(y, s, age[r_], 2, w)  # noqa: E731
        else:
            f = lambda s, w: sc.wauc(y, s, w)  # noqa: E731
        S = {n: scores(P[r_])[k] for n, P in models.items()}
        pts = {n: f(s, None) for n, s in S.items()}
        bs = {n: np.array(Parallel(n_jobs=NJ)(delayed(f)(s, Wb[i]) for i in range(NB))) for n, s in S.items()}
        for n in models:
            row = {"資料": tag, "指標": mid, "指標名稱": mname, "模型": n, "AUROC": round(pts[n], 4),
                   "lo": round(np.nanpercentile(bs[n], 2.5), 4), "hi": round(np.nanpercentile(bs[n], 97.5), 4),
                   "n_陽": int(np.nansum(y == 1)), "n_陰": int(np.nansum(y == 0))}
            for rn, rr in refs.items():
                if rr != n:
                    d = bs[n] - bs[rr]
                    row[f"Δ_{rn}"] = round(pts[n] - pts[rr], 4)
                    row[f"Δ_{rn}_lo"] = round(np.nanpercentile(d, 2.5), 4); row[f"Δ_{rn}_hi"] = round(np.nanpercentile(d, 97.5), 4)
            out.append(row)
        print(tag, mid, {n: round(v, 4) for n, v in pts.items() if not n.endswith("|int") or True}, flush=True)
    return out


REFS = {"vs列5＋偵測頭": REF_R1, "vs列6": "列6 e1_int_a_ALL（原始）", "vs列6＋MIL": REF_R2}


def run_eval(Pd, rows, tagp, seed0):
    models = {"列5 arm C（原始）": P5, "列6 e1_int_a_ALL（原始）": P6, **Pd}
    o1 = evaluate(rows, models, REFS, y3, f"{tagp} G_full", seed0, MET(y3))
    rG = rows & ~np.isnan(yG)
    o2 = evaluate(rG, models, REFS, yG, f"{tagp} G_noCOVID", seed0 + 1, MET(yG))
    o3 = evaluate(rows, models, REFS, y3, f"{tagp} G_full 子群", seed0 + 2, subgroup_mets(y3))
    o4 = evaluate(rG, models, REFS, yG, f"{tagp} G_noCOVID 子群", seed0 + 3, subgroup_mets(yG)[:3])
    return o1, o2, o3, o4


def save_scores(Pd, rows, fn):
    sv = pd.DataFrame(index=vols[rows])
    for n, P in Pd.items():
        for j, c in enumerate(["neg", "grey", "pos"]):
            sv[f"{n}|p_{c}"] = P[rows, j]
    sv["split"] = split[rows]; sv["y3"] = y3[rows]; sv["y_noCOVID"] = yG[rows]
    sv.to_csv(fn)


if stage == "sel":
    t0 = time.time()
    Poof = {key(v): stack_oof(v) for v in VARIANTS}
    print("stacks done", round(time.time() - t0), flush=True)
    pickle.dump({"P": Poof, "vols": vols}, open(W + "/oof_stacks.pkl", "wb"))
    # ---- 重現檢查（OOF）
    yb = np.where(y3 == 2, 1.0, np.where(y3 == 0, 0.0, np.nan))
    ED = pd.read_csv(SEP + "/E_dethead/tables/oof5_eval_scores.csv", index_col="volume").reindex(vols[TR])["C＋head 堆疊"].values
    me = lr(Poof[REF_R1][TR], POS, NEG)
    EMs = EM[["stackF_p_neg", "stackF_p_grey", "stackF_p_pos"]].values
    rep = [{"檢查": "R1 列5＋偵測頭 vs E_dethead C＋head 堆疊（train OOF）", "max|Δscore|": float(np.nanmax(np.abs(me - ED))),
            "AUROC_本次": sc.wauc(yb[TR], me), "AUROC_原始": sc.wauc(yb[TR], ED)},
           {"檢查": "R2 列6＋MIL vs E_MIL stackF（train OOF）", "max|Δscore|": float(np.nanmax(np.abs(Poof[REF_R2][TR] - EMs[TR]))),
            "AUROC_本次": sc.wauc(yb[TR], lr(Poof[REF_R2][TR], POS, NEG)), "AUROC_原始": sc.wauc(yb[TR], lr(EMs[TR], POS, NEG))}]
    pd.DataFrame(rep).to_csv(T + "/t0_repro_oof.csv", index=False); print(rep, flush=True)
    # ---- 選擇（只看 G_full train OOF M1）
    m1 = {k: sc.wauc(yb[TR], lr(P[TR], POS, NEG)) for k, P in Poof.items()}
    cand = {k: v for k, v in m1.items() if k.split("|")[0] in NEWCFG}
    chosen = max(cand, key=cand.get)
    json.dump({"chosen_new": chosen, "chosen_M1_oof": cand[chosen], "ref_R1_M1_oof": m1[REF_R1], "all_M1_oof": m1,
               "rule": "train OOF G_full 陽 vs 陰 AUROC 最高（新設定 a/b/c × 配方 none/bal × 形式 plain/int）；dev 只在本檔寫入後評一次，所有設定皆報",
               "info": INFO, "time": time.strftime("%F %T")},
              open(T + "/selection.json", "w"), indent=1, ensure_ascii=False, default=str)
    print("chosen", chosen, round(cand[chosen], 4), "R1", round(m1[REF_R1], 4), flush=True)
    rows = TR
    o1, o2, o3, o4 = run_eval(Poof, rows, "train OOF", 0)
    pd.DataFrame(o1).to_csv(T + "/t1_oof_G_full.csv", index=False)
    pd.DataFrame(o2).to_csv(T + "/t2_oof_G_noCOVID.csv", index=False)
    pd.DataFrame(o3 + o4).to_csv(T + "/t3_oof_subgroups.csv", index=False)
    save_scores(Poof, TR, SCD + "/E_combo_scores_oof.csv")
    print("sel DONE", round(time.time() - t0), flush=True)

elif stage == "dev":
    flag = SCD + "/dev_eval.done"
    assert os.path.exists(T + "/selection.json"), "run sel first"
    assert not os.path.exists(flag), "dev evaluated once already"
    open(flag, "w").write("started " + time.strftime("%F %T"))
    Poof = pickle.load(open(W + "/oof_stacks.pkl", "rb"))["P"]
    Pdev = {}
    import joblib
    for v in VARIANTS:
        m, P = stack_dev(v)
        joblib.dump({"model": m, "variant": v, "inputs": "Z(base)[,Z(MIL)補平均,缺失旗標][,c1,c2][,op | s,X×s]",
                     "mil_mu": np.nanmean(Z(PM)[TR], 0), "op_mean_sd": (HX[TR, 2].mean(), HX[TR, 2].std())},
                    f"{MD}/stack_{key(v).replace('|', '_').replace(' ', '_')}_full_train.joblib")
        Pdev[key(v)] = np.where(DV[:, None], P, Poof[key(v)])
    yb = np.where(y3 == 2, 1.0, np.where(y3 == 0, 0.0, np.nan))
    ED = pd.read_csv(SEP + "/E_dethead/tables/dev_once_eval_scores.csv", index_col="volume").reindex(vols[DV])["C＋head 堆疊"].values
    me = lr(Pdev[REF_R1][DV], POS, NEG)
    EMs = EM[["stackF_p_neg", "stackF_p_grey", "stackF_p_pos"]].values
    rep = [{"檢查": "R1 列5＋偵測頭 vs E_dethead C＋head 堆疊（dev）", "max|Δscore|": float(np.nanmax(np.abs(me - ED))),
            "AUROC_本次": sc.wauc(yb[DV], me), "AUROC_原始": sc.wauc(yb[DV], ED)},
           {"檢查": "R2 列6＋MIL vs E_MIL stackF（dev）", "max|Δscore|": float(np.nanmax(np.abs(Pdev[REF_R2][DV] - EMs[DV]))),
            "AUROC_本次": sc.wauc(yb[DV], lr(Pdev[REF_R2][DV], POS, NEG)), "AUROC_原始": sc.wauc(yb[DV], lr(EMs[DV], POS, NEG))}]
    pd.DataFrame(rep).to_csv(T + "/t4_repro_dev.csv", index=False); print(rep, flush=True)
    o1, o2, o3, o4 = run_eval(Pdev, DV, "dev", 10)
    pd.DataFrame(o1).to_csv(T + "/t5_dev_G_full.csv", index=False)
    pd.DataFrame(o2).to_csv(T + "/t6_dev_G_noCOVID.csv", index=False)
    pd.DataFrame(o3 + o4).to_csv(T + "/t7_dev_subgroups.csv", index=False)
    save_scores(Pdev, TR | DV, SCD + "/E_combo_scores_oof_dev.csv")
    open(flag, "a").write("\ndone " + time.strftime("%F %T"))
    print("dev DONE", flush=True)
