#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm — I_mil agent C：MIL（食道下段→胃的一串 3D 小塊＋注意力合併）的評估與合併。

輸入（全部 5 mm 血統）
  - A_baseline/baseline_scores.csv（split、fold、label、score、age；fold 一律用這份）、A_baseline/work/strata_cols.csv
  - B_quant/quant_oof.csv（s_gbm、patient_id＝bootstrap 群組）、C_cnn/cnn_oof.csv、cnn_dev.csv、C_cnn/work/crops_meta.csv（z_cov、eso_vox）
  - MIL 分數：--scores（預設 I_mil/scores/*.csv；只收表頭含 score_logit 的檔）
        欄位 case_id, split, fold, score_logit；同一 case 多列（多 seed／dev 的 5 個 fold 模型）→ logit 取平均。
        train 列的 fold 必須等於 A 的 fold（OOF）。必須涵蓋 train 21,484＋dev 2,384 全部病例，不可有 test_locked。
        （= i_b_mil.py 的 oof_fold<k>.csv、oof_f0_1_2_3_4.csv、dev_scores.csv；完全重複的列先去掉；log_*/strata_* 無 score_logit 自動略過）
  - 注意力：--attn（預設 I_mil/scores/*attn*.csv*）長表 case_id, patch_idx, attn[, inst_logit]（= i_b_mil.py att_long；patch_idx＝bag 的 K 槽位）；
        同 (case,patch) 多列取平均，每例重新正規化成總和 1。
  - bag 座標：--coords（預設 I_mil/bags/**/coords*.npy）= i_a_bags.py 的 coords_<tag>.npy (N,K,16) ＋ 同目錄 bags_meta_<tag>.csv
        （volume、row、ok、flag、anchor_slab、cx、cy、z_cov、vol_path）；dz＝z_rel_eso_mm（小塊中心相對食道最低 slab，mm，+＝頭側）。
        也接受長表 csv：case_id, patch, x, y, z（vol5 voxel 索引）, dz_mm。
評估：指標函式逐字複製自 D_fusion/src/d_fusion.py（列順序、bootstrap seed 相同 → 三方的點估計與 CI 跟 D_fusion 一模一樣）。
融合 = D_fusion：logit 輸入、LogisticRegression(C=1.0)、OOF 逐 fold 用其他 fold 的 OOF 列、dev 用全 train OOF。
test_locked 不讀（只讀 id 清單做斷言）；選擇只看 OOF；dev 只評一次。
--dryrun：用 CNN 分數冒充 MIL，注意力用隨機權重＋假座標（crops_meta 錨點），輸出到 I_mil/eval/dryrun/，不是正式結果。
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, glob, json, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

R = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm"
O = "/media/daikso/Tony/CT-rate/owl18"
I = R + "/I_mil"
VOL5 = O + "/all5mm/vol5"
FORBID = ("/masks", "ctrate_radar.h5", "ft_cache", "A6000", "hiatal_hernia_analysis", "test_locked", "_thin", "thinhw",
          "out_repro", "deprecated", "Tony_backup")
N_TR, P_TR, N_DV, P_DV = 21484, 3013, 2384, 353
REF3 = {"OOF": 0.8614, "dev": 0.8653}        # D_fusion 現行三方最終（基準＋定量＋CNN｜LR）
DEVNOTE = "dev 只評一次"

# ======================================================================= metrics: 逐字複製自 D_fusion/src/d_fusion.py
AGE_TOL = 2.0; NB = 1000; NBM = 200; EPS = 1e-6
HI_STYLES = [4, 6, 8, 11, 0]      # A s3_summary.csv hi_styles (觀察／預期 ≥1)


def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s); y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else np.asarray(w, float)[ok]
    if y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


def matched_auc(y, p, age, w=None, tol=AGE_TOL):
    """each positive vs negatives within ±tol years, (bootstrap-)weighted; exact, grouped by positive age value."""
    y = np.asarray(y, float); p = np.asarray(p, float); age = np.asarray(age, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    ok = ~np.isnan(y) & ~np.isnan(age) & ~np.isnan(p) & (w > 0)
    y, p, age, w = y[ok], p[ok], age[ok], w[ok]
    pos = y == 1; neg = ~pos
    pa, pp, pw = age[pos], p[pos], w[pos]
    na, npp, nw = age[neg], p[neg], w[neg]
    num = den = 0.0
    for a in np.unique(pa):
        ci = pa == a; nj = np.abs(na - a) <= tol
        if not nj.any():
            continue
        s = npp[nj]; ww = nw[nj]; o = np.argsort(s, kind="mergesort"); s = s[o]; ww = ww[o]
        cw = np.concatenate([[0], np.cumsum(ww)])
        lo = np.searchsorted(s, pp[ci], "left"); hi = np.searchsorted(s, pp[ci], "right")
        num += (pw[ci] * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += pw[ci].sum() * cw[-1]
    return num / den if den else np.nan


def boot_w(pid, n=NB, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True); ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n)]).astype(np.float32)


lg = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
rk = lambda s: pd.Series(s).rank(pct=True).values
# ======================================================================= end of verbatim copy
COORD_COLS = ["valid", "z_rel_eso_mm", "x_rel_anchor_mm", "y_rel_anchor_mm", "x_rel_sto_mm", "y_rel_sto_mm", "z_rel_sto_mm",
              "dist_anchor_mm", "cov", "eso_frac", "sto_frac", "slab0", "py0", "px0", "win_k", "minbox"]   # = I_mil/src/i_a_bags.py
PATCH_MM, PATCH_SLAB = 64.0, 4                                                                          # 32 px × 2 mm、4 slab
ZMAX = float(lg(np.array([1 - EPS]))[0])     # MIL logit 夾到與 lg() 相同範圍 (±13.8155)
sig = lambda z: 1 / (1 + np.exp(-z))
ALIAS = {"case_id": ("case_id", "volume", "case", "id"), "patch": ("patch", "patch_idx", "idx", "inst", "instance", "k"),
         "attn": ("attn", "attention", "weight", "a", "w"), "x": ("x", "cx", "i", "xi"), "y": ("y", "cy", "j", "yi"),
         "z": ("z", "cz", "k_slab", "zi"), "dz_mm": ("dz_mm", "dz_eso_mm", "z_off_mm", "dz"),
         "eso_low_z": ("eso_low_z", "eso_low", "anchor_slab", "eso_z0")}

LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def guard(p):
    assert not any(f in p for f in FORBID), "forbidden path: " + p
    return p


def read_tab(p):
    guard(p)
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)


def canon(d, keys):
    """rename alias columns to canonical names (first alias found wins)."""
    ren = {}
    for k in keys:
        if k in d.columns:
            continue
        for a in ALIAS[k]:
            if a in d.columns and a not in ren:
                ren[a] = k; break
    return d.rename(columns=ren)


def globs(pats):
    out = []
    for p in pats:
        out += sorted(glob.glob(p, recursive=True))
    return sorted(set(guard(f) for f in out))


# ======================================================================= args
ap = argparse.ArgumentParser()
ap.add_argument("--dryrun", action="store_true", help="CNN 冒充 MIL＋隨機注意力／假座標 → I_mil/eval/dryrun")
ap.add_argument("--scores", nargs="*", default=[I + "/scores/*.csv", I + "/scores/*.csv.gz"])
ap.add_argument("--attn", nargs="*", default=[I + "/scores/*attn*.csv", I + "/scores/*attn*.csv.gz", I + "/scores/*attn*.parquet"])
ap.add_argument("--coords", nargs="*", default=[I + "/bags/**/coords*.npy", I + "/bags/**/*coord*.csv*", I + "/scores/**/coords*.npy"],
                help="i_a_bags 的 coords_<tag>.npy（同目錄要有 bags_meta_<tag>.csv），或長表 csv（case_id,patch,x,y,z,dz_mm）")
ap.add_argument("--out", default=None)
ap.add_argument("--png-dir", default=None)
ap.add_argument("--npng", type=int, default=3, help="每類（大型、食道旁、小滑動）畫幾例")
ap.add_argument("--nb", type=int, default=NB)
ap.add_argument("--nbm", type=int, default=NBM)
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--no-sub-boot", action="store_true", help="分層只算點估計（快速檢查用）")
a = ap.parse_args()
NB, NBM = a.nb, a.nbm
OUT = a.out or (I + "/eval/dryrun" if a.dryrun else I + "/eval")
PNG = a.png_dir or (OUT + "/attn_png" if a.dryrun else I + "/attn_png")
for d in (OUT, PNG):
    guard(d); os.makedirs(d, exist_ok=True)
t0 = time.time()
say("=" * 100)
say("i_c_eval.py", "DRY RUN（CNN 冒充 MIL，非正式結果）" if a.dryrun else "正式評估", time.strftime("%Y-%m-%d %H:%M:%S"))
say("out", OUT, "png", PNG, "NB", NB, "NBM", NBM, "jobs", a.jobs)

# ======================================================================= load (順序與 D_fusion 相同)
A = pd.read_csv(guard(R + "/A_baseline/baseline_scores.csv")).set_index("case_id")
Q = pd.read_csv(guard(R + "/B_quant/quant_oof.csv")).set_index("volume")
C = pd.concat([pd.read_csv(guard(R + "/C_cnn/cnn_oof.csv")), pd.read_csv(guard(R + "/C_cnn/cnn_dev.csv"))]).set_index("case_id")
S = pd.read_csv(guard(R + "/A_baseline/work/strata_cols.csv")).set_index("volume")
SP = pd.read_csv(guard(O + "/all5mm/lists/split_traindev.csv")).set_index("volume")
CM = pd.read_csv(guard(R + "/C_cnn/work/crops_meta.csv")).set_index("volume")
locked = set(open(O + "/ids_test_locked.txt").read().split())     # id 清單，只做斷言
assert not C.index.duplicated().any()
ids = A.index
for X, nm in ((Q, "quant"), (C, "cnn"), (S, "strata"), (SP, "split"), (CM, "crops_meta")):
    assert set(X.index) == set(ids), nm
assert not (set(ids) & locked), "test_locked id present"
assert set(A.split) == {"train", "dev"}
M = A[["split", "fold", "label", "age", "score"]].rename(columns={"score": "base"})
M["q_gbm"] = Q.s_gbm.reindex(ids); M["cnn"] = C.score.reindex(ids)
M["patient_id"] = Q.patient_id.reindex(ids)
tr_ = M.split == "train"
assert (Q.fold.reindex(ids)[tr_] == M.fold[tr_]).all() and (Q.y.reindex(ids) == M.label).all()
assert (SP.fold.reindex(ids)[tr_] == M.fold[tr_]).all() and (SP.split.reindex(ids) == M.split).all()
M = M.join(S)
M["z_cov"] = CM.z_cov.reindex(ids); M["eso_vox"] = CM.eso_vox.reindex(ids); M["cflag"] = CM.flag.reindex(ids)
M["anchor_slab"] = CM.anchor_slab.reindex(ids); M["ccx"] = CM.cx.reindex(ids); M["ccy"] = CM.cy.reindex(ids)
M["nslab"] = CM.nslab.reindex(ids); M["px"] = CM.px.reindex(ids)
for c in ("base", "q_gbm", "cnn"):
    M["z_" + c] = lg(M[c].values)
cnt = M.groupby("split").label.agg(["size", "sum"])
say("loaded", M.shape, cnt.to_dict())
assert (cnt.loc["train", "size"], cnt.loc["train", "sum"], cnt.loc["dev", "size"], cnt.loc["dev", "sum"]) == (N_TR, P_TR, N_DV, P_DV)

# ----------------------------------------------------------------------- dry-run fake inputs（格式＝i_b_mil.py／i_a_bags.py 的真實輸出）
if a.dryrun:
    FK = OUT + "/fake_inputs"; FS, FB = FK + "/scores", FK + "/bags"
    for d in (FS, FB):
        os.makedirs(d, exist_ok=True)
    trm = (M.split == "train").values
    for k in sorted(M.fold[trm].unique()):
        mk = trm & (M.fold == k).values
        pd.DataFrame(dict(case_id=M.index[mk], split="train", fold=M.fold[mk].values, score_logit=M.z_cnn[mk].values)).to_csv(
            f"{FS}/oof_fold{int(k)}.csv", index=False)
        pd.DataFrame(dict(epoch=[0], loss=[0.0])).to_csv(f"{FS}/log_fold{int(k)}.csv", index=False)   # 無 score_logit → 應被略過
    pd.DataFrame(dict(case_id=M.index[trm], split="train", fold=M.fold[trm].values, score_logit=M.z_cnn[trm].values)).to_csv(
        f"{FS}/oof_f0_1_2_3_4.csv", index=False)                                                 # 與逐 fold 檔重複 → 應去重
    pd.DataFrame(dict(case_id=M.index[~trm], split="dev", fold=np.nan, score_logit=M.z_cnn[~trm].values)).to_csv(
        f"{FS}/dev_scores.csv", index=False)
    rng = np.random.default_rng(123); KF = 16; N_ = len(M)
    CF = np.zeros((N_, KF, len(COORD_COLS)), np.float32); att = []
    for i, (cid, r) in enumerate(M.iterrows()):
        n = int(rng.integers(6, KF + 1)); wz = rng.integers(-5, 10, n)               # 視窗起點相對 eb（slab）
        zc = (wz + 1.5) * 5.0; xm = rng.normal(0, 15, n); ym = rng.normal(0, 15, n)
        CF[i, :n, COORD_COLS.index("valid")] = 1; CF[i, :n, COORD_COLS.index("z_rel_eso_mm")] = zc
        CF[i, :n, COORD_COLS.index("x_rel_anchor_mm")] = xm; CF[i, :n, COORD_COLS.index("y_rel_anchor_mm")] = ym
        CF[i, :n, COORD_COLS.index("slab0")] = r.anchor_slab + wz
        att.append(pd.DataFrame(dict(case_id=cid, patch_idx=np.arange(n), attn=rng.dirichlet(np.ones(n) * 0.7), inst_logit=rng.normal(0, 1, n))))
    np.save(FB + "/coords_dryrun.npy", CF)
    bm = pd.DataFrame(dict(volume=M.index, flag=M.cflag.values, anchor_slab=M.anchor_slab.values, cx=M.ccx.values, cy=M.ccy.values,
                           z_cov=M.z_cov.values, px=M.px.values, row=np.arange(N_), ok=True))
    bm.to_csv(FB + "/bags_meta_dryrun.csv", index=False)
    att = pd.concat(att)
    for k in sorted(M.fold[trm].unique()):
        att[att.case_id.isin(M.index[trm & (M.fold == k).values])].to_csv(f"{FS}/attn_oof_fold{int(k)}.csv.gz", index=False)
    att[att.case_id.isin(M.index[~trm])].to_csv(f"{FS}/attn_dev.csv.gz", index=False)
    a.scores = [FS + "/*.csv"]; a.attn = [FS + "/*attn*.csv.gz"]; a.coords = [FB + "/coords*.npy"]
    say("dryrun fake inputs written", FK, "(MIL = logit(CNN)；注意力 Dirichlet(0.7) 隨機；bag 座標 = 假 coords npy＋crops_meta 錨點)")

# ----------------------------------------------------------------------- MIL scores
sfiles = []
for f in globs(a.scores):
    if "score_logit" in pd.read_csv(f, nrows=0).columns:
        sfiles.append(f)
assert sfiles, "找不到含 score_logit 欄的分數檔：%s" % a.scores
MS = pd.concat([pd.read_csv(f).assign(src=os.path.basename(f)) for f in sfiles], ignore_index=True)
MS = canon(MS, ["case_id"])
for c in ("case_id", "split", "score_logit"):
    assert c in MS.columns, "MIL 分數缺欄 " + c
assert np.isfinite(MS.score_logit).all(), "score_logit 有 NaN/inf"
n0 = len(MS)
MS = MS.drop_duplicates(subset=[c for c in ("case_id", "split", "fold", "score_logit") if c in MS.columns])   # 逐 fold 檔＋合併檔重複
say("MIL score files", len(sfiles), [os.path.basename(f) for f in sfiles], "rows", n0, "→ 去完全重複後", len(MS))
assert not (set(MS.case_id) & locked), "MIL 分數含 test_locked id"
extra = set(MS.case_id) - set(ids); miss = set(ids) - set(MS.case_id)
assert not extra, "MIL 分數有不在 A 的 case（例：%s）" % sorted(extra)[:5]
assert not miss, "MIL 分數缺 %d 例（train %d、dev %d；例：%s）" % (
    len(miss), (M.loc[list(miss), "split"] == "train").sum(), (M.loc[list(miss), "split"] == "dev").sum(), sorted(miss)[:5])
assert (MS.split.values == M.split.reindex(MS.case_id).values).all(), "MIL split 與 A 不符"
mtr = MS[MS.split == "train"]
if "fold" in MS.columns:
    bad = (mtr.fold.astype(float).values != M.fold.reindex(mtr.case_id).astype(float).values).sum()
    assert bad == 0, "MIL train 列 fold 與 A 不符 %d 列（OOF 必須用同一份 fold）" % bad
else:
    say("WARNING: MIL 分數無 fold 欄，無法驗證 OOF fold")
nrow = MS.groupby("case_id").size()
say("MIL rows per case（>1 ＝多 seed／不同值，logit 取平均）: train", nrow.reindex(M.index[tr_]).value_counts().to_dict(),
    "dev", nrow.reindex(M.index[~tr_]).value_counts().to_dict())
M["z_mil"] = np.clip(MS.groupby("case_id").score_logit.mean().reindex(ids).values, -ZMAX, ZMAX)
M["mil"] = sig(M.z_mil.values)
assert M.z_mil.notna().all()

# ----------------------------------------------------------------------- bag 座標（i_a_bags.py：coords_<tag>.npy＋bags_meta_<tag>.csv）
BG, BM = None, None
cfiles = globs(a.coords)
if cfiles:
    L_, MT_ = [], []
    for f in cfiles:
        if f.endswith(".npy"):
            tag = os.path.basename(f)[len("coords"):-4]
            mf = os.path.join(os.path.dirname(f), f"bags_meta{tag}.csv")
            mg = os.path.join(os.path.dirname(f), "bags_meta.csv")                    # 合併版（part 欄＝host，row＝該 host npy 列號）
            if os.path.exists(mf):
                mt = pd.read_csv(guard(mf))
            elif os.path.exists(mg) and "part" in pd.read_csv(mg, nrows=0).columns:
                mt = pd.read_csv(guard(mg)); mt = mt[mt.part.astype(str) == tag.lstrip("_")]
            else:
                say("WARNING 座標檔無對應 meta，略過", f); continue
            CA = np.load(guard(f), mmap_mode="r")
            mt = mt.rename(columns={"volume": "case_id"}) if "volume" in mt.columns else mt
            if "ok" in mt.columns:
                mt = mt[mt.ok.astype(bool)]
            rows = mt["row"].values.astype(int) if "row" in mt.columns else np.arange(len(mt))
            sub = np.asarray(CA[rows]); n_, K_, NF_ = sub.shape
            assert NF_ == len(COORD_COLS), f"{f}: NF {NF_} != {len(COORD_COLS)}（COORD_COLS 改了？）"
            df = pd.DataFrame(sub.reshape(-1, NF_), columns=COORD_COLS)
            df.insert(0, "patch", np.tile(np.arange(K_), n_)); df.insert(0, "case_id", np.repeat(mt.case_id.values, K_))
            L_.append(df[df.valid > 0]); MT_.append(mt)
        else:
            L_.append(canon(read_tab(f), ["case_id", "patch", "x", "y", "z", "dz_mm", "eso_low_z"]))
    if L_:
        BG = pd.concat(L_, ignore_index=True).drop_duplicates(["case_id", "patch"])
        if "dz_mm" not in BG.columns and "z_rel_eso_mm" in BG.columns:
            BG["dz_mm"] = BG.z_rel_eso_mm
        if MT_:
            BM = pd.concat(MT_, ignore_index=True).drop_duplicates("case_id").set_index("case_id")
        say("bag 座標", len(cfiles), "檔；小塊列", len(BG), "；例數", BG.case_id.nunique(), "；bag meta 例數", 0 if BM is None else len(BM))
if BM is not None:
    M["bag_flag"] = BM.flag.reindex(ids) if "flag" in BM.columns else np.nan
    M["bag_zcov"] = BM.z_cov.reindex(ids) if "z_cov" in BM.columns else np.nan

# 無食道 mask：crops_meta（CNN 用的 5 mm 食道 mask 為空 → 退路錨點）；MIL bag 自己的退路（flag fb_sto／fb_none）另列一群
M["no_eso"] = (M.eso_vox == 0) | (M.cflag != "eso")

# ======================================================================= scores (= D_fusion fusion recipe)
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
ytr = tr.label.values.astype(int); ydv = dv.label.values.astype(int)
folds = sorted(tr.fold.unique())
BASEK, CNNK, MILK, FIN3 = "5 mm 基準（A）", "裂孔 CNN（C）", "MIL（I）", "基準＋定量＋CNN｜LR"
AVGK, AVGRK = "CNN、MIL logit 平均（對照）", "CNN、MIL rank 平均（對照）"
SINGLE = {BASEK: "base", "定量 GBM（B）": "q_gbm", CNNK: "cnn", MILK: "mil"}
COMBOS = {"基準＋定量＋CNN": ["base", "q_gbm", "cnn"],            # 現行三方最終（重算驗證）
          "基準＋CNN": ["base", "cnn"],
          "基準＋定量＋CNN＋MIL": ["base", "q_gbm", "cnn", "mil"],
          "基準＋CNN＋MIL": ["base", "cnn", "mil"],
          "基準＋MIL": ["base", "mil"],
          "基準＋定量＋MIL": ["base", "q_gbm", "mil"],
          "CNN＋MIL": ["cnn", "mil"]}
scores_tr, scores_dv, coefs = {}, {}, {}
for k, c in SINGLE.items():
    scores_tr[k] = tr["z_" + c].values; scores_dv[k] = dv["z_" + c].values
scores_tr[AVGK] = (tr.z_cnn.values + tr.z_mil.values) / 2; scores_dv[AVGK] = (dv.z_cnn.values + dv.z_mil.values) / 2
scores_tr[AVGRK] = (rk(tr.z_cnn.values) + rk(tr.z_mil.values)) / 2; scores_dv[AVGRK] = (rk(dv.z_cnn.values) + rk(dv.z_mil.values)) / 2
for name, inp in COMBOS.items():
    cols = ["z_" + c for c in inp]
    Xtr, Xdv = tr[cols].values, dv[cols].values
    st = np.full(len(tr), np.nan); fc = {}
    for f in folds:
        te = (tr.fold == f).values
        m = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr[~te], ytr[~te])
        st[te] = m.decision_function(Xtr[te]); fc[int(f)] = dict(coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))
    mf = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr, ytr)
    scores_tr[name + "｜LR"] = st; scores_dv[name + "｜LR"] = mf.decision_function(Xdv)
    coefs[name] = dict(inputs=inp, fulltrain=dict(coef=mf.coef_[0].tolist(), intercept=float(mf.intercept_[0])), per_fold=fc)
    say(name, "fulltrain coef", np.round(mf.coef_[0], 3).tolist(), round(float(mf.intercept_[0]), 3))
names = list(scores_tr)
json.dump(dict(coefs=coefs, mil_logit_clip=ZMAX, recipe="LogisticRegression(C=1.0) on logits; OOF per-fold, dev fulltrain"),
          open(OUT + "/fusion_coef.json", "w"), indent=1, ensure_ascii=False)

# ----------------------------------------------------------------------- 三方重算驗證（vs D_fusion）
chk = {}
ref = pd.read_csv(guard(R + "/D_fusion/tables/t1_fusion_main.csv"))
for part, yy, SS in (("OOF", ytr, scores_tr), ("dev", ydv, scores_dv)):
    v = auroc(yy, SS[FIN3]); r = ref[(ref.part == part) & (ref.model == FIN3)].iloc[0]
    chk[part] = dict(auroc=v, d_fusion=float(r.auroc), ref=REF3[part], round4_ok=round(v, 4) == REF3[part],
                     exact_ok=abs(v - r.auroc) < 1e-9)
afs = R + "/D_fusion/tables/all_fusion_scores.csv"
if os.path.exists(afs):
    AF = pd.read_csv(guard(afs), usecols=["case_id", FIN3]).set_index("case_id")[FIN3]
    mx = max(np.abs(AF.reindex(tr.index).values - scores_tr[FIN3]).max(), np.abs(AF.reindex(dv.index).values - scores_dv[FIN3]).max())
    chk["max_abs_diff_vs_all_fusion_scores"] = float(mx)
say("三方重算驗證", json.dumps(chk, ensure_ascii=False, default=float))
assert chk["OOF"]["round4_ok"] and chk["dev"]["round4_ok"], "三方重算與 D_fusion .8614/.8653 不一致"

# ======================================================================= bootstrap（同 D_fusion：病人層級，train seed 0、dev seed 1）
W = boot_w(tr.patient_id.values, NB, 0); Wd = boot_w(dv.patient_id.values, NB, 1)
atr, adv = tr.age.values, dv.age.values


def _boot(yy, s, ag, WW, nbm):
    return (np.array([auroc(yy, s, w) for w in WW]), np.array([matched_auc(yy, s, ag, w) for w in WW[:nbm]]))


boot = {}
for part, yy, SS, WW, ag in (("OOF", ytr, scores_tr, W, atr), ("dev", ydv, scores_dv, Wd, adv)):
    res = Parallel(n_jobs=a.jobs)(delayed(_boot)(yy, SS[k], ag, WW, NBM) for k in names)
    boot[part] = dict(zip(names, res))
    say("boot done", part, round(time.time() - t0), "s")

pt = lambda p, q: float(np.nanpercentile(p, q))
rows = []
for part, yy, SS, ag in (("OOF", ytr, scores_tr, atr), ("dev", ydv, scores_dv, adv)):
    for k in names:
        ba, bm = boot[part][k]; a_ = auroc(yy, SS[k]); am = matched_auc(yy, SS[k], ag)
        row = dict(part=part, model=k, n=len(yy), pos=int(yy.sum()), auroc=a_, ci_lo=pt(ba, 2.5), ci_hi=pt(ba, 97.5),
                   matched=am, m_ci_lo=pt(bm, 2.5), m_ci_hi=pt(bm, 97.5))
        for tag, rk_ in (("base", BASEK), ("cnn", CNNK), ("fin3", FIN3)):
            b0a, b0m = boot[part][rk_]
            row.update({f"d_{tag}": a_ - auroc(yy, SS[rk_]), f"d_{tag}_lo": pt(ba - b0a, 2.5), f"d_{tag}_hi": pt(ba - b0a, 97.5),
                        f"dm_{tag}": am - matched_auc(yy, SS[rk_], ag), f"dm_{tag}_lo": pt(bm - b0m, 2.5),
                        f"dm_{tag}_hi": pt(bm - b0m, 97.5)})
        row["note"] = DEVNOTE if part == "dev" else ""
        rows.append(row)
T1 = pd.DataFrame(rows); T1.to_csv(OUT + "/t1_main.csv", index=False)
# CI 與 D_fusion 一致性（三方）
for part in ("OOF", "dev"):
    r = ref[(ref.part == part) & (ref.model == FIN3)].iloc[0]; m_ = T1[(T1.part == part) & (T1.model == FIN3)].iloc[0]
    chk[part]["ci_same"] = bool(np.allclose([m_.ci_lo, m_.ci_hi, m_.matched, m_.m_ci_lo, m_.m_ci_hi],
                                            [r.ci_lo, r.ci_hi, r.matched, r.m_ci_lo, r.m_ci_hi], atol=1e-9)) if NB == 1000 and NBM == 200 else None
say("三方 CI 與 D_fusion 相同:", {p: chk[p]["ci_same"] for p in ("OOF", "dev")})

PAIRS = [(MILK, BASEK), (MILK, CNNK), (MILK, FIN3), (AVGK, CNNK), (AVGK, MILK), (AVGK, FIN3), (AVGRK, CNNK),
         ("基準＋定量＋CNN＋MIL｜LR", FIN3), ("基準＋CNN＋MIL｜LR", FIN3), ("基準＋MIL｜LR", FIN3), ("基準＋定量＋MIL｜LR", FIN3),
         ("CNN＋MIL｜LR", FIN3), ("基準＋MIL｜LR", "基準＋CNN｜LR"), ("基準＋CNN＋MIL｜LR", "基準＋CNN｜LR"),
         ("基準＋定量＋MIL｜LR", FIN3), ("CNN＋MIL｜LR", CNNK)]
pr = []
for part, yy, SS, ag in (("OOF", ytr, scores_tr, atr), ("dev", ydv, scores_dv, adv)):
    for A_, B_ in dict.fromkeys(PAIRS):
        (aa, am_), (ba, bm) = boot[part][A_], boot[part][B_]
        pr.append(dict(part=part, A=A_, B=B_, d_auroc=auroc(yy, SS[A_]) - auroc(yy, SS[B_]), d_lo=pt(aa - ba, 2.5),
                       d_hi=pt(aa - ba, 97.5), p_le0=float(np.mean(aa - ba <= 0)),
                       d_matched=matched_auc(yy, SS[A_], ag) - matched_auc(yy, SS[B_], ag),
                       dm_lo=pt(am_ - bm, 2.5), dm_hi=pt(am_ - bm, 97.5), note=DEVNOTE if part == "dev" else ""))
T1b = pd.DataFrame(pr); T1b.to_csv(OUT + "/t1b_pairwise.csv", index=False)

# ----------------------------------------------------------------------- per fold (OOF)
pf = []
for f in folds:
    te = (tr.fold == f).values
    for k in names:
        pf.append(dict(fold=int(f), model=k, n=int(te.sum()), pos=int(ytr[te].sum()), auroc=auroc(ytr[te], scores_tr[k][te]),
                       matched=matched_auc(ytr[te], scores_tr[k][te], atr[te])))
T2 = pd.DataFrame(pf)
for tag, rk_ in (("base", BASEK), ("cnn", CNNK), ("fin3", FIN3)):
    ref_f = T2[T2.model == rk_].set_index("fold")
    T2["d_" + tag] = T2.auroc - T2.fold.map(ref_f.auroc); T2["dm_" + tag] = T2.matched - T2.fold.map(ref_f.matched)
T2.to_csv(OUT + "/t2_per_fold.csv", index=False)
say("boot/fold done", round(time.time() - t0), "s")


# ======================================================================= 分層
def submasks(X):
    pos = X.label == 1; neg = X.label == 0
    big = X.sizeg.isin(["large", "moderate"]); inc = X.z_cov < 1; lt75 = X.z_cov < 0.75; ne = X.no_eso
    out = {  # name -> (pos mask, neg mask, kind)
        "大小：小": (pos & (X.sizeg == "small"), neg, "陽性子群 對 全部陰性"),
        "大小：大（large／moderate）": (pos & big, neg, "陽性子群 對 全部陰性"),
        "大小：未寫": (pos & (X.sizeg == "nosize"), neg, "陽性子群 對 全部陰性"),
        "型別：滑動": (pos & (X.typeg == "sliding"), neg, "陽性子群 對 全部陰性"),
        "型別：食道旁": (pos & (X.typeg == "parae"), neg, "陽性子群 對 全部陰性"),
        "型別：未寫": (pos & (X.typeg == "notype"), neg, "陽性子群 對 全部陰性"),
        "小 × 滑動": (pos & (X.sizeg == "small") & (X.typeg == "sliding"), neg, "陽性子群 對 全部陰性"),
        "大型或混合／食道旁（tier T1）": (pos & (X.tier == "T1_大型或混合／食道旁"), neg, "陽性子群 對 全部陰性"),
        "CNN crop 部分超出（z_cov<1）": (pos & inc, neg, "陽性子群 對 全部陰性"),
        "CNN crop 部分超出（z_cov<1）群內": (pos & inc, neg & inc, "群內陽 對 群內陰"),
        "CNN crop 覆蓋<75%": (pos & lt75, neg, "陽性子群 對 全部陰性"),
        "CNN crop 覆蓋<75% 群內": (pos & lt75, neg & lt75, "群內陽 對 群內陰"),
        "無食道 mask": (pos & ne, neg, "陽性子群 對 全部陰性"),
        "無食道 mask 群內": (pos & ne, neg & ne, "群內陽 對 群內陰"),
        "全部陽性 對 高通報群陰性": (pos, neg & X.rstyle.isin(HI_STYLES), "全部陽性 對 高通報群陰性"),
        "全部陽性 對 全部陰性": (pos, neg, "全部"),
    }
    if "bag_flag" in X.columns:
        bne = X.bag_flag.notna() & (X.bag_flag != "eso"); binc = X.bag_zcov < 1
        out.update({"MIL bag 退路錨點（無食道）": (pos & bne, neg, "陽性子群 對 全部陰性"),
                    "MIL bag 退路錨點（無食道）群內": (pos & bne, neg & bne, "群內陽 對 群內陰"),
                    "MIL bag z 部分超出（bag z_cov<1）": (pos & binc, neg, "陽性子群 對 全部陰性"),
                    "MIL bag z 部分超出（bag z_cov<1）群內": (pos & binc, neg & binc, "群內陽 對 群內陰")})
    return out


SUBM = [BASEK, "定量 GBM（B）", CNNK, MILK, AVGK, FIN3, "基準＋定量＋CNN＋MIL｜LR", "基準＋CNN＋MIL｜LR", "基準＋MIL｜LR",
        "基準＋定量＋MIL｜LR", "CNN＋MIL｜LR"]


def _sub(part, g, kind, yy, ag, SSs, wb, do_boot):
    out = []
    bb = {k: (np.array([auroc(yy, SSs[k], w) for w in wb]) if do_boot else None) for k in SUBM}
    for k in SUBM:
        row = dict(part=part, subgroup=g, kind=kind, npos=int(yy.sum()), nneg=int((yy == 0).sum()), model=k,
                   auroc=auroc(yy, SSs[k]), matched=matched_auc(yy, SSs[k], ag))
        for tag, rk_ in (("base", BASEK), ("cnn", CNNK), ("fin3", FIN3)):
            row["d_" + tag] = row["auroc"] - auroc(yy, SSs[rk_])
            row["d_%s_lo" % tag] = pt(bb[k] - bb[rk_], 2.5) if do_boot else np.nan
            row["d_%s_hi" % tag] = pt(bb[k] - bb[rk_], 97.5) if do_boot else np.nan
        row["note"] = DEVNOTE if part == "dev" else ""
        out.append(row)
    return out


jobs, sizes = [], []
for part, X, SS, WW in (("OOF", tr, scores_tr, W), ("dev", dv, scores_dv, Wd)):
    for g, (mp, mn, kind) in submasks(X).items():
        sel = (mp | mn).values; yy = X.label.values[sel]
        sizes.append(dict(part=part, subgroup=g, kind=kind, npos=int(yy.sum()), nneg=int((yy == 0).sum()),
                          evaluated=bool(yy.sum() >= 5 and (yy == 0).sum() >= 5)))
        if yy.sum() < 5 or (yy == 0).sum() < 5:
            continue
        jobs.append(delayed(_sub)(part, g, kind, yy, X.age.values[sel], {k: SS[k][sel] for k in SUBM},
                                  WW[:, sel], not a.no_sub_boot))
T3 = pd.DataFrame([r for rr in Parallel(n_jobs=a.jobs)(jobs) for r in rr])
T3.to_csv(OUT + "/t3_subgroups.csv", index=False)
pd.DataFrame(sizes).to_csv(OUT + "/t3_subgroup_sizes.csv", index=False)
say("sub done", round(time.time() - t0), "s")

# 小群（陽性 <5 或覆蓋不完整／無食道 mask）逐例：陽性分數在同 part 全部陰性中的百分位
pc = []
for part, X, SS in (("OOF", tr, scores_tr), ("dev", dv, scores_dv)):
    neg = (X.label == 0).values
    sel = (X.label == 1) & ((X.z_cov < 1) | X.no_eso | X.sizeg.isin(["large", "moderate"]))
    for i in np.where(sel.values)[0]:
        r = X.iloc[i]
        row = dict(part=part, case_id=X.index[i], sizeg=r.sizeg, typeg=r.typeg, z_cov=r.z_cov, no_eso=bool(r.no_eso))
        for k in (BASEK, CNNK, MILK, AVGK, FIN3, "基準＋定量＋CNN＋MIL｜LR"):
            row["pct_" + k] = float((SS[k][neg] < SS[k][i]).mean() + .5 * (SS[k][neg] == SS[k][i]).mean())
        row["note"] = DEVNOTE if part == "dev" else ""
        pc.append(row)
T4 = pd.DataFrame(pc); T4.to_csv(OUT + "/t4_small_group_cases.csv", index=False)

# ======================================================================= 注意力
afiles = globs(a.attn)
T5 = None; attn_msg = []
if not afiles:
    attn_msg.append("找不到注意力檔（%s），略過第 4 部分" % a.attn)
elif BG is None:
    attn_msg.append("找不到 bag 座標（%s），略過第 4 部分" % a.coords)
else:
    AT = canon(pd.concat([read_tab(f) for f in afiles], ignore_index=True), ["case_id", "patch", "attn"])
    for c in ("case_id", "patch", "attn"):
        assert c in AT.columns, "注意力檔缺欄 " + c
    assert not (set(AT.case_id) & locked), "注意力檔含 test_locked id"
    AT = AT.groupby(["case_id", "patch"], as_index=False).attn.mean()          # 多 seed／多 fold 模型 → 平均
    AT = AT[AT.case_id.isin(ids)]
    gcols = [c for c in BG.columns if c not in ("attn", "inst_logit")]
    AT = AT.merge(BG[gcols], on=["case_id", "patch"], how="left")
    nmiss = int(AT.dz_mm.isna().sum()) if "dz_mm" in AT.columns else len(AT)
    attn_msg.append(f"注意力列 {len(AT)}，對不到 bag 座標 {nmiss}")
    if "dz_mm" not in AT.columns and {"z", "eso_low_z"} <= set(AT.columns):
        AT["dz_mm"] = (AT.z - AT.eso_low_z) * 5.0
    assert "dz_mm" in AT.columns, "需有 dz_mm（或 z_rel_eso_mm，或 z＋eso_low_z）"
    AT = AT[AT.dz_mm.notna()]
    AT["attn"] = AT.attn / AT.groupby("case_id").attn.transform("sum")
    top = AT.loc[AT.groupby("case_id").attn.idxmax()].set_index("case_id")
    ent = AT.groupby("case_id").attn.apply(lambda w: float(-(w * np.log(np.clip(w, 1e-12, 1))).sum() / np.log(max(len(w), 2))))
    T5 = M[["split", "label", "sizeg", "typeg", "z_cov", "no_eso", "z_mil"]].rename(columns={"z_mil": "mil_logit"}).loc[top.index.intersection(ids)].copy()
    if "bag_flag" in M.columns:
        T5["bag_flag"] = M.bag_flag.reindex(T5.index); T5["bag_zcov"] = M.bag_zcov.reindex(T5.index)
        if "flags" in BM.columns:
            T5["bag_flags"] = BM.flags.reindex(T5.index)
    T5["n_patch"] = AT.groupby("case_id").size().reindex(T5.index)
    T5["top_patch"] = top.patch.reindex(T5.index); T5["top_attn"] = top.attn.reindex(T5.index)
    T5["dz_top_mm"] = top.dz_mm.reindex(T5.index)
    T5["dz_wmean_mm"] = (AT.assign(p=AT.attn * AT.dz_mm).groupby("case_id").p.sum()).reindex(T5.index)
    T5["attn_entropy_norm"] = ent.reindex(T5.index)
    for c in ("x_rel_anchor_mm", "y_rel_anchor_mm", "eso_frac", "sto_frac", "x", "y", "z"):
        if c in top.columns:
            T5["top_" + c] = top[c].reindex(T5.index)
    T5.index.name = "case_id"; T5.to_csv(OUT + "/t5_attn_top_per_case.csv")
    cov = T5.groupby("split").size().to_dict()
    attn_msg.append("注意力涵蓋例數 %s（應為 train %d、dev %d）；dz＝小塊中心相對食道最低 slab（mm，+＝頭側；bag 退路例＝相對胃頂 slab）" % (cov, N_TR, N_DV))

    def grp(X):
        pos = X.label == 1; neg = X.label == 0
        g = {"陽性": pos, "陰性": neg, "陽性 大小：小": pos & (X.sizeg == "small"), "陽性 大小：大": pos & X.sizeg.isin(["large", "moderate"]),
             "陽性 大小：未寫": pos & (X.sizeg == "nosize"), "陽性 型別：滑動": pos & (X.typeg == "sliding"),
             "陽性 型別：食道旁": pos & (X.typeg == "parae"), "陽性 型別：未寫": pos & (X.typeg == "notype"),
             "陽性 小 × 滑動": pos & (X.sizeg == "small") & (X.typeg == "sliding"),
             "陽性 CNN crop 部分超出": pos & (X.z_cov < 1), "陰性 CNN crop 部分超出": neg & (X.z_cov < 1),
             "陽性 無食道 mask": pos & X.no_eso, "陰性 無食道 mask": neg & X.no_eso}
        if "bag_flag" in X.columns:
            g["陽性 MIL bag 退路錨點"] = pos & X.bag_flag.notna() & (X.bag_flag != "eso")
            g["陰性 MIL bag 退路錨點"] = neg & X.bag_flag.notna() & (X.bag_flag != "eso")
        return g

    sm, hist = [], []
    BINS = np.arange(-100, 155, 5.0)
    for part, sp in (("OOF", "train"), ("dev", "dev")):
        X = T5[T5.split == sp]
        if not len(X):
            continue
        sep = auroc(X.label.values, X.dz_top_mm.values)
        for g, msk in grp(X).items():
            d = X[msk]
            if not len(d):
                continue
            q = d.dz_top_mm
            sm.append(dict(part=part, group=g, n=len(d), dz_top_median=q.median(), dz_top_q25=q.quantile(.25), dz_top_q75=q.quantile(.75),
                           dz_top_mean=q.mean(), frac_below_eso_low=float((q < 0).mean()), frac_0_20mm=float(((q >= 0) & (q <= 20)).mean()),
                           frac_above_20mm=float((q > 20).mean()), dz_wmean_median=d.dz_wmean_mm.median(),
                           top_attn_median=d.top_attn.median(), entropy_median=d.attn_entropy_norm.median(),
                           auroc_dz_top_pos_vs_neg=sep if g == "陽性" else np.nan, note=DEVNOTE if part == "dev" else ""))
            h, _ = np.histogram(np.clip(q, BINS[0], BINS[-1] - 1e-6), BINS)
            for lo, n_ in zip(BINS[:-1], h):
                hist.append(dict(part=part, group=g, bin_lo_mm=lo, bin_hi_mm=lo + 5, n=int(n_), frac=n_ / len(d)))
    pd.DataFrame(sm).to_csv(OUT + "/t5b_attn_dz_summary.csv", index=False)
    pd.DataFrame(hist).to_csv(OUT + "/t5c_attn_dz_hist.csv", index=False)
    say("attn done", round(time.time() - t0), "s")

    # ------------------------------------------------------------- PNG：冠狀面疊注意力（vol5 用 a5_prep.load_vol5，與 bag 切塊同一影像空間）
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.patches as mpa
    import nibabel as nib
    sys.path.insert(0, O + "/all5mm/src")
    import a5_prep
    have_rel = {"x_rel_anchor_mm", "y_rel_anchor_mm"} <= set(AT.columns) and BM is not None and {"cx", "cy", "anchor_slab"} <= set(BM.columns)
    have_xyz = {"x", "y", "z"} <= set(AT.columns)
    pngs = []

    def vpath(c):
        cands = []
        if BM is not None and "vol_path" in BM.columns and isinstance(BM.vol_path.get(c, None), str):
            cands.append(BM.vol_path[c])
        cands += [f"{VOL5}/{c}.npz", f"{VOL5}/{c}.nii.gz"]
        for p_ in cands:
            if os.path.exists(guard(p_)):
                return p_
        return None

    if not (have_rel or have_xyz):
        attn_msg.append("座標缺 x/y 資訊，略過 PNG")
    else:
        for f in glob.glob(PNG + "/*.png"):
            os.remove(f)
        X = T5
        CAT_EN = {"大型": "large", "食道旁": "paraesoph", "小滑動": "small_sliding"}      # 圖內只用 ASCII（伺服器無中文字型）
        cats = [("大型", (X.label == 1) & X.sizeg.isin(["large", "moderate"])),
                ("食道旁", (X.label == 1) & (X.typeg == "parae")),
                ("小滑動", (X.label == 1) & (X.sizeg == "small") & (X.typeg == "sliding"))]
        used = set(); rng = np.random.default_rng(7)
        for cat, msk in cats:
            cand = sorted([c for c in X.index[msk] if c not in used], key=lambda c: (X.split[c] != "train", rng.random()))  # 優先 OOF
            pick = []
            for c in cand:
                if len(pick) >= a.npng:
                    break
                if vpath(c):
                    pick.append(c)
            for c in pick:
                used.add(c)
                img = a5_prep.load_vol5(vpath(c)); aff = np.asarray(img.affine, float)
                arr = np.asanyarray(img.dataobj).astype(np.float32)
                P_ = AT[AT.case_id == c].copy()
                if have_xyz and P_[["x", "y", "z"]].notna().all().all():
                    pts = P_[["x", "y", "z"]].values.astype(float)
                else:                                                  # i_a_bags 幾何：canvas 以 (cx,cy,eb) 為中心，偏移 mm → voxel
                    b = BM.loc[c]; Bi = np.linalg.inv(aff[:2, :2])
                    d_ = Bi @ np.vstack([P_.x_rel_anchor_mm.values, P_.y_rel_anchor_mm.values])
                    pts = np.c_[b.cx + d_[0], b.cy + d_[1], b.anchor_slab + P_.dz_mm.values / 5.0]
                pxs = np.sqrt((aff[:3, :2] ** 2).sum(0))
                sz = np.tile([PATCH_MM / pxs[0], PATCH_MM / pxs[1], PATCH_SLAB], (len(P_), 1))
                ornt = nib.io_orientation(aff); arr_c = nib.apply_orientation(arr, ornt)
                zoom = np.sqrt((aff[:3, :3] ** 2).sum(0))
                oa = [int(o) for o in ornt[:, 0]]
                q = np.zeros_like(pts); zc = np.zeros(3); sz_c = np.zeros_like(sz)
                for ax in range(3):
                    q[:, oa[ax]] = pts[:, ax] if ornt[ax, 1] == 1 else arr.shape[ax] - 1 - pts[:, ax]
                    zc[oa[ax]] = zoom[ax]; sz_c[:, oa[ax]] = sz[:, ax]
                it = int(np.argmax(P_.attn.values)); yc = int(np.clip(round(q[it, 1]), 0, arr_c.shape[1] - 1))
                sl = arr_c[:, yc, :]                                   # RAS 正規化後：(x 索引, z 索引)
                fig, ax_ = plt.subplots(figsize=(5.2, 5.2), dpi=100)
                ext = [-0.5 * zc[0], (arr_c.shape[0] - 0.5) * zc[0], -0.5 * zc[2], (arr_c.shape[2] - 0.5) * zc[2]]
                ax_.imshow(np.clip((sl.T + 160) / 400, 0, 1), cmap="gray", origin="lower", extent=ext, aspect="equal", interpolation="bilinear")
                wmax = P_.attn.max(); cmap = plt.get_cmap("magma")
                for j in np.argsort(P_.attn.values):
                    cx_, cz_ = q[j, 0] * zc[0], q[j, 2] * zc[2]; w_, h_ = sz_c[j, 0] * zc[0], sz_c[j, 2] * zc[2]
                    ww = P_.attn.values[j] / wmax
                    ax_.add_patch(mpa.Rectangle((cx_ - w_ / 2, cz_ - h_ / 2), w_, h_, facecolor=cmap(ww), alpha=0.05 + 0.45 * ww ** 1.5,
                                                edgecolor="cyan" if j == it else "none", lw=1.6))
                zlow = q[it, 2] * zc[2] - P_.dz_mm.values[it]
                ax_.axhline(zlow, color="lime", ls="--", lw=0.8)
                xs, zs = q[:, 0] * zc[0], q[:, 2] * zc[2]
                ax_.set_xlim(xs.max() + 70, xs.min() - 70)              # 放射科慣例：病人右側在影像左側
                ax_.set_ylim(zs.min() - 50, zs.max() + 50)
                r = X.loc[c]
                ax_.set_title(f"{c} [{CAT_EN[cat]}] {'OOF' if r.split == 'train' else 'dev'}  coronal y={yc}\n"
                              f"MIL p={sig(r.mil_logit):.2f}  top dz={r.dz_top_mm:+.0f} mm  top w={r.top_attn:.2f}  n={int(r.n_patch)}  cnn_zcov={r.z_cov:.2f}",
                              fontsize=8)
                ax_.set_xlabel("x (mm)   patient R <-  -> L", fontsize=7)
                ax_.set_ylabel("z (mm), superior up; green = eso lowest slab", fontsize=7); ax_.tick_params(labelsize=6)
                fn = f"{PNG}/{CAT_EN[cat]}_{c}.png"
                fig.tight_layout(); fig.savefig(fn); plt.close(fig); pngs.append(fn)
            if len(pick) < a.npng:
                attn_msg.append(f"PNG {cat}: 只找到 {len(pick)} 例（CT-rate 上有 vol5 的子集）")
        tot = sum(os.path.getsize(f) for f in pngs) / 1e6
        attn_msg.append(f"PNG {len(pngs)} 張，共 {tot:.2f} MB → {PNG}")
        assert tot < 20, "PNG 超過 20 MB"
    say("png done", round(time.time() - t0), "s")

# ======================================================================= eval.txt
f4 = lambda v: "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"
L = []
P = L.append
P("食道裂孔疝氣 5 mm — I_mil MIL 評估與合併（i_c_eval.py）  " + time.strftime("%Y-%m-%d %H:%M"))
if a.dryrun:
    P("！！ DRY RUN：MIL 分數 = CNN 分數冒充，注意力＝隨機權重＋假座標。所有數字只驗證程式，不是正式結果。 ！！")
P("全部 5 mm 血統；test_locked 未讀；選擇只看 OOF；所有 dev 數字標註「%s」。" % DEVNOTE)
P("MIL 分數檔：" + ", ".join(sfiles))
P(f"病例：train {len(tr)}（陽性 {int(ytr.sum())}）、dev {len(dv)}（陽性 {int(ydv.sum())}） — 期望 {N_TR}/{P_TR}、{N_DV}/{P_DV}：通過")
P("")
P("[0] 三方最終重算（基準＋定量＋CNN｜LR）vs D_fusion")
for part in ("OOF", "dev"):
    c_ = chk[part]
    P(f"  {part}: 重算 {c_['auroc']:.6f}｜D_fusion {c_['d_fusion']:.6f}｜要求 {c_['ref']:.4f} 四位一致={c_['round4_ok']}｜完全一致={c_['exact_ok']}｜CI 一致={c_['ci_same']}"
      + (f"（{DEVNOTE}）" if part == "dev" else ""))
if "max_abs_diff_vs_all_fusion_scores" in chk:
    P(f"  逐例分數與 D_fusion/tables/all_fusion_scores.csv 最大差 {chk['max_abs_diff_vs_all_fusion_scores']:.2e}")
P("")


def t1line(r):
    return (f"  {r.model:<28s} AUROC {r.auroc:.4f} [{r.ci_lo:.4f},{r.ci_hi:.4f}]  年齡配對 {r.matched:.4f} [{r.m_ci_lo:.4f},{r.m_ci_hi:.4f}]"
            f"  Δ基準 {r.d_base:+.4f} [{r.d_base_lo:+.4f},{r.d_base_hi:+.4f}]  ΔCNN {r.d_cnn:+.4f} [{r.d_cnn_lo:+.4f},{r.d_cnn_hi:+.4f}]"
            f"  Δ三方 {r.d_fin3:+.4f} [{r.d_fin3_lo:+.4f},{r.d_fin3_hi:+.4f}]")


for part in ("OOF", "dev"):
    P(f"[1] 主表 {part}" + (f"（{DEVNOTE}）" if part == "dev" else "（train 5-fold OOF，主證據）") + "：病人層級 bootstrap %d 次（年齡配對 %d 次）" % (NB, NBM))
    for _, r in T1[T1.part == part].iterrows():
        P(t1line(r))
    P("")
P("[1b] 配對差值（A − B）")
for _, r in T1b.iterrows():
    P(f"  {r.part:<3s} {r.A} − {r.B}: ΔAUROC {r.d_auroc:+.4f} [{r.d_lo:+.4f},{r.d_hi:+.4f}] P(Δ≤0)={r.p_le0:.3f}  Δ配對 {r.d_matched:+.4f} [{r.dm_lo:+.4f},{r.dm_hi:+.4f}] {r.note}")
P("")
P("[2] 逐 fold AUROC（OOF）")
pv_ = T2[T2.model.isin([BASEK, CNNK, MILK, AVGK, FIN3, "基準＋定量＋CNN＋MIL｜LR", "基準＋CNN＋MIL｜LR", "基準＋MIL｜LR"])].pivot(index="model", columns="fold", values="auroc")
P(pv_.round(4).to_string())
pv2 = T2[T2.model == MILK].set_index("fold")[["d_base", "d_cnn", "d_fin3"]]
P("  MIL 逐 fold Δ：\n" + pv2.round(4).to_string())
P("")
P("[3] 分層（AUROC；Δ 為 vs 基準／vs CNN／vs 三方，[ ] 為配對 bootstrap 95% CI）")
P("  各群大小：")
for _, r in pd.DataFrame(sizes).iterrows():
    P(f"    {r.part:<3s} {r.subgroup:<28s} 陽 {r.npos:>5d} 陰 {r.nneg:>6d} {'' if r.evaluated else '（陽或陰 <5，不算 AUROC；見 t4 逐例百分位）'}")
FOCUS = ["大小：大（large／moderate）", "型別：食道旁", "大型或混合／食道旁（tier T1）", "CNN crop 部分超出（z_cov<1）",
         "CNN crop 部分超出（z_cov<1）群內", "CNN crop 覆蓋<75%", "無食道 mask", "小 × 滑動", "全部陽性 對 高通報群陰性"]
for part in ("OOF", "dev"):
    P(f"  重點群 {part}" + (f"（{DEVNOTE}）" if part == "dev" else ""))
    for g in FOCUS + [g for g in T3.subgroup.unique() if g not in FOCUS]:
        d = T3[(T3.part == part) & (T3.subgroup == g)]
        if not len(d):
            continue
        P(f"    ◆ {g}（陽 {d.npos.iloc[0]}／陰 {d.nneg.iloc[0]}）")
        for _, r in d[d.model.isin([BASEK, CNNK, MILK, AVGK, FIN3, "基準＋定量＋CNN＋MIL｜LR", "基準＋CNN＋MIL｜LR"])].iterrows():
            P(f"       {r.model:<26s} {r.auroc:.4f}  Δ基準 {r.d_base:+.4f}  ΔCNN {r.d_cnn:+.4f} [{f4(r.d_cnn_lo)},{f4(r.d_cnn_hi)}]"
              f"  Δ三方 {r.d_fin3:+.4f} [{f4(r.d_fin3_lo)},{f4(r.d_fin3_hi)}]")
P("")
P("[3b] 覆蓋不完整／無食道 mask／大型 陽性逐例：分數在同 part 全部陰性中的百分位（t4_small_group_cases.csv）")
if len(T4):
    g4 = T4.assign(grp=np.where(T4.no_eso, "無食道 mask", np.where(T4.z_cov < 0.75, "覆蓋<75%", np.where(T4.z_cov < 1, "部分超出", "大型（覆蓋完整）"))))
    P(g4.groupby(["part", "grp"])[[c for c in T4.columns if c.startswith("pct_")]].median().round(3).to_string())
P("")
P("[4] 注意力")
for m_ in attn_msg:
    P("  " + m_)
if T5 is not None:
    s5 = pd.read_csv(OUT + "/t5b_attn_dz_summary.csv")
    for part in ("OOF", "dev"):
        P(f"  最高權重小塊 z 偏移（mm，相對食道最低點，+＝頭側）{part}" + (f"（{DEVNOTE}）" if part == "dev" else ""))
        for _, r in s5[s5.part == part].iterrows():
            P(f"    {r.group:<24s} n={r.n:>6d} 中位 {r.dz_top_median:+6.1f} [IQR {r.dz_top_q25:+.1f},{r.dz_top_q75:+.1f}]"
              f"  <0: {r.frac_below_eso_low:.2f}  0–20: {r.frac_0_20mm:.2f}  >20: {r.frac_above_20mm:.2f}  top w 中位 {r.top_attn_median:.2f}"
              + (f"  陽 vs 陰 dz AUROC {r.auroc_dz_top_pos_vs_neg:.3f}" if r.group == "陽性" else ""))
P("")
P("輸出：t1_main.csv、t1b_pairwise.csv、t2_per_fold.csv、t3_subgroups.csv、t3_subgroup_sizes.csv、t4_small_group_cases.csv、"
  "t5_attn_top_per_case.csv、t5b_attn_dz_summary.csv、t5c_attn_dz_hist.csv、fusion_coef.json、eval.txt、run.log")
P(f"耗時 {time.time() - t0:.0f} s")
open(OUT + "/eval.txt", "w").write("\n".join(L) + "\n")
open(OUT + "/run.log", "a").write("\n".join(LOG) + "\n")
print("\n".join(L))
