#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm — G_r4 agent C：肺結節 R4 做法搬到本病的「堆疊＋評估」。

輸入（全部 5 mm 血統）
  - A_baseline/baseline_scores.csv：case_id、split、fold（fold 一律用這份）、label、score（5 mm 基準＝opt6 final＝Platt(stack)）、age
  - B_quant/quant_oof.csv：s_gbm（主）、patient_id（bootstrap 群組）
  - C_cnn/cnn_oof.csv、cnn_dev.csv
  - RADAR 5 通用頭：all5mm/heads/U3_radar_base/out5mm/<b>/{oof,dev}_scores.csv 的 hiatal_hernia 欄
  - OWL 3 base：all5mm/heads/U4_owl_probe/out5mm/<b>__sel__stdunit/{oof,dev}_scores.csv（只給「8 base＋專用頭」變體）
  - 專用頭：--heads 目錄（預設 G_r4/heads_a、G_r4/heads_b）底下自動收集，格式見 load_heads() docstring
  - D_fusion/tables/all_fusion_scores.csv、t1_fusion_main.csv：只用來驗證三方重算一致
模型
  1. R4-like 堆疊：RADAR 5 通用頭 logit＋所有專用頭 logit → StandardScaler＋LogisticRegression（= R4 的 fit_bin）。
     nested：fold k 的堆疊只用其他 4 fold 的 OOF 列訓練；C 在內層 CV（其他 4 fold 再分 4 fold）選（--cmode inner，預設），
     或照 R4 在整體 OOF 上選（--cmode r4）。dev 用 full-train 堆疊（C 由 train 5-fold CV 選，= R4）。
     對照：只有專用頭的堆疊、RADAR 5 通用頭堆疊（無專用頭）、8 base＋專用頭 堆疊。
  2. 融合（= D_fusion：logit 輸入、LogisticRegression(C=1.0)、逐 fold 用其他 fold 的 OOF 列、dev 用全 train）：
     三方（重算驗證）、四方（＋R4-like）、R4-like 取代基準、8base 專用堆疊取代基準、三方＋專用頭堆疊。
評估：AUROC、病人層級 bootstrap 1000 次 CI、±2 歲年齡配對 AUROC（bootstrap 200 次）、配對差值 bootstrap — 指標函式逐字複製自
D_fusion/src/d_fusion.py（bootstrap seed 與列順序相同，三方的數字與 CI 會和 D_fusion 完全一樣）。
test_locked 不讀（只讀 id 清單做斷言）。選擇只看 OOF；dev 只評一次。
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, glob, json, pickle, shutil, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm"
O = "/media/daikso/Tony/CT-rate/owl18"
G = R + "/G_r4"
U3 = O + "/all5mm/heads/U3_radar_base/out5mm"
U4 = O + "/all5mm/heads/U4_owl_probe/out5mm"
RADAR5 = ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"]
OWL3 = ["E0__sel__stdunit", "E2__sel__stdunit", "E3_late__sel__stdunit"]
FIN = "hiatal_hernia"
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)          # = U6 u6_n3_stack.py CS (R4)
FORBID = ("/masks", "ctrate_radar.h5", "ft_cache", "A6000", "hiatal_hernia_analysis", "test_locked", "_thin", "thinhw",
          "out_repro", "deprecated", "Tony_backup")
N_TR, P_TR, N_DV, P_DV = 21484, 3013, 2384, 353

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
# ======================================================================= end of copied block


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def guard(p):
    rp = os.path.realpath(p)
    bad = [f for f in FORBID if f in p or f in rp]
    assert not bad, f"forbidden input path {p} -> {rp} ({bad})"
    assert rp.startswith("/media/daikso/Tony/"), rp
    return p


def read_csv(p, **kw):
    return pd.read_csv(guard(p), **kw)


# ----------------------------------------------------------------------- specialist heads
ID_COLS = ("case_id", "volume")
META_COLS = {"split", "fold", "label", "y", "age", "sex", "patient_id"}
PLAIN = ("score", "hiatal_hernia", "prob")
SUFFIX = ("_oof_scores", "_dev_scores", "_oof", "_dev", "_train")


def is_score_col(c):
    return c in PLAIN or c.startswith(("score_", "logit", "p_", "prob_"))


def load_heads(dirs, ids, A, locked, notes):
    """自動收集專用頭。接受三種排列（同一目錄可混用）：
      (1) <dir>/<name>.csv                         一個檔涵蓋 train（OOF）＋dev 全部 23,868 列
      (2) <dir>/<name>_oof.csv ＋ <dir>/<name>_dev.csv（後綴也可為 _oof_scores/_dev_scores/_train）  兩檔合併
      (3) <dir>/<name>/oof_scores.csv ＋ dev_scores.csv（U3 out5mm 樣式）
    欄位：id 欄 = case_id 或 volume（必要）；分數欄 = score / hiatal_hernia / prob（頭名＝<name>），
      或 score_* / p_* / prob_* / logit*（一檔多頭，頭名＝<name>:<欄名>）。
      同時有 X 與 X_logit（如 heads_a 的 score＋score_logit）視為同一頭，只取 X_logit。
      只讀目錄最上層的 *.csv 與 <dir>/<name>/oof_scores.csv；更深的子目錄（runs/、data/、_alt/、_ref/）不讀。
      值在 [0,1] 視為機率 → logit(clip 1e-6)；欄名以 logit 開頭或值超出 [0,1] 視為已是 logit。
      選填 split / fold / label(或 y)：有的話必須與 baseline_scores.csv 一致（fold 只比 train 列）。
    檔名含 test 的一律不讀；沒有 id 欄或沒有分數欄的 csv 跳過並記在 notes；id 不完整或含 test_locked id → 中止。"""
    groups = {}
    for d in dirs:
        tag = os.path.basename(os.path.normpath(d))
        if not os.path.isdir(d):
            notes.append(f"專用頭目錄不存在：{d}（略過）"); continue
        guard(d)
        for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
            st = os.path.basename(f)[:-4]
            if "test" in st.lower():
                notes.append(f"略過（檔名含 test）：{f}"); continue
            key = st
            for sfx in SUFFIX:
                if st.endswith(sfx):
                    key = st[: -len(sfx)]; break
            groups.setdefault((tag, key), []).append(f)
        for sub in sorted(glob.glob(os.path.join(d, "*", "oof_scores.csv"))):
            sd = os.path.dirname(sub)
            fs = [sub] + ([os.path.join(sd, "dev_scores.csv")] if os.path.exists(os.path.join(sd, "dev_scores.csv")) else [])
            groups.setdefault((tag, os.path.basename(sd)), []).extend(fs)
    heads = {}
    ytrue = A.label.reindex(ids).values
    trm = (A.split.reindex(ids) == "train").values
    for (tag, key), fs in sorted(groups.items()):
        X = pd.concat([read_csv(f) for f in fs], ignore_index=True)
        idc = next((c for c in ID_COLS if c in X.columns), None)
        if idc is None:
            notes.append(f"略過（沒有 case_id/volume 欄）：{fs}"); continue
        sc = [c for c in X.columns if c not in META_COLS and c != idc and is_score_col(c)]
        if not sc:
            notes.append(f"略過（沒有分數欄 score/score_*/p_*/logit*）：{fs}"); continue
        assert not (set(X[idc].astype(str)) & locked), f"{fs} 含 test_locked id，中止"
        dup = X[idc].duplicated(keep=False)
        if dup.any():
            Y = X[dup].groupby(idc)[sc].nunique()
            assert (Y <= 1).all().all(), f"{fs}: 同一 case 有不同分數（oof/dev 重疊）"
            X = X.drop_duplicates(idc)
        X = X.set_index(idc).reindex(ids)
        miss = int(X[sc[0]].isna().sum())
        assert miss == 0, f"{fs}: 缺 {miss} 例（必須涵蓋 train OOF＋dev 全部 {len(ids)} 例）"
        if "fold" in X.columns:
            fa = A.fold.reindex(ids).values[trm]; fh = X["fold"].values[trm]
            assert np.array_equal(fa.astype(float), fh.astype(float)), f"{fs}: train fold 與 baseline_scores.csv 不一致"
        for lc in ("label", "y"):
            if lc in X.columns:
                assert np.array_equal(X[lc].values.astype(float), ytrue.astype(float)), f"{fs}: {lc} 與 baseline 不一致"
        if "split" in X.columns:
            assert (X["split"].values == A.split.reindex(ids).values).all(), f"{fs}: split 不一致"
        alias = {}
        for c in list(sc):               # heads_a 樣式：score（機率）＋score_logit（同一頭的 logit）→ 只取 logit 一欄
            for lc in (c + "_logit", "logit_" + c):
                if lc in sc:
                    pv = X[c].values.astype(float); lv = X[lc].values.astype(float)
                    ok = (pv > 1e-4) & (pv < 1 - 1e-4)
                    assert np.abs(lg(pv[ok]) - lv[ok]).max() < 1e-2, f"{fs}: {c} 與 {lc} 不一致"
                    sc.remove(c); alias[lc] = c
                    notes.append(f"{tag}:{key}：{c} 與 {lc} 是同一頭，只用 {lc}")
        for c in sc:
            v = X[c].values.astype(float)
            assert np.isfinite(v).all(), f"{fs}:{c} 有 NaN/inf"
            as_logit = c.startswith("logit") or c.endswith("_logit") or v.min() < 0 or v.max() > 1
            cn = alias.get(c, c)
            nm = f"{tag}:{key}" + ("" if cn in PLAIN else f":{cn}")
            heads[nm] = v if as_logit else lg(v)
            notes.append(f"專用頭 {nm}：{len(fs)} 檔，欄 {c}，{'視為 logit' if as_logit else '機率→logit'}；"
                         f"fold 欄{'有，已核對' if 'fold' in X.columns else '無（用 baseline fold）'}")
    return heads


def load_u(root, run, ids, A):
    o = read_csv(os.path.join(root, run, "oof_scores.csv")); d = read_csv(os.path.join(root, run, "dev_scores.csv"))
    o = o.set_index("volume"); d = d.set_index("volume")
    tr = A[A.split == "train"]
    assert np.array_equal(o.fold.reindex(tr.index).values.astype(float), tr.fold.values.astype(float)), f"{run} fold 不一致"
    s = pd.concat([o[FIN], d[FIN]])
    assert not s.index.duplicated().any()
    s = s.reindex(ids)
    assert s.notna().all(), f"{run} 缺分數"
    return lg(s.values)


# ----------------------------------------------------------------------- stacker (= R4 fit_bin)
def fit_bin(X, y, C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X, y)


def cv_oof(X, y, fold, C):
    out = np.full(len(y), np.nan)
    for k in np.unique(fold):
        te = fold == k
        out[te] = fit_bin(X[~te], y[~te], C).decision_function(X[te])
    return out


def pick_C(X, y, fold):
    sc = {C: auroc(y, cv_oof(X, y, fold, C)) for C in CS}
    return max(CS, key=lambda c: sc[c]), sc


def _outer(X, y, fold, k):
    te = fold == k
    Ck, sc = pick_C(X[~te], y[~te], fold[~te])           # 內層 CV：只用其他 4 個 fold
    m = fit_bin(X[~te], y[~te], Ck)
    return k, Ck, sc, m, m.decision_function(X[te])


def stack_nested(Xo, Xd, y, fold, n_jobs, cmode):
    folds = sorted(np.unique(fold))
    # R4 樣式：C 在整體 OOF 上選（與 U6 nested() 相同）
    r4sc = Parallel(n_jobs=n_jobs)(delayed(lambda C: (C, cv_oof(Xo, y, fold, C)))(C) for C in CS)
    r4auc = {C: auroc(y, s) for C, s in r4sc}
    C_r4 = max(CS, key=lambda c: r4auc[c]); oof_r4 = dict(r4sc)[C_r4]
    # 內層 CV 選 C
    res = Parallel(n_jobs=n_jobs)(delayed(_outer)(Xo, y, fold, k) for k in folds)
    oof_in = np.full(len(y), np.nan); fm = {}; Ck = {}; inner_sc = {}
    for k, c, sc, m, s in res:
        oof_in[fold == k] = s; fm[int(k)] = m; Ck[int(k)] = c; inner_sc[int(k)] = sc
    if cmode == "r4":
        fm = {int(k): fit_bin(Xo[fold != k], y[fold != k], C_r4) for k in folds}
    full = fit_bin(Xo, y, C_r4)                                # dev：full-train，C 由 train 5-fold CV 選（= R4）
    return dict(oof=oof_in if cmode == "inner" else oof_r4, dev=full.decision_function(Xd), cmode=cmode,
                C_r4=C_r4, oof_auc_r4=r4auc, C_inner_per_fold=Ck, inner_cv_auc=inner_sc,
                oof_auc_inner=auroc(y, oof_in), oof_auc_r4mode=r4auc[C_r4], fold_models=fm, full_model=full)


def fuse(Ztr, Zdv, y, fold):
    """= D_fusion：logit 輸入、LogisticRegression(C=1.0)、逐 fold 用其他 fold 的 OOF 列、dev 用全 train。"""
    st = np.full(len(y), np.nan); fc = {}
    for f in sorted(np.unique(fold)):
        te = fold == f
        m = LogisticRegression(C=1.0, max_iter=1000).fit(Ztr[~te], y[~te])
        st[te] = m.decision_function(Ztr[te]); fc[int(f)] = dict(coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))
    mf = LogisticRegression(C=1.0, max_iter=1000).fit(Ztr, y)
    return st, mf.decision_function(Zdv), dict(fulltrain=dict(coef=mf.coef_[0].tolist(), intercept=float(mf.intercept_[0])), per_fold=fc)


# ----------------------------------------------------------------------- bootstrap workers
def _boot_one(y, s, WW, ag, nbm):
    return np.array([auroc(y, s, w) for w in WW]), np.array([matched_auc(y, s, ag, w) for w in WW[:nbm]])


def _boot_sub(y, s, WW):
    return np.array([auroc(y, s, w) for w in WW])


def pct(a, q):
    return float(np.percentile(a, q))


# ======================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default=f"{G}/heads_a,{G}/heads_b", help="逗號分隔的專用頭目錄")
    ap.add_argument("--out", default=f"{G}/stack")
    ap.add_argument("--cmode", default="inner", choices=["inner", "r4"])
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--nb", type=int, default=NB)
    ap.add_argument("--nbm", type=int, default=NBM)
    ap.add_argument("--drop", default="heads_a:w0_lb,heads_a:unm05,heads_a:unm025,heads_b:lin_r_cum_A",
                    help="去重版 R4-like 堆疊要拿掉的專用頭（幾乎重複的 w0 類）")
    ap.add_argument("--dryrun", action="store_true", help="用 5 個 RADAR 通用頭當假專用頭，輸出到 <out>/dryrun")
    a = ap.parse_args()
    assert a.n_jobs <= 4, "執行緒上限 4"
    t0 = time.time()
    OUT = a.out + "/dryrun" if a.dryrun else a.out
    assert os.path.realpath(OUT).startswith(os.path.realpath(G)), "只寫 G_r4/ 底下"
    for s in ("tables", "models"):
        os.makedirs(f"{OUT}/{s}", exist_ok=True)
    notes, checks = [], []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail)); say("CHECK", "OK " if ok else "FAIL", name, detail)

    # ---------------- load (= D_fusion order)
    A = read_csv(R + "/A_baseline/baseline_scores.csv").set_index("case_id")
    Q = read_csv(R + "/B_quant/quant_oof.csv").set_index("volume")
    Cn = pd.concat([read_csv(R + "/C_cnn/cnn_oof.csv"), read_csv(R + "/C_cnn/cnn_dev.csv")]).set_index("case_id")
    S = read_csv(R + "/A_baseline/work/strata_cols.csv").set_index("volume")
    locked = set(open(O + "/ids_test_locked.txt").read().split())      # id 清單，只做斷言
    ids = A.index
    assert not (set(ids) & locked) and set(A.split) == {"train", "dev"}
    for X, nm in ((Q, "quant"), (Cn, "cnn"), (S, "strata")):
        assert set(X.index) == set(ids), nm
    M = A[["split", "fold", "label", "age", "score"]].rename(columns={"score": "base"})
    M["q_gbm"] = Q.s_gbm.reindex(ids); M["cnn"] = Cn.score.reindex(ids); M["patient_id"] = Q.patient_id.reindex(ids)
    trm = (M.split == "train").values
    check("quant fold/label/split 與 baseline 一致",
          (Q.fold.reindex(ids)[trm] == M.fold[trm]).all() and (Q.y.reindex(ids) == M.label).all() and (Q.split.reindex(ids) == M.split).all())
    M = M.join(S)
    Z = {"base": lg(M.base.values), "q_gbm": lg(M.q_gbm.values), "cnn": lg(M.cnn.values)}
    gen = {f"RADAR:{b}": load_u(U3, b, ids, A) for b in RADAR5}
    owl = {f"OWL:{b.split('__')[0]}": load_u(U4, b, ids, A) for b in OWL3}
    check("U3 RADAR 5／U4 OWL 3 的 OOF fold 與 baseline_scores.csv 一致", True, "load_u 內 assert 已通過")

    # ---------------- specialist heads
    if a.dryrun:
        fk = OUT + "/fake_heads"
        shutil.rmtree(fk, ignore_errors=True); os.makedirs(fk + "/sub", exist_ok=True)
        base = M[["split", "fold", "label"]].copy(); base.index.name = "case_id"
        for i, b in enumerate(RADAR5):     # 故意混用三種排列＋一個沒有 id 欄的雜檔，測 loader
            p = 1 / (1 + np.exp(-gen[f"RADAR:{b}"]))
            df = base.assign(score=p)
            if i < 2:
                df.reset_index().to_csv(f"{fk}/{b}.csv", index=False)
            elif i == 2:
                df[df.split == "train"].reset_index().to_csv(f"{fk}/{b}_oof.csv", index=False)
                df[df.split == "dev"].reset_index().drop(columns="fold").to_csv(f"{fk}/{b}_dev.csv", index=False)
            else:
                os.makedirs(f"{fk}/sub/{b}", exist_ok=True)
                o = df[df.split == "train"].reset_index().rename(columns={"case_id": "volume", "score": FIN})
                o[["volume", "fold", FIN]].to_csv(f"{fk}/sub/{b}/oof_scores.csv", index=False)
                d = df[df.split == "dev"].reset_index().rename(columns={"case_id": "volume", "score": FIN})
                d[["volume", FIN]].to_csv(f"{fk}/sub/{b}/dev_scores.csv", index=False)
        pd.DataFrame({"model": ["x"], "auroc": [0.8]}).to_csv(f"{fk}/summary_auc.csv", index=False)
        hdirs = [fk, fk + "/sub"]
    else:
        hdirs = [d for d in a.heads.split(",") if d]
        for d in hdirs:
            if not os.path.exists(os.path.join(d, "READY")):
                notes.append(f"警告：{d} 沒有 READY 檔")
    H = load_heads(hdirs, ids, A, locked, notes)
    for n_ in notes:
        say("NOTE", n_)
    assert H, "沒有任何專用頭"
    hn = list(H)
    if a.dryrun:
        mx = max(np.abs(H[f"fake_heads:{b}" if f"fake_heads:{b}" in H else f"sub:{b}"] - gen[f"RADAR:{b}"]).max() for b in RADAR5)
        check("dry run：5 個假專用頭讀回＝RADAR 通用頭 logit（三種檔案排列都讀得到）", len(H) == 5 and mx < 1e-4,
              f"讀到 {len(H)} 個頭 {hn}，max|Δlogit|={mx:.2e}（csv 存機率，精度損失）")

    tr = M[trm].copy(); dv = M[~trm].copy()
    ytr = tr.label.values.astype(int); ydv = dv.label.values.astype(int)
    fold = tr.fold.values.astype(int)
    check("case 數 train 21,484／陽性 3,013、dev 2,384／陽性 353",
          (len(tr), ytr.sum(), len(dv), ydv.sum()) == (N_TR, P_TR, N_DV, P_DV), f"{len(tr)}/{ytr.sum()}, {len(dv)}/{ydv.sum()}")
    check("fold 0–4 各 fold 都有陽性", sorted(np.unique(fold)) == [0, 1, 2, 3, 4] and all(ytr[fold == k].sum() > 0 for k in range(5)),
          str({int(k): (int((fold == k).sum()), int(ytr[fold == k].sum())) for k in range(5)}))

    def split2(v):
        return v[trm], v[~trm]

    # ---------------- scores dict (z on train OOF / dev)
    BASEK, QK, CK = "5 mm 基準（A）", "定量 GBM（B）", "裂孔 CNN（C）"
    sc_tr, sc_dv, kind = {}, {}, {}
    for k, z in ((BASEK, Z["base"]), (QK, Z["q_gbm"]), (CK, Z["cnn"])):
        sc_tr[k], sc_dv[k] = split2(z); kind[k] = "單頭（既有）"
    for k, z in list(gen.items()) + list(owl.items()):
        sc_tr["通用頭 " + k], sc_dv["通用頭 " + k] = split2(z); kind["通用頭 " + k] = "單頭（通用）"
    for k in hn:
        sc_tr["專用頭 " + k], sc_dv["專用頭 " + k] = split2(H[k]); kind["專用頭 " + k] = "單頭（專用）"

    # ---------------- stacks
    stk = {}
    SETS = {
        "R4-like 堆疊（RADAR5＋專用頭）": (list(gen), hn),
        "專用頭堆疊（只有專用頭）": ([], hn),
        "RADAR5 通用頭堆疊（無專用頭，對照）": (list(gen), []),
        "8 base＋專用頭 堆疊": (list(gen) + list(owl), hn),
    }
    DUP = [h for h in a.drop.split(",") if h in hn]
    R4D = "R4-like 去重版（RADAR5＋專用頭去重）"
    if DUP:
        SETS[R4D] = (list(gen), [h for h in hn if h not in DUP])
        notes.append(f"去重版拿掉：{DUP}")
        hz = np.column_stack([H[h] for h in hn])
        cc = pd.DataFrame(hz[trm], columns=hn).corr()
        notes.append("專用頭 train logit 相關 ≥ .99 的配對：" + "；".join(
            f"{hn[i]}~{hn[j]} {cc.iloc[i, j]:.5f}" for i in range(len(hn)) for j in range(i + 1, len(hn)) if cc.iloc[i, j] >= .99))
    GO = {**gen, **owl}
    for nm, (gs, hs) in SETS.items():
        X = np.column_stack([GO[g] for g in gs] + [H[h] for h in hs])
        r = stack_nested(X[trm], X[~trm], ytr, fold, a.n_jobs, a.cmode)
        r["features"] = gs + ["專用:" + h for h in hs]
        stk[nm] = r; sc_tr[nm], sc_dv[nm] = r["oof"], r["dev"]; kind[nm] = "堆疊"
        say(f"{nm}: n_feat={X.shape[1]} C_r4={r['C_r4']} C_inner={r['C_inner_per_fold']} "
            f"OOF(inner)={r['oof_auc_inner']:.4f} OOF(r4 選 C)={r['oof_auc_r4mode']:.4f} dev={auroc(ydv, r['dev']):.4f}")
    R4K, HK, S8K = "R4-like 堆疊（RADAR5＋專用頭）", "專用頭堆疊（只有專用頭）", "8 base＋專用頭 堆疊"

    # ---------------- fusions
    F3 = "基準＋定量＋CNN｜LR"
    FUS = {
        F3: [BASEK, QK, CK],
        "四方：基準＋定量＋CNN＋R4-like｜LR": [BASEK, QK, CK, R4K],
        "R4-like 取代基準：R4-like＋定量＋CNN｜LR": [R4K, QK, CK],
        "8base 專用堆疊取代基準：S8H＋定量＋CNN｜LR": [S8K, QK, CK],
        "三方＋專用頭堆疊：基準＋定量＋CNN＋H｜LR": [BASEK, QK, CK, HK],
    }
    if DUP:
        FUS["四方去重版：基準＋定量＋CNN＋R4-like 去重｜LR"] = [BASEK, QK, CK, R4D]
        FUS["R4-like 去重版取代基準：R4D＋定量＋CNN｜LR"] = [R4D, QK, CK]
    fco = {}
    for nm, inp in FUS.items():
        st, sd, cf = fuse(np.column_stack([sc_tr[i] for i in inp]), np.column_stack([sc_dv[i] for i in inp]), ytr, fold)
        sc_tr[nm], sc_dv[nm] = st, sd; kind[nm] = "融合"
        fco[nm] = dict(inputs=inp, sklearn="LogisticRegression(C=1.0)", **cf,
                       input_scale="logit；基準/定量/CNN = logit(clip(p,1e-6))，堆疊 = decision_function")
        say(f"{nm}: coef(full)={np.round(cf['fulltrain']['coef'], 3)} OOF={auroc(ytr, st):.4f} dev={auroc(ydv, sd):.4f}")

    # ---------------- 三方重算 vs D_fusion
    DF = read_csv(R + "/D_fusion/tables/all_fusion_scores.csv").set_index("case_id")
    T1D = read_csv(R + "/D_fusion/tables/t1_fusion_main.csv")
    d_tr = np.abs(DF[F3].reindex(tr.index).values - sc_tr[F3]).max(); d_dv = np.abs(DF[F3].reindex(dv.index).values - sc_dv[F3]).max()
    check("三方重算分數＝D_fusion all_fusion_scores（逐例）", max(d_tr, d_dv) < 1e-6, f"max|Δ| train {d_tr:.1e} dev {d_dv:.1e}")
    a3o, a3d = auroc(ytr, sc_tr[F3]), auroc(ydv, sc_dv[F3])
    ref = T1D[T1D.model == F3].set_index("part")
    check("三方 AUROC 與 D_fusion 一致（小數第四位內）", abs(a3o - ref.auroc["OOF"]) < 5e-5 and abs(a3d - ref.auroc["dev"]) < 5e-5,
          f"OOF {a3o:.4f}（D {ref.auroc['OOF']:.4f}）dev {a3d:.4f}（D {ref.auroc['dev']:.4f}）")
    a0o = auroc(ytr, sc_tr[BASEK])
    check("5 mm 基準 OOF AUROC＝.8394", abs(a0o - T1D[(T1D.model == BASEK) & (T1D.part == "OOF")].auroc.iloc[0]) < 5e-5, f"{a0o:.4f}")

    names = list(sc_tr)
    # ---------------- bootstrap (D_fusion seeds 0/1, same row order)
    say("bootstrap 開始", len(names), "個模型", round(time.time() - t0))
    W = boot_w(tr.patient_id.values, a.nb, 0); Wd = boot_w(dv.patient_id.values, a.nb, 1)
    atr, adv = tr.age.values, dv.age.values
    boot = {}
    for part, yy, SS, WW, ag in (("OOF", ytr, sc_tr, W, atr), ("dev", ydv, sc_dv, Wd, adv)):
        res = Parallel(n_jobs=a.n_jobs, max_nbytes="1M")(delayed(_boot_one)(yy, SS[k], WW, ag, a.nbm) for k in names)
        boot[part] = dict(zip(names, res))
        say("boot done", part, round(time.time() - t0))

    rows = []
    for part, yy, SS, ag in (("OOF", ytr, sc_tr, atr), ("dev", ydv, sc_dv, adv)):
        b0a, b0m = boot[part][BASEK]; b3a, b3m = boot[part][F3]
        a0 = auroc(yy, SS[BASEK]); am0 = matched_auc(yy, SS[BASEK], ag)
        a3 = auroc(yy, SS[F3]); am3 = matched_auc(yy, SS[F3], ag)
        for k in names:
            ba, bm = boot[part][k]
            aa = auroc(yy, SS[k]); am = matched_auc(yy, SS[k], ag)
            rows.append(dict(part=part, kind=kind[k], model=k, n=len(yy), pos=int(yy.sum()), auroc=aa,
                             ci_lo=pct(ba, 2.5), ci_hi=pct(ba, 97.5), matched=am, m_ci_lo=pct(bm, 2.5), m_ci_hi=pct(bm, 97.5),
                             d_base=aa - a0, d_base_lo=pct(ba - b0a, 2.5), d_base_hi=pct(ba - b0a, 97.5),
                             dm_base=am - am0, dm_base_lo=pct(bm - b0m, 2.5), dm_base_hi=pct(bm - b0m, 97.5),
                             d_3way=aa - a3, d_3way_lo=pct(ba - b3a, 2.5), d_3way_hi=pct(ba - b3a, 97.5),
                             dm_3way=am - am3, dm_3way_lo=pct(bm - b3m, 2.5), dm_3way_hi=pct(bm - b3m, 97.5)))
    T1 = pd.DataFrame(rows); T1.to_csv(OUT + "/tables/t1_main.csv", index=False)
    r3 = T1[(T1.model == F3)].set_index("part")
    check("三方 95% CI 與 D_fusion 相同（同 seed）",
          all(abs(r3.loc[p, c] - ref.loc[p, c]) < 1e-6 for p in ("OOF", "dev") for c in ("ci_lo", "ci_hi", "m_ci_lo", "m_ci_hi")) if a.nb == NB and a.nbm == NBM else True,
          ("" if a.nb == NB and a.nbm == NBM else "（bootstrap 次數非預設，未比對）") +
          f"OOF [{r3.ci_lo['OOF']:.4f},{r3.ci_hi['OOF']:.4f}] vs D [{ref.ci_lo['OOF']:.4f},{ref.ci_hi['OOF']:.4f}]；"
          f"dev [{r3.ci_lo['dev']:.4f},{r3.ci_hi['dev']:.4f}] vs D [{ref.ci_lo['dev']:.4f},{ref.ci_hi['dev']:.4f}]；"
          f"年齡配對 {r3.matched['OOF']:.4f} vs D {ref.matched['OOF']:.4f}")

    # pairwise
    PAIRS = [(R4K, "通用頭 RADAR:lin_gate"), (R4K, BASEK), (R4K, "RADAR5 通用頭堆疊（無專用頭，對照）"), (R4K, HK),
             (HK, BASEK), (HK, "通用頭 RADAR:lin_gate"), (S8K, BASEK), (S8K, R4K)] + \
            [(k, F3) for k in FUS if k != F3] + \
            [("R4-like 取代基準：R4-like＋定量＋CNN｜LR", "四方：基準＋定量＋CNN＋R4-like｜LR")] + \
            [("專用頭 " + h, "通用頭 RADAR:lin_gate") for h in hn] + \
            ([(R4D, R4K), (R4D, "通用頭 RADAR:lin_gate"), (R4D, BASEK), (R4D, "RADAR5 通用頭堆疊（無專用頭，對照）"),
              ("四方去重版：基準＋定量＋CNN＋R4-like 去重｜LR", "四方：基準＋定量＋CNN＋R4-like｜LR")] if DUP else [])
    pr = []
    for part, yy, SS, ag in (("OOF", ytr, sc_tr, atr), ("dev", ydv, sc_dv, adv)):
        for A_, B_ in PAIRS:
            (aa, am_), (ba, bm) = boot[part][A_], boot[part][B_]
            pr.append(dict(part=part, A=A_, B=B_, d_auroc=auroc(yy, SS[A_]) - auroc(yy, SS[B_]),
                           d_lo=pct(aa - ba, 2.5), d_hi=pct(aa - ba, 97.5),
                           d_matched=matched_auc(yy, SS[A_], ag) - matched_auc(yy, SS[B_], ag),
                           dm_lo=pct(am_ - bm, 2.5), dm_hi=pct(am_ - bm, 97.5)))
    T1b = pd.DataFrame(pr); T1b.to_csv(OUT + "/tables/t1b_pairwise.csv", index=False)

    # per fold
    pf = []
    for f in range(5):
        te = fold == f
        for k in names:
            pf.append(dict(fold=f, model=k, n=int(te.sum()), pos=int(ytr[te].sum()), auroc=auroc(ytr[te], sc_tr[k][te]),
                           matched=matched_auc(ytr[te], sc_tr[k][te], atr[te])))
    T2 = pd.DataFrame(pf)
    for ref_k, col in ((BASEK, "base"), (F3, "3way")):
        rr = T2[T2.model == ref_k].set_index("fold")
        T2["d_auroc_" + col] = T2.auroc - T2.fold.map(rr.auroc); T2["d_matched_" + col] = T2.matched - T2.fold.map(rr.matched)
    T2.to_csv(OUT + "/tables/t2_per_fold.csv", index=False)
    say("per fold done", round(time.time() - t0))

    # subgroups (= D_fusion submasks ＋ 大小／型別分層)
    def submasks(X):
        pos = X.label == 1; neg = X.label == 0
        g = {
            "小 × 滑動": (pos & (X.sizeg == "small") & (X.typeg == "sliding"), neg),
            "小型／輕度": (pos & (X.tier == "T3_小型／輕度"), neg),
            "滑動型": (pos & (X.typeg == "sliding"), neg),
            "大型或混合／食道旁": (pos & (X.tier == "T1_大型或混合／食道旁"), neg),
            "全部陽性 對 高通報群陰性": (pos, neg & X.rstyle.isin(HI_STYLES)),
            "全部陽性 對 全部陰性": (pos, neg),
        }
        for v, lab in (("small", "小"), ("nosize", "未寫大小"), ("large", "大"), ("moderate", "中")):
            g[f"大小分層：{lab}"] = (pos & (X.sizeg == v), neg)
        for v, lab in (("sliding", "滑動"), ("notype", "未寫型別"), ("parae", "食道旁／混合")):
            g[f"型別分層：{lab}"] = (pos & (X.typeg == v), neg)
        g["tier 分層：T2_滑動型或未寫大小"] = (pos & (X.tier == "T2_滑動型或未寫大小"), neg)
        return g

    sub = []
    for part, X, SS, WW in (("OOF", tr, sc_tr, W), ("dev", dv, sc_dv, Wd)):
        for gname, (mp, mn) in submasks(X).items():
            sel = (mp | mn).values
            yy = X.label.values[sel]; ag = X.age.values[sel]
            if yy.sum() < 5:
                continue
            wb = WW[:, sel]
            bb = dict(zip(names, Parallel(n_jobs=a.n_jobs, max_nbytes="1M")(delayed(_boot_sub)(yy, SS[k][sel], wb) for k in names)))
            a0 = auroc(yy, SS[BASEK][sel]); a3 = auroc(yy, SS[F3][sel])
            for k in names:
                aa = auroc(yy, SS[k][sel])
                sub.append(dict(part=part, subgroup=gname, npos=int(yy.sum()), nneg=int((yy == 0).sum()), model=k, auroc=aa,
                                ci_lo=pct(bb[k], 2.5), ci_hi=pct(bb[k], 97.5), matched=matched_auc(yy, SS[k][sel], ag),
                                d_base=aa - a0, d_base_lo=pct(bb[k] - bb[BASEK], 2.5), d_base_hi=pct(bb[k] - bb[BASEK], 97.5),
                                d_3way=aa - a3, d_3way_lo=pct(bb[k] - bb[F3], 2.5), d_3way_hi=pct(bb[k] - bb[F3], 97.5)))
        say("sub done", part, round(time.time() - t0))
    T3 = pd.DataFrame(sub); T3.to_csv(OUT + "/tables/t3_submetrics.csv", index=False)
    d3 = read_csv(R + "/D_fusion/tables/t3_submetrics.csv")
    mm = T3.merge(d3, on=["part", "subgroup", "model"], suffixes=("", "_D"))
    mx = float(np.abs(mm.auroc - mm.auroc_D).max()) if len(mm) else np.nan
    check("子群：基準／定量／CNN／三方 AUROC 與 D_fusion t3_submetrics 一致", len(mm) > 0 and mx < 1e-6, f"{len(mm)} 列比對，max|Δ|={mx:.1e}")

    # ---------------- save
    AS = pd.DataFrame({"split": ["train"] * len(tr) + ["dev"] * len(dv), "fold": list(fold) + [np.nan] * len(dv),
                       "label": list(ytr) + list(ydv)}, index=list(tr.index) + list(dv.index))
    for k in names:
        AS[k] = np.r_[sc_tr[k], sc_dv[k]]
    AS["fold"] = AS.fold.astype("Int64"); AS.index.name = "case_id"
    AS.to_csv(OUT + "/scores_all.csv", float_format="%.6f")
    for nm, r in stk.items():
        fn = {R4K: "r4like_stack.pkl", R4D: "r4like_dedup_stack.pkl", HK: "headonly_stack.pkl",
              S8K: "base8_heads_stack.pkl"}.get(nm, "radar5_stack.pkl")
        pickle.dump({k: r[k] for k in ("features", "cmode", "C_r4", "oof_auc_r4", "C_inner_per_fold", "inner_cv_auc",
                                       "oof_auc_inner", "oof_auc_r4mode", "fold_models", "full_model")} |
                    {"name": nm, "input": "logit(clip(p,1e-6)) of each feature, column order = features",
                     "oof": "fold k = fold_models[k] (fitted on other 4 folds)", "dev/new": "full_model.decision_function"},
                    open(f"{OUT}/models/{fn}", "wb"))
    json.dump(dict(fusions=fco, stacks={nm: dict(features=r["features"], cmode=r["cmode"], C_r4=r["C_r4"],
                                                C_inner_per_fold=r["C_inner_per_fold"], oof_auc_inner=r["oof_auc_inner"],
                                                oof_auc_r4mode=r["oof_auc_r4mode"]) for nm, r in stk.items()},
                   heads=hn, heads_dirs=hdirs, notes=notes, dryrun=a.dryrun),
              open(OUT + "/models/fusion_coef.json", "w"), indent=1, ensure_ascii=False)

    # ---------------- txt summary
    L = [f"食道裂孔疝氣 5 mm G_r4 堆疊＋評估（g_c_stack.py）{'【DRY RUN：假專用頭＝5 個 RADAR 通用頭，不是正式結果】' if a.dryrun else ''}",
         time.strftime("%Y-%m-%d %H:%M"), f"cmode={a.cmode}；bootstrap AUROC {a.nb} 次、年齡配對 {a.nbm} 次（病人層級，seed 同 D_fusion）",
         f"專用頭（{len(hn)}）：{hn}", "", "驗證檢查："]
    L += [f"  [{'OK' if ok else 'FAIL'}] {n_} {d_}" for n_, ok, d_ in checks]
    L += ["", "讀檔備註："] + [f"  {n_}" for n_ in notes]
    L += ["", "堆疊（C：r4＝在 OOF 上選；inner＝內層 CV 各 fold 選）："]
    for nm, r in stk.items():
        L.append(f"  {nm}: n_feat={len(r['features'])} C_r4={r['C_r4']} C_inner={r['C_inner_per_fold']} "
                 f"OOF(inner)={r['oof_auc_inner']:.4f} OOF(r4)={r['oof_auc_r4mode']:.4f}")
    f3 = lambda v: f"{v:.4f}"
    L += ["", "主表（AUROC [95% CI]｜年齡配對；Δ vs 5 mm 基準、Δ vs 三方，括號為配對差值 95% CI）："]
    for part in ("OOF", "dev"):
        L.append(f"-- {part}")
        for _, r in T1[T1.part == part].iterrows():
            L.append(f"  {r.model:<44s} {f3(r.auroc)} [{f3(r.ci_lo)},{f3(r.ci_hi)}]｜{f3(r.matched)} [{f3(r.m_ci_lo)},{f3(r.m_ci_hi)}]"
                     f"  Δ基準 {r.d_base:+.4f} [{r.d_base_lo:+.4f},{r.d_base_hi:+.4f}]  Δ三方 {r.d_3way:+.4f} [{r.d_3way_lo:+.4f},{r.d_3way_hi:+.4f}]")
    L += ["", "兩兩比較（A − B）："]
    for _, r in T1b.iterrows():
        L.append(f"  {r.part:<3s} {r.A} − {r.B}: {r.d_auroc:+.4f} [{r.d_lo:+.4f},{r.d_hi:+.4f}]｜年齡配對 {r.d_matched:+.4f} [{r.dm_lo:+.4f},{r.dm_hi:+.4f}]")
    key = [BASEK, "通用頭 RADAR:lin_gate", "RADAR5 通用頭堆疊（無專用頭，對照）", R4K] + ([R4D] if DUP else []) + [HK, S8K, F3,
           "四方：基準＋定量＋CNN＋R4-like｜LR"] + (["四方去重版：基準＋定量＋CNN＋R4-like 去重｜LR"] if DUP else []) + \
          ["R4-like 取代基準：R4-like＋定量＋CNN｜LR"]
    L += ["", "逐 fold AUROC（重點模型）：", T2[T2.model.isin(key)].pivot(index="model", columns="fold", values="auroc").reindex(key).round(4).to_string()]
    L += ["", "子群（重點模型，AUROC｜Δ三方 [CI]）："]
    for part in ("OOF", "dev"):
        for gname in T3[T3.part == part].subgroup.unique():
            x = T3[(T3.part == part) & (T3.subgroup == gname) & T3.model.isin(key)].set_index("model").reindex(key)
            L.append(f"  {part} {gname}（陽性 {int(x.npos.iloc[0])}）: " + "；".join(
                f"{m.split('｜')[0][:14]} {r.auroc:.3f}{'' if m == F3 else f' ({r.d_3way:+.3f} [{r.d_3way_lo:+.3f},{r.d_3way_hi:+.3f}])'}"
                for m, r in x.iterrows()))
    L.append(f"\n耗時 {round(time.time() - t0)} 秒；輸出 {OUT}/（tables/、models/、scores_all.csv）")
    open(OUT + ("/validation.txt" if a.dryrun else "/summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    nfail = sum(not ok for _, ok, _ in checks)
    say("DONE", "checks fail =", nfail)
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
