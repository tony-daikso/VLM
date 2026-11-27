#!/usr/bin/env python3
"""肺浸潤（lung_opacity）5 mm agent D：把肺結節 5 mm 最終堆疊裡的「R4」概念套到肺浸潤。CPU only（nice 10）。

R4（肺結節，all5mm/heads/U6_stacks/out5mm/R4，u6_n3_stack.py）＝只用 RADAR 系 5 mm 頭的 OOF logit 做 LR 堆疊：
  U3 5 個 RADAR base（lin_gate／mlp_gate／shared_mlp／organ_attn／xgb）＋U5 9 個 RADAR-only nod_rflat* 頭＋radar5.h5 emb lin_r 頭。
肺浸潤沒有專屬的 RADAR-only opt6 頭（nod_rflat*、lin_r 都只有 lung_nodule 一欄），所以 R4 在肺浸潤上的對應物是：
  R4_same   ：5 個 U3 RADAR base 的 lung_opacity 欄（5 維）
  R4_18     ：5 個 U3 RADAR base × 18 類 logit（90 維；「RADAR 18-head stack」）
  R4_18_owl3：R4_18＋3 個 U4 OWL base 的 lung_opacity 欄（93 維；= 現行 stack 的輸入＋RADAR 跨疾病欄）
  ALL144    ：8 個 base × 18 類（144 維；stack_radar5_owl3 的 kind=all 但逐疾病選 C）
  R4_18_owl3_mt11：R4_18_owl3＋ens3_mt11_age／ens3_mt11_w0 的 lung_opacity（95 維；opt6 extras 變體）
每個變體：StandardScaler＋LR（balanced），外層 split.csv 5 fold OOF；C 在外層訓練折內以內層 4-fold CV 選（巢狀，C 選擇不碰外層測試折）。
dev＝全 train 以 5-fold OOF 選 C 後重訓，只預測一次。之後：
  融合 F(R4)＝LR([s5 logit, R4 logit])（與 B_fusion 同樣 cross-fit），以及 F(s17)、F(s17＋R4) 以檢查與 B「其他 17 類」的重疊。
評估：train OOF 主（v6 二元、uncertain 遮罩）；病人層級 bootstrap 1,000；年齡 ±2 歲配對（radar_probe.matched_auc 等價，bootstrap 1,000）；
  子群：GGO 型陽性 對 全部陰性、全部陽性 對 有肋膜積液陰性、全部陽性 對 有小葉間隔增厚陰性、實質化／混合型陽性 對 全部陰性；dev 只看方向。
血統：程式內逐項驗證（tables/lineage.csv）；audit hook 擋所有薄切路徑、test_locked、官方 valid。"""
import os, sys, json, pickle, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
O = "/media/daikso/Tony/CT-rate/owl18"
A5 = O + "/all5mm"
D = O + "/lung_opacity_5mm/D_R4"
W, T, MOD, LG = D + "/work", D + "/tables", D + "/models", D + "/logs"
for d in (W, T, MOD, LG):
    os.makedirs(d, exist_ok=True)
FIND = "lung_opacity"
NJ = int(os.environ.get("D4_NJ", "3"))
NB = 1000
FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "nodule_feats",
          "mosaic_attenuation_analysis", "/owl18/owl_probe", "/owl18/radar_probe", "/owl18/opt6/", "out_thin", "thinhw", "out_repro",
          "nodule_enc", "emb_thin", "seg_thin", "/deprecated/", "lung_opacity_analysis", "repro_thin", "runs_thin", "/owl18/emb/",
          "/owl18/patches", "quant_raw.pkl", "Tony_backup_20261116", "/owl18/nodule3/")


def _audit(ev, args):
    if ev != "open" or not args:
        return
    p = args[0]
    if isinstance(p, (bytes, os.PathLike)):
        p = os.fsdecode(p)
    if isinstance(p, str):
        for f in FORBID:
            if f in p:
                raise PermissionError(f"D_R4 guard: forbidden path opened: {p}")


T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- AUROC helpers (weighted = bootstrap via patient multiplicity)
def wauc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    if w is None:
        w = np.ones(len(y))
    ok = ~np.isnan(y) & ~np.isnan(s) & (w > 0)
    y, s, w = y[ok], s[ok], w[ok]
    pos = y == 1; neg = y == 0
    sn, wn = s[neg], w[neg]
    o = np.argsort(sn, kind="mergesort"); sn, wn = sn[o], wn[o]
    cw = np.concatenate([[0.0], np.cumsum(wn)])
    sp_, wp = s[pos], w[pos]
    lo = cw[np.searchsorted(sn, sp_, "left")]; hi = cw[np.searchsorted(sn, sp_, "right")]
    den = wp.sum() * cw[-1]
    return float((wp * (lo + 0.5 * (hi - lo))).sum() / den) if den > 0 else np.nan


def matched_wauc(y, s, g, tol=2, w=None):
    """年齡 ±tol 歲配對 AUROC：每個陽性只和年齡相差 ≤tol 歲的陰性比較（整數年齡、w=None 時等同 radar_probe.matched_auc）。"""
    y = np.asarray(y, float); s = np.asarray(s, float); g = np.asarray(g, float)
    if w is None:
        w = np.ones(len(y))
    ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(g) & (w > 0)
    y, s, g, w = y[ok], s[ok], g[ok].astype(np.int64), w[ok]
    neg = y == 0
    grp = {}
    for gv in np.unique(g[neg]):
        m = neg & (g == gv); sn, wn = s[m], w[m]
        o = np.argsort(sn, kind="mergesort")
        grp[gv] = (sn[o], np.concatenate([[0.0], np.cumsum(wn[o])]))
    num = den = 0.0
    pos = np.where(y == 1)[0]; gp = g[pos]
    for gv in np.unique(gp):
        idx = pos[gp == gv]; sp_, wp = s[idx], w[idx]
        for d in range(-tol, tol + 1):
            t = grp.get(gv + d)
            if t is None:
                continue
            sn, cw = t
            lo = cw[np.searchsorted(sn, sp_, "left")]; hi = cw[np.searchsorted(sn, sp_, "right")]
            num += (wp * (lo + 0.5 * (hi - lo))).sum(); den += wp.sum() * cw[-1]
    return num / den if den > 0 else np.nan


def boot_weights(patients, n_boot, seed):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(patients), return_inverse=True)
    ng = inv.max() + 1
    out = np.empty((n_boot, len(inv)), np.float32)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv]
    return out


def main():
    sys.addaudithook(_audit)
    LIN = []

    def lin(item, path, kind, ok, note):
        LIN.append({"項目": item, "路徑": path, "類型": kind, "驗證": "通過" if ok else "不通過", "依據": note})
        assert ok, f"lineage check failed: {item} {note}"

    # ------------------------------------------------------------ rows / labels (report-derived)
    sp = pd.read_csv(O + "/split.csv", index_col="volume")
    sp = sp[sp.split.isin(["train", "dev"])]
    assert len(sp) == 23868 and set(sp.official_split) == {"train"}
    vols = sp.index.values
    tr = (sp.split == "train").values; dv = ~tr
    fold = np.where(tr, sp.fold.fillna(-1).values, -1).astype(int)
    age = sp.age.values.astype(float); pid = sp.patient_id.values
    L = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(vols)
    y = L[FIND].values.astype(float)
    eff = L["pleural_effusion"].values; sep = L["interlobular_septal_thickening"].values
    BM = pd.read_pickle(O + "/lung_opacity_5mm/B_fusion/work/master.pkl").reindex(vols)   # 只取 v6 detail.pattern（報告衍生）
    assert np.allclose(np.nan_to_num(BM.y.values, nan=-1), np.nan_to_num(y, nan=-1)) and (BM.fold.values == fold).all()
    pat = BM.pattern.values
    lin("標籤", "owl18/labels_disease18.csv＋B_fusion/work/master.pkl（v6 pattern）", "報告文字衍生", True,
        f"train 陽 {int(np.nansum(y[tr] == 1))}／陰 {int(np.nansum(y[tr] == 0))}；pattern 來自 full_v6_merged.jsonl（只取 train／dev text_id）")

    # ------------------------------------------------------------ inputs + lineage
    RAD = ["lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb"]
    OWL = ["E2__sel__stdunit", "E3_late__sel__stdunit", "E0__sel__stdunit"]
    BASES = [("radar:" + b, f"{A5}/heads/U3_radar_base/out5mm/{b}") for b in RAD] + \
            [("owl:" + b, f"{A5}/heads/U4_owl_probe/out5mm/{b}") for b in OWL]
    FIND18 = None
    Z = []
    for b, p in BASES:
        o = pd.read_csv(p + "/oof_scores.csv"); d = pd.read_csv(p + "/dev_scores.csv")
        cols = [c for c in o.columns if c not in ("volume", "fold")]
        FIND18 = FIND18 or cols
        assert cols == FIND18 and len(cols) == 18
        ok = set(o.volume) == set(vols[tr]) and set(d.volume) == set(vols[dv]) and \
            (o.set_index("volume").reindex(vols[tr]).fold.values == fold[tr]).all()
        lin(f"base {b}", p, "5 mm base（在 5 mm 特徵上重新訓練）", ok, f"OOF {len(o)}／dev {len(d)}；OOF fold 與 split.csv 逐列一致")
        X = pd.concat([o.drop(columns="fold").set_index("volume"), d.set_index("volume")]).reindex(vols)[FIND18].values.astype(float)
        assert np.isfinite(X).all()
        Z.append(logit(X))
    Z = np.stack(Z, 1)                                                  # [N, 8, 18]
    for nm in RAD:
        t = open(f"{A5}/heads/U3_radar_base/out5mm/logs/{nm}.log").read()[:3000]
        lin(f"U3 {nm} 輸入", "U3_radar_base/out5mm/logs", "5 mm 特徵", "radar5.h5" in t and "'organs': 'rule'" in t,
            "log args：h5＝all5mm/features/radar5/ctrate_radar5.h5、organs＝rule")
    for nm in ("E0_max", "E0_mean", "E2_max", "E2_mean", "E3_late_max", "E3_late_mean"):
        t = open(f"{A5}/heads/U4_owl_probe/out5mm/v6/logs/probe_{nm}_unit.log").read()[:3000]
        lin(f"U4 {nm} 輸入", "U4_owl_probe/out5mm/v6/logs", "5 mm 特徵", "emb_matrix_5mm.npz" in t, "matrix＝emb_matrix_5mm.npz")
    mk = open(f"{A5}/features/nano5_logs/logs/main_482364_s0.log").read()
    lin("5 mm mask／RADAR／OWL 萃取", "all5mm/features（nano5 job 482364）", "5 mm 影像上萃取", "thin=False" in mk,
        "a5_gpu：輸入 vol5，TotalSegmentator 在 5 mm 影像上重跑")
    pr = open(f"{A5}/src/a5_prep.py").read()
    lin("vol5", "all5mm/src/a5_prep.py", "薄切→模擬 5 mm（唯一允許的薄切使用）", ("ft_cache" not in pr) and ("thick_slab" in pr or "slab_matrix" in pr),
        "原始 CT → canonical → 5 mm boxcar slab；不讀 ft_cache 或任何 mask")
    # opt6 mt11 extras（5 mm U5 runs＋redo5mm runs）
    U5 = f"{A5}/heads/U5_opt6/out5mm"; MY = f"{O}/redo5mm/atelectasis/opt6_5mm/runs"
    t = open(f"{A5}/heads/U5_opt6/src/run5mm.sh").read()
    lin("U5 5 mm 資料", "U5_opt6/src/run5mm.sh", "5 mm 特徵", "features/radar5.h5" in t and "owl5" in t, "radar5.h5、owl5 emb → emb_matrix_5mm")

    def run_dir(n):
        for base in (MY, U5):
            if os.path.exists(f"{base}/{n}/meta.json"):
                return f"{base}/{n}"
        raise FileNotFoundError(n)

    def ens(members):
        Ps = []
        for m in members:
            p = run_dir(m)
            o = pd.read_csv(p + "/oof_scores.csv"); d = pd.read_csv(p + "/dev_scores.csv")
            ok = set(o.volume) == set(vols[tr]) and set(d.volume) == set(vols[dv]) and \
                (o.set_index("volume").reindex(vols[tr]).fold.values == fold[tr]).all()
            lin(f"opt6 head {m}", p, "5 mm head（opt6_u5，5 mm emb／radar5.h5）", ok, "OOF／dev 列完整；fold 與 split.csv 一致")
            Ps.append(pd.concat([o.drop(columns="fold").set_index("volume"), d.set_index("volume")]).reindex(vols)[FIND].values.astype(float))
        return logit(np.mean(Ps, 0))
    E_mt11a = ens(["mt11_age", "mt11_age_s1", "mt11_age_s2"])
    E_mt11w = ens(["mt11_w0", "mt11_w0_s1", "mt11_w0_s2"])
    # s5 / s17（現行 5 mm 最佳，opt6 final 5 mm＋Platt）
    S5D = O + "/redo5mm/atelectasis/opt6_5mm/final"
    so = pd.read_csv(S5D + "/scores_train_oof_prob.csv", index_col="volume"); sd = pd.read_csv(S5D + "/scores_dev_prob.csv", index_col="volume")
    lin("s5（現行最佳）", S5D, "純 5 mm opt6 final＋Platt（redo5mm atel5_pure.py）", set(so.index) == set(vols[tr]) and set(sd.index) == set(vols[dv]),
        "肺浸潤欄＝stack_radar5_owl3（kind=same，C=0.1）＋Platt；8 個 5 mm base")
    S = pd.concat([so, sd]).reindex(vols)
    s5 = logit(S[FIND].values); S17 = logit(S.drop(columns=[FIND]).values)
    fi = FIND18.index(FIND)

    # ------------------------------------------------------------ variants
    RADZ = Z[:, :5, :]
    VAR = {
        "R4_same": RADZ[:, :, fi],
        "R4_18": RADZ.reshape(len(vols), -1),
        "R4_18_owl3": np.c_[RADZ.reshape(len(vols), -1), Z[:, 5:, fi]],
        "ALL144": Z.reshape(len(vols), -1),
        "R4_18_owl3_mt11": np.c_[RADZ.reshape(len(vols), -1), Z[:, 5:, fi], E_mt11a, E_mt11w],
        "s17": S17,
    }
    CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
    lab = ~np.isnan(y)
    folds = [int(k) for k in sorted(set(fold[tr]))]

    def fit(X, yy, C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X, yy)

    def cv_pick(X, yy, ff):
        """在給定列（含 fold id ff）內做 CV 選 C，回傳最佳 C 與每個 C 的 CV AUROC。"""
        fs = sorted(set(ff))
        jobs = [(C, k) for C in CS for k in fs]
        ms = Parallel(n_jobs=NJ)(delayed(fit)(X[ff != k], yy[ff != k], C) for C, k in jobs)
        P = {C: np.full(len(yy), np.nan) for C in CS}
        for (C, k), m in zip(jobs, ms):
            P[C][ff == k] = m.decision_function(X[ff == k])
        sc = {C: wauc(yy, P[C]) for C in CS}
        return max(sc, key=sc.get), sc, P

    preds, info = {}, {}
    for name, X in VAR.items():
        t0 = time.time()
        out = np.full(len(vols), np.nan); chosen = {}
        fold_models = {}
        for k in folds:
            a = tr & lab & (fold != k)
            C, sc, _ = cv_pick(X[a], y[a], fold[a])                     # 內層 4-fold（外層 fold k 不參與）
            m = fit(X[a], y[a], C); fold_models[k] = m; chosen[k] = C
            b = tr & (fold == k); out[b] = m.decision_function(X[b])
        a = tr & lab
        Cf, scf, _ = cv_pick(X[a], y[a], fold[a])                       # 全 train：5-fold 選 C → 重訓 → dev 一次
        mf = fit(X[a], y[a], Cf); out[dv] = mf.decision_function(X[dv])
        preds[name] = out
        info[name] = {"dim": int(X.shape[1]), "outer_C": chosen, "full_C": Cf, "full_cv": scf, "sec": round(time.time() - t0)}
        pickle.dump({"variant": name, "full_model": mf, "full_C": Cf, "fold_models": fold_models, "outer_C": chosen,
                     "inputs": name, "bases": BASES, "findings18": FIND18}, open(f"{MOD}/stk_{name}.pkl", "wb"))
        log(name, "dim", X.shape[1], "outer C", chosen, "OOF", round(wauc(y[tr & lab], out[tr & lab]), 4), f"{time.time() - t0:.0f}s")

    # ------------------------------------------------------------ fusion with s5 (B_fusion 同法)
    def crossfit(cols, name):
        Xc = np.column_stack(cols).astype(float)
        o = np.full(len(vols), np.nan)
        for k in folds:
            a = tr & lab & (fold != k); b = tr & (fold == k)
            o[b] = LogisticRegression(C=1.0, max_iter=2000).fit(Xc[a], y[a]).decision_function(Xc[b])
        a = tr & lab
        m = LogisticRegression(C=1.0, max_iter=2000).fit(Xc[a], y[a]); o[dv] = m.decision_function(Xc[dv])
        pickle.dump({"model": m, "inputs": name, "coef": m.coef_.tolist()}, open(f"{MOD}/fuse_{name}.pkl", "wb"))
        info["fuse_" + name] = {"coef": m.coef_.ravel().round(4).tolist()}
        return o

    preds["s5"] = s5
    for name in ("R4_same", "R4_18", "R4_18_owl3", "ALL144", "R4_18_owl3_mt11", "s17"):
        preds["s5+" + name] = crossfit([s5, preds[name]], "s5+" + name)
    for name in ("R4_18", "R4_18_owl3"):
        preds[f"s5+s17+{name}"] = crossfit([s5, preds["s17"], preds[name]], f"s5+s17+{name}")
    pd.DataFrame(preds, index=vols).assign(split=sp.split.values, fold=fold).to_csv(f"{W}/preds.csv", float_format="%.6f")
    json.dump(info, open(f"{W}/fit_info.json", "w"), indent=1, default=str)

    # ------------------------------------------------------------ evaluation
    negm = lab & (y == 0); posm = lab & (y == 1)
    SUB = {"全部": lab,
           "GGO 型陽性 對 全部陰性": (posm & (pat == "ground_glass")) | negm,
           "實質化／混合型陽性 對 全部陰性": (posm & np.isin(pat, ["consolidation", "mixed"])) | negm,
           "全部陽性 對 有肋膜積液陰性": posm | (negm & (eff == 1)),
           "全部陽性 對 有小葉間隔增厚陰性": posm | (negm & (sep == 1))}
    cnt = {k: {"train 陽": int((v & posm & tr).sum()), "train 陰": int((v & negm & tr).sum()),
               "dev 陽": int((v & posm & dv).sum()), "dev 陰": int((v & negm & dv).sum())} for k, v in SUB.items()}
    json.dump(cnt, open(f"{T}/subgroup_counts.json", "w"), indent=1, ensure_ascii=False)
    BWt = boot_weights(pid[tr], NB, 0); BWd = boot_weights(pid[dv], NB, 1)
    rs = {"oof": tr, "dev": dv}; BW = {"oof": BWt, "dev": BWd}

    def ci(a, b, msk, part, agem=False):
        r = rs[part]; m = msk[r]; yy = y[r][m]; aa = a[r][m]; bb = b[r][m]; gg = age[r][m]
        if agem:
            f = lambda s, w=None: matched_wauc(yy, s, gg, w=w)
        else:
            f = lambda s, w=None: wauc(yy, s, w)
        d0 = f(aa) - f(bb)
        ds = np.array([f(aa, w[m]) - f(bb, w[m]) for w in BW[part]])
        return d0, np.nanpercentile(ds, 2.5), np.nanpercentile(ds, 97.5)

    def auc_ci(a, msk, part, agem=False):
        r = rs[part]; m = msk[r]; yy = y[r][m]; aa = a[r][m]; gg = age[r][m]
        f = (lambda w=None: matched_wauc(yy, aa, gg, w=w)) if agem else (lambda w=None: wauc(yy, aa, w))
        v = f(); bs = np.array([f(w[m]) for w in BW[part][:200]])        # 單一 AUROC 的 CI 用 200 次（Δ 用 1,000 次）
        return v, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)

    rows = []
    order = ["s5", "R4_same", "R4_18", "R4_18_owl3", "ALL144", "R4_18_owl3_mt11", "s17", "s5+R4_same", "s5+R4_18", "s5+R4_18_owl3",
             "s5+ALL144", "s5+R4_18_owl3_mt11", "s5+s17", "s5+s17+R4_18", "s5+s17+R4_18_owl3"]
    for nm in order:
        p = preds[nm]
        for part in ("oof", "dev"):
            for sub, msk in list(SUB.items()) + [("全部（年齡 ±2 歲配對）", lab)]:
                agem = sub.startswith("全部（年齡")
                v, lo, hi = auc_ci(p, msk, part, agem)
                r = {"模型": nm, "資料": part, "評估": sub, "AUROC": v, "CI_lo": lo, "CI_hi": hi}
                if nm != "s5":
                    d, dlo, dhi = ci(p, s5, msk, part, agem)
                    r.update({"Δ vs s5": d, "Δ_lo": dlo, "Δ_hi": dhi})
                rows.append(r)
        log("eval", nm)
        pd.DataFrame(rows).to_csv(f"{T}/metrics_all.csv", index=False, float_format="%.4f")
    # 與 s17 的重疊
    ov = []
    for nm in ("R4_same", "R4_18", "R4_18_owl3", "ALL144"):
        m = tr & lab
        ov.append({"變體": nm, "Spearman vs s5（OOF）": pd.Series(preds[nm][m]).corr(pd.Series(s5[m]), method="spearman"),
                   "Spearman vs s17 分數（OOF）": pd.Series(preds[nm][m]).corr(pd.Series(preds["s17"][m]), method="spearman")})
        if f"s5+s17+{nm}" in preds:
            d, lo, hi = ci(preds[f"s5+s17+{nm}"], preds["s5+s17"], lab, "oof")
            ov[-1].update({"Δ(s5+s17+R4 − s5+s17) OOF": d, "lo": lo, "hi": hi})
    pd.DataFrame(ov).to_csv(f"{T}/overlap_s17.csv", index=False, float_format="%.4f")
    # OOF-only 選擇（不看 dev）
    M_ = pd.DataFrame(rows)
    oo = M_[(M_["資料"] == "oof") & (M_["評估"] == "全部")].set_index("模型")["AUROC"]
    best = oo.idxmax()
    json.dump({"best_by_oof": best, "oof": oo.round(4).to_dict()}, open(f"{T}/selection.json", "w"), indent=1, ensure_ascii=False)
    pd.DataFrame(LIN).to_csv(f"{T}/lineage.csv", index=False)
    log("best by OOF", best, round(oo[best], 4), "DONE")


if __name__ == "__main__":
    main()
