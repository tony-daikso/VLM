#!/usr/bin/env python3
"""E_R4 — 小葉間隔增厚 三分類（陽性／灰區／陰性）：nodule3 的 R4（只有 RADAR）／F4（＋OWL）累積雙頭 logistic 堆疊，純 5 mm 輸入。

stages
  probe : emb_radar / emb_owl probe（E_radar.npy、E_owl.npy 上的 A＝≥灰區、B＝陽性 二元 LR），train 5-fold OOF＋全 train 重訓；
          C 在 {0.001,0.003,0.01,0.03,0.1} 以 train OOF 頭 AUROC 選。dev 列只用全 train 模型預測（此步不評估）。
  fit   : 各特徵集的堆疊器（nodule3 n3_stack.nested 同法：fold-k 堆疊器用其他 fold 的 OOF 列；C 在 CS 上以 OOF 選；
          全 train 重訓存模型）。兩種：cum＝雙頭 A/B LR → cum_to3；soft＝multinomial LR（C 以 OOF 陽 vs 陰 AUROC 選）。
          只產出 train OOF；dev 預測留到 dev stage。
  oofeval : train OOF 全部指標（標準 y3 與 G_noCOVID），病人 bootstrap 1000，配對 Δ vs arm C、vs D3_fusion final；
            依 train OOF 主指標選 final。
  dev   : 只跑一次（work/dev.done 哨兵）：全 train 模型預測 dev，評估全部指標。
"""
import argparse, json, os, sys, time, pickle
import numpy as np, pandas as pd, joblib
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import er4_common as R  # noqa: E402
R.install_guard()
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
NJ = int(os.environ.get("ER4_NJ", "4"))
for d in (R.W, R.T, R.MD, R.SC_DIR, R.LOGD):
    os.makedirs(d, exist_ok=True)


def frame():
    F = R.load_frame()
    F["tr"] = (F.split == "train").values
    return F


# ------------------------------------------------------------------ probes
def stage_probe():
    F = frame(); vols = F.index.values; tr = F.tr.values; dv = ~tr; fold = F.fold.values; y3 = F.y3.values
    lab = tr & ~np.isnan(y3)
    mm = pd.read_pickle(R.MC + "/master.pkl")
    assert (mm.index.values == vols).all(), "E_*.npy row order != C_features master"
    specs = {"emb_radar": (R.MC + "/E_radar.npy", 64), "emb_owl": (R.MC + "/E_owl.npy", 0)}
    out = {}
    for name, (path, pca) in specs.items():
        t0 = time.time()
        X = np.asarray(np.load(path, mmap_mode="r"), np.float32)
        assert X.shape[0] == len(vols)
        keep = np.where(~np.all(np.isnan(X[lab]), 0) & (np.nanstd(X[lab], 0) > 0))[0]
        X = X[:, keep]

        def fac(C):
            st = [SimpleImputer(strategy="mean"), StandardScaler()]
            if pca:
                st.append(PCA(n_components=pca, svd_solver="randomized", random_state=0))
            return make_pipeline(*st, LogisticRegression(C=C, max_iter=3000))
        cols, info = {}, {}
        for head, yy in (("A", (y3 >= 1).astype(float)), ("B", (y3 == 2).astype(float))):
            yy = np.where(np.isnan(y3), np.nan, yy)
            best = None
            for C in (0.001, 0.003, 0.01, 0.03, 0.1):
                ms = Parallel(n_jobs=NJ)(delayed(lambda k: fac(C).fit(X[lab & (fold != k)], yy[lab & (fold != k)]))(k) for k in range(5))
                p = np.full(len(vols), np.nan)
                for k, m in zip(range(5), ms):
                    p[tr & (fold == k)] = m.predict_proba(X[tr & (fold == k)])[:, 1]
                a = R.auc_vec(yy[tr], p[tr], np.ones((1, tr.sum()), np.float32))[0]
                if best is None or a > best[0]:
                    best = (a, C, p, ms)
            a, C, p, ms = best
            full = fac(C).fit(X[lab], yy[lab])
            p[dv] = full.predict_proba(X[dv])[:, 1]          # dev 列預測（不評估）
            joblib.dump({"folds": ms, "full": full, "keep": keep, "C": C, "src": path}, f"{R.MD}/probe_{name}_{head}.joblib")
            cols[f"{name}:{head}"] = R.logit(p); info[head] = {"C": C, "oof_auc_head": round(float(a), 4)}
        out[name] = pd.DataFrame(cols, index=vols)
        print(name, info, round(time.time() - t0), "s", flush=True)
        json.dump(info, open(f"{R.W}/probe_{name}.json", "w"), indent=1)
    pd.concat(out.values(), axis=1).to_pickle(R.W + "/probes.pkl")


# ------------------------------------------------------------------ blocks
def blocks(F):
    vols = F.index.values
    B = {}
    rad, owl = {}, {}
    for m, d in R.RADAR5.items():
        x, o = R.read_run(d, vols, None)
        assert (o.fold.reindex(vols[F.tr.values]).values == F.fold.values[F.tr.values]).all(), m
        rad[m] = x
    for e, d in R.OWL5.items():
        x, o = R.read_run(d, vols, None)
        assert (o.fold.reindex(vols[F.tr.values]).values == F.fold.values[F.tr.values]).all(), e
        owl[e] = x
    findings = [c for c in rad["xgb"].columns if c != "fold"]
    others = [f for f in findings if f != R.FIND]
    lg = lambda df, c: R.logit(df[c].values)
    B["base_radar"] = (np.c_[tuple(lg(rad[m], R.FIND) for m in rad)], [f"radar:{m}" for m in rad])
    B["base_owl"] = (np.c_[tuple(lg(owl[e], R.FIND) for e in owl)], [f"owl:{e}" for e in owl])
    B["cross_radar"] = (np.stack([np.mean([lg(rad[m], f) for m in rad], 0) for f in others], 1), [f"xr:{f}" for f in others])
    B["cross8"] = (np.stack([np.mean([lg(x, f) for x in list(rad.values()) + list(owl.values())], 0) for f in others], 1),
                   [f"x8:{f}" for f in others])
    for g, runs in (("opt6_radar", R.OPT6_RADAR), ("opt6_owl", R.OPT6_OWL)):
        cols, nm = [], []
        for n, d in runs.items():
            if not os.path.exists(d + "/meta.json"):
                print("missing opt6 run", d, flush=True); continue
            x, o = R.read_run(d, vols)
            assert not np.isnan(x).any(), n
            assert (o.fold.reindex(vols[F.tr.values]).values == F.fold.values[F.tr.values]).all(), n
            cols.append(R.logit(x)); nm.append(f"{g}:{n}")
        if cols:
            B[g] = (np.stack(cols, 1), nm)
    Pb = pd.read_pickle(R.W + "/probes.pkl").reindex(vols)
    for g in ("emb_radar", "emb_owl"):
        c = [x for x in Pb.columns if x.startswith(g + ":")]
        B[g] = (Pb[c].values, c)
    # arm C（D3_main）與 D3_fusion final 的三類機率 → Z = [log Pg/Pn, log Pp/Pn]
    o = pd.read_csv(R.D3M_SCORES + "/oof_scores.csv", index_col="volume")
    d = pd.read_csv(R.D3M_SCORES + "/dev_scores.csv", index_col="volume")
    PC = pd.concat([o, d]).reindex(vols)[["C_p_neg", "C_p_grey", "C_p_pos"]].values
    fz = pickle.load(open(R.FUS_PRED, "rb"))
    sel = json.load(open(R.FUS_SEL))["chosen"]
    PF = pd.DataFrame(fz["P"][sel], index=np.asarray(fz["vols"]).astype(str)).reindex(vols).values
    assert not np.isnan(PC).any() and not np.isnan(PF).any()
    B["armC"] = (R.Z(PC), ["armC:lgn", "armC:lpn"])
    B["fus"] = (R.Z(PF), ["fus:lgn", "fus:lpn"])
    for k, (X, nm) in B.items():
        assert X.shape == (len(vols), len(nm)) and np.isfinite(X).all(), k
    return B, {"armC": PC, "fus": PF, "fus_name": sel}


SETS = {
    # nodule3 原式（只有 RADAR）
    "R2": ["base_radar", "opt6_radar"],
    "R4": ["base_radar", "opt6_radar", "emb_radar"],
    "R4x": ["base_radar", "opt6_radar", "emb_radar", "cross_radar"],       # ＋RADAR 17 類交叉分數（RADAR base 全 18 類）
    "Re": ["emb_radar"],
    # ＋OWL 5 mm
    "F4": ["base_radar", "base_owl", "opt6_radar", "opt6_owl", "cross8", "emb_radar", "emb_owl"],
    "O4": ["base_owl", "opt6_owl", "emb_owl"],
    # 疊在 arm C / D3_fusion final 之上
    "C_only": ["armC"], "C+R4": ["armC", "base_radar", "opt6_radar", "emb_radar"],
    "C+R4x": ["armC", "base_radar", "opt6_radar", "emb_radar", "cross_radar"],
    "C+F4": ["armC", "base_radar", "base_owl", "opt6_radar", "opt6_owl", "cross8", "emb_radar", "emb_owl"],
    "Fu_only": ["fus"], "Fu+R4": ["fus", "base_radar", "opt6_radar", "emb_radar"],
    "Fu+R4x": ["fus", "base_radar", "opt6_radar", "emb_radar", "cross_radar"],
    "Fu+F4": ["fus", "base_radar", "base_owl", "opt6_radar", "opt6_owl", "cross8", "emb_radar", "emb_owl"],
}


def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def _fit(X, y, C):
    return lr(C).fit(X, y)


def nested(X, y, tr, fold, score, k_out):
    """nodule3 n3_stack.nested：每個 C 做 5 個 fold 模型 → OOF；以 score 選 C；全 train 重訓。只回 train OOF。"""
    lab = tr & ~np.isnan(y)
    best = None
    for C in CS:
        ms = Parallel(n_jobs=NJ)(delayed(_fit)(X[lab & (fold != k)], y[lab & (fold != k)].astype(int), C) for k in range(5))
        P = np.full((len(y), k_out), np.nan)
        for k, m in zip(range(5), ms):
            pr = m.predict_proba(X[tr & (fold == k)])
            P[tr & (fold == k)] = pr[:, 1:] if k_out == 1 else pr
        sc = score(P)
        if best is None or sc > best[0] + 1e-6:
            best = (sc, C, P, ms)
    sc, C, P, ms = best
    full = _fit(X[lab], y[lab].astype(int), C)
    return {"score": sc, "C": C, "P": P, "folds": ms, "full": full}


def stage_fit():
    F = frame(); tr = F.tr.values; fold = F.fold.values; y3 = F.y3.values
    B, ref = blocks(F)
    ya = np.where(np.isnan(y3), np.nan, (y3 >= 1).astype(float)); yb = np.where(np.isnan(y3), np.nan, (y3 == 2).astype(float))
    one = np.ones((1, tr.sum()), np.float32)
    auc1 = lambda yy: (lambda P: R.auc_vec(yy[tr], P[tr, 0], one)[0])
    m1 = np.isin(y3[tr], [0, 2])

    def pn_auc(P):
        s = np.log(np.clip(P[tr, 2], 1e-12, 1)) - np.log(np.clip(P[tr, 0], 1e-12, 1))
        return R.auc_vec(np.where(m1, (y3[tr] == 2).astype(float), np.nan), s, one)[0]
    rows, OOF = [], {}
    for s, parts in SETS.items():
        miss = [b for b in parts if b not in B]
        if miss:
            print("skip", s, "missing", miss, flush=True); continue
        t0 = time.time()
        X = np.concatenate([B[b][0] for b in parts], 1); names = sum([B[b][1] for b in parts], [])
        rA = nested(X, ya, tr, fold, auc1(ya), 1); rB = nested(X, yb, tr, fold, auc1(yb), 1)
        rS = nested(X, y3, tr, fold, pn_auc, 3)
        Pc = R.cum_to3(rA["P"][:, 0], rB["P"][:, 0])
        OOF[f"{s}|cum"] = Pc[tr]; OOF[f"{s}|soft"] = rS["P"][tr]
        joblib.dump({"features": names, "blocks": parts, "A": {k: rA[k] for k in ("C", "folds", "full")},
                     "B": {k: rB[k] for k in ("C", "folds", "full")}, "soft": {k: rS[k] for k in ("C", "folds", "full")}},
                    f"{R.MD}/stack_{s.replace('+', 'p')}.joblib")
        r = {"set": s, "blocks": "+".join(parts), "n_feat": len(names), "C_A": rA["C"], "C_B": rB["C"], "C_soft": rS["C"],
             "oof_headA": round(rA["score"], 4), "oof_headB": round(rB["score"], 4),
             "oof_pn_cum": round(pn_auc(Pc), 4), "oof_pn_soft": round(rS["score"], 4),
             "sec": round(time.time() - t0)}
        rows.append(r); print(r, flush=True)
    pd.DataFrame(rows).to_csv(R.T + "/t1_stack_oof_selection.csv", index=False)
    vt = F.index.values[tr]
    for k, P in OOF.items():
        assert P.shape == (tr.sum(), 3)
    out = pd.DataFrame({f"{k}:{c}": P[:, j] for k, P in OOF.items() for j, c in enumerate(("p_neg", "p_grey", "p_pos"))}, index=vt)
    out.insert(0, "fold", fold[tr])
    out.to_csv(R.SC_DIR + "/oof_scores.csv", float_format="%.6g")
    json.dump({"fus_name": ref["fus_name"], "blocks": {k: v[1] for k, v in B.items()}, "gfull_agree": F.attrs["gfull_agree"]},
              open(R.W + "/fit_meta.json", "w"), indent=1, ensure_ascii=False)


def _pad(P, tr):
    Q = np.full((len(tr), 3), np.nan); Q[tr] = P[tr] if P.shape[0] == len(tr) else P
    return Q


# ------------------------------------------------------------------ evaluation
REF_C, REF_F = "arm C（D3_main，B8＋17 類＋年齡性別 softmax）", "D3_fusion final（e1_int_a_ALL）"
METRICS = [("M1", "陽性 vs 陰性（去灰區）【主】", "pn", 2, [0]), ("M1m", "陽性 vs 陰性 年齡配對 ±2 歲", "pn", 2, [0]),
           ("M5", "肺浸潤陽性層內：陽性 vs 陰性", "pn", 2, [0]), ("M2", "陽性 vs 灰區", "pg", 2, [1]),
           ("M4", "灰區 vs 陰性", "gn", 1, [0]), ("M3", "陽性 vs（灰區＋陰性）", "pr", 2, [0, 1])]


def evaluate(F, models, tag, nb, seed):
    """models: dict name -> P3 [n_rows,3] aligned with F rows. returns long table."""
    Wb = R.boot_weights(F.patient.values, nb, seed)
    Wm = np.vstack([np.ones((1, len(F)), np.float32), Wb])
    Wmm = Wm[:min(501, len(Wm))]
    rows = []
    for lab_name, ycol in (("標準 y3（G_full）", "y3"), ("G_noCOVID", "y3_nc")):
        y3 = F[ycol].values
        for mid, mname, key, pos, negs in METRICS:
            y = np.where(y3 == pos, 1.0, np.where(np.isin(y3, negs), 0.0, np.nan))
            if mid == "M5":
                y = np.where(F.op.values == 1, y, np.nan)
            A = {}
            for n, P in models.items():
                s = R.scores3(P)[key]
                A[n] = R.matched_vec(y, s, F.age.values.astype(float), Wmm) if mid == "M1m" else R.auc_vec(y, s, Wm)
            for n, a in A.items():
                r = {"資料": tag, "標籤": lab_name, "指標": mid, "指標名稱": mname, "模型": n, "AUROC": round(a[0], 4),
                     "CI_lo": round(np.nanpercentile(a[1:], 2.5), 4), "CI_hi": round(np.nanpercentile(a[1:], 97.5), 4),
                     "n_pos": int(np.nansum(y == 1)), "n_neg": int(np.nansum(y == 0)), "n_boot": len(a) - 1}
                for rn, short in ((REF_C, "armC"), (REF_F, "fusion")):
                    if n != rn and rn in A:
                        dl = a - A[rn]
                        r[f"Δvs{short}"] = round(dl[0], 4)
                        r[f"Δvs{short}_CI"] = f"{np.nanpercentile(dl[1:], 2.5):+.4f}～{np.nanpercentile(dl[1:], 97.5):+.4f}"
                rows.append(r)
            print(tag, lab_name, mid, {n: round(a[0], 4) for n, a in A.items()}, flush=True)
    return pd.DataFrame(rows)


def ref_models(F, rowsel):
    vols = F.index.values
    o = pd.read_csv(R.D3M_SCORES + "/oof_scores.csv", index_col="volume")
    d = pd.read_csv(R.D3M_SCORES + "/dev_scores.csv", index_col="volume")
    S = pd.concat([o, d]).reindex(vols)
    fz = pickle.load(open(R.FUS_PRED, "rb")); sel = json.load(open(R.FUS_SEL))["chosen"]
    PF = pd.DataFrame(fz["P"][sel], index=np.asarray(fz["vols"]).astype(str)).reindex(vols).values
    rad = R.logit(R.read_run(R.RADAR5["shared_mlp"], vols)[0])
    sig = lambda z: 1 / (1 + np.exp(-z))
    bin3 = lambda z: np.c_[1 - sig(z), np.full(len(z), 1e-9), sig(z)]       # 二元分數：pn＝pg＝pr＝logit（排序等價）
    return {REF_C: S[["C_p_neg", "C_p_grey", "C_p_pos"]].values[rowsel], REF_F: PF[rowsel],
            "base(RADAR) radar_shared_mlp（二元）": bin3(rad)[rowsel]}


def load_oof_models(F):
    tr = F.tr.values
    o = pd.read_csv(R.SC_DIR + "/oof_scores.csv", index_col=0).reindex(F.index.values[tr])
    keys = sorted({c.rsplit(":", 1)[0] for c in o.columns if c != "fold"}, key=lambda k: list(o.columns).index(k + ":p_neg"))
    return {k: o[[f"{k}:p_neg", f"{k}:p_grey", f"{k}:p_pos"]].values for k in keys}


def stage_oofeval():
    F = frame(); tr = F.tr.values
    Ft = F[tr]
    models = {**ref_models(F, tr), **load_oof_models(F)}
    T = evaluate(Ft, models, "train OOF", 1000, 0)
    T.to_csv(R.T + "/t2_oof_metrics_ci.csv", index=False)
    m1 = T[(T.指標 == "M1") & (T.標籤 == "標準 y3（G_full）")].set_index("模型").AUROC
    cand = m1.drop([REF_C, REF_F, "base(RADAR) radar_shared_mlp（二元）"])
    fam = {"R4 系（只有 RADAR）": [k for k in cand.index if k.split("|")[0] in ("R2", "R4", "R4x", "Re")],
           "F4 系（RADAR＋OWL）": [k for k in cand.index if k.split("|")[0] in ("F4", "O4")],
           "疊在 arm C 上": [k for k in cand.index if k.startswith("C")],
           "疊在 D3_fusion 上": [k for k in cand.index if k.startswith("Fu")]}
    choice = {f: max(ks, key=lambda k: cand[k]) for f, ks in fam.items() if ks}
    choice["overall"] = cand.idxmax()
    json.dump({"rule": "train OOF M1（陽性 vs 陰性，標準 y3）最大；dev 未參與", "choice": choice,
               "oof_M1": {k: float(cand[k]) for k in choice.values()}}, open(R.W + "/choice.json", "w"), indent=1, ensure_ascii=False)
    print(choice, flush=True)


def stage_dev():
    done = R.W + "/dev.done"
    if os.path.exists(done):
        sys.exit("dev already scored once — refusing")
    assert os.path.exists(R.W + "/choice.json"), "run oofeval first (selection before dev)"
    open(done, "w").write(time.ctime())
    F = frame(); dv = ~F.tr.values
    B, _ = blocks(F)
    preds = {}
    for s, parts in SETS.items():
        p = f"{R.MD}/stack_{s.replace('+', 'p')}.joblib"
        if not os.path.exists(p):
            continue
        M = joblib.load(p); assert M["blocks"] == parts
        X = np.concatenate([B[b][0] for b in parts], 1)[dv]
        pa = M["A"]["full"].predict_proba(X)[:, 1]; pb = M["B"]["full"].predict_proba(X)[:, 1]
        preds[f"{s}|cum"] = R.cum_to3(pa, pb); preds[f"{s}|soft"] = M["soft"]["full"].predict_proba(X)
    out = pd.DataFrame({f"{k}:{c}": P[:, j] for k, P in preds.items() for j, c in enumerate(("p_neg", "p_grey", "p_pos"))},
                       index=F.index.values[dv])
    out.to_csv(R.SC_DIR + "/dev_scores.csv", float_format="%.6g")
    models = {**ref_models(F, dv), **preds}
    T = evaluate(F[dv], models, "dev（只評一次）", 1000, 1)
    T.to_csv(R.T + "/t3_dev_metrics_ci.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["probe", "fit", "oofeval", "dev"])
    a = ap.parse_args()
    {"probe": stage_probe, "fit": stage_fit, "oofeval": stage_oofeval, "dev": stage_dev}[a.stage]()
