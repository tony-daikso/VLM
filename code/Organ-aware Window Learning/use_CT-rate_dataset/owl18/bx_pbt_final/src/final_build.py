#!/usr/bin/env python3
"""bx_pbt_final (CT-rate CPU): pack the official final 支氣管擴張 = bx_pbt_grade (b), 支氣管周圍增厚 = bx_pbt_grade (c).
Reporting only: selection is frozen in bx_pbt_grade/results/frozen_grade.json; dev is not used to choose anything.
bx_pbt_grade/ and d117_5mm_full/ are only read (gs_common / gs_run imported read-only, python -B: no .pyc written).

stages
  scores  final_{oof,dev}_scores.csv (volume, disease, score).  bx_pbt_grade masked 「不確定」 rows (training and its scores),
          so those rows have no score there.  To give the final model a score on EVERY ladder row:
            OOF : fold-k heads + fuser are refit exactly as gs_run (same graded rows, folds, seeds) and applied to the
                  不確定 rows of fold k (they were never in any training set) -> verified: graded-row OOF scores reproduce
                  results/grade_oof_scores_<f>.csv.gz
            dev : the frozen full-train model results/models/<f>_full_train.pkl is applied to all dev rows -> verified against
                  results/grade_dev_scores_<f>.csv.gz on graded rows.  (gs_run.py dev is NOT run; nothing is selected.)
  ladder  notion_bx_pbt ladder_eval procedure (v6 binary labels, d117_5mm_full eval rows, patient bootstrap 1,000,
          OOF seed 1 / dev seed 2, AUROC, ±2 y matched, 5-y bins weighted by min(n_pos, n_neg)).  First reproduces the
          old final row of ladder_metrics.csv, then new final, paired Δ new − old.  Also a graded-only subset
          (rows bx_pbt_grade scored) with the SAME bootstrap draws (columns of the full-row draw matrix).
  pack    m1_summary.csv (copied from bx_pbt_grade results, not recomputed), final_config.json (md5s).
test_locked / master.pkl / thin-slice data never read."""
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
GR = O + "/bx_pbt_grade"
FIN = O + "/bx_pbt_final"
RES = FIN + "/results/"
sys.path.insert(0, GR + "/src")
import gs_common as C  # noqa: E402
import gs_run as R  # noqa: E402
from gs_common import L, say  # noqa: E402

SEL = {"bronchiectasis": "b", "peribronchial_thickening": "c"}
ZH = C.TARGETS
OLD = "A＋MIL＋D117（主要）"
DF = O + "/d117_5mm_full/results/"
LADDER_CSV = O + "/notion_bx_pbt/results/ladder_metrics.csv"
V6 = O + "/all5mm/heads/U5_opt6/data5mm/labels_traindev.csv"
FORBID = ("test_locked", "valid_", "master.pkl", "thin", "CTDATA")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def chk(p):
    for b in FORBID:
        assert b not in p, p
    return p


# ------------------------------------------------------------------ scores
def oof_fill(f, meth, F, Xq, E, g):
    keep = ~np.isnan(g)
    t, x = F[keep], F[~keep]
    tfn, wfn = R.SPEC[meth]
    y, sw = tfn(g[keep]), wfn(g[keep])
    fo, fx = t.fold.values, x.fold.values
    Xv, Ev = Xq.loc[t.index].values, E.loc[t.index].values
    Xx, Ex = Xq.loc[x.index].values, E.loc[x.index].values
    K = len(np.unique(y))
    Pq, Pe = np.full((len(t), K), np.nan), np.full((len(t), K), np.nan)
    Pqx, Pex = np.full((len(x), K), np.nan), np.full((len(x), K), np.nan)
    folds = sorted(np.unique(fo))
    assert set(np.unique(fx)) <= set(folds)
    tfs = {}
    for k in folds:                                   # = gs_run.emb_cache + head_oof, plus the extra rows of fold k
        m, mx = fo == k, fx == k
        tf = C.emb_tf()
        Ztr = tf.fit_transform(Ev[~m]); Zte = tf.transform(Ev[m]); tfs[k] = tf
        kw = {} if sw is None else {"sample_weight": sw[~m]}
        gq = C.gbm().fit(Xv[~m], y[~m], **kw)
        ge = C.emb_lr().fit(Ztr, y[~m], **kw)
        Pq[m] = gq.predict_proba(Xv[m]); Pe[m] = ge.predict_proba(Zte)
        if mx.any():
            Pqx[mx] = gq.predict_proba(Xx[mx]); Pex[mx] = ge.predict_proba(tf.transform(Ex[mx]))
        say(f"  {f} fold {k}: heads done (extra rows {int(mx.sum())})")
    Zf = R.fuser_inputs(meth, L(t["s0_" + f].values), t.M.values, Pq, Pe)
    Zfx = R.fuser_inputs(meth, L(x["s0_" + f].values), x.M.values, Pqx, Pex)
    S, Sx = np.full(len(t), np.nan), np.full(len(x), np.nan)
    for k in folds:                                   # = gs_run.fuse_oof
        m, mx = fo == k, fx == k
        kw = {} if sw is None else {"sample_weight": sw[~m]}
        fu = C.lrf().fit(Zf[~m], y[~m], **kw)
        S[m] = R.score(meth, fu.predict_proba(Zf[m]))
        if mx.any():
            Sx[mx] = R.score(meth, fu.predict_proba(Zfx[mx]))
    return pd.Series(S, index=t.index), pd.Series(Sx, index=x.index)


def stage_scores():
    os.makedirs(RES, exist_ok=True)
    info = {}
    # ---- OOF
    F = R.train_frame()
    GL, _, _ = R.grade_labels(F, "train")
    Graw = pd.read_csv(chk(C.PATHS["grade"])).set_index("volume")
    Xq, E = C.features(list(F.index))
    oof, prov = [], []
    for f, meth in SEL.items():
        g, _ = GL[f]
        t0 = time.time()
        S, Sx = oof_fill(f, meth, F, Xq, E, g)
        ref = pd.read_csv(chk(GR + f"/results/grade_oof_scores_{f}.csv.gz")).set_index("volume")
        assert list(ref.index) == list(S.index)
        d = float(np.abs(S.values - ref[meth].values).max())
        info[f"oof/{f}: max|refit graded-row score - bx_pbt_grade {meth}|"] = d
        info[f"oof/{f}: graded rows with |diff| > 1e-9"] = int((np.abs(S.values - ref[meth].values) > 1e-9).sum())
        info[f"oof/{f}: spearman(refit, bx_pbt_grade) graded rows"] = float(pd.Series(S.values).corr(pd.Series(ref[meth].values), method="spearman"))
        assert d < 0.05, d
        info[f"oof/{f}: graded rows, filled 不確定 rows"] = [int(len(S)), int(len(Sx))]
        info[f"oof/{f}: seconds"] = round(time.time() - t0)
        say(f"{f}: OOF repro max diff {d:.3g}; filled {len(Sx)}")
        full = pd.concat([ref[meth], Sx]).reindex(F.index)          # graded rows: the bx_pbt_grade file value itself
        assert not full.isna().any()
        oof.append(pd.DataFrame({"volume": F.index, "disease": f, "score": full.values}))
        col = C.GRADE_COL[f]
        prov.append(pd.DataFrame({"part": "oof", "disease": f, "volume": Sx.index, "grade_v2": Graw[col].reindex(Sx.index).values,
                                  "v6": F.loc[Sx.index, "v6_" + f].values, "fold": F.loc[Sx.index, "fold"].values, "score": Sx.values}))
    pd.concat(oof).to_csv(FIN + "/final_oof_scores.csv", index=False)
    # ---- dev (frozen full-train model applied; gs_run dev stage NOT run)
    Fd = R.dev_frame()
    GLd, _, _ = R.grade_labels(Fd, "dev")
    Xqd, Ed = C.features(list(Fd.index))
    dev = []
    for f, meth in SEL.items():
        mdl = pickle.load(open(chk(GR + f"/results/models/{f}_full_train.pkl"), "rb"))
        s = R.apply_models(mdl["methods"], mdl["emb_tf"], Xqd.values, Ed.values, L(Fd["s0_" + f].values), Fd.M.values, [meth])[meth]
        s = pd.Series(s, index=Fd.index)
        ref = pd.read_csv(chk(GR + f"/results/grade_dev_scores_{f}.csv.gz")).set_index("volume")
        d = float(np.abs(s.reindex(ref.index).values - ref[meth].values).max())
        info[f"dev/{f}: max|full-train model on graded rows - bx_pbt_grade {meth}|"] = d
        assert d < 1e-6, d
        g, _ = GLd[f]
        miss = Fd.index[np.isnan(g)]
        assert set(miss) == set(Fd.index) - set(ref.index)
        info[f"dev/{f}: graded rows, filled 不確定 rows"] = [int(len(ref)), int(len(miss))]
        say(f"{f}: dev repro max diff {d:.3g}; filled {len(miss)}")
        full = pd.concat([ref[meth], s.loc[miss]]).reindex(Fd.index)
        assert not full.isna().any()
        dev.append(pd.DataFrame({"volume": Fd.index, "disease": f, "score": full.values}))
        col = C.GRADE_COL[f]
        prov.append(pd.DataFrame({"part": "dev", "disease": f, "volume": miss, "grade_v2": Graw[col].reindex(miss).values,
                                  "v6": Fd.loc[miss, "v6_" + f].values, "fold": -1, "score": s.loc[miss].values}))
    pd.concat(dev).to_csv(FIN + "/final_dev_scores.csv", index=False)
    pd.concat(prov).to_csv(RES + "filled_uncertain_rows.csv", index=False)
    info["reads"] = sorted(set(C.READ_LOG))
    json.dump(info, open(RES + "scores_checks.json", "w"), ensure_ascii=False, indent=1)
    say(json.dumps(info, ensure_ascii=False, indent=1))


# ------------------------------------------------------------------ ladder
METRIC_COLS = ["AUROC", "AUROC CI 低", "AUROC CI 高", "±2歲配對", "±2歲 CI 低", "±2歲 CI 高", "5歲層配對", "5歲層 CI 低", "5歲層 CI 高"]


def mrow(r):
    pc = lambda v, q: float(np.nanpercentile(v, q))
    return {"AUROC": r["auc"], "AUROC CI 低": pc(r["b_auc"], 2.5), "AUROC CI 高": pc(r["b_auc"], 97.5),
            "±2歲配對": r["m2"], "±2歲 CI 低": pc(r["b_m2"], 2.5), "±2歲 CI 高": pc(r["b_m2"], 97.5),
            "5歲層配對": r["bin5"], "5歲層 CI 低": pc(r["b_bin5"], 2.5), "5歲層 CI 高": pc(r["b_bin5"], 97.5)}


def stage_ladder():
    sp = pd.read_csv(chk(O + "/split.csv")).set_index("volume")
    Lb = pd.read_csv(chk(V6)).set_index("volume")
    lad = pd.read_csv(chk(LADDER_CSV))
    new = {p: pd.read_csv(FIN + f"/final_{p}_scores.csv") for p in ("oof", "dev")}
    rows, drows, rep, checks = [], [], [], {}
    NEWNM, OLDNM = "最終（新：分級標籤）", "最終（舊：d117_5mm_full）"
    for part, seed in (("oof", 1), ("dev", 2)):
        for f, zh in ZH.items():
            Rr = pd.read_csv(chk(DF + f"{part}_pred_{f}.csv")).set_index("volume")
            ids = Rr.index
            y = Rr.y.values.astype(int)
            assert (Lb.loc[ids, f].values == y).all(), "label mismatch vs U5_opt6 v6"
            spl = sp.loc[ids]
            assert set(spl.split) == ({"train"} if part == "oof" else {"dev"})
            if part == "oof":
                assert (spl.fold.values == Rr.fold.values).all()
            nz = new[part][new[part].disease == f].set_index("volume")["score"]
            s_new = nz.reindex(ids).values.astype(float)
            assert not np.isnan(s_new).any(), (part, f)
            s_old = Rr[OLD].values.astype(float)
            graded = pd.read_csv(chk(GR + f"/results/grade_{part}_scores_{f}.csv.gz")).set_index("volume").index
            gm = np.asarray(ids.isin(graded))
            age = spl.age.values.astype(float)
            ok = ~np.isnan(age)
            W = C.boot_counts(spl.patient_id.values, C.NB, seed)            # identical draws to ladder_eval (same rows, same seed)
            for rs, extra in (("ladder 全列", np.ones(len(ids), bool)), ("僅分級列（不含不確定）", gm)):
                Pm, Nm = (y == 1) & ok & extra, (y == 0) & ok & extra
                WP, WN = W[:, Pm], W[:, Nm]
                res = {nm: C.evaluate(s[Pm], s[Nm], age[Pm], age[Nm], WP, WN) for nm, s in ((OLDNM, s_old), (NEWNM, s_new))}
                for nm in (NEWNM, OLDNM):
                    rows.append({"疾病": zh, "資料": part, "列集": rs, "#": "6", "模型": nm, "n 陽": int(Pm.sum()), "n 陰": int(Nm.sum()),
                                 **mrow(res[nm])})
                dd = {"疾病": zh, "資料": part, "列集": rs, "模型": NEWNM, "對照": OLDNM, "n 陽": int(Pm.sum()), "n 陰": int(Nm.sum())}
                for k, kb, lab in (("auc", "b_auc", "AUROC"), ("m2", "b_m2", "±2歲配對"), ("bin5", "b_bin5", "5歲層配對")):
                    dif = res[NEWNM][kb] - res[OLDNM][kb]
                    dd[f"Δ {lab}"] = res[NEWNM][k] - res[OLDNM][k]
                    dd[f"Δ {lab} CI 低"] = float(np.nanpercentile(dif, 2.5))
                    dd[f"Δ {lab} CI 高"] = float(np.nanpercentile(dif, 97.5))
                    dd[f"P(Δ {lab}>0)"] = float(np.nanmean(dif > 0))
                drows.append(dd)
                say(part, zh, rs, {nm: round(res[nm]["auc"], 4) for nm in res}, "Δ", round(dd["Δ AUROC"], 4))
                if rs == "ladder 全列":
                    ref = lad[(lad["疾病"] == zh) & (lad["資料"] == part) & (lad["來源欄"] == OLD)].iloc[0]
                    mr = mrow(res[OLDNM])
                    rr = {"疾病": zh, "資料": part, "n 陽 (ladder)": int(ref["n 陽"]), "n 陽 (重算)": int(Pm.sum()),
                          "n 陰 (ladder)": int(ref["n 陰"]), "n 陰 (重算)": int(Nm.sum())}
                    for c in METRIC_COLS:
                        rr[c + " (ladder)"] = float(ref[c]); rr[c + " (重算)"] = mr[c]
                    rr["max |差|"] = max(abs(float(ref[c]) - mr[c]) for c in METRIC_COLS)
                    rep.append(rr)
                    checks[f"{part}/{f}: old-final reproduction max|diff| over 9 numbers"] = rr["max |差|"]
                    checks[f"{part}/{f}: n mismatch"] = bool(rr["n 陽 (ladder)"] != Pm.sum() or rr["n 陰 (ladder)"] != Nm.sum())
                else:
                    checks[f"{part}/{f}: rows dropped in graded-only subset (pos, neg)"] = [int(((y == 1) & ok & ~gm).sum()),
                                                                                            int(((y == 0) & ok & ~gm).sum())]
            checks[f"{part}/{f}: spearman(new, old)"] = float(pd.Series(s_new).corr(pd.Series(s_old), method="spearman"))
    pd.DataFrame(rows).to_csv(RES + "ladder_row_new_final.csv", index=False)
    pd.DataFrame(drows).to_csv(RES + "ladder_delta_new_vs_old.csv", index=False)
    pd.DataFrame(rep).to_csv(RES + "repro_check_old_final.csv", index=False)
    json.dump(checks, open(RES + "ladder_checks.json", "w"), ensure_ascii=False, indent=1)
    say(json.dumps(checks, ensure_ascii=False, indent=1))


# ------------------------------------------------------------------ pack
def stage_pack():
    T = pd.concat([pd.read_csv(chk(GR + "/results/grade_oof_metrics.csv")), pd.read_csv(chk(GR + "/results/grade_dev_metrics.csv"))])
    D = pd.concat([pd.read_csv(chk(GR + "/results/grade_oof_deltas.csv")), pd.read_csv(chk(GR + "/results/grade_dev_deltas.csv"))])
    out = []
    for f, zh in ZH.items():
        s = SEL[f]
        for part in ("train OOF", "dev（一次）"):
            for key, role in (("a", "舊最終（v6 二元，現狀）"), (s, "新最終（採用）")):
                r = T[(T["疾病"] == zh) & (T["資料"] == part) & (T["指標"] == "M1") & (T.key == key)]
                assert len(r) == 1, (zh, part, key)
                r = r.iloc[0]
                row = {"疾病": zh, "資料": part, "指標": "M1 確定 vs 全部陰性", "角色": role, "方法": r["方法"], "key": key,
                       "n 陽": int(r["n 陽"]), "n 陰": int(r["n 陰"])}
                for c in ["AUROC", "AUROC CI 低", "AUROC CI 高", "5歲層配對", "5歲層 CI 低", "5歲層 CI 高", "±2歲配對", "±2歲 CI 低", "±2歲 CI 高"]:
                    row[c] = float(r[c])
                if key != "a":
                    d = D[(D["疾病"] == zh) & (D["資料"] == part) & (D["指標"] == "M1") & (D.key == f"{key}-a")]
                    assert len(d) == 1
                    d = d.iloc[0]
                    for c in ["Δ AUROC", "Δ AUROC CI 低", "Δ AUROC CI 高", "Δ 5歲層配對", "Δ 5歲層配對 CI 低", "Δ 5歲層配對 CI 高",
                              "Δ ±2歲配對", "Δ ±2歲配對 CI 低", "Δ ±2歲配對 CI 高"]:
                        row[c + "（vs 舊）"] = float(d[c])
                out.append(row)
    pd.DataFrame(out).to_csv(RES + "m1_summary.csv", index=False)
    fz = json.load(open(chk(GR + "/results/frozen_grade.json")))
    for f, s in SEL.items():
        assert fz["selection"][f]["selected"] == s
    gl = C.PATHS["grade"]
    assert md5(gl) == fz["grade_md5"], "grade_labels.csv changed since frozen_grade.json"
    cfg = {
        "official_final": {
            "bronchiectasis": {"中文": "支氣管擴張", "method": "b", "說明": "(b) 三類 multinomial（陰性／可能／確定）",
                               "score": "P(確定) + 0.5·P(可能)"},
            "peribronchial_thickening": {"中文": "支氣管周圍增厚", "method": "c", "說明": "(c) 二元（確定＋可能為陽性），可能樣本權重 0.5",
                                         "score": "P(陽性)"}},
        "replaces": {"dir": "d117_5mm_full", "column": OLD, "frozen_full.json md5": md5(DF + "frozen_full.json"),
                     **{f"{p}_pred_{f}.csv md5": md5(DF + f"{p}_pred_{f}.csv") for p in ("oof", "dev") for f in SEL}},
        "models": {f: {"path": "bx_pbt_grade/results/models/" + f + "_full_train.pkl",
                       "md5": md5(GR + f"/results/models/{f}_full_train.pkl"),
                       "use": f"pickle -> ['methods']['{SEL[f]}'] (q GBM, e LR, fuser LR) + ['emb_tf']; inputs B=logit(s0_5mm), "
                              "M=MIL full_c2 logit_bx; see gs_run.apply_models"} for f in SEL},
        "labels": {"grade_labels.csv (v2)": {"path": "bx_pbt_grade/labels/grade_labels.csv", "md5": md5(gl)},
                   "v6 labels_traindev.csv": {"path": "all5mm/heads/U5_opt6/data5mm/labels_traindev.csv", "md5": md5(V6)},
                   "split.csv": {"path": "split.csv", "md5": md5(O + "/split.csv")}},
        "selection": {"file": "bx_pbt_grade/results/frozen_grade.json", "md5": md5(GR + "/results/frozen_grade.json"),
                      "prereg.md md5": fz["prereg_md5"], "rule": "OOF only (prereg §4); dev run once, not used for selection"},
        "source_scores": {os.path.basename(p): md5(p) for p in
                          [GR + f"/results/grade_{x}_scores_{f}.csv.gz" for x in ("oof", "dev") for f in SEL]},
        "outputs": {p: md5(FIN + "/" + p) for p in ["final_oof_scores.csv", "final_dev_scores.csv"]},
        "uncertain_rows": "bx_pbt_grade 把「不確定」遮罩（訓練與評估）。final_*_scores 對這些列也給分：OOF 用同 fold 重擬合的 fold 模型"
                          "（逐位重現分級列分數），dev 用 full-train 模型；清單見 results/filled_uncertain_rows.csv",
        "time": time.strftime("%F %T"),
    }
    json.dump(cfg, open(FIN + "/final_config.json", "w"), ensure_ascii=False, indent=1)
    say("pack done")


if __name__ == "__main__":
    {"scores": stage_scores, "ladder": stage_ladder, "pack": stage_pack}[sys.argv[1]]()
    say("done", sys.argv[1])
