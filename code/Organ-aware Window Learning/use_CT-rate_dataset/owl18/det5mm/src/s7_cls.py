#!/usr/bin/env python3
"""det5mm step 7: lung-nodule 3-class classifier (f3b recipe) with OLD vs NEW 5 mm detector features, same rows, same folds.

Recipe = nodule_enc f3b (s3_softmax.py / s3_more.py, unchanged code imported): bases S5gbm (multiclass GBM on the 5 mm
detector statistics), M5lr (multinomial GPU LR on the intermediate-layer features), MIL (attention-MIL over the 5 candidate
tokens + lung vector) -> multinomial LR stack with RADAR R4 logits; base hyper-parameters on OOF OvR macro, stack C on the
OOF main metric (確定 vs absent). 5-fold OOF with split.csv folds.
Rows
  main : train volumes NOT in batch1_5k AND of patients not in batch1_5k (rest_clean, ~15.4k; patient-disjoint from the
         detector's training data) + dev (2,384) for the final config only
  supp : all train volumes not in batch1_5k (16,484, incl. 1,063 volumes of batch1_5k patients) - supplementary
Features: OLD = nodule_enc/cases_t5 (Dataset913), NEW = det5mm/cases_new (fine-tuned detector), identical extraction code
(nenc_extract.py, --thick 5) and identical rows. Labels v2 and v3 (ne_labels_v3.py) - every model is trained and
evaluated on the same label version.
Outputs (det5mm/cls/): cache/ (data, OOF / dev predictions, models), results_<set>.md / .csv, pred_oof_<set>.csv
dev: only with --dev (once; final config picked on the main-set OOF main metric).  test_locked never read.
usage: python s7_cls.py --sets main[,supp] [--labels v2,v3] [--dev]
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

NEROOT = "/media/daikso/Tony/CT-rate/owl18/nodule_enc"
sys.path.insert(0, os.path.join(NEROOT, "src"))
import ne_common as N  # noqa: E402
import s2_eval as S2  # noqa: E402
import s3_full as F  # noqa: E402
import s3_softmax as M  # noqa: E402
import s3_more as MO  # noqa: E402

D5 = "/media/daikso/Tony/CT-rate/owl18/det5mm"
OUT = os.path.join(D5, "cls")
CACHE = os.path.join(OUT, "cache")
NEW_CASES = os.environ.get("D5_NEW_CASES", os.path.join(D5, "cases_new"))
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def ids(n):
    return [l.strip() for l in open(os.path.join(D5, "lists", n)) if l.strip()]


def load_all():
    z = np.load(os.path.join(NEROOT, "s3", "cache", "data.npz"), allow_pickle=True)     # OLD features, all train + dev rows
    Z = {k: z[k] for k in z.files}
    assert set(Z["S"]) <= {"train", "dev"}
    L3 = pd.read_csv(os.path.join(NEROOT, "labels", "labels_nodule_v3_train_dev.csv")).set_index("volume").loc[Z["vol"]]
    assert np.array_equal(np.nan_to_num(L3.cls_v2.values.astype(float), nan=-1), np.nan_to_num(Z["cls_v2"], nan=-1))
    Z["cls_v3"] = L3.cls_v3.values.astype(float)
    return Z


def load_case_at(cid, cases_dir):
    """= s2_eval.load_case with an explicit case directory (S2.CASES is fixed at import time in joblib workers:
    patching it in the parent silently loaded the OLD cases in the first attempt, 11-17 23:20)."""
    z = np.load(os.path.join(cases_dir, cid + ".npz"))
    s = S2.stats_one(z)
    lung = np.concatenate([z[k].astype(np.float32) for k in S2.LUNG_KEYS])
    cand = np.concatenate([z[k].astype(np.float32) for k in S2.CAND_KEYS], 1)
    g = z["cand_geo"]
    valid = ~np.isnan(g[:, 0])
    tok = np.concatenate([cand, S2.geo_tok(g)], 1)
    tok[~valid] = 0
    return cid, s, lung, tok, valid, int(z["cand_n"])


def new_features(vols):
    fp = os.path.join(CACHE, "data_new.npz")
    if os.path.exists(fp):
        z = np.load(fp, allow_pickle=True)
        if set(vols) <= set(z["vol"]):
            return {k: z[k] for k in z.files}
    from joblib import Parallel, delayed
    miss = [v for v in vols if not os.path.exists(os.path.join(NEW_CASES, v + ".npz"))]
    assert not miss, f"{len(miss)} new cases missing, e.g. {miss[:3]}"
    R = Parallel(n_jobs=8, batch_size=64)(delayed(load_case_at)(i, NEW_CASES) for i in vols)
    old_dir = os.path.join(NEROOT, "cases_t5")
    v0 = vols[0]
    assert not np.array_equal(R[0][1], S2.load_case(v0)[1]) or not np.array_equal(np.load(os.path.join(NEW_CASES, v0 + ".npz"))["comps"],
                                                                                   np.load(os.path.join(old_dir, v0 + ".npz"))["comps"]), "new == old?"
    S5 = pd.DataFrame([r[1] for r in R], index=vols)
    out = dict(vol=np.array(vols), S5=S5.values.astype(np.float32), scols=np.array(S5.columns),
               lung=np.stack([r[2] for r in R]).astype(np.float32), tok=np.stack([r[3] for r in R]).astype(np.float32),
               valid=np.stack([r[4] for r in R]), cn=np.array([r[5] for r in R]))
    os.makedirs(CACHE, exist_ok=True)
    np.savez(fp, **out)
    return out


def subset(Z, rows):
    n = len(Z["vol"])
    return {k: (v[rows] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v) for k, v in Z.items()}


def f3b(Z, key):
    """-> dict(oof (len tr, 3 logp), dev (len dv, 3 logp), info). Cached per key."""
    fp = os.path.join(CACHE, f"f3b_{key}.pkl")
    if os.path.exists(fp):
        return pickle.load(open(fp, "rb"))
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    fold, y = Z["fold"], Z["cls_v2"]
    ok = np.ones(len(Z["vol"]), bool)
    Xs = S2.log1p_nonneg(Z["S5"].astype(float), ok)
    Xm = S2.m5_flat(Z["lung"], Z["tok"], Z["valid"], Z["cn"])
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    B, models = {}, {}
    o, d, inf, m = M.mc_gbm_oof(Xs, y, fold, tr, dv)
    B["S5gbm"], models["S5gbm"] = dict(oof=o, dev=d, info=inf), m
    say(key, "S5gbm", inf)
    o, d, inf, m = M.mc_lr_oof(Xm, y, fold, tr, dv, Cs=(1e-4, 3e-4, 1e-3, 3e-3))
    B["M5lr"], models["M5lr"] = dict(oof=o, dev=d, info=inf), m
    say(key, "M5lr", inf)
    o, d, inf, st = MO.mil3(Z["tok"], Z["valid"], Z["lung"], Z["cn"], y, fold, tr, dv)
    B["MIL"], models["MIL_states"] = dict(oof=o, dev=d, info=inf), st
    say(key, "MIL", inf)
    cols = []
    for k in ("S5gbm", "M5lr", "MIL"):
        v = np.zeros((len(Z["vol"]), 3))
        v[tr], v[dv] = B[k]["oof"], B[k]["dev"]
        cols.append(v)
    X = np.concatenate(cols + [XR], 1)
    mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 1.0):
        oof = np.zeros((len(tr), 3))
        for k in np.unique(fold[tr]):
            fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
            te = np.where(fold[tr] == k)[0]
            oof[te] = mk(C).fit(X[fi], y[fi].astype(int)).predict_log_proba(X[tr[te]])
        sc = M.main_metric(Z, tr, oof[:, 2])
        if best is None or sc > best[0]:
            best = (sc, C, oof)
    fi = tr[~np.isnan(y[tr])]
    stk = mk(best[1]).fit(X[fi], y[fi].astype(int))
    models["stack"] = stk
    res = dict(oof=best[2], dev=stk.predict_log_proba(X[dv]), info=dict(C=best[1], oof_main=best[0], bases={k: v["info"] for k, v in B.items()}),
               bases=B, vol_tr=Z["vol"][tr], vol_dv=Z["vol"][dv])
    pickle.dump(res, open(fp, "wb"))
    pickle.dump(models, open(os.path.join(CACHE, f"models_{key}.pkl"), "wb"))
    say(key, "stack C", best[1], "OOF main", round(best[0], 4))
    return res


def f3b_both(Z, ro, rn, key):
    """old+new: one multinomial LR stack over BOTH detectors' f3b bases (S5gbm, M5lr, MIL of old and of new; OOF on
    train, refit-on-train predictions on dev) + R4 logits; C chosen on the OOF main metric (same procedure as f3b)."""
    fp = os.path.join(CACHE, f"f3b_{key}.pkl")
    if os.path.exists(fp):
        return pickle.load(open(fp, "rb"))
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    assert np.array_equal(ro["vol_tr"], Z["vol"][tr]) and np.array_equal(rn["vol_tr"], Z["vol"][tr])
    fold, y = Z["fold"], Z["cls_v2"]
    cols = []
    for r in (ro, rn):
        for k in ("S5gbm", "M5lr", "MIL"):
            v = np.zeros((len(Z["vol"]), 3))
            v[tr], v[dv] = r["bases"][k]["oof"], r["bases"][k]["dev"]
            cols.append(v)
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    X = np.concatenate(cols + [XR], 1)
    mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 1.0):
        oof = np.zeros((len(tr), 3))
        for k in np.unique(fold[tr]):
            fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
            te = np.where(fold[tr] == k)[0]
            oof[te] = mk(C).fit(X[fi], y[fi].astype(int)).predict_log_proba(X[tr[te]])
        sc = M.main_metric(Z, tr, oof[:, 2])
        if best is None or sc > best[0]:
            best = (sc, C, oof)
    fi = tr[~np.isnan(y[tr])]
    stk = mk(best[1]).fit(X[fi], y[fi].astype(int))
    res = dict(oof=best[2], dev=stk.predict_log_proba(X[dv]), info=dict(C=best[1], oof_main=best[0], bases="old+new f3b bases"),
               vol_tr=Z["vol"][tr], vol_dv=Z["vol"][dv])
    pickle.dump(res, open(fp, "wb"))
    pickle.dump(dict(stack=stk), open(os.path.join(CACHE, f"models_{key}.pkl"), "wb"))
    say(key, "stack C", best[1], "OOF main", round(best[0], 4))
    return res


def ovr(y, lp):
    ok = ~np.isnan(y)
    return [N.auroc((y[ok] == k).astype(float), lp[ok, k]) for k in range(3)]


def table(R, tl, models):
    L = ["| 模型 | " + " | ".join(tl) + " |", "|---" * (len(tl) + 1) + "|"]
    for mn in models:
        d = R[R.model == mn].set_index("task")
        cells = []
        for t in tl:
            x = d.loc[t]
            s = f"{N.fm(x.auroc)} [{N.fm(x.lo)},{N.fm(x.hi)}]"
            if "d" in d.columns and not pd.isna(x.get("d", np.nan)):
                s += f"<br>Δ{x.d:+.3f} [{x.d_lo:+.3f},{x.d_hi:+.3f}]"
            cells.append(s)
        L.append(f"| {mn} | " + " | ".join(cells) + " |")
    n = R.drop_duplicates("task").set_index("task")
    L.append("\n例數（陽性／陰性）：" + "；".join(f"{t} {n.loc[t, 'n_pos']}／{n.loc[t, 'n_neg']}" for t in tl))
    return L


def run_set(Zall, Znew, setname, labs, L, do_dev, final):
    trv = set(ids("rest_clean_ids.txt") if setname == "main" else ids("rest_train_ids.txt"))
    dvv = set(ids("dev_ids.txt"))
    rows = np.where([(v in trv and s == "train") or (v in dvv and s == "dev") for v, s in zip(Zall["vol"], Zall["S"])])[0]
    Zo = subset(Zall, rows)
    pos = {v: i for i, v in enumerate(Znew["vol"])}
    j = np.array([pos[v] for v in Zo["vol"]])
    assert list(Znew["scols"]) == list(Zo["scols"])
    Zn = dict(Zo)
    for k in ("S5", "lung", "tok", "valid", "cn"):
        Zn[k] = Znew[k][j]
    tr, dv = np.where(Zo["S"] == "train")[0], np.where(Zo["S"] == "dev")[0]
    L += [f"\n## 列集合 {setname}：train {len(tr)}（{'病人層級完全不和偵測器訓練重疊' if setname == 'main' else '含 1,063 例 batch1_5k 同病人，補充'}）、dev {len(dv)}\n"]
    allrows = []
    for lab in labs:
        y = Zo["cls_v2"] if lab == "v2" else Zo["cls_v3"]
        Zo_, Zn_ = dict(Zo, cls_v2=y), dict(Zn, cls_v2=y)
        ro = f3b(Zo_, f"{setname}_{lab}_old")
        rn = f3b(Zn_, f"{setname}_{lab}_new")
        rb = f3b_both(Zo_, ro, rn, f"{setname}_{lab}_both")
        models = {"RADAR R4（對照）": {"A": Zo["R4A"][tr], "B": Zo["R4B"][tr]},
                  "f3b・舊偵測器（Dataset913）": {"A": 1 - np.exp(ro["oof"][:, 0]), "B": np.exp(ro["oof"][:, 2])},
                  "f3b・新偵測器（微調）": {"A": 1 - np.exp(rn["oof"][:, 0]), "B": np.exp(rn["oof"][:, 2])},
                  "f3b・舊＋新（兩組基底一起堆疊）": {"A": 1 - np.exp(rb["oof"][:, 0]), "B": np.exp(rb["oof"][:, 2])}}
        R = F.evaluate(models, Zo_, tr, "f3b・舊偵測器（Dataset913）", 0)
        R["set"], R["labels"], R["part"] = setname, lab, "OOF"
        allrows.append(R)
        tl = [t[0] for t in F.tasks(Zo_, tr)]
        L += [f"\n### 標籤 {lab}・train 5-fold OOF（Δ＝相對舊偵測器，配對病人 bootstrap 1000 次）\n"] + table(R, tl, models)
        L.append(f"\n設定：舊 C={ro['info']['C']}，新 C={rn['info']['C']}，舊＋新 C={rb['info']['C']}；基底 舊 {json.dumps(ro['info']['bases'], default=str)}；新 {json.dumps(rn['info']['bases'], default=str)}")
        for nm, r in (("舊偵測器", ro), ("新偵測器", rn), ("舊＋新", rb)):
            rule = M.pick_rule(y[tr], r["oof"])
            tc = M.three_class(y[tr], r["oof"], rule)
            op = F.oper(Zo_, tr, dv, np.exp(r["oof"][:, 2]), None)
            o3 = ovr(y[tr], r["oof"])
            L += [f"\n#### {nm}・{lab}：三類 OvR（陰性／可能／確定）{o3[0]:.3f}／{o3[1]:.3f}／{o3[2]:.3f}，macro {tc['macro']:.3f}，QWK {tc['qwk']:.3f}（規則 {rule['kind']}）\n",
                  M.conf_md(tc["conf"]),
                  f"\n主指標子集 OOF Youden 閾值 P(確定)≥{op['thr']:.3f}：recall {op['OOF']['recall']:.3f}／特異度 {op['OOF']['spec']:.3f}／PPV {op['OOF']['ppv']:.3f}"]
            final.setdefault(setname, {})[(lab, nm)] = dict(res=r, rule=rule, Z=Zn_ if nm == "新偵測器" else Zo_, main=r["info"]["oof_main"])
        pr = pd.DataFrame({"volume": Zo["vol"][tr], "fold": Zo["fold"][tr], "label": y[tr], "status": Zo["status"][tr]})
        for nm, r in (("old", ro), ("new", rn), ("both", rb)):
            for k in range(3):
                pr[f"{nm}_logp{k}"] = r["oof"][:, k]
        pr.to_csv(os.path.join(OUT, f"pred_oof_{setname}_{lab}.csv"), index=False)
    return pd.concat(allrows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="main")
    ap.add_argument("--labels", default="v2,v3")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--only-old", action="store_true", help="precompute the OLD-feature f3b runs (cached) and exit")
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    Zall = load_all()
    need = sorted(set(ids("rest_train_ids.txt") if "supp" in a.sets else ids("rest_clean_ids.txt")) | set(ids("dev_ids.txt")))
    if a.only_old:
        for setname in a.sets.split(","):
            trv = set(ids("rest_clean_ids.txt") if setname == "main" else ids("rest_train_ids.txt"))
            dvv = set(ids("dev_ids.txt"))
            rows = np.where([(v in trv and s == "train") or (v in dvv and s == "dev") for v, s in zip(Zall["vol"], Zall["S"])])[0]
            Zo = subset(Zall, rows)
            say(setname, "rows", len(rows), "train", int((Zo["S"] == "train").sum()), "dev", int((Zo["S"] == "dev").sum()))
            for lab in a.labels.split(","):
                y = Zo["cls_v2"] if lab == "v2" else Zo["cls_v3"]
                r = f3b(dict(Zo, cls_v2=y), f"{setname}_{lab}_old")
                say(setname, lab, "old f3b OOF main", round(r["info"]["oof_main"], 4))
        return
    Znew = new_features(need)
    say("data", len(Zall["vol"]), "new", len(Znew["vol"]))
    L = ["# det5mm 第 7 步：肺結節三類分類（f3b 配方）舊 vs 新 5 mm 偵測器\n",
         "- 同一批例子、同一 fold（split.csv）、同一程式；只換 5 mm 偵測器特徵。主指標＝確定 vs absent（P(確定)）。",
         "- 頭A＝1−P(陰性)；其他任務用 P(確定)。dev 只對最終設定評一次（--dev）。test_locked 未讀。"]
    final = {}
    out = [run_set(Zall, Znew, s, a.labels.split(","), L, a.dev, final) for s in a.sets.split(",")]
    pd.concat(out).to_csv(os.path.join(OUT, "results_oof.csv"), index=False)
    if a.dev:
        cand = final["main"]
        lab = "v3" if any(k[0] == "v3" for k in cand) else "v2"
        nm = max(("舊偵測器", "新偵測器", "舊＋新"), key=lambda n: cand[(lab, n)]["main"])
        L.append(f"\n## dev（只評一次）：最終設定依 main 集合 OOF 主指標（標籤 {lab}）選 → {nm}；同列另一偵測器作對照\n")
        for lab_ in [x for x in ("v2", "v3") if (x, nm) in cand]:
            ref, fin = cand[(lab_, "舊偵測器")], cand[(lab_, nm)]
            Zd = fin["Z"]
            dv = np.where(Zd["S"] == "dev")[0]
            dm = {"RADAR R4（對照）": {"A": Zd["R4A"][dv], "B": Zd["R4B"][dv]},
                  "f3b・舊偵測器（Dataset913）": {"A": 1 - np.exp(ref["res"]["dev"][:, 0]), "B": np.exp(ref["res"]["dev"][:, 2])}}
            fin_name = {"新偵測器": "f3b・新偵測器（微調）", "舊＋新": "f3b・舊＋新（兩組基底一起堆疊）"}.get(nm)
            if fin_name:
                dm[fin_name] = {"A": 1 - np.exp(fin["res"]["dev"][:, 0]), "B": np.exp(fin["res"]["dev"][:, 2])}
            Rd = F.evaluate(dm, Zd, dv, "f3b・舊偵測器（Dataset913）", 1)
            Rd["labels"], Rd["part"] = lab_, "dev"
            Rd.to_csv(os.path.join(OUT, f"results_dev_{lab_}.csv"), index=False)
            tl = [t[0] for t in F.tasks(Zd, dv)]
            L += [f"\n### dev・標籤 {lab_}\n"] + table(Rd, tl, dm)
            y = Zd["cls_v2"]
            for nm2 in [x for x in dict.fromkeys(("舊偵測器", nm)) if (lab_, x) in cand]:
                r = cand[(lab_, nm2)]
                tc = M.three_class(y[dv], r["res"]["dev"], r["rule"])
                trr = np.where(Zd["S"] == "train")[0]
                op = F.oper(Zd, trr, dv, np.exp(r["res"]["oof"][:, 2]), np.exp(r["res"]["dev"][:, 2]))
                o3 = ovr(y[dv], r["res"]["dev"])
                L += [f"\n#### dev {nm2}・{lab_}：三類 OvR {o3[0]:.3f}／{o3[1]:.3f}／{o3[2]:.3f}，macro {tc['macro']:.3f}，QWK {tc['qwk']:.3f}\n",
                      M.conf_md(tc["conf"]),
                      f"\n主指標子集（OOF 閾值 {op['thr']:.3f}）dev：recall {op['dev']['recall']:.3f}／特異度 {op['dev']['spec']:.3f}／PPV {op['dev']['ppv']:.3f}"]
                pd.DataFrame({"volume": Zd["vol"][dv], **{f"logp{k}": r["res"]["dev"][:, k] for k in range(3)}}).to_csv(
                    os.path.join(OUT, f"pred_dev_{lab_}_{dict(舊偵測器='old', 新偵測器='new').get(nm2, 'both')}.csv"), index=False)
        json.dump(dict(final=nm, labels=lab), open(os.path.join(OUT, "final_config.json"), "w"), ensure_ascii=False)
    fn = "results_dev.md" if a.dev else "results_oof.md"
    open(os.path.join(OUT, fn), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    say("done")


if __name__ == "__main__":
    main()
