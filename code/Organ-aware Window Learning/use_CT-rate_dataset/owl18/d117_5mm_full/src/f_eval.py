"""d117_5mm_full step 4 (CT-rate CPU): pre-registered full-cohort evaluation (prereg.md, md5 in prereg.md5).

Base scores (logits): B = s0_5mm, M = MIL full_c2 logit_bx, q = quant GBM on the 141 frozen pilot features, e = emb head
(PCA64 C=.1) on the pilot emb5 columns; q / e = 5-fold OOF on train (master.pkl folds = s0 folds); fusion ae_eval.lrf cross-fitted
on the OOF logits.  Only new-pipeline D117 features (this folder) are used.  Age-matched AUROC (+-2 y) and patient bootstrap
(1000) paired deltas via bronchiectasis_mil5 bx_eval.pair_eval.  --dev: one shot after results/frozen_full.json exists.
usage: python -B f_eval.py [--dev]"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
D = O + "/d117_5mm_full"
RES, W = D + "/results/", D + "/work/"
sys.path.insert(0, O + "/bronchiectasis_analysis/src")
sys.path.insert(0, O + "/airway_emb_pilot/src")
sys.path.insert(0, O + "/airway_emb_5mm/src")
sys.path.insert(0, O + "/bronchiectasis_mil5/src")
sys.path.insert(0, O + "/d117_5mm_ft/src")
import ae_eval as AE  # noqa: E402
from ae5_eval import derive  # noqa: E402
from ba_common import md_table  # noqa: E402
from bx_eval import pair_eval, boot_counts  # noqa: E402
from d117_eval import load_emb  # noqa: E402   (pilot emb matrix builder, unchanged)

TARGETS = {"bronchiectasis": "支氣管擴張", "peribronchial_thickening": "支氣管周圍增厚"}
COMBOS = {"A 基線 s0-5mm": ["B"], "A＋D117": ["B", "q", "e"], "A＋MIL": ["B", "M"], "A＋MIL＋D117（主要）": ["B", "M", "q", "e"],
          "D117 定量＋嵌入": ["q", "e"], "D117 定量": ["q"], "D117 嵌入": ["e"], "MIL 單獨": ["M"]}
PAIRS = [("A＋MIL＋D117 − A＋MIL【主要】", "A＋MIL＋D117（主要）", "A＋MIL"), ("A＋D117 − A", "A＋D117", "A 基線 s0-5mm"),
         ("A＋MIL − A", "A＋MIL", "A 基線 s0-5mm"), ("A＋MIL＋D117 − A", "A＋MIL＋D117（主要）", "A 基線 s0-5mm"),
         ("A＋MIL＋D117 − A＋D117", "A＋MIL＋D117（主要）", "A＋D117")]


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def features(ids):
    feats = json.load(open(O + "/d117_5mm_ft/results/frozen_config.json"))["feats"]
    Q = pd.read_pickle(W + "quant5_raw.pkl").reindex(ids)
    Xk, _ = derive(Q[[c for c in Q.columns if not c.startswith("g_")]])
    for c in feats:
        if c not in Xk.columns:
            Xk[c] = np.nan
    cache = W + "emb5_matrix.pkl"
    if not os.path.exists(cache):
        have = [i for i in ids if os.path.exists(f"{D}/out/emb5/{i}.npz")]
        load_emb(have, D + "/out/emb5").to_pickle(cache)
    E = pd.read_pickle(cache).reindex(ids)
    return Xk[feats], E, feats


def table(tag, y, age, pid, S, seed):
    P, N = y == 1, y == 0
    ok = ~np.isnan(age)
    P, N = P & ok, N & ok
    Wb = boot_counts(pid, 1000, seed)
    WP, WN = Wb[:, P], Wb[:, N]
    one = lambda a: np.ones(int(a.sum()), np.float32)
    R = {k: pair_eval(s[P], s[N], age[P], age[N], one(P), one(N), WP, WN) for k, s in S.items()}
    rows = [{"資料": tag, "模型": k, "n 陽": int(P.sum()), "n 陰": int(N.sum()), "AUROC": r[0],
             "AUROC CI 低": np.percentile(r[1], 2.5), "AUROC CI 高": np.percentile(r[1], 97.5), "年齡配對": r[2],
             "年齡配對 CI 低": np.percentile(r[3], 2.5), "年齡配對 CI 高": np.percentile(r[3], 97.5)} for k, r in R.items()]
    drows = []
    for nm, a1, a2 in PAIRS:
        r1, r2 = R[a1], R[a2]
        drows.append({"資料": tag, "比較": nm, "Δ AUROC": r1[0] - r2[0], "Δ CI 低": np.percentile(r1[1] - r2[1], 2.5),
                      "Δ CI 高": np.percentile(r1[1] - r2[1], 97.5), "Δ 年齡配對": r1[2] - r2[2],
                      "Δ 年齡配對 CI 低": np.percentile(r1[3] - r2[3], 2.5), "Δ 年齡配對 CI 高": np.percentile(r1[3] - r2[3], 97.5),
                      "P(Δ年齡配對>0)": float((r1[3] - r2[3] > 0).mean())})
    return pd.DataFrame(rows), pd.DataFrame(drows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    assert hashlib.md5(open(D + "/prereg.md", "rb").read()).hexdigest() == open(D + "/prereg.md5").read().split()[0], "prereg changed"
    M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
    s0o = pd.read_csv(O + "/airway_5mm_restack/s0_5mm/oof_scores.csv").set_index("volume")
    s0d = pd.read_csv(O + "/airway_5mm_restack/s0_5mm/dev_scores.csv").set_index("volume")
    mo = pd.read_csv(O + "/bronchiectasis_mil5/runs/full_c2/oof.csv").set_index("volume")
    md = pd.read_csv(O + "/bronchiectasis_mil5/runs/full_c2/dev.csv").set_index("volume")
    tr = [i for i in s0o.index if i in mo.index]
    dv = list(s0d.index)
    assert len(tr) == 21481 and set(dv) == set(md.index) and len(dv) == 2384
    assert (M.loc[tr, "fold"].values == s0o.loc[tr, "fold"].values).all() and (M.loc[tr, "fold"].values == mo.loc[tr, "fold"].values).all()
    assert set(M.loc[tr, "split"]) == {"train"} and set(M.loc[dv, "split"]) == {"dev"}
    X, E, feats = features(tr + dv)
    miss = {"quant": int(X.isna().all(1).sum()), "emb": int(E.isna().all(1).sum())}
    say(f"features: quant {X.shape}, emb {E.shape}, all-missing rows {miss}")
    if a.dev:
        assert os.path.exists(RES + "frozen_full.json"), "run OOF first"
        assert not os.path.exists(W + "dev_done.flag"), "dev already evaluated once"
        fz = json.load(open(RES + "frozen_full.json"))
        assert fz["feats"] == feats and fz["emb_cols"] == list(E.columns)
    PR = AE.PRIMARY
    allT, allD = [], []
    for f, zh in TARGETS.items():
        t = M.loc[tr]; t = t[t["y_" + f].notna()]
        y = t["y_" + f].values.astype(int); fo = t.fold.values
        base = {"B": AE.L(s0o.loc[t.index, f].values), "M": mo.loc[t.index, "logit_bx"].values}
        if f == "bronchiectasis":
            assert int(y.sum()) == 2279, y.sum()
        base["q"] = AE.L(AE.cv(AE.gbm, X.loc[t.index].values, y, fo)[0])
        base["e"] = AE.L(AE.cv(lambda: AE.emb_model(PR["n_pc"], PR["C"]), E.loc[t.index].values, y, fo)[0])
        S = {}
        for nm, cols in COMBOS.items():
            Z = np.c_[tuple(base[c] for c in cols)]
            S[nm] = Z[:, 0] if len(cols) == 1 else AE.cv(AE.lrf, Z, y, fo)[0]
        if not a.dev:
            T, Dl = table("train OOF", y, t.age.values.astype(float), t.patient_id.values, S, 1)
            pd.DataFrame({"y": y, "fold": fo, **{k: v for k, v in base.items()}, **S}, index=t.index).to_csv(RES + f"oof_pred_{f}.csv")
        else:
            d = M.loc[dv]; d = d[d["y_" + f].notna()]
            yd = d["y_" + f].values.astype(int)
            bd = {"B": AE.L(s0d.loc[d.index, f].values), "M": md.loc[d.index, "logit_bx"].values,
                  "q": AE.L(AE.gbm().fit(X.loc[t.index].values, y).predict_proba(X.loc[d.index].values)[:, 1]),
                  "e": AE.L(AE.emb_model(PR["n_pc"], PR["C"]).fit(E.loc[t.index].values, y).predict_proba(E.loc[d.index].values)[:, 1])}
            Sd = {}
            for nm, cols in COMBOS.items():
                Z = np.c_[tuple(base[c] for c in cols)]
                Zd = np.c_[tuple(bd[c] for c in cols)]
                Sd[nm] = Zd[:, 0] if len(cols) == 1 else AE.lrf().fit(Z, y).decision_function(Zd)
            T, Dl = table("dev（一次）", yd, d.age.values.astype(float), d.patient_id.values, Sd, 2)
            pd.DataFrame({"y": yd, **bd, **Sd}, index=d.index).to_csv(RES + f"dev_pred_{f}.csv")
        T.insert(0, "疾病", zh); Dl.insert(0, "疾病", zh)
        allT.append(T); allD.append(Dl)
        say(zh + "\n" + md_table(T[["模型", "AUROC", "年齡配對"]]) + "\n" + md_table(Dl[["比較", "Δ 年齡配對", "Δ 年齡配對 CI 低", "Δ 年齡配對 CI 高"]]))
    suf = "_dev" if a.dev else "_oof"
    T, Dl = pd.concat(allT), pd.concat(allD)
    T.to_csv(RES + f"main_table{suf}.csv", index=False); Dl.to_csv(RES + f"delta_boot{suf}.csv", index=False)
    with open(RES + f"results{suf}.md", "w") as fh:
        fh.write(f"# d117_5mm_full {'dev 一次' if a.dev else 'train OOF'}\n\nall-missing feature rows: {miss}\n\n" + md_table(T) + "\n\n" + md_table(Dl) + "\n")
    if a.dev:
        open(W + "dev_done.flag", "w").write(time.strftime("%F %T"))
    else:
        json.dump({"feats": feats, "emb_cols": list(E.columns), "emb": PR, "gbm": "ae_eval.gbm", "fusion": "ae_eval.lrf",
                   "combos": COMBOS, "prereg_md5": open(D + "/prereg.md5").read().split()[0], "time": time.strftime("%F %T")},
                  open(RES + "frozen_full.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
