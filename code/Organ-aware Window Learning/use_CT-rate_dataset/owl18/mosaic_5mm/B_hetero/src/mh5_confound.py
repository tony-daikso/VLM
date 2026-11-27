#!/usr/bin/env python3
"""B 組 follow-up: is the fusion gain mosaic information or covariate adjustment of s5 (age / sex / inspiration / lung volume)?
Reads the same inputs as mh5_analyze.py (pure 5 mm lineage re-checked there).  CPU, sklearn only; test_locked / valid never opened.
  1. covariate baselines: LR(s5 + age + sex), LR(s5 + age + sex + lung volume + global density) -> gain of the heterogeneity
     features over each (train 5-fold OOF by subset fold, dev from the all-train fit, patient bootstrap 1000)
  2. within-pair (conditional) test: A 組 1:1 age/sex pairs are inside one fold; LR without intercept on pair differences
     (case - control, random sign flip) -> OOF pair concordance of s5 alone, features alone, s5 + features
  3. correlation of features with age / lung volume in the controls
Output: tables/confound_*.csv"""
import os, sys, json, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mh5_analyze as M   # noqa: E402  (installs the same open() guard)

B = M.B; T = B + "/tables"


def load():
    rows = [json.loads(l) for fp in sorted(glob.glob(B + "/work/feat_*.jsonl")) for l in open(fp)]
    F = pd.DataFrame([r for r in rows if "error" not in r]).drop_duplicates("volume", keep="last")
    sub = pd.read_csv(B + "/../shared/subset_cases.csv").rename(columns={"volume_name": "volume"})
    df = sub.merge(F.drop(columns=["lineage"]), on="volume")
    s = pd.concat([pd.read_csv(M.OPT6 + "/scores_train_oof_prob.csv", usecols=["volume", M.D]),
                   pd.read_csv(M.OPT6 + "/scores_dev_prob.csv", usecols=["volume", M.D])]).rename(columns={M.D: "s5"})
    df = df.merge(s, on="volume", how="left"); df["s5_logit"] = M.logit(df.s5); df["male"] = (df.sex == "M").astype(float)
    cols = [c for c in M.feat_cols(F) if df[c].notna().mean() > .8]
    return df, cols


def main():
    df, cols = load()
    tr = df[df.split == "train"].reset_index(drop=True); dv = df[df.split == "dev"].reset_index(drop=True)
    G1 = [c for c in cols if M.group_of(c) == "G1_全肺密度與容積"]
    het = [c for c in cols if M.group_of(c) != "G1_全肺密度與容積"]
    specs = {
        "s5": ["s5_logit"],
        "s5+年齡性別": ["s5_logit", "age", "male"],
        "s5+年齡性別+肺容積": ["s5_logit", "age", "male", "lung_ml"],
        "s5+年齡性別+G1全肺密度容積": ["s5_logit", "age", "male"] + G1,
        "s5+年齡性別+全部特徵": ["s5_logit", "age", "male"] + cols,
        "s5+年齡性別+G1+異質性(G2-G6)": ["s5_logit", "age", "male"] + G1 + het,
        "s5+年齡性別+只異質性(G2-G6)": ["s5_logit", "age", "male"] + het,
        "s5+全部特徵(無年齡)": ["s5_logit"] + cols,
    }
    for k, c in specs.items():
        o, d, _ = M.fit_pred(tr, dv, c, "lr"); tr[k] = o; dv[k] = d
    rows = []
    for k in specs:
        for nm, x in (("train_OOF", tr), ("dev", dv)):
            e = M.evaluate(x, k, "lung_ml"); e.update(model=k, set=nm); rows.append(e)
    tab = pd.DataFrame(rows)
    tab = tab[["model", "set", "AUROC", "配對一致率(A組年齡性別1:1)", "年齡±2y配對AUROC", "肺容積±10%配對AUROC"]]
    tab.round(4).to_csv(T + "/confound_models.csv", index=False); print(tab.round(4).to_string())
    g = []
    for a, b in [("s5+年齡性別", "s5"), ("s5+年齡性別+全部特徵", "s5+年齡性別"), ("s5+年齡性別+只異質性(G2-G6)", "s5+年齡性別"),
                 ("s5+年齡性別+G1全肺密度容積", "s5+年齡性別"), ("s5+年齡性別+全部特徵", "s5+年齡性別+G1全肺密度容積"),
                 ("s5+年齡性別+全部特徵", "s5+年齡性別+肺容積")]:
        for nm, x in (("train_OOF", tr), ("dev", dv)):
            lo, hi, p = M.boot_delta(x, a, b)
            g.append({"fused": a, "base": b, "set": nm, "base_AUROC": M.auroc(x.label, x[b]), "fused_AUROC": M.auroc(x.label, x[a]),
                      "gain": M.auroc(x.label, x[a]) - M.auroc(x.label, x[b]), "CI95_lo": lo, "CI95_hi": hi, "P(gain<=0)": p,
                      "pair_conc_gain": M.pair_conc(x, a) - M.pair_conc(x, b)})
    g = pd.DataFrame(g); g.round(4).to_csv(T + "/confound_gain_bootstrap.csv", index=False); print(g.round(4).to_string())
    # ---- within-pair conditional model (pair differences; pairs never cross folds)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    def pairs(x):
        x = x.sort_values(["pair_id", "label"])
        cnt = x.groupby("pair_id").label.transform("size"); x = x[cnt == 2]
        ca = x[x.label == 1].set_index("pair_id"); co = x[x.label == 0].set_index("pair_id").loc[ca.index]
        return ca, co

    out = []
    for nm, c in (("s5", ["s5_logit"]), ("全部特徵", cols), ("s5+全部特徵", ["s5_logit"] + cols), ("s5+G1", ["s5_logit"] + G1),
                  ("s5+只異質性(G2-G6)", ["s5_logit"] + het), ("s5+G4分葉分區", ["s5_logit"] + [k for k in cols if M.group_of(k) == "G4_殘差_分葉分區"])):
        ca, co = pairs(tr); cad, cod = pairs(dv)
        imp = SimpleImputer(strategy="median").fit(tr[c])
        def diff(a_, b_):
            return imp.transform(a_[c]) - imp.transform(b_[c])
        Xd = diff(ca, co); fold = ca.fold.values
        rng = np.random.default_rng(0); sg = rng.choice([-1, 1], len(Xd))
        oof = np.full(len(Xd), np.nan)
        for k in np.unique(fold):
            a_ = fold != k
            sc = StandardScaler(with_mean=False).fit(Xd[a_])
            m = LogisticRegression(C=0.05, fit_intercept=False, max_iter=3000).fit(sc.transform(Xd[a_] * sg[a_, None]), (sg[a_] > 0).astype(int))
            oof[~a_] = sc.transform(Xd[~a_]) @ m.coef_.ravel()
        sc = StandardScaler(with_mean=False).fit(Xd)
        m = LogisticRegression(C=0.05, fit_intercept=False, max_iter=3000).fit(sc.transform(Xd * sg[:, None]), (sg > 0).astype(int))
        dd = sc.transform(diff(cad, cod)) @ m.coef_.ravel()
        # pair-bootstrap CI of dev concordance
        r2 = np.random.default_rng(1); bs = [np.mean(dd[r2.integers(0, len(dd), len(dd))] > 0) for _ in range(1000)]
        out.append({"model": nm, "train_OOF_pair_conc": float(np.mean(oof > 0)), "n_pairs_train": len(oof),
                    "dev_pair_conc": float(np.mean(dd > 0)), "dev_CI95": f"{np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f}",
                    "n_pairs_dev": len(dd)})
    out = pd.DataFrame(out); out.round(4).to_csv(T + "/confound_within_pair.csv", index=False); print(out.round(4).to_string())
    # ---- covariate correlations in controls
    ctl = df[df.label == 0]
    cc = pd.DataFrame({"feature": cols + ["s5_logit"],
                       "spearman_age_controls": [ctl[c].corr(ctl.age, method="spearman") for c in cols + ["s5_logit"]],
                       "spearman_lungml_controls": [ctl[c].corr(ctl.lung_ml, method="spearman") for c in cols + ["s5_logit"]]})
    cc.round(3).to_csv(T + "/confound_covariate_corr.csv", index=False)
    print(cc[cc.feature.isin(["s5_logit", "par_p50", "par_mean", "laa856", "R_sd", "R_lo30", "L_sd", "v_ratio", "lung_ml"])].round(3).to_string())
    print("s5 AUROC vs age in all", M.auroc(df.label, df.age), "lung_ml AUROC", M.auroc(df.label, -df.lung_ml))


if __name__ == "__main__":
    main()
