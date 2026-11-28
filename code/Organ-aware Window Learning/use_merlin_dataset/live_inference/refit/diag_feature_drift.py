"""For the tier-A stacks whose val does not reproduce on a few rows (heads exact), find which feature columns of those rows
differ from what the stack saw: per bad row, set one feature column at a time to NaN (-> Prep median, i.e. 'missing at
stack time') and report the columns whose change reproduces the stored score (|d| < 1e-6); then pairs of the top
candidates. Also reports where each bad row's features come from (a6 vs ct file) and their mtime.
usage: diag_feature_drift.py <disease> [...]   -> refit_work/diag/<disease>_drift.csv + .json"""
import os, sys, json, itertools, numpy as np, pandas as pd
sys.argv_ = list(sys.argv); sys.argv = sys.argv[:1]
import verify_tierA as V
import live_loader as L
OUT = "/media/daikso/Tony/owl_live/refit_work/diag/"; os.makedirs(OUT, exist_ok=True)


def main(fd):
    an, heads = V.TA[fd]
    sv = pd.read_csv(V.IB + f"scores/{fd}_val.csv"); ids = list(sv.study_id)
    F, c = V.ib_feats(fd)
    feat = pd.DataFrame({"study_id": ids}).merge(F, on="study_id", how="left").drop(columns="study_id")
    hc = list(heads)
    H = pd.DataFrame({k: pd.read_csv(V.OF + f"analysis_{an}/{heads[k][1]}").set_index("study_id")[heads[k][2]].reindex(ids).values for k in hc})
    M = L._load(f"{fd}/stack.joblib")
    s = L.ib_stack_score(f"{fd}/stack.joblib", fd, H, feat); ref = sv["stack"].values
    bad = np.where(np.abs(ref - s) > 1e-4)[0]
    raw_cols = [x for x in M["cols"] if x in feat.columns]
    qs = {col: np.unique(np.r_[np.nanquantile(feat[col].astype(float), np.linspace(0, 1, 201)), 0.0]) for col in raw_cols}
    rows = []
    for i in bad:
        f1 = feat.iloc[[i]].reset_index(drop=True); h1 = H.iloc[[i]].reset_index(drop=True)
        vari, tag = [], []
        for col in raw_cols:                         # one column changed at a time: NaN or any value on a 201-quantile grid
            for v in [np.nan] + list(qs[col]):
                f2 = f1.copy(); f2[col] = v; vari.append(f2); tag.append((col, v))
        FF = pd.concat(vari, ignore_index=True); HH = pd.concat([h1] * len(vari), ignore_index=True)
        sc = L.ib_stack_score(f"{fd}/stack.joblib", fd, HH, FF)
        ok = np.abs(sc - ref[i]) < 1e-6
        hit_cols = sorted({tag[k][0] for k in np.where(ok)[0]})
        nan_cols = sorted({tag[k][0] for k in np.where(ok)[0] if pd.isna(tag[k][1])})
        rows.append(dict(study_id=ids[i], stored=ref[i], from_disk=s[i], cols_any_value_reproduces=";".join(hit_cols),
                         cols_nan_reproduces=";".join(nan_cols), n_nan_now=int(f1[raw_cols].isna().sum(1).iloc[0]),
                         current_values={c: (None if pd.isna(f1[c].iloc[0]) else float(f1[c].iloc[0])) for c in hit_cols}))
    R = pd.DataFrame(rows); R.to_csv(OUT + f"{fd}_drift.csv", index=False)
    cnt = pd.Series([h for r in rows for h in r["cols_any_value_reproduces"].split(";") if h]).value_counts().to_dict()
    cntn = pd.Series([h for r in rows for h in r["cols_nan_reproduces"].split(";") if h]).value_counts().to_dict()
    src = {}
    for f in c["feats"]:
        p = V.IB + "features/" + f[1:] if f.startswith("+") else V.OF + f"analysis_{c['an']}/{f}"
        if os.path.exists(p):
            d = pd.read_csv(p, usecols=["study_id"]); src[f] = dict(n_bad_rows=int(d.study_id.isin(R.study_id).sum()), mtime=os.path.getmtime(p))
    J = dict(disease=fd, n_bad=len(bad), rows_explained_by_one_column=int((R.cols_any_value_reproduces != "").sum()),
             rows_explained_by_one_column_nan=int((R.cols_nan_reproduces != "").sum()), col_hits_any_value=cnt, col_hits_nan=cntn, sources=src)
    json.dump(J, open(OUT + f"{fd}_drift.json", "w"), indent=1, default=str); print(json.dumps(J, default=str), flush=True)


if __name__ == "__main__":
    for fd in sys.argv_[1:]: main(fd)
