"""Secondary metric: lung-nodule AUROC on the D3b clean subset (>=5 mm positive vs absent), train OOF (all 5 folds) and dev (once).
Scores: row_scores.npz from ft_eval_all.py (FT alone, S0, S0+FT, official stack; probabilities).  Patient bootstrap 1000 (seed 0 oof /
1 dev), paired delta S0+FT - S0.  usage: python na_clean_eval.py EVALDIR nodule_d3b_labels.csv"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
FINDINGS_IDX = 9  # lung_nodule (order in ft_train / make_labels_split FINDINGS)
od = Path(sys.argv[1]); M = pd.read_csv(sys.argv[2], index_col=0)
Z = np.load(od / "row_scores.npz", allow_pickle=True)
MOD = ["FT", "S0", "S0+FT", "official_stack"]; out = {}
for s, ids, seed in (("oof", Z["vt"], 0), ("dev", Z["vd"], 1)):
    d = M.loc[ids]; keep = d.d3b_keep.values.astype(bool); y = d.d3b_y.values[keep]; pid = d.patient_id.values[keep]
    sc = {m: Z[f"{m}|{s}"][keep, FINDINGS_IDX] for m in MOD}
    up = np.unique(pid); grp = pd.Series(np.arange(len(pid))).groupby(pid).apply(np.array).to_dict()
    rng = np.random.default_rng(seed); B = {m: [] for m in MOD}
    for _ in range(1000):
        jj = np.concatenate([grp[p] for p in rng.choice(up, len(up))])
        for m in MOD: B[m].append(roc_auc_score(y[jj], sc[m][jj]))
    r = {m: dict(auc=float(roc_auc_score(y, sc[m])), ci=np.percentile(B[m], [2.5, 97.5]).round(4).tolist()) for m in MOD}
    dd = np.array(B["S0+FT"]) - np.array(B["S0"])
    r["delta"] = dict(d=r["S0+FT"]["auc"] - r["S0"]["auc"], ci=np.percentile(dd, [2.5, 97.5]).round(4).tolist())
    r["n"], r["pos"] = int(keep.sum()), int(y.sum()); out[s] = r
json.dump(out, open(od / "nodule_d3b.json", "w"), indent=1)
f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1); sg = lambda x: ("+" if x >= 0 else "−") + f"{abs(x):.3f}".replace("0.", ".", 1)
L = ["", "## 次要指標：肺結節乾淨子集（D3b：報告 ≥5 mm 陽性 對 absent）", "",
     "定義與程式照 nodule_analysis（na_build.py／na_analyze.py 的 D3b）：v6 status 為 present 且 largest_mm ≥ 5 為陽性，status 為 absent 為陰性，其餘排除。只算 train OOF（5 fold）與 dev（只報一次）；依病人 bootstrap 1000 次。", "",
     "| 列 | n（陽性） | FT 單獨 | S0 | S0+FT | 官方堆疊 | Δ(S0+FT − S0) [95% CI] |", "|---|---|---|---|---|---|---|"]
for s, nm in (("oof", "train OOF"), ("dev", "dev")):
    r = out[s]
    L.append(f"| {nm} | {r['n']}（{r['pos']}） | " + " | ".join(f"{f3(r[m]['auc'])} [{f3(r[m]['ci'][0])}, {f3(r[m]['ci'][1])}]" for m in MOD)
             + f" | {sg(r['delta']['d'])} [{sg(r['delta']['ci'][0])}, {sg(r['delta']['ci'][1])}] |")
with open(od / "report.md", "a") as f: f.write("\n".join(L) + "\n")
print(json.dumps(out))
