"""Analyse H3 LLM categories of fibrosis 'unmentioned' negatives vs fibrosis_mil full_c1 stack scores.
Inputs: work/llm_targets.jsonl, work/llm_validate.jsonl (from Spark), labels_fib3_v1.csv (read-only), stack_oof/dev.npz.
Outputs: tables/*.csv, per_volume_llm.csv, lists/<category>_<split>.txt. Labels are never modified."""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
B = "/media/daikso/Tony/CT-rate/owl18/fibrosis_unmentioned_clues/h3_llm"
lab = pd.read_csv("/media/daikso/Tony/CT-rate/owl18/fibrosis_3class/labels_fib3_v1.csv")
lab = lab[lab.split.isin(["train", "dev"])]
R = "/media/daikso/Tony/CT-rate/owl18/fibrosis_mil/runs/full_c1/"
sc = {}
for f in ["stack_oof.npz", "stack_dev.npz"]:
    z = np.load(R + f, allow_pickle=True)
    P = np.clip(z["P"], 1e-8, 1)
    sc.update(dict(zip([str(v) for v in z["vol"]], np.log(P[:, 2]) - np.log(P[:, 0]))))
lab["score"] = lab.volume.map(sc)

rows = [json.loads(l) for l in open(f"{B}/work/llm_targets.jsonl")]
ok = {}
for r in rows:
    if r.get("ok"): ok[r["volume"]] = r
print("llm ok", len(ok), "failed", sum(1 for r in rows if not r.get("ok")))
def aff(r):
    return [t for t in r.get("terms", []) if t.get("status") == "affirmed"]
pv = []
for v, r in ok.items():
    a = aff(r)
    pv.append(dict(volume=v, llm_category=r["category"],
                   affirmed_terms=";".join(sorted({t.get("term", "") for t in a})),
                   negated_terms=";".join(sorted({t.get("term", "") for t in r.get("terms", []) if t.get("status") == "negated"})),
                   affirmed_quotes=" | ".join(t.get("quote", "") for t in a), reason=r.get("reason", "")))
pv = pd.DataFrame(pv)
meta = pd.read_csv(f"{B}/work/targets_meta.csv")
pv = meta.merge(pv, on="volume", how="inner").merge(lab[["volume", "score"]], on="volume", how="left")
pv.to_csv(f"{B}/per_volume_llm.csv", index=False)
import os; os.makedirs(f"{B}/lists", exist_ok=True)
for (c, s), g in pv.groupby(["llm_category", "split"]):
    g.volume.to_csv(f"{B}/lists/{c}_{s}.txt", index=False, header=False)

def auc_age(pos, neg):
    tot = w = 0.0
    for b in sorted(set((pos.age // 5).dropna()) & set((neg.age // 5).dropna())):
        p, n = pos[pos.age // 5 == b].score, neg[neg.age // 5 == b].score
        if len(p) and len(n):
            k = min(len(p), len(n))
            tot += k * roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]); w += k
    return tot / w if w else np.nan

out = []
for s in ["train", "dev"]:
    L = lab[(lab.split == s) & lab.score.notna()]
    pos = L[L.fib3 == 2]
    thr = np.quantile(pos.score, 0.20)  # 80% of 明顯 positives >= thr
    P = pv[(pv.split == s)]
    groups = [("all_unmentioned_processed", P)] + [(c, P[P.llm_category == c]) for c in ["possible_fibrosis_miss", "weak_hint", "none"]]
    wh = P[P.llm_category == "weak_hint"]
    groups += [("weak_hint|has_linear_band", wh[wh.affirmed_terms.astype(str).str.contains("linear_or_band")]),
               ("weak_hint|septal_only", wh[wh.affirmed_terms.astype(str) == "septal_or_interstitial_thickening"]),
               ("weak_hint|has_reticulonodular", wh[wh.affirmed_terms.astype(str).str.contains("reticulonodular")])]
    groups += [("ref_absent_neg", L[(L.fib3 == 0) & L.neg_type.astype(str).str.startswith("absent")]),
               ("ref_mild_fib3=1", L[L.fib3 == 1])]
    for name, g in groups:
        g = g[g.score.notna()]
        out.append(dict(split=s, group=name, n=len(g),
                        pct_of_processed=100 * len(g) / len(P) if not name.startswith("ref") else np.nan,
                        median_age=g.age.median(), median_score=g.score.median(),
                        fp_rate_at_80sens=(g.score >= thr).mean() if len(g) else np.nan, thr_80sens=thr,
                        auroc_overt_vs=roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(g))], np.r_[pos.score, g.score]) if len(g) else np.nan,
                        auroc_overt_vs_agematched=auc_age(pos, g) if len(g) else np.nan,
                        n_overt=len(pos), median_age_overt=pos.age.median()))
T = pd.DataFrame(out)
T.to_csv(f"{B}/tables/per_category_metrics.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(T.round(3).to_string())
# term frequencies among affirmed
tf = pv.assign(t=pv.affirmed_terms.str.split(";")).explode("t")
tf = tf[tf.t.astype(str) != ""].groupby(["split", "llm_category", "t"]).size().rename("n").reset_index()
tf.to_csv(f"{B}/tables/affirmed_term_counts.csv", index=False)
print(tf.sort_values("n", ascending=False).head(30).to_string())
# examples
ex = pv[pv.llm_category == "possible_fibrosis_miss"].sample(min(15, (pv.llm_category == "possible_fibrosis_miss").sum()), random_state=0)
ex[["volume", "split", "age", "score", "affirmed_terms", "affirmed_quotes"]].to_csv(f"{B}/tables/examples_possible_fibrosis_miss.csv", index=False)
for r in ex.itertuples():
    print(r.volume, r.split, r.age, round(r.score, 2), r.affirmed_terms, "::", r.affirmed_quotes)
