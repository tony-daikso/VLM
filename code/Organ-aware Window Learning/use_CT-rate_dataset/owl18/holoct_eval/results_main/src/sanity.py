"""Sanity checks on HoloCT scores_all.csv (dev 5 mm). Writes results_main/sanity/*."""
import re, json, numpy as np, pandas as pd
from pathlib import Path
H = Path("/media/daikso/Tony/CT-rate/owl18/holoct_eval"); O = H / "results_main/sanity"; O.mkdir(parents=True, exist_ok=True)
S = pd.read_csv(H / "holoct_scores/scores_all.csv", low_memory=False)
out = {"n_rows": len(S), "n_cases": S.case_id.nunique(), "templates": S.template.value_counts().to_dict(),
       "dup_rows": int(S.duplicated(["case_id","template","disease"]).sum()),
       "nan_score": int(S.score.isna().sum()), "nan_strict": int(S.score_strict.isna().sum())}
ids = set(open(H / "ids_dev.txt").read().split()); out["cases_eq_ids_dev"] = set(S.case_id) == ids
out["any_valid_or_test_ids"] = int(S.case_id.str.startswith("valid").sum())
# yes/no mass
rows = []
for t, g in S.groupby("template"):
    m = g.yes_no_mass.astype(float)
    q = m.quantile([0, .001, .01, .05, .25, .5, .75, 1]).round(5).to_dict()
    rows.append({"template": t, "n": len(m), "mean": m.mean(), **{f"q{k}": v for k, v in q.items()},
                 "frac_lt_0.99": (m < .99).mean(), "frac_lt_0.9": (m < .9).mean(), "frac_lt_0.5": (m < .5).mean()})
M = pd.DataFrame(rows); M.to_csv(O / "yes_no_mass_by_template.csv", index=False)
per_d = S.groupby(["template","disease"]).yes_no_mass.agg(["median","min", lambda x: (x < .9).mean()]).rename(columns={"<lambda_0>":"frac_lt_0.9"})
per_d.to_csv(O / "yes_no_mass_by_template_disease.csv")
# top1 token
S["top1_norm"] = S.top1_token.astype(str).str.strip().str.lower()
top = S.groupby("template").top1_norm.value_counts().rename("n").reset_index()
top.to_csv(O / "top1_token_counts.csv", index=False)
# score vs strict
d = (S.score - S.score_strict).abs()
out["score_vs_strict"] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "p99_abs": float(d.quantile(.99)),
                          "spearman_all": float(S[["score","score_strict"]].corr("spearman").iloc[0,1])}
# greedy agreement
G = S[S.greedy_text.fillna("").astype(str).str.strip().str.len() > 0].copy()
def yn(t):
    w = re.findall(r"[a-zA-Z]+", str(t).lower())
    return 1.0 if w and w[0] == "yes" else 0.0 if w and w[0] == "no" else np.nan
G["greedy_yn"] = G.greedy_text.map(yn)
G["score_pos"] = (G.score.astype(float) > .5).astype(float)
G["agree"] = (G.greedy_yn == G.score_pos).where(G.greedy_yn.notna())
G["gen_diff"] = (G.score - pd.to_numeric(G.score_gen, errors="coerce")).abs()
ag = []
for t, g in G.groupby("template"):
    ag.append({"template": t, "n_q": len(g), "n_cases": g.case_id.nunique(), "n_yesno_parse": int(g.greedy_yn.notna().sum()),
               "agree": g.agree.mean(), "n_disagree": int((g.agree == False).sum()),
               "greedy_yes_frac": g.greedy_yn.mean(), "score_gt05_frac": g.score_pos.mean(),
               "max_kv_vs_gen_diff": g.gen_diff.max(), "median_kv_vs_gen_diff": g.gen_diff.median()})
A = pd.DataFrame(ag); A.to_csv(O / "greedy_agreement.csv", index=False)
G[G.agree == False][["case_id","template","disease","score","score_gen","greedy_text"]].to_csv(O / "greedy_disagreements.csv", index=False)
G[G.greedy_yn.isna()][["case_id","template","disease","score","greedy_text"]].to_csv(O / "greedy_unparsed.csv", index=False)
out["greedy_overall_agree"] = float(G.agree.mean()); out["greedy_n"] = len(G)
# positive rate of score>0.5 per template/disease
S.assign(pos=S.score > .5).groupby(["template","disease"]).pos.mean().unstack(0).to_csv(O / "frac_score_gt05.csv")
# template correlation
P = S.pivot_table(index=["case_id","disease"], columns="template", values="score")
out["template_spearman_pooled"] = float(P.corr("spearman").iloc[0,1])
out["template_spearman_per_disease"] = {k: float(v.corr("spearman").iloc[0,1]) for k, v in P.groupby(level="disease")}
# VERIFY lines
log = (H / "holoct_scores/nano5_logs/holoct_dev5mm_492647_shard0.log").read_text(errors="ignore").splitlines()
out["verify_lines"] = [l.strip() for l in log if "VERIFY" in l]
out["finish_line"] = [l.strip() for l in log if "finished" in l]
(O / "sanity.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
print(json.dumps(out, indent=1, ensure_ascii=False, default=float)); print(M.to_string()); print(A.to_string())
print(top.groupby("template").head(6).to_string())
