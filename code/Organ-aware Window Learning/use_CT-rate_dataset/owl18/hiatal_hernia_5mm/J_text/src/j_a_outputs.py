"""J_text / agent A: write a_counts.csv, a_hits.csv, a_case_flags.csv and the English part of a_examples (translations added separately).
Counts use non-negated hits only. Text statistics only; no labels written."""
import os; os.environ["OMP_NUM_THREADS"] = "2"
import pandas as pd, numpy as np
OUT = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/J_text"
U = "/media/daikso/Tony/CT-rate/owl18/all5mm/heads/U5_opt6/data5mm"
H = pd.read_pickle(OUT + "/work/work_a_hits_all.pkl")
a = pd.read_csv(U + "/opt6_aux_traindev.csv", usecols=["volume", "split", "st_hiatal_hernia"])
a["patient"] = a.volume.str.rsplit("_", n=2).str[0]
a["grp"] = a.st_hiatal_hernia.map({"present": "pos", "probable": "probable", "absent": "neg", "unmentioned": "neg"})
CATS = sorted(H.category.unique())
HIATAL_CUE = ["1a_stomach_intrathoracic", "2_hiatus_wide", "3a_esoph_dilat_fluid", "3b_distal_esoph_wall_thick",
              "3c_achalasia", "4a_antireflux_hiatal_surgery", "5a_hernia_wording_hiatal_site"]
CONTEXT = ["1b_bochdalek", "1c_morgagni", "1d_other_diaphragm_hernia_defect", "4b_esophagectomy_pullup_conduit",
           "4c_gastrectomy", "5b_hernia_unspecified_site"]
ALLCATS = ["1a_stomach_intrathoracic", "1b_bochdalek", "1c_morgagni", "1d_other_diaphragm_hernia_defect", "2_hiatus_wide",
           "3a_esoph_dilat_fluid", "3b_distal_esoph_wall_thick", "3c_achalasia", "4a_antireflux_hiatal_surgery",
           "4b_esophagectomy_pullup_conduit", "4c_gastrectomy", "5a_hernia_wording_hiatal_site", "5b_hernia_unspecified_site",
           "5c_hiatus_mention_no_hernia", "6_esoph_normal", "6b_lower_esoph_egj_normal"]
Hp = H[H.negated == 0]
F = pd.DataFrame(0, index=a.volume, columns=ALLCATS)
for k, g in Hp.groupby("category"):
    F.loc[g.case_id.unique(), k] = 1
F["any_hiatal_cue"] = F[HIATAL_CUE].max(1)
F["any_hiatal_or_context"] = F[HIATAL_CUE + CONTEXT].max(1)
# negated hernia statement in a v6-unmentioned case (= would be 'absent', not a missed positive)
neg5 = H[(H.negated == 1) & H.category.str.startswith("5a")].case_id.unique()
F["5a_negated_statement"] = 0; F.loc[neg5, "5a_negated_statement"] = 1
F = F.reset_index().rename(columns={"volume": "case_id"}).merge(a.rename(columns={"volume": "case_id"}), on="case_id")
F.to_csv(OUT + "/a_case_flags.csv", index=False)

rows = []
for k in ALLCATS + ["any_hiatal_cue", "any_hiatal_or_context", "5a_negated_statement"]:
    r = dict(category=k)
    for sp in ["train", "dev"]:
        for g in ["neg", "pos", "probable"]:
            sub = F[(F.split == sp) & (F.grp == g)]
            if g == "probable" and len(sub) == 0: continue
            hit = sub[sub[k] == 1]
            r[f"{sp}_{g}_cases"] = len(hit); r[f"{sp}_{g}_patients"] = hit.patient.nunique()
            if g == "pos": r[f"{sp}_pos_rate"] = round(len(hit) / len(sub), 4)
            if g == "neg": r[f"{sp}_neg_rate"] = round(len(hit) / len(sub), 5)
    allpos = F[F.grp == "pos"]; allneg = F[F.grp == "neg"]
    r["all_pos_rate"] = round(allpos[k].mean(), 4); r["all_neg_rate"] = round(allneg[k].mean(), 5)
    r["enrichment_pos_over_neg"] = round(allpos[k].mean() / allneg[k].mean(), 2) if allneg[k].mean() > 0 else np.nan
    rows.append(r)
C = pd.DataFrame(rows)
den = {f"{sp}_{g}": int(((F.split == sp) & (F.grp == g)).sum()) for sp in ["train", "dev"] for g in ["neg", "pos", "probable"]}
C.to_csv(OUT + "/a_counts.csv", index=False)
print("denominators", den)
print(C.to_string())

# a_hits.csv: every non-6 hit (incl. negated, flagged) in v6 negatives + probable; plus 6b (small). Positives excluded (calibration only, see a_counts).
Hh = H[(H.grp != "pos") & (H.category != "6_esoph_normal")].drop_duplicates(["case_id", "category", "matched_sentence"])
Hh = Hh[["case_id", "split", "category", "matched_sentence", "status", "patient", "section", "negated", "uncertain", "matched_text"]]
Hh.sort_values(["category", "case_id"]).to_csv(OUT + "/a_hits.csv", index=False)
print("a_hits rows", len(Hh), Hh.groupby(["category", "negated"]).case_id.nunique().to_dict())

# examples: 5 random per category (non-negated, negatives), all of category 5 (incl. negated)
rng = np.random.RandomState(0)
ex = []
N = H[(H.grp == "neg")].drop_duplicates(["case_id", "category", "matched_sentence"])
for k in ALLCATS:
    g = N[N.category == k]
    if k.startswith("5"):
        sel = g
    else:
        g = g[g.negated == 0].drop_duplicates("case_id")
        sel = g.iloc[rng.permutation(len(g))[:5]] if len(g) else g
    for r in sel.itertuples():
        ex.append(dict(category=k, case_id=r.case_id, split=r.split, status=r.status, negated=r.negated, uncertain=r.uncertain, sentence=r.matched_sentence))
E = pd.DataFrame(ex)
E.to_csv(OUT + "/work/a_examples_en.csv", index=False)
print("examples", len(E))
