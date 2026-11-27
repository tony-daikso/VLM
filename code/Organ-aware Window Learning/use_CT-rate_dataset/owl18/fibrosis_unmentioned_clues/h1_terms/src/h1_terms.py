#!/usr/bin/env python3
"""h1_terms — 纖維化後遺症 label-miss audit for specific report terms (CPU text only).

Reads: fibrosis_3class/labels_fib3_v1.csv, fibrosis_analysis/work/master.pkl (findings/impression = official TRAIN
reports, already restricted to train/dev volumes), fibrosis_mil/runs/full_c1/stack_{oof,dev}.npz.
Official valid / test_locked never opened.  Writes only h1_terms/tables/."""
import re
import time

import numpy as np
import pandas as pd

T0 = time.time()
O = "/media/daikso/Tony/CT-rate/owl18"
OUT = O + "/fibrosis_unmentioned_clues/h1_terms/tables"

TERMS = [  # (group, term name, regex)
    (1, "subpleural reticular/reticulation", r"subpleural\s+(?:\w+\s+){0,2}reticul|reticul\w*\s+(?:\w+\s+){0,3}subpleural"),
    (1, "reticular", r"\breticular\b"),
    (1, "reticulation", r"\breticulations?\b"),
    (1, "reticulonodular", r"\breticulo-?nodular\b"),
    (2, "interstitial change(s)", r"\binterstitial\s+changes?\b"),
    (2, "interstitial lung abnormality", r"\binterstitial\s+lung\s+abnormalit"),
    (2, "ILA", r"\bILAs?\b"),
    (2, "interstitial thickening", r"\binterstitial\s+(?:\w+\s+)?thicken"),
    (2, "interstitial pattern", r"\binterstitial\s+(?:\w+\s+)?patterns?\b"),
    (3, "linear opacities", r"\blinear\s+(?:\w+\s+)?opacit"),
    (3, "linear densities", r"\blinear\s+(?:\w+\s+)?densit"),
    (3, "fibrotic/fibrous strands", r"\bfibr(?:otic|ous)\s+(?:\w+\s+)?strand"),
    (3, "fibrotic/fibrous bands", r"\bfibr(?:otic|ous)\s+(?:\w+\s+)?bands?\b"),
    (3, "scar", r"\bscars?\b"),
    (3, "scarring", r"\bscarring\b"),
    (4, "traction bronchiectasis", r"\btraction\s+(?:\w+\s+)?bronchiect"),
    (4, "honeycombing", r"\bhoneycombing\b"),
    (4, "honeycomb (non -ing)", r"\bhoneycomb(?!ing)\w*"),
]
CRX = [(g, n, re.compile(r, 0 if n == "ILA" else re.I)) for g, n, r in TERMS]
PRE_NEG = re.compile(r"\b(?:no|not|without|neither|nor|negative for|absence of|free of|rule out|ruled out|exclude[sd]?)\b", re.I)
POST_NEG = re.compile(r"\b(?:not\s+(?:\w+\s+)?(?:observed|seen|detected|identified|noted|present|found|evident|visualized|monitored|"
                      r"encountered|determined|considered)|(?:is|are|was|were)\s+(?:not|absent|normal)|absent|within normal limits|"
                      r"not\s+(?:\w+\s+)?(?:observed|seen))\b", re.I)
CONTRAST = re.compile(r"\b(?:but|however|although|though|while|whereas|except|apart from|other than|besides)\b", re.I)


def sentences(txt):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+", str(txt)) if s.strip()]


def negated(sent, m):
    pre, post = sent[:m.start()], sent[m.end():]
    # pre-negation: last negation cue before term, with no contrast word between it and the term
    cues = list(PRE_NEG.finditer(pre))
    if cues and not CONTRAST.search(pre[cues[-1].end():]):
        return True
    # post-negation: up to next contrast word / clause break
    seg = re.split(r"\b(?:but|however|while|whereas)\b|,", post, maxsplit=1, flags=re.I)[0]
    return bool(POST_NEG.search(seg[:80]))


def main():
    L = pd.read_csv(O + "/fibrosis_3class/labels_fib3_v1.csv").set_index("volume")
    M = pd.read_pickle(O + "/fibrosis_analysis/work/master.pkl").reindex(L.index)
    sc = {}
    for f in ["oof", "dev"]:
        z = np.load(O + f"/fibrosis_mil/runs/full_c1/stack_{f}.npz", allow_pickle=True)
        P = np.clip(z["P"].astype(float), 1e-12, 1)
        sc.update(dict(zip(z["vol"], np.log(P[:, 2]) - np.log(P[:, 0]))))
    L["score"] = L.index.map(sc)
    print("score missing:", int(L.score.isna().sum()))
    L["cat"] = np.select(
        [(L.fib3 == 0) & (L.neg_type == "unmentioned"), (L.fib3 == 0) & L.neg_type.str.startswith("absent", na=False),
         L.fib3 == 1, L.fib3 == 2, L.grey_atel.astype(bool), L.fib3.isna()],
        ["unm", "absent", "mild", "overt", "grey_atel", "masked_other"], "other")
    txt = (M.findings.fillna("") + " " + M.impression.fillna(""))

    hits = []  # one row per (volume, term, sentence match)
    for v, t in txt.items():
        for s in sentences(t):
            for g, n, rx in CRX:
                for m in rx.finditer(s):
                    hits.append((v, g, n, negated(s, m), s[:300]))
                    break
    H = pd.DataFrame(hits, columns=["volume", "group", "term", "negated", "sentence"])
    H = H.merge(L[["split", "cat", "fib3", "neg_type", "age", "score"]], left_on="volume", right_index=True)
    # per volume x term: non-negated if any non-negated sentence
    VT = H.groupby(["volume", "group", "term"]).agg(any_nonneg=("negated", lambda x: (~x).any()),
                                                    any_neg=("negated", "any")).reset_index()
    VT = VT.merge(L[["split", "cat", "age", "score"]], left_on="volume", right_index=True)

    thr = {sp: float(np.quantile(L.score[(L.split == sp) & (L.fib3 == 2)], 0.2)) for sp in ["train", "dev"]}
    print("thr80", thr)
    nonneg_any = set(VT.volume[VT.any_nonneg])
    rows = []
    for sp in ["train", "dev"]:
        Ls = L[L.split == sp]
        base = Ls[(Ls.cat == "unm") & ~Ls.index.isin(nonneg_any)]
        base_fp = float((base.score >= thr[sp]).mean())
        for g, n, _ in TERMS:
            x = VT[(VT.split == sp) & (VT.term == n)]
            u = x[(x.cat == "unm") & x.any_nonneg]
            r = {"split": sp, "group": g, "term": n,
                 "unm_nonneg": len(u), "unm_negated_only": int(((x.cat == "unm") & ~x.any_nonneg).sum()),
                 "absent_any": int((x.cat == "absent").sum()), "absent_nonneg": int(((x.cat == "absent") & x.any_nonneg).sum()),
                 "mild_輕微": int((x.cat == "mild").sum()), "overt_明顯": int((x.cat == "overt").sum()),
                 "grey_atel": int((x.cat == "grey_atel").sum()), "masked_other": int((x.cat == "masked_other").sum()),
                 "unm_nonneg_age_med": u.age.median(), "unm_nonneg_score_med": u.score.median(),
                 "unm_nonneg_FP@80": float((u.score >= thr[sp]).mean()) if len(u) else np.nan,
                 "unm_nomatch_FP@80": base_fp, "unm_nomatch_n": len(base),
                 "unm_nomatch_age_med": base.age.median(), "unm_nomatch_score_med": base.score.median(), "thr80": thr[sp]}
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(OUT + "/term_table.csv", index=False)

    # label-miss candidates: groups 1/2/4 non-negated in unmentioned negatives
    C = H[(H.cat == "unm") & ~H.negated & H.group.isin([1, 2, 4])]
    C = C.sort_values(["group", "term", "split", "volume"])
    C.to_csv(OUT + "/label_miss_candidates_sentences.csv", index=False)
    CV = C.groupby(["split", "volume"]).agg(terms=("term", lambda x: "|".join(sorted(set(x)))), age=("age", "first"),
                                            score=("score", "first")).reset_index()
    CV["above_thr80"] = CV.apply(lambda r: r.score >= thr[r.split], axis=1)
    CV.to_csv(OUT + "/label_miss_candidates_volumes.csv", index=False)
    sm = []
    for sp in ["train", "dev"]:
        for g in [1, 2, 4, "1|2|4"]:
            gg = [1, 2, 4] if g == "1|2|4" else [g]
            c = C[(C.split == sp) & C.group.isin(gg)]
            vv = c.volume.unique()
            sm.append({"split": sp, "group": g, "n_volumes": len(vv), "n_patients": L.loc[vv].patient_id.nunique(),
                       "FP@80": float((L.loc[vv].score >= thr[sp]).mean()) if len(vv) else np.nan,
                       "age_med": float(L.loc[vv].age.median()) if len(vv) else np.nan})
    pd.DataFrame(sm).to_csv(OUT + "/label_miss_summary.csv", index=False)
    # negated examples sample (for checking negation detector)
    H[(H.cat == "unm") & H.negated & H.group.isin([1, 2, 4])].groupby("term").head(8).to_csv(
        OUT + "/negated_examples_sample.csv", index=False)
    # group-3 sentences in unm negatives (sample) for explanation
    H[(H.cat == "unm") & ~H.negated & (H.group == 3)].groupby("term").head(10).to_csv(OUT + "/group3_unm_examples.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(R.drop(columns=["thr80"]).round(3).to_string())
    print(pd.DataFrame(sm))
    print(f"runtime {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
