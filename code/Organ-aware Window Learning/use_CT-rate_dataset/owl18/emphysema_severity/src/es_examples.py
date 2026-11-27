"""Example sentences per severity group (for the user / doctor to confirm the rules), all distinct ambiguous patterns,
and the validation sample (30 random per group, seed 7, + all ambiguous).  Text only.
usage: python es_examples.py <emphysema_severity_labels.csv> <out_dir>"""
import sys, os, re
import pandas as pd

L = pd.read_csv(sys.argv[1], index_col=0)
OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
P = L[L.emph_binary == 1].copy()
P["w"] = P.severity_words.fillna("") + P.report_severity_words.fillna("").map(lambda s: f" /報告句:{s}" if s else "")
P["main_word"] = P.w.str.extract(r"([a-z ]+)\[(?:mild|sev)_[ie]\]")[0].fillna("")
P["qn"] = P.quote.str.lower().str.replace(r"\s+", " ", regex=True)

ex = []
for g in ["嚴重", "輕微", "未寫程度"]:
    x = P[P.severity == g].drop_duplicates("qn")
    picks = []
    if g != "未寫程度":
        # one or two per distinct word first (vocabulary coverage), then fill randomly
        for w, gg in x.groupby("main_word"):
            picks += list(gg.sample(min(2 if len(gg) > 50 else 1, len(gg)), random_state=0).index)
    rest = x.drop(picks).sample(frac=1, random_state=0).index
    for v in list(picks) + list(rest):
        if len(set(picks)) >= 15 and v not in picks:
            break
        if v not in picks:
            picks.append(v)
    picks = picks[:max(15, len(set(picks)))][:20]
    for v in picks:
        r = P.loc[v]
        ex.append({"組": g, "volume": v, "split": r.split, "type_tag": r.type_tag, "判定字": r.w, "ambiguous": r.ambiguous,
                   "quote": r.quote, "報告肺氣腫句（如有補判）": r.report_emph_sentences if r.sev_source == "report_sentence" else ""})
pd.DataFrame(ex).to_csv(OUT + "/examples_per_group.csv", index=False)

# distinct ambiguous patterns
A = P[P.ambiguous].copy()
A["reason"] = A.ambiguous_reason.str.split(r" \| ")
A = A.explode("reason")
pat = A.groupby("reason").agg(n=("quote", "size"), 預設歸組=("severity", lambda s: ", ".join(f"{k}:{v}" for k, v in s.value_counts().items())),
                              例句1=("quote", lambda s: s.iloc[0]), 例句2=("quote", lambda s: s.iloc[1] if len(s) > 1 else ""),
                              例句3=("quote", lambda s: s.iloc[2] if len(s) > 2 else "")).reset_index().sort_values("n", ascending=False)
pat.to_csv(OUT + "/ambiguous_patterns.csv", index=False)
P[P.ambiguous][["split", "severity", "severity_intensity_only", "w", "type_tag", "ambiguous_reason", "quote",
                "report_emph_sentences"]].to_csv(OUT + "/ambiguous_all.csv")

# validation sample
V = pd.concat([P[P.severity == g].sample(30, random_state=7).assign(抽樣=g) for g in ["嚴重", "輕微", "未寫程度"]])
V[["抽樣", "split", "severity", "w", "type_tag", "ambiguous", "quote"]].to_csv(OUT + "/validation_sample_random30.csv")
print(pd.DataFrame(ex).groupby("組").size()); print(pat[["reason", "n", "預設歸組"]].to_string())
