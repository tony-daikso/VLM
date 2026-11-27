"""Q3 broad pool (negatives with any septal / crazy-paving / Kerley / intralobular / interstitial-thickening wording, incl.
history and fissure uses) -> 30-report sample for manual adjudication; extra grey-zone splits.  Text + labels only, no scores."""
import re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/septal_5mm/B_labels/src")
from sb_build import OUT
import sb_analyze as A  # re-runs analysis (cheap), reuse M + helpers

M, T = A.M, A.T
pd.set_option("display.max_colwidth", 500); pd.set_option("display.width", 500)
TXT = pd.read_pickle(OUT + "/work/master.pkl").reindex(M.index)
TXT = TXT.findings + " " + TXT.impression
BROAD = (r"septa|septum|craz\w* pav|crayz|kerley|intralobul|interstiti\w* (thicken|prominen|increase|densit|sign|pattern|marking|tissue|element)|"
         r"thicken\w* (of|in) (the )?interstiti|interlobul")
N = M.y == 0


def any_hit(t):
    out = []
    for s in A.sents(t):
        m = re.search(BROAD, s, re.I)
        if m and not re.search(A.CARD, s, re.I):
            out.append(s)
    return " || ".join(out)


M["broad"] = TXT.map(any_hit)
pool = M[N & (M.broad != "")].drop_duplicates("text_id")
print("broad pool negatives (unique reports):", len(pool), "volumes:", int((N & (M.broad != "")).sum()))
cat = np.select([pool.broad.str.contains(r"interlobular fissure|interlobar fissure|fissure", case=False) & ~pool.broad.str.contains(r"septa|craz|kerley|intralob", case=False),
                 pool.broad.str.contains(r"\b(no|not|without)\b[^.]{0,60}(septa|craz|interstiti|kerley)", case=False)],
                ["只是 fissure 用語", "明確否定句"], "其他")
pool = pool.assign(cat=cat)
print(pool.cat.value_counts())
pool[["split", "status", "cat", "broad", "why"]].to_csv(T + "q3_broad_pool.csv")
s30 = pool[pool.cat == "其他"]
s30 = s30.sample(min(30, len(s30)), random_state=0)
s30[["split", "status", "broad", "why"]].to_csv(T + "q3_missed_sample30.csv")
for i, r in s30.iterrows():
    print("\n#", i, r.status, "|", r.broad[:600], "| WHY:", r.why)

# history-only positives
print("\n==== positives, septal wording only in previous/regressed sentences")
H = M[M.pos_hist_only]
for i, r in H.iterrows():
    print("#", i, "|", r.quotes[:300])
# v6-/official+
print("\n==== v6 negative / official positive")
c = M[(M.y == 0) & (M.y_official == 1)].drop_duplicates("text_id")
for i, r in c.iterrows():
    print("#", i, r.status, "|", A.hits(TXT[i], r"sept|craz|kerley|interstiti|reticul|ground|crazy|thicken", "loose")[:400])
# extra grey-zone splits
G = {"diffuse": M["gz_瀰漫／融合／廣泛 GGO 或不透明"] != "", "edema": M["gz_肺水腫／鬱血／心衰竭"] != "",
     "covid": M["gz_COVID／病毒性／非典型肺炎"] != ""}
rows = []
for lab, m in [("瀰漫不透明＋水腫（不含 COVID）", G["diffuse"] | G["edema"]), ("COVID 且瀰漫不透明", G["covid"] & G["diffuse"]),
               ("COVID 但無瀰漫不透明字眼", G["covid"] & ~G["diffuse"]), ("COVID 且 v6 肺浸潤陽性", G["covid"] & (M.y_lung_opacity == 1)),
               ("COVID 且 v6 肺浸潤非陽性", G["covid"] & (M.y_lung_opacity != 1))]:
    rows.append({"子集（陰性中）": lab, "train": int((N & m & (M.split == "train")).sum()), "dev": int((N & m & (M.split == "dev")).sum()),
                 "合計": int((N & m).sum()), "陽性中同類": int(((M.y == 1) & m).sum())})
d = pd.DataFrame(rows); d.to_csv(T + "q6_greyzone_extra.csv", index=False); print(d.to_string(index=False))
# D1b sizes
nm = N & ~(G["diffuse"] | G["edema"])
print("D1b (mask diffuse+edema only): train pos %d neg %d | dev pos %d neg %d" % (
    ((M.y == 1) & (M.split == "train")).sum(), (nm & (M.split == "train")).sum(), ((M.y == 1) & (M.split == "dev")).sum(), (nm & (M.split == "dev")).sum()))
