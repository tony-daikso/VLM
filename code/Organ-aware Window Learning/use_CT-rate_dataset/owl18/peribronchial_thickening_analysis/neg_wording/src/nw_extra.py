"""neg_wording extra: family effect within a single kernel (YA) and within SOMATOM go.All; roll-up examples. Reads nw_main outputs only."""
import numpy as np, pandas as pd
FA = "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis"; OUT = FA + "/neg_wording"; T = OUT + "/tables/"
pd.set_option("display.width", 250)
C = pd.read_pickle(OUT + "/work/nw_case.pkl"); tr = C[C.split == "train"]
thr = 0.109621
rows = []
for name, sub in (("YA(iCT 256)", tr[tr.kcat == "YA"]), ("Br40f", tr[tr.kcat == "Br40f"]), ("Bl56f", tr[tr.kcat == "Bl56f"])):
    for fam, d in sub.groupby("family"):
        un = d[d.status == "unmentioned"]; la = d[d.lung_abn]
        rows.append(dict(kernel=name, family=fam, n=len(d), 陽性率=(d.status == "present").mean(), 肺異常者陽性率=(la.status == "present").mean(),
                         present_s=d[d.status == "present"].s.mean(), unmentioned_s=un.s.mean(), unmentioned_誤判率=(un.s >= thr).mean()))
R = pd.DataFrame(rows); R.to_csv(T + "q3_family_within_kernel.csv", index=False); print(R.round(3).to_string())
SR = pd.read_csv(OUT + "/work/airway_sentences_classified.csv")
SR = SR[(SR.split == "train") & (SR.status == "unmentioned")].merge(C[["s"]], left_on="volume", right_index=True)
roll = lambda c: "僅中央氣道模板" if c == "正常_中央氣道模板句" else ("隱含正常(周邊)" if c.startswith("正常") else c.split("_")[0])
SR["roll"] = SR.cls.map(roll)
ex = []
for r in ["可能增厚", "模糊", "隱含正常(周邊)", "無關", "僅中央氣道模板"]:
    d = SR[SR.roll == r]
    ex.append(d.sample(min(10, len(d)), random_state=1).assign(n_sent=len(d), n_case=d.volume.nunique()))
ex = pd.concat(ex)[["roll", "cls", "volume", "s", "sentence", "n_sent", "n_case"]]
ex.to_csv(T + "q2_airway_examples_rollup.csv", index=False)
for r, d in ex.groupby("roll", sort=False):
    print("###", r, "sent", d.n_sent.iloc[0], "case", d.n_case.iloc[0])
    for _, x in d.iterrows():
        print(f"  [{x.volume} s={x.s:.2f}] ({x.cls}) {x.sentence[:200]}")
print(SR.groupby("cls").agg(n_sent=("sentence", "size"), n_case=("volume", "nunique")))
