"""Prep report texts for H3 LLM re-read of fibrosis 'unmentioned' negatives.
Reads ONLY CT-RATE train_reports.csv (labels' dev split is a subset of CT-RATE train).
Output: work/texts_targets.jsonl (fib3==0 & neg_type=='unmentioned', train+dev),
        work/texts_validate.jsonl (30 known reports), work/targets_meta.csv.
No label file is modified."""
import json, numpy as np, pandas as pd
OUT = "/media/daikso/Tony/CT-rate/owl18/fibrosis_unmentioned_clues/h3_llm/work"
lab = pd.read_csv("/media/daikso/Tony/CT-rate/owl18/fibrosis_3class/labels_fib3_v1.csv")
rep = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv",
                  usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
rep["volume"] = rep.VolumeName.str.replace(".nii.gz", "", regex=False)
rep = rep.drop_duplicates("volume").set_index("volume")
lab = lab[lab.split.isin(["train", "dev"])].copy()
assert lab.volume.str.startswith("train_").all()
lab = lab[lab.volume.isin(rep.index)]

def rec(r, group):
    x = rep.loc[r.volume]
    return dict(volume=r.volume, split=r.split, group=group,
                findings=str(x.Findings_EN) if pd.notna(x.Findings_EN) else "",
                impression=str(x.Impressions_EN) if pd.notna(x.Impressions_EN) else "")

tg = lab[(lab.fib3 == 0) & (lab.neg_type == "unmentioned")].copy()
# fixed-seed stratified sample of 2000 train (fold x age-decade) as fallback
rng = np.random.RandomState(0)
tr = tg[tg.split == "train"].copy()
tr["ageb"] = (tr.age // 10).fillna(-1)
frac = 2000 / len(tr)
samp = tr.groupby(["fold", "ageb"], group_keys=False).apply(lambda g: g.sample(n=int(round(len(g) * frac)), random_state=0))
tg["sample2000"] = tg.volume.isin(samp.volume) | (tg.split == "dev")
print("targets", tg.groupby("split").size().to_dict(), "sample2000 train", int(tg[tg.split=="train"].sample2000.sum()))
# order: dev first, then sampled train, then rest of train (random order)
tg["ord"] = np.where(tg.split == "dev", 0, np.where(tg.sample2000, 1, 2))
tg["r"] = rng.rand(len(tg))
tg = tg.sort_values(["ord", "r"])
tg[["volume", "split", "fold", "age", "sample2000"]].to_csv(f"{OUT}/targets_meta.csv", index=False)
with open(f"{OUT}/texts_targets.jsonl", "w") as f:
    for r in tg.itertuples():
        f.write(json.dumps(rec(r, "target")) + "\n")
# validation set (train split only)
L = lab[lab.split == "train"]
v = [L[L.fib3 == 2].sample(10, random_state=1).assign(g="pos_overt"),
     L[(L.fib3 == 0) & L.neg_type.astype(str).str.startswith("absent")].sample(10, random_state=1).assign(g="neg_absent"),
     L[L.fib3 == 1].sample(5, random_state=1).assign(g="pos_mild"),
     L[(L.fib3 == 0) & (L.neg_type == "unmentioned")].sample(5, random_state=1).assign(g="neg_unmentioned")]
with open(f"{OUT}/texts_validate.jsonl", "w") as f:
    for d in v:
        for r in d.itertuples():
            f.write(json.dumps(rec(r, r.g)) + "\n")
print("validate", sum(len(d) for d in v))
