"""步驟 3：灰區理由 audit（只用 train）。
(a) 影像面：每個灰區理由的例子，在二元 B8（D0）train OOF 分數上落在哪裡——
    陽性 vs 該理由灰區 AUROC、該理由灰區 vs 乾淨陰性 AUROC、分數中位數在乾淨陰性中的百分位；「只有此理由」子集另列。
(b) 文字面：每個理由隨機 20 例（train，seed 0），列出觸發句＋報告 findings/impression 中與肺相關的節錄，供人工判讀。"""
import os, sys, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gv_common import *

install_guard()
M, R, A = load_frame()
Pd = pd.read_pickle(W + "/preds.pkl").reindex(M.index)
tr = (M.split == "train").values
s = Pd["bin_B8"].values
y = M.y.values
pos = tr & (y == 1)
clean = tr & (Pd["G_full__y3"].values == 0)
OPR = M.op.values == 1
cn = np.sort(s[clean])
rows = []
for k, (col, zh) in REASONS.items():
    g = tr & R[k].values
    only = g & (R.drop(columns=[k]).sum(axis=1).values == 0)
    for tag, gg in (("含此理由", g), ("只有此理由", only)):
        if gg.sum() < 5:
            rows.append({"理由": zh, "子集": tag, "n": int(gg.sum())}); continue
        rows.append({"理由": zh, "子集": tag, "n": int(gg.sum()), "其中肺浸潤陽性%": round(100 * OPR[gg].mean(), 1),
                     "陽性 vs 此灰區 AUROC": wauc(np.r_[np.ones(pos.sum()), np.zeros(gg.sum())], np.r_[s[pos], s[gg]]),
                     "此灰區 vs 乾淨陰性 AUROC": wauc(np.r_[np.ones(gg.sum()), np.zeros(clean.sum())], np.r_[s[gg], s[clean]]),
                     "分數中位數在乾淨陰性中的百分位": round(100 * np.searchsorted(cn, np.median(s[gg])) / len(cn), 1),
                     "分數中位數在陽性中的百分位": round(100 * np.searchsorted(np.sort(s[pos]), np.median(s[gg])) / pos.sum(), 1)})
rows.append({"理由": "（對照）陽性", "子集": "", "n": int(pos.sum()), "其中肺浸潤陽性%": round(100 * OPR[pos].mean(), 1),
             "此灰區 vs 乾淨陰性 AUROC": wauc(np.r_[np.ones(pos.sum()), np.zeros(clean.sum())], np.r_[s[pos], s[clean]]),
             "分數中位數在乾淨陰性中的百分位": round(100 * np.searchsorted(cn, np.median(s[pos])) / len(cn), 1)})
rows.append({"理由": "（對照）乾淨陰性中肺浸潤陽性", "子集": "", "n": int((clean & OPR).sum()),
             "此灰區 vs 乾淨陰性 AUROC": wauc(np.r_[np.ones((clean & OPR).sum()), np.zeros((clean & ~OPR).sum())], np.r_[s[clean & OPR], s[clean & ~OPR]]),
             "分數中位數在乾淨陰性中的百分位": round(100 * np.searchsorted(cn, np.median(s[clean & OPR])) / len(cn), 1)})
T_ = pd.DataFrame(rows)
T_.round(4).to_csv(T + "/audit_reason_scores_train.csv", index=False)
print(T_.round(3).to_string(), flush=True)

# (b) 文字樣本
B = pd.read_pickle(BMASTER)[["split", "findings", "impression"]].reindex(M.index)
LUNG = r"lung|pulmon|parenchym|ground|glass|opacit|consolid|septa|interlob|interstit|reticul|edema|effusion|covid|pneumon|infiltrat|honeycomb|fibro|kerley|crazy"


def lung_excerpt(t, n=600):
    ss = [x.strip() for x in re.split(r"(?<=[.;])\s+", str(t)) if re.search(LUNG, x, re.I)]
    return " ".join(ss)[:n]


samp = []
for k, (col, zh) in REASONS.items():
    idx = M.index[tr & R[k].values]
    pick = pd.Series(idx).sample(min(20, len(idx)), random_state=0).values
    for v in pick:
        trig = A.loc[v, col] if col else A.loc[v, "quotes"]
        samp.append({"理由": zh, "volume": v, "其他理由": "".join(c for c in "DECIFLKU" if c != k and R.loc[v, c]),
                     "肺浸潤": M.loc[v, "op"], "B8分數百分位（乾淨陰性中）": round(100 * np.searchsorted(cn, Pd.loc[v, "bin_B8"]) / len(cn), 1),
                     "觸發句": str(trig)[:400], "肺部節錄": lung_excerpt(str(B.loc[v, "findings"]) + " " + str(B.loc[v, "impression"]))})
assert (B.loc[[r_["volume"] for r_ in samp], "split"] == "train").all()
pd.DataFrame(samp).to_csv(T + "/audit_samples_train.csv", index=False)
print("samples", len(samp))
