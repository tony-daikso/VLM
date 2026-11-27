"""步驟 2：評估。usage: python gv_eval.py train   （train OOF，可重跑）
                    python gv_eval.py dev     （dev 只評一次：寫 work/dev.done 後拒絕重跑）
每個變體：計數、被移出陰性的例數；自身定義的 陽性vs陰性（bootstrap CI、年齡 ±2 配對）、陽性vs灰區、灰區vs陰性、肺浸潤陽性子群；
共同評估集（所有變體同一批例子）：陽性 vs 最乾淨陰性（G_full 的陰性）、陽性 vs 全部 D0 陰性；對 G_full 頭的配對 Δ（bootstrap CI）。
病人層級 bootstrap 1,000 次（同一組權重，配對）。"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gv_common import *

install_guard()
SPL = sys.argv[1]
assert SPL in ("train", "dev")
if SPL == "dev":
    assert not os.path.exists(W + "/dev.done"), "dev already scored once"
M, R, A = load_frame()
Pd = pd.read_pickle(W + "/preds.pkl").reindex(M.index)
rows_sel = (M.split == SPL).values
age = M.age.values; op = M.op.values; y = M.y.values
BW = boot_weights(M.patient.values[rows_sel], 1000, seed=0 if SPL == "train" else 1)
VS = [v for v in list(VARIANTS) + ["G_full_recon"] if f"{v}__y3" in Pd.columns]


def sc(v):
    P = Pd[[f"{v}__p_neg", f"{v}__p_grey", f"{v}__p_pos"]].values
    lp = np.log(np.clip(P, 1e-12, 1))
    return {"pn": lp[:, 2] - lp[:, 0], "pg": lp[:, 2] - lp[:, 1], "gn": lp[:, 1] - lp[:, 0]}


S = {v: sc(v) for v in VS}
SB = Pd["bin_B8"].values
Y3 = {v: Pd[f"{v}__y3"].values for v in VS}


def auc_ci(pos, neg, s, s_ref=None, matched=False):
    """pos/neg: bool arrays (full length). AUROC on rows_sel; CI by bootstrap; optional paired Δ vs s_ref."""
    m = (pos | neg) & rows_sel & ~np.isnan(s)
    yy = pos[m].astype(float); ss = s[m]
    mm = m[rows_sel]
    a0 = wauc(yy, ss)
    bs = np.array([wauc(yy, ss, w[mm]) for w in BW])
    r = {"n_pos": int(pos[m].sum()), "n_neg": int(neg[m].sum()), "auc": a0,
         "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5)}
    if matched:
        r["auc_age_matched"] = matched_wauc(yy, ss, age[m])
    if s_ref is not None:
        sr = s_ref[m]
        d0 = a0 - wauc(yy, sr)
        bd = bs - np.array([wauc(yy, sr, w[mm]) for w in BW])
        r.update(d_vs_ref=d0, d_lo=np.nanpercentile(bd, 2.5), d_hi=np.nanpercentile(bd, 97.5))
    return r


# ------------------------------------------------ counts
D0neg = y == 0
cnt = []
for v in VS:
    y3 = Y3[v]
    r = {"變體": VAR_ZH.get(v, v), "灰區理由": VARIANTS.get(v, "標準檔")}
    for sp in ("train", "dev"):
        s_ = (M.split == sp).values
        r[f"{sp}_陽性"] = int((s_ & (y3 == 2)).sum()); r[f"{sp}_灰區"] = int((s_ & (y3 == 1)).sum()); r[f"{sp}_陰性"] = int((s_ & (y3 == 0)).sum())
        r[f"{sp}_移出陰性數"] = int((s_ & D0neg & (y3 != 0)).sum())
        r[f"{sp}_移出陰性%"] = round(100 * (s_ & D0neg & (y3 != 0)).sum() / (s_ & D0neg).sum(), 2)
        r[f"{sp}_肺浸潤陽性中移出陰性數"] = int((s_ & D0neg & (op == 1) & (y3 != 0)).sum())
        r[f"{sp}_陽性率%（陽性/(陽性+陰性)）"] = round(100 * r[f"{sp}_陽性"] / (r[f"{sp}_陽性"] + r[f"{sp}_陰性"]), 2)
    cnt.append(r)
pd.DataFrame(cnt).to_csv(T + "/counts.csv", index=False)
print(pd.DataFrame(cnt).to_string(), flush=True)

# ------------------------------------------------ metrics
out = []
pos = y == 1
cleanneg = Y3["G_full"] == 0          # 最乾淨陰性（標準 G_full 的陰性）
OPR = op == 1
ref_full = S["G_full"]["pn"]
for v in VS + ["bin_B8"]:
    if v == "bin_B8":
        s = {"pn": SB, "pg": SB, "gn": SB}; y3 = Y3["G_full"]; nm = "二元 B8（現行 D0 標籤，參照）"
    else:
        s = S[v]; y3 = Y3[v]; nm = VAR_ZH.get(v, v)
    neg = y3 == 0; gry = y3 == 1
    ev = [("自身：陽性 vs 陰性", pos, neg, s["pn"], True),
          ("自身：陽性 vs 灰區", pos, gry, s["pg"], False),
          ("自身：灰區 vs 陰性", gry, neg, s["gn"], False),
          ("自身｜肺浸潤陽性：陽性 vs 陰性", pos & OPR, neg & OPR, s["pn"], True),
          ("自身｜肺浸潤陽性：陽性 vs 灰區", pos & OPR, gry & OPR, s["pg"], False)]
    if v == "bin_B8":
        ev = [e for e in ev if "灰區 vs 陰性" not in e[0]]
    for name, p_, n_, ss, mt in ev:
        r = auc_ci(p_, n_, ss, matched=mt); r.update(模型=nm, 指標=name); out.append(r)
    for name, p_, n_ in [("共同：陽性 vs 乾淨陰性（G_full 陰性）", pos, cleanneg), ("共同：陽性 vs 全部 D0 陰性", pos, D0neg),
                         ("共同｜肺浸潤陽性：陽性 vs 乾淨陰性", pos & OPR, cleanneg & OPR), ("共同｜肺浸潤陽性：陽性 vs 全部 D0 陰性", pos & OPR, D0neg & OPR)]:
        r = auc_ci(p_, n_, s["pn"], s_ref=ref_full, matched=True); r.update(模型=nm, 指標=name); out.append(r)
    print(v, "done", flush=True)
O_ = pd.DataFrame(out)
cols = ["模型", "指標", "n_pos", "n_neg", "auc", "lo", "hi", "auc_age_matched", "d_vs_ref", "d_lo", "d_hi"]
O_ = O_[cols].rename(columns={"d_vs_ref": "Δ對G_full頭", "d_lo": "Δ_lo", "d_hi": "Δ_hi", "auc_age_matched": "年齡配對AUROC"})
O_.round(4).to_csv(T + f"/metrics_{SPL}.csv", index=False)
print(O_.round(4).to_string(), flush=True)
if SPL == "dev":
    open(W + "/dev.done", "w").write("dev scored once\n")
