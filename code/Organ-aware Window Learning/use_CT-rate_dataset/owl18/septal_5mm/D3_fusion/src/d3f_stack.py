"""D3_fusion 步驟 2：在 B8 三分類 head 之上堆疊各特徵集三分類 head，OOF 評估、只用 train OOF 選設定，dev 最後只評一次（被選設定＋B8）。
B8 三分類 head：若 D3_main 已有 B8 三分類 OOF/dev 分數則直接用（--b8 路徑），否則自建：8 個 5 mm base logit → multinomial LR（cross-fit 同 fold）。
每個 head 給堆疊的輸入：log(P灰/P陰)、log(P陽/P陰)。
設定：
  B8            參考
  a_ALL         B8 + 全部合格特徵集（s17,dens,lobe5,d117q,disp,quant_all,mil,owl,radar,d117e,d117x）
  b_quant       B8 + quant_all（肺密度＋肺葉＋D117q＋離散度 合併）
  c_owl         B8 + OWL 5 mm 逐肺葉 embedding
  d_s17         B8 + 其他 17 類 5 mm 分數
  e1_int_*      交互作用：輸入 + q + q×輸入，q＝5 mm 預測的肺浸潤 logit（可部署）
  e2_gate_*     分開的 head：肺浸潤標籤陽性列單獨訓練一個堆疊器（報告標籤當閘門，非可部署，只作條件分析）
  e3_pgate_*    分開的 head：以預測肺浸潤 q≥門檻（門檻使 train 陽性比例＝標籤比例）分流（可部署）
主指標：陽性 vs 陰性 AUROC（灰區排除），分數＝log(P陽/P陰)。"""
import os, sys, json, pickle, time, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d3f_common import *
install_guard()
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--b8", default="", help="D3_main B8 三分類分數檔（volume 索引，含 p_neg/p_grey/p_pos 或同義欄）")
ap.add_argument("--b8dev", default="", help="D3_main B8 三分類 dev 分數檔（若 --b8 只含 train）")
ap.add_argument("--b8prefix", default="", help="欄位前綴，如 A_")
ap.add_argument("--dev", action="store_true", help="最後一次：評 dev（只評被選設定與 B8）")
args = ap.parse_args()
t0 = time.time()
M = pd.read_pickle(W + "/master3.pkl")
vols = M.index.values
y3 = M.y3.values; fold = M.fold.values; op = M.op.values; age = M.age.values
tr = (M.split == "train").values; dev = ~tr
lab = ~np.isnan(y3)
OPR = op == 1
SETS = ["s17", "dens", "lobe5", "d117q", "disp", "quant_all", "mil", "owl", "radar", "d117e", "d117x"]
H = {s: pd.read_pickle(W + f"/h_{s}.pkl").reindex(vols).values for s in SETS}


def Z(P):
    return np.column_stack([lr3(P, GREY, NEG), lr3(P, POS, NEG)])


def crossfit(X, rowmask, name=None, C=1.0):
    X = np.asarray(X, float)
    X = np.where(np.isnan(X), np.nanmean(X[tr], 0), X)
    P = np.full((len(vols), 3), np.nan)
    fac = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    for k in range(5):
        a = tr & lab & rowmask & (fold != k); b = tr & (fold == k)
        m = fac().fit(X[a], y3[a].astype(int)); P[b] = m.predict_proba(X[b])
    a = tr & lab & rowmask
    m = fac().fit(X[a], y3[a].astype(int)); P[dev] = m.predict_proba(X[dev])
    if name:
        pickle.dump({"model": m, "name": name, "classes": ["陰性", "灰區", "陽性"], "n_train": int(a.sum())},
                    open(MOD + f"/stack_{name}.pkl", "wb"))
    return P


# ---------------- B8 三分類 head
if args.b8:
    rd = lambda f: pd.read_csv(f, index_col=0) if f.endswith(".csv") else pd.read_pickle(f)
    E = rd(args.b8)
    if args.b8dev:
        E = pd.concat([E, rd(args.b8dev)])
    E = E.reindex(vols)
    cols = [args.b8prefix + c for c in ("p_neg", "p_grey", "p_pos") if args.b8prefix + c in E.columns]
    assert len(cols) == 3, E.columns.tolist()
    PB8 = E[cols].values
    assert not np.isnan(PB8).any(), "external B8 missing rows"
    b8src = args.b8
else:
    PB8 = crossfit(M[OWL8].values, np.ones(len(vols), bool), name="B8")
    b8src = "self (8 base logits -> multinomial LR, D3_fusion)"
ZB8 = Z(PB8)
# 預測肺浸潤 logit（純 5 mm opt6 final 欄，可部署）
import sc_common as SC
so = pd.read_csv(SC.S5_DIR + "/scores_train_oof_prob.csv", index_col="volume")
sd = pd.read_csv(SC.S5_DIR + "/scores_dev_prob.csv", index_col="volume")
q = logit(pd.concat([so, sd])["lung_opacity"].reindex(vols).values)
thr = np.quantile(q[tr], 1 - np.nanmean(OPR[tr]))       # 預測陽性比例＝train 標籤陽性比例（不看間隔標籤）
QG = q >= thr

ZALL = np.column_stack([ZB8] + [Z(H[s]) for s in SETS])
CFG = {"B8": None,
       "a_ALL": ZALL,
       "b_quant": np.column_stack([ZB8, Z(H["quant_all"])]),
       "c_owl": np.column_stack([ZB8, Z(H["owl"])]),
       "d_s17": np.column_stack([ZB8, Z(H["s17"])])}
P = {"B8": PB8}
for c, X in CFG.items():
    if X is not None:
        P[c] = crossfit(X, np.ones(len(vols), bool), name=c)
    print(c, round(time.time() - t0), flush=True)
for base in ("B8", "a_ALL", "b_quant"):
    X0 = ZB8 if base == "B8" else CFG[base]
    qs = (q - np.mean(q[tr])) / np.std(q[tr])
    P[f"e1_int_{base}"] = crossfit(np.column_stack([X0, qs, X0 * qs[:, None]]), np.ones(len(vols), bool), name=f"e1_int_{base}")
    for tag, G in (("e2_gate", OPR), ("e3_pgate", QG)):
        Pin = crossfit(X0, G, name=f"{tag}_{base}_in")
        Pout = P[base] if base != "B8" else PB8
        if tag == "e3_pgate":
            Pout = crossfit(X0, ~G, name=f"{tag}_{base}_out")
        P[f"{tag}_{base}"] = np.where(G[:, None], Pin, Pout)
    print("e", base, round(time.time() - t0), flush=True)

# ---------------- 評估（train OOF）
BW = boot_weights(M.patient.values[tr], 1000, seed=0)
BWd = boot_weights(M.patient.values[dev], 1000, seed=1)


def delta(sn, so_, mask, pairset, rowsel, BWx):
    m = (mask & np.isin(y3, pairset))[rowsel]
    yy = (y3[rowsel][m] == POS).astype(float); a = sn[rowsel][m]; b = so_[rowsel][m]
    d0 = wauc(yy, a) - wauc(yy, b)
    ds = np.array([wauc(yy, a, w[m]) - wauc(yy, b, w[m]) for w in BWx])
    return d0, np.nanpercentile(ds, 2.5), np.nanpercentile(ds, 97.5)


def evaluate(name, rowsel, BWx, pref):
    s = lr3(P[name], POS, NEG); sb = lr3(PB8, POS, NEG)
    sg = lr3(P[name], POS, GREY); sgb = lr3(PB8, POS, GREY)
    m_pn = rowsel & np.isin(y3, [NEG, POS])
    r = {"config": name, "split": pref,
         "pn": auc_pn(y3, s, rowsel), "pn_op": auc_pn(y3, s, rowsel & OPR), "pn_nonop": auc_pn(y3, s, rowsel & (op == 0)),
         "pn_agem": matched_wauc((y3[m_pn] == POS).astype(float), s[m_pn], age[m_pn]),
         "pg": auc_pg(y3, sg, rowsel), "pg_pnscore": auc_pg(y3, s, rowsel), "pg_op": auc_pg(y3, sg, rowsel & OPR),
         "grey_vs_neg": auc_pn(np.where(y3 == GREY, POS, np.where(y3 == POS, np.nan, y3)), lr3(P[name], GREY, NEG), rowsel)}
    if name != "B8":
        for key, a_, b_, mask, ps in (("pn", s, sb, lab, [NEG, POS]), ("pn_op", s, sb, lab & OPR, [NEG, POS]), ("pg", sg, sgb, lab, [GREY, POS])):
            d = delta(a_, b_, mask, ps, rowsel, BWx)
            r.update({f"d_{key}": d[0], f"d_{key}_lo": d[1], f"d_{key}_hi": d[2]})
        m2 = m_pn
        r["d_pn_agem"] = r["pn_agem"] - matched_wauc((y3[m2] == POS).astype(float), sb[m2], age[m2])
    return r


rows = [evaluate(n, tr, BW, "train_oof") for n in P]
R = pd.DataFrame(rows)
R.round(4).to_csv(T + "/stack_oof.csv", index=False)
print(R[["config", "pn", "d_pn", "d_pn_lo", "d_pn_hi", "pn_op", "d_pn_op", "pg", "pn_agem"]].round(4).to_string(), flush=True)
counts = {"train": pd.Series(y3[tr]).value_counts(dropna=False).to_dict(), "dev": pd.Series(y3[dev]).value_counts(dropna=False).to_dict(),
          "train_op": pd.Series(y3[tr & OPR]).value_counts(dropna=False).to_dict()}
# 選設定：train OOF 陽性 vs 陰性 AUROC 最高（只限可部署設定；e2_gate 用報告標籤當閘門，不參選）
elig = R[(R.config != "B8") & ~R.config.str.startswith("e2_gate")]
chosen = elig.sort_values("pn", ascending=False).iloc[0].config
json.dump({"b8_source": b8src, "chosen": chosen, "opacity_thr_logit": float(thr), "counts": {k: {str(a): int(b) for a, b in v.items()} for k, v in counts.items()}},
          open(T + "/selection.json", "w"), indent=1, ensure_ascii=False)
pickle.dump({"P": P, "vols": vols}, open(W + "/pred_stack.pkl", "wb"))
print("chosen", chosen, counts, flush=True)
if args.dev:
    Rd = pd.DataFrame([evaluate("B8", dev, BWd, "dev"), evaluate(chosen, dev, BWd, "dev")])
    Rd.round(4).to_csv(T + "/dev_once.csv", index=False)
    print(Rd.round(4).T.to_string(), flush=True)
print("DONE", round(time.time() - t0), flush=True)
