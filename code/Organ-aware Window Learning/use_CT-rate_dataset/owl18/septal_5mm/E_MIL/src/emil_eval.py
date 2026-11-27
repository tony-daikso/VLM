#!/usr/bin/env python3
"""E_MIL 步驟 3（CPU）：MIL 單獨、MIL 堆疊在 D3_main arm C 之上、MIL 堆疊在 D3_fusion e1_int_a_ALL 之上；病人層 bootstrap 配對 Δ。

stages
  sel : 只用 train OOF。各 head 變體的 OOF 指標（MIL 單獨，限有 fib5 patch 的列）；選 M1 最高者（0.002 內取較簡單：att<ord<pos<lobe<opac，imnet 先於 fib）。
        對選定的 head 做堆疊（fold 巢狀：fold k 的 stacker 用其他 fold 的 OOF 擬合），輸出 OOF 主表、G_noCOVID、子群、肺浸潤層、陽 vs 灰、attention 位置。
  dev  : 只一次（scores/dev_eval.done）。stacker 用全部 train OOF 擬合後鎖定 → dev。
堆疊器：multinomial LR（StandardScaler、class_weight=balanced、C=1，與 D3_main 一致），輸入 = base 的 log(P灰/P陰)、log(P陽/P陰) ＋ MIL 的同兩項 ＋ 缺 patch 旗標
（缺 patch 的 344 例 MIL 兩項用 train 平均補）。"""
import os, sys, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emil_common import *  # noqa
install_guard()
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, SEP + "/C_features/src")
import sc_common as sc  # noqa: E402
sys.path.insert(0, SEP + "/D3_greyvariants/src")
import gv_common as gv  # noqa: E402

stage = sys.argv[1]
NB = int(os.environ.get("EMIL_NB", 1000))
ORDER = ["imnet_att", "imnet_ord", "imnet_pos", "imnet_lobe", "imnet_opac", "fib_att", "fib_ord", "fib_pos", "fib_lobe", "fib_opac"]
VZH = {"att": "單一 attention（3 類 softmax）", "ord": "單一 attention（累積兩頭）", "pos": "attention＋位置編碼（肺葉／胸膜距離／基底）",
       "lobe": "肺葉池化 attention", "opac": "雙分支 肺浸潤感知 attention"}
EZH = {"imnet": "ImageNet ResNet18 凍結", "fib": "fib5 纖維化 MIL encoder 凍結"}

# ---------------- 共用資料
L = pd.read_csv(LABELS, index_col="volume")
vols = L.index.values
y3 = L.y3_int.values.astype(float); y3[y3 < 0] = np.nan
op = L.lung_opacity_v6.values.astype(float)
age = L.age.values.astype(float); pid = L.patient_id.values; fold = L.fold.values; split = L.split.values
TR, DV = split == "train", split == "dev"
Mg, Rg, Ag = gv.load_frame()
yG = pd.Series(gv.variant_labels(Mg, Rg, "G_noCOVID"), index=Mg.index).reindex(vols).values
A = pd.read_pickle(SEP + "/B_labels/work/master_annot.pkl").reindex(vols)
assert (A.split.values == split).all()

D3o = pd.read_csv(SEP + "/D3_main/scores/oof_scores.csv", index_col="volume")
D3d = pd.read_csv(SEP + "/D3_main/scores/dev_scores.csv", index_col="volume")
D3 = pd.concat([D3o, D3d]).reindex(vols)
PC = D3[["C_p_neg", "C_p_grey", "C_p_pos"]].values
assert np.isfinite(PC[TR | DV]).all()
PS = pickle.load(open(SEP + "/D3_fusion/work/pred_stack.pkl", "rb"))
PF = PS["P"]["e1_int_a_ALL"][pd.Index(PS["vols"]).get_indexer(vols)]
assert np.isfinite(PF).all()


def feats(P):
    return np.c_[lr(P, GREY, NEG), lr(P, POS, NEG)]


def mil_P(tag, part):
    if tag.startswith("ens_"):   # 兩個 encoder 各自最佳 head 的機率平均（選擇規則中排最後＝最複雜）
        return np.mean([mil_P(t, part) for t in tag[4:].split("+")], 0)
    d = pd.read_csv(f"{SC}/{part}_{tag}.csv", index_col="volume")
    P = np.full((len(vols), 3), np.nan)
    ix = pd.Index(vols).get_indexer(d.index); P[ix] = d[["p_neg", "p_grey", "p_pos"]].values
    return P


def fit_stack(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)).fit(X, y.astype(int))


def stack_X(Pbase, Pmil, mu):
    fm = feats(Pmil); miss = np.isnan(fm[:, 0])
    fm[miss] = mu
    return np.c_[feats(Pbase), fm, miss.astype(float)]


def stack_oof(Pbase, Pmil):
    lab = TR & ~np.isnan(y3)
    out = np.full((len(vols), 3), np.nan)
    for k in range(5):
        trk = lab & (fold != k)
        mu = np.nanmean(feats(Pmil)[trk], 0)
        m = fit_stack(stack_X(Pbase, Pmil, mu)[trk], y3[trk])
        te = TR & (fold == k); out[te] = m.predict_proba(stack_X(Pbase, Pmil, mu)[te])
    return out


def scores(P):
    return {"pn": lr(P, POS, NEG), "pg": lr(P, POS, GREY), "gn": lr(P, GREY, NEG),
            "pr": np.log(np.clip(P[:, 2], 1e-6, 1)) - np.log(np.clip(1 - P[:, 2], 1e-6, 1))}


def MET(yy, opv):
    return [("M1", "陽性 vs 陰性（去灰區）【主】", "pn", (yy == 2), (yy == 0)),
            ("M1m", "M1 年齡配對 ±2 歲", "pn", (yy == 2), (yy == 0)),
            ("M2", "陽性 vs 灰區", "pg", (yy == 2), (yy == 1)),
            ("M3", "陽性 vs（灰區＋陰性）", "pr", (yy == 2), np.isin(yy, [0, 1])),
            ("M4", "灰區 vs 陰性", "gn", (yy == 1), (yy == 0)),
            ("M5", "肺浸潤陽性層：陽性 vs 陰性", "pn", (yy == 2) & (opv == 1), (yy == 0) & (opv == 1))]


def evaluate(rows, models, ref_pairs, yy, tag, seed=0, mets=None):
    """models: {name: P}; ref_pairs: [(name, refname)] 配對 Δ。rows: bool 選列。"""
    r_ = np.where(rows)[0]
    Wb = sc.boot_weights(pid[r_], NB, seed).astype(float)
    out = []
    for mid, mname, key, pr, nr in (mets or MET(yy, op)):
        y = np.where(pr[r_], 1.0, np.where(nr[r_], 0.0, np.nan))
        f = (lambda s, w: sc.matched_wauc(y, s, age[r_], 2, w)) if mid == "M1m" else (lambda s, w: sc.wauc(y, s, w))
        S = {n: scores(P[r_])[key] for n, P in models.items()}
        pts = {n: f(s, None) for n, s in S.items()}
        bs = {n: np.array(Parallel(n_jobs=8)(delayed(f)(s, Wb[i]) for i in range(NB))) for n, s in S.items()}
        for n in models:
            row = {"資料": tag, "指標": mid, "指標名稱": mname, "模型": n, "AUROC": round(pts[n], 4),
                   "CI": f"[{np.nanpercentile(bs[n], 2.5):.3f}, {np.nanpercentile(bs[n], 97.5):.3f}]",
                   "n_陽": int(np.nansum(y == 1)), "n_陰": int(np.nansum(y == 0))}
            for a, b in ref_pairs:
                if a == n:
                    d = bs[a] - bs[b]
                    row["比較對象"] = b; row["Δ"] = round(pts[a] - pts[b], 4)
                    row["Δ_CI"] = f"[{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]"
            out.append(row)
        print(tag, mid, {n: round(v, 4) for n, v in pts.items()}, flush=True)
    return out


def subgroup_mets(yy):
    P = yy == 2; N = yy == 0
    side = A.side.fillna("").values; sev = A.sev.fillna("").values; grp = A.grp.fillna("").values
    return [("S_focal", "局部字眼（focal）陽性 vs 全部陰性", "pn", P & A.focal.fillna(False).values.astype(bool), N),
            ("S_unilat", "單側（左或右）陽性 vs 全部陰性", "pn", P & np.isin(side, ["left", "right"]), N),
            ("S_mild", "輕度字眼陽性 vs 全部陰性", "pn", P & (sev == "輕度字眼"), N),
            ("S_ggo", "間隔增厚＋同句 GGO 陽性 vs 全部陰性", "pn", P & (grp == "間隔增厚＋同句 GGO"), N),
            ("S_crazy", "碎石路徑陽性 vs 全部陰性", "pn", P & (grp == "碎石路徑"), N),
            ("S_pg_op", "肺浸潤陽性層：陽性 vs 灰區", "pg", P & (op == 1), (yy == 1) & (op == 1)),
            ("S_covidgrey", "陽性 vs COVID／病毒性灰區", "pg", P, (yy == 1) & Rg.reindex(vols)["C"].fillna(False).values.astype(bool))]


def mil_alone_metrics(tag, P, rows):
    r = rows & ~np.isnan(P[:, 0])
    S = scores(P)
    y = np.where(y3 == 2, 1.0, np.where(y3 == 0, 0.0, np.nan))
    return {"head": tag, "n": int(r.sum()), "M1": round(sc.wauc(y[r], S["pn"][r]), 4),
            "M1m": round(sc.matched_wauc(y[r], S["pn"][r], age[r]), 4),
            "M2": round(sc.wauc(np.where(y3 == 2, 1.0, np.where(y3 == 1, 0.0, np.nan))[r], S["pg"][r]), 4),
            "M5": round(sc.wauc(np.where(op == 1, y, np.nan)[r], S["pn"][r]), 4),
            "C_same_rows_M1": round(sc.wauc(y[r], scores(PC)["pn"][r]), 4)}


if stage == "sel":
    avail = [t for t in ORDER if os.path.exists(f"{SC}/oof_{t}.csv")]
    rows = []
    for t in avail:
        P = mil_P(t, "oof"); r = mil_alone_metrics(t, P, TR)
        Pst = stack_oof(PC, P); rr = TR & ~np.isnan(y3)
        y = np.where(y3 == 2, 1.0, np.where(y3 == 0, 0.0, np.nan))
        r["stackC_M1"] = round(sc.wauc(y[rr], scores(Pst)["pn"][rr]), 4)
        r["encoder"] = EZH[t.split("_")[0]]; r["變體"] = VZH[t.split("_")[1]]
        rows.append(r); print(r, flush=True)
    R0 = pd.DataFrame(rows).set_index("head")
    bi = R0.loc[[t for t in avail if t.startswith("imnet")], "M1"].idxmax(); bf = R0.loc[[t for t in avail if t.startswith("fib")], "M1"].idxmax()
    te = f"ens_{bi}+{bf}"; P = mil_P(te, "oof"); r = mil_alone_metrics(te, P, TR)
    y = np.where(y3 == 2, 1.0, np.where(y3 == 0, 0.0, np.nan)); rr = TR & ~np.isnan(y3)
    r["stackC_M1"] = round(sc.wauc(y[rr], scores(stack_oof(PC, P))["pn"][rr]), 4)
    r["encoder"] = "兩個 encoder 平均"; r["變體"] = f"{bi}＋{bf} 機率平均"
    rows.append(r); print(r, flush=True); avail.append(te); ORDER.append(te)
    R = pd.DataFrame(rows); R.to_csv(T + "/t1_oof_head_selection.csv", index=False)
    top = R.M1.max()
    chosen = [t for t in ORDER if t in avail and R.set_index("head").loc[t, "M1"] >= top - 0.002][0]
    json.dump({"chosen": chosen, "rule": "train OOF MIL-alone M1 max; simplest within .002 (order " + ",".join(ORDER) + ")",
               "M1": float(R.set_index("head").loc[chosen, "M1"])}, open(W + "/choice.json", "w"), indent=1, ensure_ascii=False)
    print("chosen", chosen, flush=True)
    Pm = mil_P(chosen, "oof")
    PCm, PFm = stack_oof(PC, Pm), stack_oof(PF, Pm)
    pickle.dump({"Pm": Pm, "PCm": PCm, "PFm": PFm, "chosen": chosen}, open(W + "/oof_stacks.pkl", "wb"))
    lab = TR & ~np.isnan(y3)
    out = []
    has = lab & ~np.isnan(Pm[:, 0])
    out += evaluate(has, {"arm C（同列）": PC, "MIL 單獨": Pm}, [("MIL 單獨", "arm C（同列）")], y3, "train OOF（有 patch 列）")
    out += evaluate(lab, {"arm C": PC, "arm C＋MIL": PCm, "fusion e1_int_a_ALL": PF, "fusion＋MIL": PFm},
                    [("arm C＋MIL", "arm C"), ("fusion＋MIL", "fusion e1_int_a_ALL")], y3, "train OOF")
    pd.DataFrame(out).to_csv(T + "/t2_oof_main.csv", index=False)
    labG = TR & ~np.isnan(yG)
    outG = evaluate(labG, {"arm C": PC, "arm C＋MIL": PCm, "fusion e1_int_a_ALL": PF, "fusion＋MIL": PFm},
                    [("arm C＋MIL", "arm C"), ("fusion＋MIL", "fusion e1_int_a_ALL")], yG, "train OOF G_noCOVID", seed=2)
    pd.DataFrame(outG).to_csv(T + "/t3_oof_G_noCOVID.csv", index=False)
    outS = evaluate(lab, {"arm C": PC, "arm C＋MIL": PCm, "fusion e1_int_a_ALL": PF, "fusion＋MIL": PFm},
                    [("arm C＋MIL", "arm C"), ("fusion＋MIL", "fusion e1_int_a_ALL")], y3, "train OOF 子群", seed=3, mets=subgroup_mets(y3))
    outS += evaluate(has, {"arm C（同列）": PC, "MIL 單獨": Pm}, [("MIL 單獨", "arm C（同列）")], y3, "train OOF 子群（有 patch 列）",
                     seed=4, mets=subgroup_mets(y3))
    pd.DataFrame(outS).to_csv(T + "/t4_oof_subgroups.csv", index=False)
    print("sel DONE (tables t1-t4)", flush=True)

if stage in ("sel", "att"):
    chosen = json.load(open(W + "/choice.json"))["chosen"]
    # attention 位置（選定 head；OOF；集成時取兩個 head 的間隔分支 attention 平均）
    parts = chosen[4:].split("+") if chosen.startswith("ens_") else [chosen]
    Zs = [np.load(f"{SC}/att_oof_{t}.npz") for t in parts]
    assert all((z["rows"] == Zs[0]["rows"]).all() for z in Zs)
    att = np.mean([z["att"].astype(np.float32) for z in Zs], 0); rws = Zs[0]["rows"]
    pos = np.load(EMB + "/pos.npz"); ix = pd.Index(vols).get_indexer(pos["vols"][rws])
    lobe, dist, zf = pos["lobe"][rws], pos["dist_mm"][rws].astype(float), pos["z_frac"][rws].astype(float)
    bins = {"右上葉": lobe == 12, "右中葉": lobe == 13, "右下葉": lobe == 14, "左上葉": lobe == 10, "左下葉": lobe == 11,
            "胸膜 ≤5 mm": dist <= 5, "胸膜 5–10 mm": (dist > 5) & (dist <= 10), "胸膜 10–20 mm": dist > 10,
            "基底（z<.33）": zf < 0.33, "中段": (zf >= 0.33) & (zf < 0.67), "上段（z≥.67）": zf >= 0.67}
    g = {"陽性": y3[ix] == 2, "灰區": y3[ix] == 1, "陰性": y3[ix] == 0}
    ar = []
    for bn, bm in bins.items():
        r = {"區域": bn, "取樣比例": round(bm.mean(), 3)}
        for gn, gm in g.items():
            r[f"attention_{gn}"] = round(float((att[gm] * bm[gm]).sum(1).mean()), 3)
        ar.append(r)
    ar.append({"區域": "每例最高單一 attention（中位數）", "取樣比例": round(1 / 192, 4),
               **{f"attention_{gn}": round(float(np.median(att[gm].max(1))), 3) for gn, gm in g.items()}})
    pd.DataFrame(ar).to_csv(T + "/t5_attention_location_oof.csv", index=False)
    print("att DONE", flush=True)

elif stage == "dev":
    flag = SC + "/dev_eval.done"
    assert not os.path.exists(flag), "dev evaluated once already"
    ch = json.load(open(W + "/choice.json"))["chosen"]
    O = pickle.load(open(W + "/oof_stacks.pkl", "rb")); assert O["chosen"] == ch
    Pm = mil_P(ch, "oof"); Pd = mil_P(ch, "dev"); Pall = np.where(DV[:, None], Pd, Pm)
    lab = TR & ~np.isnan(y3)
    res = {}
    for nm, Pb in (("C", PC), ("F", PF)):
        mu = np.nanmean(feats(Pm)[lab], 0)
        m = fit_stack(stack_X(Pb, Pall, mu)[lab], y3[lab])
        import joblib; joblib.dump({"model": m, "mil_mu": mu, "head": ch}, f"{MD}/stack_{nm}_full_train.joblib")
        res[nm] = m.predict_proba(stack_X(Pb, Pall, mu))
    dl = DV & ~np.isnan(y3)
    out = []
    has = dl & ~np.isnan(Pall[:, 0])
    out += evaluate(has, {"arm C（同列）": PC, "MIL 單獨": Pall}, [("MIL 單獨", "arm C（同列）")], y3, "dev（有 patch 列）", seed=11)
    out += evaluate(dl, {"arm C": PC, "arm C＋MIL": res["C"], "fusion e1_int_a_ALL": PF, "fusion＋MIL": res["F"]},
                    [("arm C＋MIL", "arm C"), ("fusion＋MIL", "fusion e1_int_a_ALL")], y3, "dev", seed=12)
    pd.DataFrame(out).to_csv(T + "/t6_dev_main.csv", index=False)
    dG = DV & ~np.isnan(yG)
    outG = evaluate(dG, {"arm C": PC, "arm C＋MIL": res["C"], "fusion e1_int_a_ALL": PF, "fusion＋MIL": res["F"]},
                    [("arm C＋MIL", "arm C"), ("fusion＋MIL", "fusion e1_int_a_ALL")], yG, "dev G_noCOVID", seed=13)
    pd.DataFrame(outG).to_csv(T + "/t7_dev_G_noCOVID.csv", index=False)
    outS = evaluate(dl, {"arm C": PC, "arm C＋MIL": res["C"], "fusion e1_int_a_ALL": PF, "fusion＋MIL": res["F"]},
                    [("arm C＋MIL", "arm C"), ("fusion＋MIL", "fusion e1_int_a_ALL")], y3, "dev 子群", seed=14, mets=subgroup_mets(y3))
    pd.DataFrame(outS).to_csv(T + "/t8_dev_subgroups.csv", index=False)
    sv = pd.DataFrame(index=vols[TR | DV])
    for nm, P in (("mil", Pall), ("stackC", np.where(DV[:, None], res["C"], O["PCm"])), ("stackF", np.where(DV[:, None], res["F"], O["PFm"]))):
        for j, c in enumerate(["neg", "grey", "pos"]):
            sv[f"{nm}_p_{c}"] = P[TR | DV, j]
    sv["split"] = split[TR | DV]; sv["y3"] = y3[TR | DV]
    sv.to_csv(SC + "/E_MIL_scores_oof_dev.csv")
    open(flag, "w").write(time.strftime("%F %T"))
    print("dev DONE", flush=True)
