#!/usr/bin/env python3
"""pbt_wall5 S0 on SIMULATED 5 mm (CT-rate CPU): thin-slice S0 recipe (pbt_wall/s0_eval/src/s0_eval.py) re-run unchanged on
  --feat emb5      Dataset117 frozen airway embedding from the 5 mm simulation (airway_emb_5mm/emb5/*.npz)
  --feat embthin   thin-slice pilot embedding (airway_emb_pilot/work/emb_matrix.pkl) on the SAME case list (like-for-like ref)
  --feat quant5    explicit airway quant on the 5 mm Dataset117 seg (airway_emb_5mm/quant5mm/*.json), ae_eval derived features
  --feat quantthin same feature list from the thin quant_raw.pkl (reference)
Pre-registered = thin S0 protocol: thickening y3_L1 (確定 vs 陰性, 可能 masked); bronchiectasis v6 y_bronchiectasis;
baseline thickening H·B (pbt3/train3 H_B_p) or, with --base-csv, a 5 mm baseline (train OOF on split.csv folds + dev);
baseline bronchiectasis opt6 s_bronchiectasis (or --base-bx-col).  emb head PRIMARY = PCA64 whiten + LR C=.1, SECONDARY MLP(32)x3;
quant head = ae_eval GBM.  stack = LR C=1 [logit base, logit head], nested cross-fit on pbt3 folds.  Paired patient
bootstrap 1,000 (seed 7 train / 11 dev, as thin).  Gates G1/G3 on the PRIMARY head (LR for emb, GBM for quant), train OOF.
dev one shot per tag (work/<tag>/dev.done).  test_locked never read.
usage: s0_eval5.py --feat emb5 --tag emb5_hb [--ids FILE] [--base-csv CSV --base-col COL [--base-bx-col COL]] [--dev]"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s0_common5 import *  # noqa: F401,F403


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True, choices=["emb5", "embthin", "quant5", "quantthin"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ids", default=None, help="case list (default: all 3,567 pilot ids)")
    ap.add_argument("--base-csv", default=None)
    ap.add_argument("--base-col", default=None)
    ap.add_argument("--base-bx-col", default=None)
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    WD, TD = R + f"work/{a.tag}/", R + f"tables/{a.tag}/"
    os.makedirs(WD, exist_ok=True); os.makedirs(TD, exist_ok=True)
    if a.dev and os.path.exists(WD + "dev.done"):
        sys.exit("dev already evaluated once for this tag - refusing")
    ids = list(P.index) if a.ids is None else [l.strip() for l in open(a.ids) if l.strip()]
    assert set(ids) <= set(P.index) and not any(i.startswith("test") for i in ids)
    Mx = M.copy()
    base_tag = {"thickening": "H·B", "bronchiectasis": "現行最佳 opt6"}
    if a.base_csv:
        B = pd.read_csv(a.base_csv, index_col=0)
        B = B[B.index.isin(Mx.index)]
        if "fold" in B:
            bt = B[Mx.split.reindex(B.index) == "train"]
            assert (bt.fold.values == Mx.fold.reindex(bt.index).values).all(), "baseline fold != split.csv fold"
        Mx["H_B"] = B[a.base_col].reindex(Mx.index)
        base_tag["thickening"] = "H·B 5mm"
        if a.base_bx_col:
            Mx["s_bronchiectasis"] = B[a.base_bx_col].reindex(Mx.index)
            base_tag["bronchiectasis"] = "支擴基準 5mm"
        miss = Mx.loc[ids, "H_B"].isna().sum()
        say(f"5 mm baseline {a.base_csv}:{a.base_col} (bx {a.base_bx_col}); missing on case list {miss}")
        ids = [i for i in ids if pd.notna(Mx.at[i, "H_B"]) and pd.notna(Mx.at[i, "s_bronchiectasis"])]
    if a.feat.startswith("emb"):
        Hd = EmbHead
        E = emb_matrix("5mm" if a.feat == "emb5" else "thin", ids)
        hz = {"LR": "嵌入", "MLP": "嵌入"}
        prim = "LR"
    else:
        Hd = QuantHead
        X5, XT, feats = quant_common(ids)
        E = X5 if a.feat == "quant5" else XT
        hz = {"GBM": "定量"}
        prim = "GBM"
        json.dump(feats, open(WD + "quant_feats.json", "w"))
        E.to_csv(WD + "quant_features.csv", index_label="volume")
        say(f"quant feats {len(feats)}; missing frac {np.isnan(E.values).mean():.4f}")
    say(f"feat {a.feat} {E.shape} on {len(ids)} cases")
    rows, drows, dev_rows = [], [], []
    gates = {}
    for key, t in TGT.items():
        bz = base_tag[key]
        say(f"=== {t['zh']} (base {bz})")
        prox, prox_auc = proxy_full_train(t)
        say(f"proxy P3 full-train OOF AUROC {prox_auc:.4f}")
        D = Mx.loc[ids].copy(); D["y_t"] = t["y"](D)
        tr = D[(D.split == "train") & D.y_t.notna()]; dv = D[(D.split == "dev") & D.y_t.notna()]
        y = tr.y_t.values.astype(int); fo = tr.fold.values; b = tr[t["base"]].values; X = E.loc[tr.index].values.astype(float)
        say(f"train n={len(y)} pos={y.sum()} | dev n={len(dv)} pos={int(dv.y_t.sum())}")
        ck = WD + f"oof_{key}.pkl"
        if os.path.exists(ck):
            e_oof, st_oof = pd.read_pickle(ck)
        else:
            e_oof, st_oof = nested_stack(Hd, X, y, fo, b)
            pd.to_pickle((e_oof, st_oof), ck)
        sc = {f"{bz}（基準）": b}
        for n in Hd.names:
            sc[f"{hz[n]}單獨・{n}"] = e_oof[n]
        for n in Hd.names:
            sc[f"{bz}＋{hz[n]}・{n}" + ("（主）" if n == prim else "")] = st_oof[n]
        if key == "thickening":
            sc = {"只改標籤 opt6（ref）": tr.s.values, **sc}
        ctx = context(tr, y, prox, t["f"])
        yf = y.astype(float)
        for nm, s in sc.items():
            r = {"疾病": t["zh"], "set": "train OOF（子集）", "模型": nm, "n陽": int(y.sum()), "n陰": int((y == 0).sum()),
                 **metric_set(yf, s, ctx)}
            rows.append(r); say({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        pd.DataFrame({"y": y, "fold": fo, **sc}, index=tr.index).to_csv(WD + f"oof_scores_{key}.csv")
        W = boot_counts(tr.patient_id.values, NB, 7)
        for n in Hd.names:
            say(f"bootstrap Δ {n} ...")
            dd = paired(yf, b, st_oof[n], ctx, W)
            drows.append({"疾病": t["zh"], "比較": f"{bz}＋{hz[n]}・{n} − {bz}", "head": n, "set": "OOF", **dd})
            say({k: round(v, 4) for k, v in dd.items()})
        g = [r for r in drows if r["疾病"] == t["zh"] and r["head"] == prim and r["set"] == "OOF"][0]
        if key == "thickening":
            gates["G1"] = dict(dAUROC=g["ΔAUROC"], dAUROC_CI=[g["ΔAUROC_lo"], g["ΔAUROC_hi"]], dProxy=g["Δproxy十分位層內"],
                               dProxy_CI=[g["Δproxy十分位層內_lo"], g["Δproxy十分位層內_hi"]], pass_=gate_g1(g),
                               S0_rule_lower_A1_prior=bool(g["Δproxy十分位層內"] <= .005))
        else:
            gates["G3"] = dict(dAUROC=g["ΔAUROC"], dAUROC_CI=[g["ΔAUROC_lo"], g["ΔAUROC_hi"]], dAgeMatched=g["Δ年齡配對"],
                               dAgeMatched_CI=[g["Δ年齡配對_lo"], g["Δ年齡配對_hi"]], pass_=gate_g3(g))
        if a.dev:
            Xd = E.loc[dv.index].values.astype(float); yd = dv.y_t.values.astype(float); bd = dv[t["base"]].values
            h = Hd.fit_predict(X, y, Xd)
            sd = {f"{bz}（基準）": bd}
            for n in Hd.names:
                sd[f"{hz[n]}單獨・{n}"] = h[n]
            for n in Hd.names:
                st = LogisticRegression(C=1.0, max_iter=2000).fit(np.c_[L(b), L(e_oof[n])], y)
                sd[f"{bz}＋{hz[n]}・{n}" + ("（主）" if n == prim else "")] = st.predict_proba(np.c_[L(bd), L(h[n])])[:, 1]
            if key == "thickening":
                sd = {"只改標籤 opt6（ref）": dv.s.values, **sd}
            ctxd = context(dv, yd, prox, t["f"])
            Wd = boot_counts(dv.patient_id.values, NB, 11)
            for nm, s in sd.items():
                dev_rows.append({"疾病": t["zh"], "set": "dev（子集，一次）", "模型": nm, "n陽": int(yd.sum()), "n陰": int((yd == 0).sum()),
                                 **metric_set(yd, s, ctxd)})
            for n in Hd.names:
                k2 = [k for k in sd if k.startswith(f"{bz}＋{hz[n]}・{n}")][0]
                dd = paired(yd, bd, sd[k2], ctxd, Wd)
                drows.append({"疾病": t["zh"], "比較": f"[dev] {bz}＋{hz[n]}・{n} − {bz}", "head": n, "set": "dev", **dd})
            pd.DataFrame({"y": yd, **sd}, index=dv.index).to_csv(WD + f"dev_scores_{key}.csv")
    suf = "_dev" if a.dev else ""
    T = pd.DataFrame(rows + dev_rows); T.to_csv(TD + f"s0_metrics{suf}.csv", index=False)
    Dl = pd.DataFrame(drows); Dl.to_csv(TD + f"s0_paired_delta{suf}.csv", index=False)
    meta = dict(feat=a.feat, tag=a.tag, n_cases=len(ids), base_csv=a.base_csv, base_col=a.base_col, base_bx_col=a.base_bx_col,
                gates=gates, time=time.strftime("%F %T"))
    json.dump(meta, open(TD + f"s0_gates{suf}.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(T.round(4).to_string()); print(Dl.round(4).to_string()); print(json.dumps(gates, ensure_ascii=False, default=float))
    if a.dev:
        json.dump({"time": time.strftime("%F %T")}, open(WD + "dev.done", "w"))
    say("DONE")


if __name__ == "__main__":
    main()
