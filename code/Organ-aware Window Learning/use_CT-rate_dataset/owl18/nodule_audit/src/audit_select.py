"""肺結節 f3b 漏判抽查（train OOF 確定→判陰性）：抽樣 30 例，分三層。
只讀 train：OOF 預測、labels v2（split==train）、v6 train compact、train_reports.csv。不讀 dev / valid / test_locked。
輸出 nodule_audit/sample.csv（含分層與偵測摘要）、population.csv。
"""
import fcntl
import json
import os
import re

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
NE = f"{O}/nodule_enc"
AU = f"{O}/nodule_audit"
SEED = 20261116
COL = "f3b 堆疊[b＋attention-MIL]|logp"


def comps(p):
    z = np.load(p)
    c = z["comps"].reshape(-1, 12)
    ex = json.loads(str(z["extra"]))
    if len(c) == 0:
        return 0, 0.0, 0.0, ex.get("pmax_lung", 0.0)
    j = int(np.argmax(c[:, 2]))
    return len(c), float(c[j, 2]), float(c[j, 3]), ex.get("pmax_lung", 0.0)


def main():
    P = pd.read_csv(f"{NE}/s3_spark/pred_softmax_oof.csv", usecols=["volume", "cls_v2", "status", COL + "0", COL + "1", COL + "2"])
    pr = np.exp(P[[COL + "0", COL + "1", COL + "2"]].values)
    rule = json.load(open(f"{NE}/s3_spark/final_config.json"))["rule"]
    P["pred"] = np.where(pr[:, 2] >= rule["tB"], 2, np.where(1 - pr[:, 0] >= rule["tA"], 1, 0))
    P["P0"], P["P1"], P["P2"] = pr[:, 0], pr[:, 1], pr[:, 2]
    L = pd.read_csv(f"{NE}/labels/labels_nodule_v2_train_dev.csv")
    L = L[L.split == "train"]
    P = P.merge(L[["volume", "text_id", "size_mm", "subtype", "upgraded_mass", "quotes"]], on="volume")
    M = P[(P.cls_v2 == 2) & (P.pred == 0)].copy()
    n_pop = len(M)
    nat = {f[:-4] for f in os.listdir(f"{O}/nodule_feats/cases") if f.endswith(".npz")}
    t5 = {f[:-4] for f in os.listdir(f"{NE}/cases_t5") if f.endswith(".npz")}
    M = M[M.volume.isin(nat) & M.volume.isin(t5)].copy()
    r = []
    for v in M.volume:
        r.append(comps(f"{O}/nodule_feats/cases/{v}.npz") + comps(f"{NE}/cases_t5/{v}.npz"))
    M[["nat_n", "nat_max", "nat_pmax_big", "nat_pmax_lung", "t5_n", "t5_max", "t5_pmax_big", "t5_pmax_lung"]] = np.array(r)
    # 分層：5 mm「沒偵測」= 5 mm 輸入無任何 argmax 結節元件；「有偵測」= 有 ≥5 mm 元件
    s1 = (M.t5_n == 0) & (M.nat_max >= 5)
    s1b = (M.t5_n == 0) & (M.nat_n > 0) & (M.nat_max >= 3) & (M.nat_max < 5)
    s2 = (M.t5_n == 0) & (M.nat_n == 0)
    s3 = M.t5_max >= 5
    M["pool"] = np.select([s1, s1b, s2, s3], ["S1", "S1b", "S2", "S3"], "other")
    M.to_csv(f"{AU}/population.csv", index=False)
    rng = np.random.default_rng(SEED)
    pick = []
    take = lambda pool, k: list(rng.permutation(M.volume[M.pool == pool].values)[:k])
    a = take("S1", 10)
    b = take("S1b", 10 - len(a))
    pick += [(v, "S1", "1 5mm無／原生≥5mm") for v in a] + [(v, "S1", "1' 5mm無／原生3–5mm（補）") for v in b]
    pick += [(v, "S2", "2 5mm無／原生無") for v in take("S2", 10)]
    pick += [(v, "S3", "3 5mm有≥5mm／仍判陰性") for v in take("S3", 10)]
    S = pd.DataFrame(pick, columns=["volume", "stratum", "stratum_zh"]).merge(M, on="volume")
    S.insert(0, "no", np.arange(1, len(S) + 1))
    S.to_csv(f"{AU}/sample.csv", index=False)
    summ = dict(seed=SEED, n_population=n_pop, n_with_native_and_t5=len(M), pools=M.pool.value_counts().to_dict(),
                picked=S.stratum_zh.value_counts().to_dict(), rule=rule)
    json.dump(summ, open(f"{AU}/sample_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
