#!/usr/bin/env python
"""擴大資料池後的訓練池統計、held-out 洩漏檢查、取樣權重建議。
  python scripts/pool_stats_expand.py --index ALL.parquet --cache-root fm_cache --out DIR
輸出 DIR/pool_stats.json 與 DIR/pool_stats.md。兩種口徑並列：
  full_pool  = select_pool(ssl, include_val=True, exclude_dup=False)  （build_cache 的快取篩選口徑，含別名）
  train_pool = select_pool(ssl, include_val=False)                    （train_mae 的訓練池：僅 train split、去重、排除 dup_of_heldout）
  all_pool   = select_pool(ssl, include_val=True)                     （訓練 job log 的 pool 事件口徑）
"""
import argparse, glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from fm.data.pool import select_pool, estimate_voxels
from fm.data.schema import read_table


def done_paths(cr):
    s = {}
    for p in glob.glob(os.path.join(cr, "*", "_done*.tsv")):
        try:
            d = pd.read_csv(p, sep="\t", dtype=str, usecols=["uid"])
        except Exception:
            continue
        for u in d["uid"]:
            s[u] = 1
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--cache-root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = read_table(a.index)
    done = done_paths(a.cache_root)
    held = df[df.split.isin(["val", "test", "test_locked"])]
    full, _ = select_pool(df, task="ssl", include_val=True, exclude_dup=False)
    allp, st_all = select_pool(df, task="ssl", include_val=True)
    tr, st_tr = select_pool(df, task="ssl", include_val=False)
    for d in (full, allp, tr):
        d["cached"] = d["uid"].isin(done)
    out = {"n_manifest": len(df), "full_pool": len(full), "full_pool_noalias": int((~full.dataset.isin(["radgenome", "ctrate_rexg"])).sum()),
           "full_cached": int(full.cached.sum()), "all_pool_dedup_include_val": len(allp), "all_pool_cached": int(allp.cached.sum()),
           "train_pool": len(tr), "train_pool_cached": int(tr.cached.sum()),
           "train_excluded": {k: int(v) for k, v in st_tr.get("excluded_by_reason", {}).items()}}
    # 洩漏檢查：train 池 vs held-out（val/test/test_locked）
    hp = set(held.img_path)
    out["leak_train_imgpath_in_heldout"] = int(tr.img_path.isin(hp).sum())
    hpat = set(zip(held.dataset, held.patient_id.dropna()))
    trp = tr.dropna(subset=["patient_id"])
    out["leak_train_patient_in_heldout_same_dataset"] = int(sum((d, p) in hpat for d, p in zip(trp.dataset, trp.patient_id)))
    out["train_pool_splits"] = {k: int(v) for k, v in tr.split.value_counts().items()}
    # 逐資料集
    tr["vox"] = estimate_voxels(tr)
    rows = []
    for ds, g in tr.groupby("dataset"):
        rows.append({"dataset": ds, "n": len(g), "cached": int(g.cached.sum()), "vox_G": round(float(g.vox.sum()) / 1e9, 1),
                     "region": g.region.value_counts().to_dict(), "license": sorted({f for v in g.license_flags for f in (v or [])})})
    rows.sort(key=lambda r: -r["cached"])
    out["datasets"] = rows
    reg = tr[tr.cached].groupby("region").size()
    out["region_cached"] = {k: int(v) for k, v in reg.items()}
    # 權重建議（以已快取 train 池計）
    n = pd.Series({r["dataset"]: r["cached"] for r in rows}); n = n[n > 0]
    sch = {}
    sch["proportional"] = n / n.sum()
    p = n ** 0.5; sch["alpha0.5"] = p / p.sum()
    cap = np.minimum(n, 6000); sch["cap6000_prop"] = cap / cap.sum()
    # 溫度 0.5 後再限制單一資料集 <= 12%
    w = (n ** 0.5); w = w / w.sum()
    for _ in range(20):
        over = w > 0.12
        if not over.any(): break
        ex = (w[over] - 0.12).sum(); w[over] = 0.12; w[~over] += ex * w[~over] / w[~over].sum()
    sch["alpha0.5_cap12pct"] = w
    out["weights"] = {k: {d: round(float(v), 4) for d, v in s.items()} for k, s in sch.items()}
    # 各方案的有效 epoch：假設 1 輪 = 100k 步 × 批次 B（B 由使用者定）；回報各資料集被重複次數與比例
    json.dump(out, open(os.path.join(a.out, "pool_stats.json"), "w"), indent=1, ensure_ascii=False, default=str)
    L = ["# 擴大後資料池統計", "", f"- manifest {out['n_manifest']} 筆；full_pool（快取口徑，含別名）{out['full_pool']}，扣別名 {out['full_pool_noalias']}，已快取 {out['full_cached']}",
         f"- all_pool（include_val=True，去重；訓練 log 的 pool 口徑）{out['all_pool_dedup_include_val']}，已快取 {out['all_pool_cached']}",
         f"- train_pool（include_val=False，去重）{out['train_pool']}，已快取 {out['train_pool_cached']}；排除原因 {out['train_excluded']}",
         f"- 洩漏檢查：train 池影像路徑在 held-out 者 {out['leak_train_imgpath_in_heldout']}；同資料集 patient 同時在 held-out 者 {out['leak_train_patient_in_heldout_same_dataset']}",
         f"- 已快取 train 池各部位：{out['region_cached']}", "",
         "| dataset | train池 | 已快取 | 估計 G voxel | 部位 | proportional | α=0.5 | cap6000 | α=0.5 且≤12% |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = r["dataset"]; g = lambda k: f"{out['weights'][k].get(d, 0) * 100:.1f}%"
        L.append(f"| {d} | {r['n']} | {r['cached']} | {r['vox_G']} | {r['region']} | {g('proportional')} | {g('alpha0.5')} | {g('cap6000_prop')} | {g('alpha0.5_cap12pct')} |")
    open(os.path.join(a.out, "pool_stats.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
