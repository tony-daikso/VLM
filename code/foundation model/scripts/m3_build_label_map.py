#!/usr/bin/env python
"""由 fm/seg/labels.py（單一事實來源）產生 configs/label_map/{canonical,datasets}.json，並印出統計（markdown）。
  python scripts/m3_build_label_map.py [--out configs/label_map] [--stats]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.seg import labels as L  # noqa: E402


def stats_md() -> str:
    s1, s2 = L.LabelSpace(L.NODES, 1), L.LabelSpace(L.NODES, 2)
    cats = {}
    for k in s1.leaf_names:
        cats[s1.nodes[k].cat] = cats.get(s1.nodes[k].cat, 0) + 1
    out = [f"節點總數 {len(L.NODES)}；tier-1 葉 {len(s1.leaf_names)}（softmax 通道 {s1.n_classes} 含背景）；tier-2 葉 {len(s2.leaf_names)}（{s2.n_classes}）",
           "tier-1 葉依類別：" + "，".join(f"{k} {v}" for k, v in sorted(cats.items())), "",
           "| 資料集 | 狀態 | 原生標籤數 | tier-1 群組數 | 因 tier 丟棄 | 來源 | 訓練政策 | 權重 |", "|---|---|---|---|---|---|---|---|"]
    for n, d in L.DATASETS.items():
        st = d.get("status", "mapped" if d["labels"] else "registered_only")
        if d["labels"]:
            g = L.resolve_dataset(n, s1, ignore_policy=True, allow_pending=True)
            k, dr = g.K, len(g.dropped)
        else:
            k = dr = "-"
        pol = d["policy"]
        out.append(f"| {n} | {st}{'' if d.get('verified', True) else '（名稱未核實）'} | {len(d['labels'])} | {k} | {dr} | {d['provenance']} | "
                   f"{'可訓練' if pol.get('train') else '禁止訓練'} | {pol.get('weight', '-')} |")
    cov = L.coverage(s1)
    gaps = [k for k, v in cov.items() if not v]
    pseudo_only = [k for k, v in cov.items() if v and all(L.DATASETS[x]['provenance'] == 'pseudo' for x in v)]
    single = [k for k, v in cov.items() if len(v) == 1]
    out += ["", f"tier-1 葉的『已映射且可訓練』資料集覆蓋：0 個資料集 {len(gaps)} 個葉；僅 1 個資料集 {len(single)} 個葉；僅偽標註 {len(pseudo_only)} 個葉",
            "0 覆蓋（待 pending 資料集補上）：" + ", ".join(gaps)]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=L.CONFIG_DIR)
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    L.export_json(a.out)
    print("wrote", a.out)
    if a.stats:
        print(stats_md())
