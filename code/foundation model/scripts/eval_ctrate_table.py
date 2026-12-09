#!/usr/bin/env python
"""建立 CT-RATE 18 疾病任務表（train／val）並稽核預訓練池接觸。
  python scripts/eval_ctrate_table.py --out-dir <dir> [--audit-pool]
輸出 <out-dir>/ctrate_table.csv、ctrate_table_stats.json（含 pool_audit）。"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.eval.ctrate_data import CTRATE_LABELS, audit_pretrain_pool, build_ctrate_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--index", default="/mnt/shared/p01/Tony/fm_index/ALL.parquet")
ap.add_argument("--cache-root", default="/mnt/shared/p01/Tony/fm_cache")
ap.add_argument("--labels", default=CTRATE_LABELS)
ap.add_argument("--audit-pool", action="store_true")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
t, st = build_ctrate_table(a.index, a.cache_root, a.labels)
if a.audit_pool:
    st["pool_audit"] = audit_pretrain_pool(a.index, t)
t.to_csv(os.path.join(a.out_dir, "ctrate_table.csv"), index=False)
json.dump(st, open(os.path.join(a.out_dir, "ctrate_table_stats.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in st.items() if k not in ("train", "val")}, ensure_ascii=False))
print({sp: (st[sp]["n"], st[sp]["patients"]) for sp in ("train", "val")})
