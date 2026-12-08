#!/usr/bin/env python
"""由「分層樣本」的 _done.tsv 外推全量快取大小與建構時間，輸出 markdown 表。
  python scripts/estimate_cache.py --index ALL.parquet --sample-root fm_cache_sample [--cpus 16] [--stream-mbps 150]
全量每資料集影像數 = select_records 之後、以 img_path 去重（別名只算一份）。
時間 = 影像數 × 樣本平均單體積耗時（worker 內，含 16 worker 並行的 Lustre 競爭）/ 同時 worker 數 + tar.gz 串流時間。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pandas as pd  # noqa: E402

from fm.data import archive_io as aio  # noqa: E402
from fm.data import cache  # noqa: E402
from fm.data.schema import read_table  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from build_cache import select_records  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--sample-root", required=True)
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--stream-mbps", type=float, default=150.0, help="tar.gz 循序串流解壓吞吐 (MB/s，單行程)")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    df = read_table(a.index)
    test_paths = set(df.loc[df["split"].isin(["test", "test_locked"]), "img_path"])
    sel = select_records(df)
    sel = sel[~sel["img_path"].isin(test_paths)]
    sel = sel.drop_duplicates("img_path")          # 別名只算一份（ctrate 優先，因 select_records 輸出保序）
    rows = []
    tot_b = tot_t = 0.0
    for ds, g in sel.groupby("dataset"):
        fs = glob.glob(os.path.join(a.sample_root, ds, "_done*.tsv"))
        done = pd.concat([pd.read_csv(f, sep="\t") for f in fs]) if fs else pd.DataFrame()
        done = done[done["flags"].astype(str) != "alias"] if len(done) else done
        ff = glob.glob(os.path.join(a.sample_root, ds, "_failed*.tsv"))
        fail = pd.concat([pd.read_csv(f, sep="\t") for f in ff]) if ff else pd.DataFrame()
        n_ok, n_fail = len(done), len(fail)
        if n_ok == 0:
            rows.append({"dataset": ds, "n_full": len(g), "n_sample": 0, "n_fail": n_fail})
            continue
        mb = done["bytes"].mean() / 1e6
        sec = done["seconds"].mean()
        # 失敗率：full 規模中預期失敗的影像不產生快取
        okfrac = n_ok / max(1, n_ok + n_fail)
        n_cache = len(g) * okfrac
        tb = n_cache * mb / 1e6
        cpu_h = n_cache * sec / 3600
        stream_h = 0.0
        tars = g[g["img_kind"] == "tar_nifti"]["img_path"].map(lambda p: aio.split_uri(p)[1]).unique()
        for t in tars:
            if aio.is_gz_tar(t) and os.path.exists(t):
                stream_h += os.path.getsize(t) / 1e6 / a.stream_mbps / 3600
        rows.append({"dataset": ds, "n_full": len(g), "n_sample": n_ok, "n_fail": n_fail,
                     "MB_per_vol": mb, "sec_per_vol": sec, "TB_full": tb, "cpu_hours": cpu_h + stream_h,
                     "stream_hours": stream_h,
                     "median_out_vox_M": float((done["shape"].map(lambda s: __import__("numpy").prod(json.loads(s))).median()) / 1e6)})
        tot_b += tb
        tot_t += cpu_h + stream_h
    r = pd.DataFrame(rows)
    cols = list(r.columns)
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join("---" for _ in cols) + "|")
    for _, x in r.iterrows():
        print("| " + " | ".join((f"{v:.2f}" if isinstance(v, float) else str(v)) for v in x.tolist()) + " |")
    print(f"\n全量快取約 {tot_b:.2f} TB；CPU 小時 {tot_t:.0f}；以 {a.cpus} CPU×1 作業約 {tot_t / a.cpus:.1f} 小時，"
          f"×4 並行作業約 {tot_t / a.cpus / 4:.1f} 小時")
    if a.json:
        r.to_json(a.json, orient="records", indent=1)


if __name__ == "__main__":
    main()
