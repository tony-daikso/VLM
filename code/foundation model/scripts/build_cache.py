#!/usr/bin/env python
"""建體積快取（int16 HU、RAS、等向 spacing、單檔分塊壓縮 .fmc）。

  python scripts/build_cache.py --datasets A,B|all --cache-root DIR --index ALL.parquet \
      --workers 16 [--limit N] [--shard i/n] [--resume] [--target 1.5] [--sample-per-dataset N]

輸出：<cache-root>/<dataset>/<case_id 安全化>.fmc ；<cache-root>/<dataset>/_done.tsv、_failed.tsv
  - _done.tsv 欄位：uid、path、bytes、shape、秒數、orig_spacing、flags；分片（--shard i/n，n>1）時寫 _done.s<i>.tsv，
    各分片完成後可用 --merge-done 合併成 _done.tsv。
  - --resume：輸出檔已存在者略過（寫入為原子 rename，存在即完整）。
  - 失敗（含 Skip 原因）記入 _failed.tsv 並繼續。
篩選：預設用 fm.data.pool.select_pool(task='ssl', include_val=True, exclude_dup=False)（排除 orient_flag!='ok'、
  split 為 test／test_locked、license no_val_for_train 且非 train、unassigned 等）；pool 不存在時用內建簡單規則。
  不做去重：快取是「可能被用到的影像」的超集，去重在 pool 端決定。
工作單元：tar.gz 每個 tar 一個單元（循序串流一次）；其餘每個影像一個單元。別名資料集（radgenome／ctrate_rexg）
  與 ctrate 共用同一 npz，只快取一份並在各自的 _done.tsv 記錄指向同一路徑。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import traceback
from collections import defaultdict
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

# 重採樣的 BLAS 執行緒數：每個 worker 1 條，避免 16 worker 搶核心
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from fm.data import archive_io as aio  # noqa: E402
from fm.data import cache, preprocess as pp  # noqa: E402
from fm.data.schema import read_table  # noqa: E402

DONE_COLS = ["uid", "path", "bytes", "shape", "seconds", "orig_spacing", "orig_shape", "flags"]
FAIL_COLS = ["uid", "reason", "img_path"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ 篩選 ----
def select_records(df, include_val=True):
    """回傳要快取的 DataFrame（依 select_pool；不存在時退回內建規則）。"""
    try:
        from fm.data.pool import select_pool
    except Exception:  # noqa: BLE001
        select_pool = None
    if select_pool is not None:
        pool, _stats = select_pool(df, task="ssl", include_val=include_val, exclude_dup=False)
        return pool
    # TODO: pool.py 就緒後移除此內建規則
    lic = df["license_flags"].map(lambda v: set(v) if v is not None else set())
    m = (df["orient_flag"] == "ok") & ~df["split"].isin(["test", "test_locked"]) \
        & ~(lic.map(lambda s: "no_val_for_train" in s) & (df["split"] != "train")) \
        & df["split"].isin(["train", "val"] if include_val else ["train"])
    return df[m].reset_index(drop=True)


def stratified_sample(df, per_dataset, seed=0):
    """每個資料集抽 per_dataset 筆（依 split 與 z_spacing 分層：排序後等距取，確保厚薄皆涵蓋）。"""
    parts = []
    rng = np.random.RandomState(seed)
    for ds, g in df.groupby("dataset", sort=True):
        if len(g) <= per_dataset:
            parts.append(g)
            continue
        g = g.assign(_z=g["z_spacing"].astype(float).fillna(0), _r=rng.rand(len(g)))
        g = g.sort_values(["_z", "_r"]).reset_index(drop=True)
        idx = np.unique(np.linspace(0, len(g) - 1, per_dataset).round().astype(int))
        parts.append(g.iloc[idx].drop(columns=["_z", "_r"]))
    import pandas as pd
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------- 工作單元 ----
def make_units(df, cache_root, resume):
    """-> (units, alias_rows, n_skip_existing)
    unit = ("tar", tar_path, [rec...]) 或 ("one", None, [rec])；每個影像（以 img_path 去重）只出現一次，
    owner = ALIAS_OWNER 映射後的資料集；alias_rows：{uid: out_path} 之外的別名記錄。"""
    by_path = {}
    alias = []   # (rec, out_path)
    for rec in df.to_dict("records"):
        out = cache.cache_path(cache_root, rec["dataset"], rec["case_id"])
        key = rec["img_path"]
        if key in by_path:
            alias.append((rec, by_path[key][1]))
            continue
        by_path[key] = (rec, out)
    units_tar = defaultdict(list)
    singles = []
    n_exist = 0
    for key, (rec, out) in by_path.items():
        rec["_out"] = out
        if resume and os.path.exists(out) and os.path.getsize(out) > 0:
            n_exist += 1
            continue
        if rec["img_kind"] == "tar_nifti":
            arch = aio.split_uri(rec["img_path"])[1]
            if aio.is_gz_tar(arch):
                units_tar[arch].append(rec)
                continue
        singles.append(rec)
    units = [("tar", t, sorted(rs, key=lambda r: r["img_path"])) for t, rs in sorted(units_tar.items())]
    units += [("one", None, [r]) for r in singles]
    return units, alias, n_exist


def _record_result(rec, out_path, meta, w, seconds):
    return {"uid": rec["uid"], "dataset": rec["dataset"], "path": out_path, "bytes": w["bytes"],
            "shape": list(w["shape"]), "seconds": round(seconds, 2),
            "orig_spacing": [round(float(x), 3) for x in meta["orig_spacing"]],
            "orig_shape": meta["orig_shape"], "flags": meta["flags"]}


def process_unit(args):
    """在 worker 內處理一個單元；回傳 (done_rows, failed_rows)。"""
    kind, tar, recs, target, cparams = args
    done, failed = [], []

    def run(rec, raw=None):
        t0 = time.time()
        try:
            arr, meta = pp.preprocess_record(rec, target, raw=raw)
            w = cache.write_volume(rec["_out"], arr, meta, **cparams)
            done.append(_record_result(rec, rec["_out"], meta, w, time.time() - t0))
        except pp.Skip as e:
            failed.append({"uid": rec["uid"], "reason": e.reason, "img_path": rec["img_path"]})
        except Exception as e:  # noqa: BLE001
            failed.append({"uid": rec["uid"], "reason": f"error:{type(e).__name__}:{str(e)[:120]}",
                           "img_path": rec["img_path"]})
            traceback.print_exc(file=sys.stderr)

    if kind == "tar":
        want = {aio.split_uri(r["img_path"])[2]: r for r in recs}
        seen = set()
        try:
            for name, data in pp.iter_tar_gz(tar, list(want)):
                seen.add(name)
                run(want[name], raw=data)
        except Exception as e:  # noqa: BLE001
            for n, r in want.items():
                if n not in seen:
                    failed.append({"uid": r["uid"], "reason": f"tar_stream_error:{type(e).__name__}",
                                   "img_path": r["img_path"]})
            return done, failed
        for n, r in want.items():
            if n not in seen:
                failed.append({"uid": r["uid"], "reason": "tar_member_missing", "img_path": r["img_path"]})
    else:
        run(recs[0])
    return done, failed


# -------------------------------------------------------------- tsv 輸出 ----
def _fmt(v):
    import json
    return json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else str(v)


class Tsv:
    def __init__(self, path, cols):
        new = not os.path.exists(path)
        self.f = open(path, "a", buffering=1)
        self.cols = cols
        if new:
            self.f.write("\t".join(cols) + "\n")

    def write(self, row):
        self.f.write("\t".join(_fmt(row.get(c, "")) for c in self.cols) + "\n")

    def close(self):
        self.f.close()


def merge_done(cache_root):
    import pandas as pd
    for d in sorted(glob.glob(os.path.join(cache_root, "*"))):
        if not os.path.isdir(d):
            continue
        parts = [p for p in glob.glob(os.path.join(d, "_done*.tsv"))]
        if not parts:
            continue
        df = pd.concat([pd.read_csv(p, sep="\t", dtype=str) for p in parts], ignore_index=True)
        df = df.drop_duplicates("uid", keep="last")
        tmp = os.path.join(d, "_done.tsv.tmp")
        df.to_csv(tmp, sep="\t", index=False)
        for p in parts:
            if os.path.basename(p) != "_done.tsv":
                os.unlink(p)
        os.replace(tmp, os.path.join(d, "_done.tsv"))
        log("merged", d, len(df))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="最多處理 N 個影像（取篩選後前 N，單元順序）")
    ap.add_argument("--shard", default="0/1", help="i/n：單元依序號 mod n 分配")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--target", type=float, default=1.5)
    ap.add_argument("--chunk", type=int, default=cache.DEFAULT_CHUNK[0])
    ap.add_argument("--cname", default=cache.DEFAULT_CNAME)
    ap.add_argument("--clevel", type=int, default=cache.DEFAULT_CLEVEL)
    ap.add_argument("--sample-per-dataset", type=int, default=0, help="容量估算：每資料集分層抽 N 個")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-val", action="store_true", help="不含 val split")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--merge-done", action="store_true", help="只合併 _done.s*.tsv 後結束")
    a = ap.parse_args()
    if a.merge_done:
        merge_done(a.cache_root)
        return
    si, sn = (int(x) for x in a.shard.split("/"))
    df = read_table(a.index)
    # 同一影像若在任何 manifest 記錄中屬 test／test_locked（例如 ctrate 的 test_locked 在 ctrate_rexg 標 train），一律不快取
    test_paths = set(df.loc[df["split"].isin(["test", "test_locked"]), "img_path"])
    if a.datasets != "all":
        want = [x.strip() for x in a.datasets.split(",") if x.strip()]
        bad = set(want) - set(df["dataset"].unique())
        if bad:
            sys.exit(f"unknown datasets: {sorted(bad)}")
        df = df[df["dataset"].isin(want)]
    sel = select_records(df, include_val=not a.no_val)
    n_before = len(sel)
    sel = sel[~sel["img_path"].isin(test_paths)].reset_index(drop=True)
    if len(sel) != n_before:
        log(f"dropped {n_before - len(sel)} records whose image is test/test_locked under another dataset")
    log(f"manifest {len(df)} -> selected {len(sel)}")
    if a.sample_per_dataset:
        sel = stratified_sample(sel, a.sample_per_dataset, a.seed)
        log("stratified sample:", len(sel))
    # 不可處理者（格式等）先列入 failed，不送 worker
    os.makedirs(a.cache_root, exist_ok=True)
    units, alias, n_exist = make_units(sel, a.cache_root, a.resume)
    units = [u for k, u in enumerate(units) if k % sn == si]
    if a.limit:
        cnt, keep = 0, []
        for u in units:
            if cnt >= a.limit:
                break
            keep.append(u)
            cnt += len(u[2])
        units = keep
    n_img = sum(len(u[2]) for u in units)
    log(f"units {len(units)} images {n_img} (resume-skipped {n_exist}, alias rows {len(alias)}) shard {si}/{sn}")
    if a.dry_run:
        return
    suffix = "" if sn == 1 else f".s{si}"
    outs: dict = {}

    def sink(ds, kind):
        key = (ds, kind)
        if key not in outs:
            os.makedirs(os.path.join(a.cache_root, ds), exist_ok=True)
            outs[key] = Tsv(os.path.join(a.cache_root, ds, f"_{kind}{suffix}.tsv"),
                            DONE_COLS if kind == "done" else FAIL_COLS)
        return outs[key]

    cparams = {"chunk": (a.chunk,) * 3, "cname": a.cname, "clevel": a.clevel}
    work = [(k, t, rs, a.target, cparams) for k, t, rs in units]
    t0 = time.time()
    nd = nf = 0
    nbytes = 0
    ctx = get_context("fork")
    done_by_path = {}
    with ctx.Pool(a.workers, maxtasksperchild=50) as pool:
        for done, failed in pool.imap_unordered(process_unit, work):
            for r in done:
                sink(r["dataset"], "done").write(r)
                done_by_path[r["path"]] = r
                nd += 1
                nbytes += r["bytes"]
            for r in failed:
                ds = r["uid"].split("/", 1)[0]
                sink(ds, "failed").write(r)
                nf += 1
            if (nd + nf) % 50 < len(done) + len(failed) or nd + nf == n_img:
                el = time.time() - t0
                log(f"done {nd} failed {nf}/{n_img}  {el:.0f}s  {nd / max(el, 1e-9):.2f} img/s  {nbytes / 1e9:.2f} GB")
    # 別名資料集：指向同一檔（只記錄已存在或本次完成者）
    for rec, out in alias:
        if out in done_by_path or os.path.exists(out):
            r = done_by_path.get(out)
            row = {"uid": rec["uid"], "path": out, "bytes": os.path.getsize(out),
                   "shape": r["shape"] if r else "", "seconds": 0, "orig_spacing": r["orig_spacing"] if r else "",
                   "orig_shape": r["orig_shape"] if r else "", "flags": "alias"}
            sink(rec["dataset"], "done").write(row)
    for o in outs.values():
        o.close()
    log(f"finished: done {nd} failed {nf}, {nbytes / 1e9:.2f} GB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
