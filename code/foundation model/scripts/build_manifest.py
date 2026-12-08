#!/usr/bin/env python
"""建 manifest。

  python scripts/build_manifest.py --datasets all --out DIR --workers 16 [--hu-sample 100] [--limit N] [--resume]

流程（所有資料集共用一個行程池，工作項目：tar.gz 分組 > 一般 chunk > HU 抽樣）：
  1. 逐資料集列舉 adapter 記錄並驗證契約；
  2. 依來源分工：
       - tar.gz（AbdomenAtlas、PanTS）：每個 tar 一個工作項目，對該 tar 做「一次」循序串流，
         遇到目標成員只讀前 16 KB（不寫暫存檔），並記錄成員 offset；全部目標找到即提前結束；
         每個 tar 的結果存 DIR/_partial/，--resume 時直接沿用（8 小時作業中斷可續跑）；
       - 其餘（直接檔案、zip://、未壓縮 tar://、rar://、dicom_dir）：每 64 筆一個 chunk；
  3. --hu-sample N：只對「直接檔案」的 nifti 與 npz 各抽 N 筆算 HU；壓縮檔內影像在 qc_notes 標 hu_not_sampled；
  4. 每個資料集完成即寫 <name>.parquet(.jsonl.gz)、<name>.qc.json、<name>.hu.tsv；
  5. 全部完成後合併 ALL、跨資料集重複候選 dup_candidates.parquet、summary.md。
--resume：已有表格的資料集直接略過；tar.gz 的部分結果沿用。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import os
import pickle
import pkgutil
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fm.data import archive_io as aio  # noqa: E402
from fm.data import dedup, qc, schema  # noqa: E402
from fm.data import nifti_utils as nu  # noqa: E402

CHUNK = 64
TAR_HEAD = aio.HEAD_READ


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- registry --
def adapter_modules():
    import fm.data.adapters as pkg
    return sorted(m.name for m in pkgutil.iter_modules(pkg.__path__) if not m.name.startswith("_"))


def load_registry():
    try:
        import yaml
        with open(os.path.join(ROOT, "configs/data/datasets.yaml")) as f:
            return [k for k in yaml.safe_load(f)["datasets"] if "*" not in k]
    except Exception:  # noqa: BLE001
        return []


def expand_names(arg: str):
    avail = adapter_modules()
    if arg == "all":
        reg = [n for n in load_registry() if n in avail]
        return reg + [a for a in avail if a not in reg]
    out = []
    for n in [x for x in arg.split(",") if x]:
        out += [a for a in avail if a.startswith(n[:-1])] if n.endswith("*") else [n]
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------ workers --
def _fail(rec, note):
    out = dict(rec)
    for k, v in schema.CORE_FIELDS.items():
        out.setdefault(k, v)
    out["orient_flag"] = "unreadable"
    out["qc_notes"] = note
    return out


def _tar_group(ds, tar, items, partial_path, resume):
    """items: [(idx, rec)]；對 tar.gz 串流一次。回傳 [(idx, annotated)]。"""
    t0 = time.time()
    if resume and partial_path and os.path.exists(partial_path):
        try:
            with open(partial_path, "rb") as f:
                saved = pickle.load(f)
            if set(saved) == {i for i, _ in items}:
                return [(i, saved[i]) for i, _ in items], {"cached": True, "seconds": 0.0}
        except Exception:  # noqa: BLE001
            pass
    targets: dict = {}
    for i, r in items:
        targets.setdefault(aio.split_uri(r["img_path"])[2], []).append((i, r))
    found, err, nbytes = {}, None, 0
    try:
        for name, off, size, head in aio.stream_tar_gz(tar, list(targets), TAR_HEAD):
            for i, r in targets[name]:
                found[i] = qc.annotate_record(r, head=head, member=(off, size))
    except Exception as e:  # noqa: BLE001
        err = type(e).__name__
    res = []
    for i, r in items:
        res.append((i, found[i] if i in found else
                    _fail(r, "tar_gz_stream_error:" + err if err else "tar_member_not_found")))
    if partial_path and err is None:
        tmp = partial_path + ".tmp"
        os.makedirs(os.path.dirname(partial_path), exist_ok=True)
        with open(tmp, "wb") as f:
            pickle.dump({i: r for i, r in res}, f)
        os.replace(tmp, partial_path)
    return res, {"cached": False, "seconds": time.time() - t0, "found": len(found), "n": len(items), "err": err}


def run_task(task):
    kind = task[0]
    try:
        if kind == "chunk":
            _, ds, items = task
            return ("chunk", ds, [(i, qc.annotate_record(r)) for i, r in items], None)
        if kind == "tar":
            _, ds, tar, items, partial, resume = task
            res, meta = _tar_group(ds, tar, items, partial, resume)
            return ("tar", ds, res, dict(meta, tar=os.path.basename(tar)))
        if kind == "hu":
            _, ds, uid, path, k, n = task
            s = nu.hu_sample_npz(path, n) if k == "npz" else nu.hu_sample_stats(path, n_slices=n)
            s["uid"] = uid
            return ("hu", ds, s, None)
    except Exception as e:  # noqa: BLE001  防止單一工作項目讓整個作業中斷
        if kind in ("chunk", "tar"):
            items = task[2] if kind == "chunk" else task[3]
            return (kind, task[1], [(i, _fail(r, "worker_error:" + type(e).__name__)) for i, r in items],
                    {"err": type(e).__name__})
        return ("hu", task[1], {"uid": task[2], "ok": False, "hu_ok": False, "reasons": "worker_error"}, None)
    raise ValueError(kind)


# ---------------------------------------------------------------- enumerate --
def enumerate_dataset(name, args):
    try:
        mod = importlib.import_module(f"fm.data.adapters.{name}")
    except ModuleNotFoundError as e:
        if e.name and e.name.startswith("fm.data.adapters"):
            return None, [], "missing_adapter"
        raise
    lim = args.limit or None
    it = mod.iter_records(root=None, limit=lim)
    if lim:
        it = itertools.islice(it, lim)
    recs, bad = [], []
    for r in it:
        e = schema.validate_record(r)
        if e:
            bad.append((r.get("case_id"), e))
            continue
        recs.append(schema.normalize_record(r))
    return recs, bad, "ok"


_GZ_CACHE: dict = {}


def tar_gz_archive(img_path):
    """若 img_path 是 tar.gz 內成員，回傳 tar 路徑，否則 None。"""
    if not img_path.startswith("tar://"):
        return None
    arch = aio.split_uri(img_path)[1]
    if arch not in _GZ_CACHE:
        _GZ_CACHE[arch] = aio.is_gz_tar(arch)
    return arch if _GZ_CACHE[arch] else None


# ----------------------------------------------------------------- finalize --
def pct(a, qs=(1, 5, 25, 50, 75, 95, 99)):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    if len(a) == 0:
        return {}
    return {f"p{q}": round(float(np.percentile(a, q)), 3) for q in qs}


def _note_tokens(series, top=8):
    c = Counter()
    for s in series.fillna(""):
        for t in str(s).split(";"):
            t = t.strip()
            if t:
                c[t.split("=")[0].split("(")[0]] += 1
    return dict(c.most_common(top))


def finalize_dataset(name, st, out_dir):
    base = os.path.join(out_dir, name)
    recs = [st["done"][i] for i in sorted(st["done"])]
    df = schema.records_to_df(recs)
    path = schema.write_table(df, base)
    hu_rows = st["hu"]
    if hu_rows:
        pd.DataFrame(hu_rows).to_csv(base + ".hu.tsv", sep="\t", index=False)
    leak = qc.check_leakage(df) if len(df) else {"ok": True}
    zs = df["z_spacing"].astype(float)
    ps = [float(np.mean(p)) for p in df["plane_spacing"] if p is not None and not isinstance(p, float)] if len(df) else []
    hu_bad = [h for h in hu_rows if not h.get("hu_ok")]
    notes = df["notes"].fillna("").astype(str)
    prov = Counter()
    nlabeled = 0
    for ls in df["label_sources"]:
        if ls:
            nlabeled += 1
        for d in ls or []:
            prov[f"{d.get('kind')}:{d.get('provenance')}"] += 1
    lic = Counter()
    for f in df["license_flags"]:
        for x in f or []:
            lic[x] += 1
    summ = {
        "dataset": name, "n": int(len(df)), "n_invalid_records": len(st["bad"]), "invalid_examples": st["bad"][:5],
        "orient_flag": df["orient_flag"].value_counts().to_dict(),
        "z_spacing_pct": pct(zs), "plane_spacing_pct": pct(ps),
        "axcodes": df["axcodes"].value_counts().head(8).to_dict(),
        "hu_sampled": len(hu_rows), "hu_abnormal": len(hu_bad),
        "hu_abnormal_reasons": pd.Series([h.get("reasons", "") for h in hu_bad]).value_counts().head(8).to_dict() if hu_bad else {},
        "leakage": {k: v for k, v in leak.items() if k != "cross_dataset_patient_overlap"},
        "split_counts": df["split"].value_counts().to_dict(),
        "license_counts": dict(lic), "provenance_counts": dict(prov), "n_with_label_sources": nlabeled,
        "notes_dup_group": int(notes.str.contains("dup_group=").sum()),
        "notes_dup_of": int(notes.str.contains("dup_of=").sum()),
        "notes_src": int(notes.str.contains(r"(?:^|[;\s])src=", regex=True).sum()),
        "range_inferred": int(notes.str.contains("range_inferred").sum()),
        "qc_note_tokens": _note_tokens(df["qc_notes"], 12),
        "table": os.path.basename(path), "seconds": round(time.time() - st["t0"]),
    }
    with open(base + ".qc.json", "w") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1, default=str)
    log(f"[{name}] done: n={len(df)} orient={summ['orient_flag']} hu={len(hu_rows)}")


def _fmt_pct(d, keys=("p5", "p50", "p95")):
    return "/".join(str(d.get(k)) for k in keys) if d else "-"


def write_summary(out_dir, names, status, args):
    L = ["# Manifest summary", f"generated {time.strftime('%F %T')}；--hu-sample {args.hu_sample}；--limit {args.limit}", "",
         "## 各資料集", "",
         "| dataset | n | orient_flag | z 厚度 p5/p50/p95 | 平面 spacing p5/p50/p95 | HU 異常/抽樣 | leakage | 狀態 |",
         "|---|---|---|---|---|---|---|---|"]
    frames, qj = [], {}
    for n in names:
        p = os.path.join(out_dir, n + ".qc.json")
        if os.path.exists(p):
            s = json.load(open(p))
            qj[n] = s
            lk = s["leakage"]
            L.append(f"| {n} | {s['n']} | {s['orient_flag']} | {_fmt_pct(s['z_spacing_pct'])} | "
                     f"{_fmt_pct(s['plane_spacing_pct'])} | {s['hu_abnormal']}/{s['hu_sampled']} | "
                     f"{'OK' if lk.get('ok') else 'CONFLICT ' + str({k: v for k, v in lk.items() if k.startswith('n_')})} | "
                     f"{status.get(n, 'ok')} |")
            frames.append(schema.read_table(schema.find_table(os.path.join(out_dir, n))))
        else:
            L.append(f"| {n} | - | - | - | - | - | - | {status.get(n, '?')} |")
    L += ["", "## split / license_flag / label provenance 筆數", "",
          "| dataset | split | license_flags | label provenance（kind:provenance 的標註來源數） | 有標註的影像數 |",
          "|---|---|---|---|---|"]
    for n, s in qj.items():
        L.append(f"| {n} | {s['split_counts']} | {s['license_counts'] or '-'} | {s['provenance_counts'] or '-'} | "
                 f"{s['n_with_label_sources']} |")
    L += ["", "## HU 異常與 qc_notes（前幾名 token）", ""]
    for n, s in qj.items():
        extra = []
        if s["hu_abnormal_reasons"]:
            extra.append(f"HU 異常原因 {s['hu_abnormal_reasons']}")
        extra.append(f"qc_notes {s['qc_note_tokens'] or '-'}")
        if s.get("range_inferred"):
            extra.append(f"**清單為 range_inferred（未驗證）{s['range_inferred']} 筆**")
        L.append(f"- {n}：" + "；".join(extra))
    if frames:
        df = pd.concat(frames, ignore_index=True)
        allp = schema.write_table(df, os.path.join(out_dir, "ALL"))
        lk = qc.check_leakage(df)
        L += ["", f"## 合併 ALL（{len(df)} 筆）-> {os.path.basename(allp)}", "",
              f"- leakage ok: {lk['ok']}；patient/split 衝突 {lk['n_patient_split_conflicts']}；"
              f"license/split 衝突 {lk['n_license_split_conflicts']}；重複 uid {lk['n_duplicate_uid']}；"
              f"跨資料集同 patient_id {lk['cross_dataset_patient_overlap']['n']}（僅參考）",
              f"- orient_flag（全部）：{df['orient_flag'].value_counts().to_dict()}",
              f"- split（全部）：{df['split'].value_counts().to_dict()}"]
        cpath, ds_ = dedup.write_candidates(df, out_dir)
        L += ["", "## 跨資料集重複候選（dup_candidates，只標記不刪除）", "",
              "指紋（shape／spacing／dtype／affine 四捨五入）相同或 notes 標示重疊者；指紋相同不保證是同一影像，僅為「候選」。", "",
              f"- 檔案：{os.path.basename(cpath)}；候選列數 {ds_['candidate_rows']}；各依據的群組數 {ds_['groups_by_basis']}",
              f"- header 指紋：{ds_['header_fp_groups']} 群、{ds_['header_fp_records']} 筆",
              f"- notes dup_group：{ds_['notes_dup_group_records']} 筆（{ds_['notes_dup_group_groups']} 群）；"
              f"dup_of：{ds_['notes_dup_of_records']} 筆（{ds_['notes_dup_of_groups']} 群，目標不在 manifest 的 "
              f"{ds_['notes_dup_of_target_missing_records']} 筆）；src：{ds_['notes_src_records']} 筆 {ds_['notes_src_values']}"]
    miss = [n for n in names if status.get(n) in ("missing_adapter",)]
    empty = [n for n in names if status.get(n) == "empty"]
    if miss:
        L += ["", "## 缺少 adapter（已跳過）", ", ".join(miss)]
    if empty:
        L += ["", "## adapter 無記錄（資料未下載或未解壓，未寫表格）", ", ".join(empty)]
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")


# --------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--hu-sample", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = expand_names(args.datasets)
    status: dict = {}
    states: dict = {}
    t_start = time.time()

    # 1. 列舉
    for n in names:
        if args.resume and schema.find_table(os.path.join(args.out, n)):
            status[n] = "skipped_resume"
            log(f"[{n}] resume: exists, skip")
            continue
        t0 = time.time()
        recs, bad, stt = enumerate_dataset(n, args)
        if stt != "ok":
            status[n] = stt
            log(f"[{n}] adapter missing, skip")
            continue
        log(f"[{n}] {len(recs)} records ({len(bad)} invalid) enumerated in {time.time() - t0:.0f}s")
        if bad:
            log(f"[{n}] invalid examples: {bad[:3]}")
        if not recs:
            status[n] = "empty"
            continue
        status[n] = "ok"
        states[n] = {"recs": recs, "bad": bad, "done": {}, "hu": [], "t0": t0, "left": 0, "ntar": 0, "ntar_done": 0}

    # 2. 工作項目
    tar_tasks, other_tasks = [], []
    for n, st in states.items():
        groups: dict = {}
        plain = []
        for i, r in enumerate(st["recs"]):
            t = tar_gz_archive(r["img_path"]) if r["img_kind"] == "tar_nifti" else None
            if t:
                groups.setdefault(t, []).append((i, r))
            else:
                plain.append((i, r))
        for tar, items in groups.items():
            partial = os.path.join(args.out, "_partial", f"{n}__{hashlib.md5(tar.encode()).hexdigest()[:10]}.pkl")
            try:
                sz = os.path.getsize(tar)
            except OSError:
                sz = 0
            tar_tasks.append((sz, ("tar", n, tar, items, partial, args.resume)))
            st["left"] += 1
            st["ntar"] += 1
        for k in range(0, len(plain), CHUNK):
            other_tasks.append(("chunk", n, plain[k:k + CHUNK]))
            st["left"] += 1
        if args.hu_sample:
            cand = [r for r in st["recs"] if r["img_kind"] in ("nifti", "npz") and "://" not in r["img_path"]]
            rng = random.Random(0)
            for r in rng.sample(cand, min(args.hu_sample, len(cand))):
                other_tasks.append(("hu", n, r["uid"], r["img_path"], r["img_kind"], 16))
                st["left"] += 1
    tar_tasks.sort(key=lambda x: -x[0])
    tasks = [t for _, t in tar_tasks] + other_tasks
    log(f"tasks: {len(tar_tasks)} tar.gz streams (parallel, one process per tar), "
        f"{len(other_tasks)} chunk/HU tasks; workers={args.workers}")

    # 3. 執行
    if tasks:
        with Pool(args.workers) as pool:
            for kind, ds, payload, meta in pool.imap_unordered(run_task, tasks, chunksize=1):
                st = states[ds]
                if kind == "hu":
                    st["hu"].append(payload)
                else:
                    for i, r in payload:
                        st["done"][i] = r
                    if kind == "tar":
                        st["ntar_done"] += 1
                        log(f"[{ds}] tar {st['ntar_done']}/{st['ntar']} {meta.get('tar')} "
                            f"found={meta.get('found')}/{meta.get('n')} {meta.get('seconds', 0):.0f}s"
                            f"{' cached' if meta.get('cached') else ''}{' ERR ' + str(meta.get('err')) if meta.get('err') else ''}")
                st["left"] -= 1
                if st["left"] == 0:
                    finalize_dataset(ds, st, args.out)
                    states[ds] = {"done_flag": True}
    log(f"all datasets processed in {time.time() - t_start:.0f}s; writing summary")
    write_summary(args.out, names, status, args)
    log("done; summary:", os.path.join(args.out, "summary.md"))


if __name__ == "__main__":
    main()
