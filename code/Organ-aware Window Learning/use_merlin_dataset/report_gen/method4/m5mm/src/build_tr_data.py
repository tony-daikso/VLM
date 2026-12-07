#!/usr/bin/env python3
"""Token route (X1 / X2 / X3) dataset builder. Train + val only; a test row is refused.

5 MM REDO (m5mm): copy of token_route/build_tr_data.py; only the M4 default path (env M5_M4, default <M5_ROOT>/m4_5mm), the docstring
shapes and the sys.path (m4lib next to this file) changed. Layout comes from features/token_meta.csv, so 914 tokens need no logic change.
Inputs (m4_5mm folder on taipei1; features/ is a symlink to feat5/):
  <m4>/data/{train,val}.jsonl            U-gt / T-gt rows (prompt with "<image>" line, 14-class cue line, measurement
                                         line, tagged target lines) -- prompts copied unchanged
  <m4>/inputs/targets_v2/targets_*.jsonl report status per disease (pos / neg / uncertain / not_mentioned)
  <m4>/unit_labels/unit_labels_*.jsonl   per-kidney hydronephrosis, per-vertebra fracture (build_unit_labels.py)
  <m4>/features/token_meta.csv, <m4>/features/main/<id>.npz (tok [914,448] fp16 + mask)
  <m4>/cue/cue_gt.json                   train labels / pools for the gt_dropout cue (copied)
Outputs (<out>):
  data/train.jsonl, data/val.jsonl   rows: case_id, split, feature_path (relative to <out>), n_valid, prompt, target,
                                     target_diseases, line_pos (1 = target line whose tags include a disease the report
                                     calls positive; X3 weights), aux ([unit, disease, 0/1, source] with source 0 unit
                                     label, 1 case label, 2 case label of a non-vertebral bone unit; X2 / X3 heads)
  data/unit_layout.json              tr_units.build_layout output (+ md5 of the token_meta it was built from)
  data/token_meta_unit.csv           token_meta rows in unit order (tok = new index)
  data/cue_gt.json                   copy
  data/build_stats.json              counts (rows, aux labels per unit / disease, positive lines, prompt checks)
  features/<id>.npz                  tok [914,448] fp16 + mask [914] bool, rows in unit order (= old tok[order]);
                                     identical bytes to the old npz up to the permutation (pooling is learned, so
                                     there is nothing smaller to store)
usage (taipei1):
  python build_tr_data.py --out $M5_ROOT/m4_5mm/tr [--workers 6]   (NOT token_route/: that folder holds the old thin / C10 data)
  [--no-features] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "m4lib"):
    sys.path.insert(0, str(p))
from m4_common import ATTR_PREFIX, DISEASES, GRADE_PREFIX, TAG_RE, UNIT_PREFIX  # noqa: E402
from tr_units import build_layout  # noqa: E402

M4 = os.environ.get("M5_M4", os.path.join(os.environ.get("M5_ROOT", "/mnt/home/tony.tu/Tony/merlin_m4"), "m4_5mm"))
SRC = {"unit": 0, "case": 1, "case_bone": 2}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def line_positive(line, status):
    m = TAG_RE.match(line)
    if not m:
        return 0
    return int(any(status.get(t.strip()) == "pos" for t in m.group(1).split(",")))


def aux_triplets(layout, status, unit_lab):
    """status: {disease: report status}; unit_lab: {"group/unit": {disease_index: 0/1}} (unit_labels row)."""
    out = []
    for ui, u in enumerate(layout["units"]):
        for d, src in u["aux"].items():
            di = DISEASES.index(d)
            if src == "unit":
                vals = {unit_lab.get(m, {}).get(di) for m in u["members"]} - {None}
                if len(vals) > 1:
                    raise SystemExit(f"unit {u['key']}: members disagree on {d}")
                y = vals.pop() if vals else None
            else:
                st = status.get(d)
                y = 1 if st == "pos" else 0 if st == "neg" else None
            if y is not None:
                out.append([ui, di, int(y), SRC[src]])
    return out


def write_feature(job):
    src, dst, order = job
    if os.path.exists(dst):
        return 0
    z = np.load(src)
    tok, mask = z["tok"], z["mask"]
    assert tok.shape == (len(order), 448) and tok.dtype == np.float16 and mask.shape == (len(order),)
    tmp = dst + ".tmp.npz"
    np.savez(tmp, tok=tok[order], mask=mask[order].astype(bool))
    os.replace(tmp, dst)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m4", default=M4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--q-small", type=int, default=2)
    ap.add_argument("--q-large", type=int, default=3)
    ap.add_argument("--large-from", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-features", action="store_true", help="jsonl / layout only")
    ap.add_argument("--limit", type=int, default=0, help="first N rows per split (debug)")
    ap.add_argument("--overwrite", action="store_true", help="allow writing into an <out> that already has data/train.jsonl")
    a = ap.parse_args()
    m4, out = Path(a.m4), Path(a.out)
    if (out / "data/train.jsonl").exists() and not a.overwrite:   # 5 MM REDO guard: token_route/ on taipei1 holds other sessions' data
        raise SystemExit(f"{out}/data/train.jsonl exists; pick a fresh --out (e.g. $M5/m4_5mm/tr) or pass --overwrite")
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "features").mkdir(parents=True, exist_ok=True)

    meta_p = m4 / "features/token_meta.csv"
    meta = sorted(csv.DictReader(open(meta_p)), key=lambda r: int(r["tok"]))
    lay = build_layout(meta, a.q_small, a.q_large, a.large_from)
    lay["token_meta_md5"] = md5(meta_p)
    order = lay["order"]
    with open(out / "data/token_meta_unit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tok", "orig_tok", "unit_key", "group", "unit", "region", "window", "pool"])
        w.writeheader()
        u_of = {}
        for ui, u in enumerate(lay["units"]):
            for i in range(u["start"], u["end"]):
                u_of[i] = u["key"]
        for i, o in enumerate(order):
            r = meta[o]
            w.writerow({"tok": i, "orig_tok": o, "unit_key": u_of[i], "group": r["group"], "unit": r["unit"],
                        "region": r["region"], "window": r["window"], "pool": r["pool"]})
    (out / "data/unit_layout.json").write_text(json.dumps(lay, indent=1))
    shutil.copy(m4 / "cue/cue_gt.json", out / "data/cue_gt.json")

    stats = {"layout": {"n_units": lay["n_units"], "n_img": lay["n_img"]}, "inputs_md5": {}}
    jobs = []
    for sp in ("train", "val"):
        src_rows = read_jsonl(m4 / f"data/{sp}.jsonl")
        tg = {r["case_id"]: r for r in read_jsonl(m4 / f"inputs/targets_v2/targets_{sp}.jsonl")}
        ul = {r["case_id"]: r for r in read_jsonl(m4 / f"unit_labels/unit_labels_{sp}.jsonl")}
        for p in (m4 / f"data/{sp}.jsonl", m4 / f"inputs/targets_v2/targets_{sp}.jsonl",
                  m4 / f"unit_labels/unit_labels_{sp}.jsonl"):
            stats["inputs_md5"][str(p)] = md5(p)
        st = Counter()
        aux_n = defaultdict(Counter)
        with open(out / f"data/{sp}.jsonl", "w") as f:
            for k, r in enumerate(src_rows):
                if a.limit and k >= a.limit:
                    break
                if r["split"] != sp:
                    raise SystemExit(f"row split {r['split']} in {sp}.jsonl (test is locked)")
                cid = r["case_id"]
                pr = r["prompt"]
                if any(l.startswith((UNIT_PREFIX, GRADE_PREFIX, ATTR_PREFIX)) for l in pr.split("\n")):
                    raise SystemExit(f"{cid}: prompt has a unit / grade / attribute line (A+ additions not allowed)")
                assert pr.split("\n").count("<image>") == 1, cid
                status = {d: (v or {}).get("status") for d, v in (tg[cid].get("diseases") or {}).items()}
                unit_lab = {key: dict(map(tuple, pairs)) for key, pairs in ul[cid]["units"].items()}
                lines = r["target"].split("\n")
                line_pos = [line_positive(l, status) for l in lines]
                aux = aux_triplets(lay, status, unit_lab)
                for ui, di, y, s in aux:
                    aux_n[f"{lay['units'][ui]['key']}:{DISEASES[di]}"][y] += 1
                st["rows"] += 1
                st["lines"] += len(lines)
                st["pos_lines"] += sum(line_pos)
                st["rows_with_pos_line"] += int(any(line_pos))
                st["untagged_lines"] += sum(1 for l in lines if not TAG_RE.match(l))
                rel = f"features/{cid}.npz"
                row = {"case_id": cid, "split": sp, "feature_path": rel, "n_valid": r.get("n_valid"),
                       "prompt": pr, "target": r["target"], "target_diseases": r.get("target_diseases"),
                       "line_pos": line_pos, "aux": aux}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                jobs.append((str(m4 / "features/main" / r["feature_path"].split("/features/main/")[-1]),
                             str(out / rel), order))
        stats[sp] = dict(st)
        stats[f"aux_{sp}"] = {k: {"pos": v[1], "neg": v[0]} for k, v in sorted(aux_n.items())}
        print(sp, dict(st), flush=True)
    (out / "data/build_stats.json").write_text(json.dumps(stats, indent=1))

    if a.no_features:
        return
    t0, n_new = time.time(), 0
    with Pool(a.workers, initializer=os.nice, initargs=(10,)) as pool:
        for i, k in enumerate(pool.imap_unordered(write_feature, jobs, chunksize=16)):
            n_new += k
            if (i + 1) % 2000 == 0 or i + 1 == len(jobs):
                print(f"features {i + 1}/{len(jobs)} new {n_new} {time.time() - t0:.0f}s", flush=True)
    print("done", out)


if __name__ == "__main__":
    main()
