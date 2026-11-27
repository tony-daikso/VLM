#!/usr/bin/env python3
"""probe_tokens / P_gt step (c) staging (CT-rate): the step-(c) subset of the P_gt Pillar store (same layout as
pack_pillar.py, so p_arm.PillarStore reads it unchanged) + prompt-only jsonl (case_id, split, prompt; no target / report
text) from improve/data_v2_nounit, in subset order (val first, then train)."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--data", required=True, help="improve/data_v2_nounit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="dry run: first N subset cases (val, then train)")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "store").mkdir(parents=True, exist_ok=True)
    c = np.load(a.cases, allow_pickle=True)
    sub = np.where(c["subset"])[0]
    sub = sub[np.argsort(c["split"][sub] != "val", kind="stable")]
    if a.limit:
        sub = np.concatenate([sub[:a.limit // 2], sub[c["split"][sub] == "train"][:a.limit - a.limit // 2]])
    ids, rows = c["ids"][sub], c["store_row"][sub]
    src_ids = (Path(a.store) / "ids.txt").read_text().split()
    assert all(src_ids[r] == i for r, i in zip(rows, ids))
    (out / "store/ids.txt").write_text("\n".join(ids) + "\n")
    n = len(ids)
    for k in ("grid16", "units", "uinfo", "zvalid", "done"):
        s = np.load(Path(a.store) / f"{k}.npy", mmap_mode="r")
        d = open_memmap(out / f"store/{k}.npy", mode="w+", dtype=s.dtype, shape=(n,) + s.shape[1:])
        for j in range(0, n, 256):
            d[j:j + 256] = s[rows[j:j + 256]]
        d.flush()
        del d
        print(k, "done", flush=True)
    want = set(ids)
    got = {}
    for sp in ("train", "val"):
        for line in open(Path(a.data) / f"{sp}.jsonl"):
            r = json.loads(line)
            if r["case_id"] in want:
                assert r["split"] == sp
                got[r["case_id"]] = {"case_id": r["case_id"], "split": sp, "prompt": r["prompt"]}
    assert len(got) == n, (len(got), n)
    with open(out / "prompts.jsonl", "w") as f:
        for i in ids:
            f.write(json.dumps(got[i]) + "\n")
    print(f"staged {n} cases ({int((c['split'][sub] == 'val').sum())} val)", flush=True)


if __name__ == "__main__":
    main()
