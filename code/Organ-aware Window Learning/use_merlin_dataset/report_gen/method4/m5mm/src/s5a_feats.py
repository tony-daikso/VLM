#!/usr/bin/env python3
"""S5a (CPU): feat5/main/<id>.npz (tok fp16 [914,448], mask) -> pooled block features, one part file per shard.
Each slot = masked mean of tokens (see s5_common.build_blocks).  Output <out>/part_<i>of<N>.npz:
  ids str[n], X fp16 [n, n_slots, 448], present bool [n, n_slots]   (slot present = any token valid)
plus <out>/blocks.json (block -> slot start/count, slot names) written once, md5 of token_meta recorded.
usage: s5a_feats.py --shard i/N [--ids-file F] [--out DIR]     (ids = lists/ids_trval.txt whitelist, ids[i::N])"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s5_common import D, M5, block_layout, build_blocks, md5, whitelist  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(M5)); ap.add_argument("--shard", required=True)
    ap.add_argument("--ids-file", default=None, help="subset of the whitelist (smoke test); must be inside ids_trval.txt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root); out = Path(a.out or root / "oof5/s5feat"); out.mkdir(parents=True, exist_ok=True)
    ids, sp = whitelist(root)
    if a.ids_file:
        sub = [l.strip() for l in open(a.ids_file) if l.strip()]
        assert set(sub) <= set(ids), "ids-file not within the train/val whitelist"
        ids = sub
    i, n = map(int, a.shard.split("/")); ids = ids[i::n]
    meta = pd.read_csv(root / "feat5/token_meta.csv"); assert len(meta) == 914
    blocks = build_blocks(meta); lay, S = block_layout(blocks)
    bj = out / "blocks.json"
    info = {"token_meta_md5": md5(root / "feat5/token_meta.csv"), "n_slots": S,
            "blocks": {k: {"start": v[0], "n": v[1], "slots": [s for s, _ in dict(blocks)[k]]} for k, v in lay.items()}}
    if bj.exists():
        assert json.load(open(bj))["token_meta_md5"] == info["token_meta_md5"], "token_meta changed under an existing s5feat dir"
    else:
        bj.write_text(json.dumps(info, indent=1))
    slots = [(idx) for _, sl in blocks for _, idx in sl]
    X = np.zeros((len(ids), S, D), np.float16); P = np.zeros((len(ids), S), bool); t0 = time.time()
    for r, cid in enumerate(ids):
        z = np.load(root / f"feat5/main/{cid}.npz"); tok = z["tok"].astype(np.float32); m = z["mask"]
        assert tok.shape == (914, D) and np.isfinite(tok).all()
        for s, idx in enumerate(slots):
            mk = m[idx]; k = int(mk.sum())
            if k:
                X[r, s] = (tok[idx][mk].sum(0) / k).astype(np.float16); P[r, s] = True
        if r % 200 == 0:
            print(f"shard {a.shard}: {r}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    tmp = out / f"part_{i}of{n}.tmp.npz"
    np.savez(tmp, ids=np.array(ids), X=X, present=P)
    tmp.rename(out / f"part_{i}of{n}.npz")
    print(f"done shard {a.shard}: n={len(ids)} slots={S} present_rate={P.mean():.3f} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
