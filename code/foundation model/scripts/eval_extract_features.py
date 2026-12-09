#!/usr/bin/env python
"""INSPECT 凍結編碼器特徵抽取（一次讀取、同時餵多個編碼器，資料只讀一遍）。

  python scripts/eval_extract_features.py --out-dir <dir> \
      --encoder pilot_vitb_20k=/path/encoder_final.pt --encoder rand0=random:0 --encoder rand1=random:1 ...
已存在 <out-dir>/feat_<name>.npz 的編碼器會略過（隨機初始化特徵可跨預訓練版本重用）。
--limit N 只處理前 N 個體積（benchmark；不寫特徵檔，只寫 bench_extract.json）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.eval.encoder_io import load_encoder, parse_encoder_args  # noqa: E402
from fm.eval.features import LAYERS, aggregate, encode_tiles, load_tiles  # noqa: E402
from fm.eval.inspect_data import build_inspect_table  # noqa: E402


class TileDS(torch.utils.data.Dataset):
    def __init__(self, table, crop, stride, max_tiles):
        self.t, self.crop, self.stride, self.max_tiles = table, crop, stride, max_tiles

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        tiles, starts, shape = load_tiles(self.t.path.iloc[i], self.crop, self.stride, self.max_tiles)
        return i, tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--encoder", action="append", required=True)
    ap.add_argument("--index", default="/mnt/shared/p01/Tony/fm_index/ALL.parquet")
    ap.add_argument("--cache-root", default="/mnt/shared/p01/Tony/fm_cache")
    ap.add_argument("--label", default="pe_positive")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--max-tiles", type=int, default=48)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    table, st = build_inspect_table(a.index, a.cache_root, a.label)
    print(json.dumps({"event": "table", **st}, ensure_ascii=False), flush=True)
    table.to_csv(os.path.join(a.out_dir, "inspect_table.csv"), index=False)
    bench = a.limit > 0
    if bench:
        table = table.sample(a.limit, random_state=0).reset_index(drop=True)
    encs = parse_encoder_args(a.encoder)
    todo = {n: s for n, s in encs.items() if bench or not os.path.exists(os.path.join(a.out_dir, f"feat_{n}.npz"))}
    print("encoders to run:", list(todo), "skipped:", [n for n in encs if n not in todo], flush=True)
    if not todo:
        return
    dev = torch.device("cuda")
    models = {n: load_encoder(s).to(dev).eval() for n, s in todo.items()}
    feats = {n: np.zeros((len(table), len(LAYERS), 2, 768), np.float32) for n in todo}
    ntile = np.zeros(len(table), np.int32)
    dl = torch.utils.data.DataLoader(TileDS(table, a.crop, a.stride, a.max_tiles), batch_size=None, shuffle=False,
                                     num_workers=a.workers, prefetch_factor=4, persistent_workers=False)
    t0, nt, wait, tl = time.time(), 0, 0.0, time.time()
    gpu_busy = 0.0
    for k, (i, tiles) in enumerate(dl):
        wait += time.time() - tl
        tg = time.time()
        for n, m in models.items():
            feats[n][i] = aggregate(encode_tiles(m, tiles, dev, a.chunk)).cpu().numpy()
        torch.cuda.synchronize()
        gpu_busy += time.time() - tg
        ntile[i] = tiles.shape[0]
        nt += tiles.shape[0]
        tl = time.time()
        if (k + 1) % 200 == 0 or k + 1 == len(table):
            el = time.time() - t0
            print(json.dumps({"event": "progress", "vol": k + 1, "of": len(table), "tiles": nt, "elapsed_s": round(el),
                              "vol_per_s": round((k + 1) / el, 2), "tile_enc_per_s": round(nt * len(models) / el, 1),
                              "gpu_busy_frac": round(gpu_busy / el, 3), "data_wait_frac": round(wait / el, 3)}), flush=True)
    el = time.time() - t0
    summ = {"volumes": len(table), "tiles": int(nt), "encoders": list(todo), "elapsed_s": round(el, 1),
            "vol_per_s": round(len(table) / el, 3), "tile_encodes_per_s": round(nt * len(models) / el, 1),
            "gpu_busy_frac": round(gpu_busy / el, 3), "data_wait_frac": round(wait / el, 3), "workers": a.workers}
    print(json.dumps({"event": "done", **summ}), flush=True)
    if bench:
        json.dump(summ, open(os.path.join(a.out_dir, "bench_extract.json"), "w"), indent=1)
        return
    for n in todo:
        np.savez(os.path.join(a.out_dir, f"feat_{n}.npz"), uid=table.uid.values, feats=feats[n], ntile=ntile,
                 enc_spec=todo[n], layers=np.array(LAYERS))
        print("saved", n, flush=True)
    json.dump(summ, open(os.path.join(a.out_dir, "extract_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
