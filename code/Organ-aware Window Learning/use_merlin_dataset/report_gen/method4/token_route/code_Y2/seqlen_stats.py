#!/usr/bin/env python3
"""Sequence-length check for the token route data (CPU, tokenizer only): prompt (with the interleaved unit block and
the jsonl cue line = the longest cue form; the gt_dropout cue only drops items), target (+<|im_end|>), total, per split.
Fails (exit 1) when any total exceeds --max-len (= a target would be truncated). Writes <root>/data/seqlen_stats.json.
  python seqlen_stats.py --root <token_route> --tokenizer <Lingshu-7B dir or a copy of its tokenizer files>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from tr_data import chatml_tr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-len", type=int, default=1536)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    root = Path(a.root)
    layout = json.loads((root / "data/unit_layout.json").read_text())
    img_id = tk.convert_tokens_to_ids("<|image_pad|>")
    end = tk("<|im_end|>", add_special_tokens=False)["input_ids"]
    res, bad = {}, 0
    for sp in ("train", "val"):
        P, T = [], []
        for line in open(root / f"data/{sp}.jsonl"):
            r = json.loads(line)
            assert r["split"] == sp
            p = tk(chatml_tr(r["prompt"], layout), add_special_tokens=False)["input_ids"]
            assert sum(x == img_id for x in p) == layout["n_img"]
            P.append(len(p))
            T.append(len(tk(r["target"], add_special_tokens=False)["input_ids"]) + len(end))
        P, T = np.array(P), np.array(T)
        S = P + T
        q = lambda x: {"p50": int(np.percentile(x, 50)), "p95": int(np.percentile(x, 95)),  # noqa: E731
                       "p99": int(np.percentile(x, 99)), "max": int(x.max()), "mean": round(float(x.mean()), 1)}
        res[sp] = {"n": len(S), "prompt": q(P), "target": q(T), "total": q(S), "n_over_max_len": int((S > a.max_len).sum())}
        bad += int((S > a.max_len).sum())
        print(sp, json.dumps(res[sp]), flush=True)
    res["max_len"] = a.max_len
    (root / "data/seqlen_stats.json").write_text(json.dumps(res, indent=1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
