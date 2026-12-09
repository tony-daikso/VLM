#!/usr/bin/env python
"""AMOS22 探針的「翻轉增強」影響評估：以 monkeypatch 把 AmosCropDS 的 flip 預設改為 --flip 值，其餘完全沿用
scripts/eval_seg_train.py（不修改既有檔與既有結果）。用法同 eval_seg_train.py，另加 --flip 0/1（必須放在最前面）。
  python scripts/m3_flip_ablation.py --flip 0 --encoder vitb_100k=... --mode frozen --seed 0 --iters 2000 --table ... --out-dir ...
"""
import functools
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
assert sys.argv[1] == "--flip"
flip = bool(int(sys.argv[2]))
del sys.argv[1:3]
import fm.eval.seg as S  # noqa: E402

S.AmosCropDS = functools.partial(S.AmosCropDS, flip=flip)
print(f"[flip_ablation] AmosCropDS flip={flip}", flush=True)
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_seg_train.py"), run_name="__main__")
