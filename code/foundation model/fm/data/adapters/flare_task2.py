"""FLARE Task2-LaptopSeg adapter。

2026-12-08 實測：<root>/FLARE/Task2-LaptopSeg 只有 manifest.tsv / README，尚無任何影像（未開始下載）。
本模組仍會掃描：若日後下載出現 *.nii.gz（非 .part），就產生影像記錄；偽標註壓縮檔（7z/zip）保持打包，
不列入 label_sources。validation（250：200 hidden + 50 public）→ test_locked / test。
"""
from __future__ import annotations

import os

from . import _abd_common as C

NAME = 'flare_task2'


def _gen(root):
    base = os.path.join(root, 'FLARE', 'Task2-LaptopSeg')
    for sub in C.listdir(base):
        if sub.startswith('_') or sub in ('manifest.tsv',) or sub.startswith('README'):
            continue
        d = os.path.join(base, sub)
        if not os.path.isdir(d):
            continue
        low = sub.lower()
        for fn in C.listdir(d):
            if not fn.endswith('.nii.gz') or not C.is_complete_name(fn):
                continue
            stem = fn[:-len('.nii.gz')]
            stem = stem[:-5] if stem.endswith('_0000') else stem
            if 'val' in low:
                split = 'test_locked' if 'hidden' in low else 'test'
            else:
                split = C.hash_split(stem)
            yield C.record(
                'flare_task2', '%s__%s' % (sub, stem), os.path.join(d, fn), 'nifti', 'abdomen', split,
                label_sources=[], license_flags=['NC'],
                notes='FLARE22 影像（訓練 50 GT + 2000 偽標註）；子資料夾 %s；偽標註在壓縮檔，未解壓不納入' % sub)


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
