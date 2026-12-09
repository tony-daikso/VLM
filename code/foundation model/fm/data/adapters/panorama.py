"""PANORAMA（Zenodo 13715870，CC BY-NC 4.0）adapter。

2026-12-09：batch_1..4.zip 皆完整（約 49 GB／片，zipfile 可開啟；共 2,238 位 PDAC 研究病患 + MSD 194 + NIH 80 的 CT）。
zip 內成員是 <patient>_<exam>_0000.nii.gz（batch_3／4 另帶 batch_N/ 前綴）；每個成員 = 一個 CT。
標註（胰臟病灶 mask）不在這四個 zip，不列入 label_sources。
MSD（Task07 pancreas）與 NIH Pancreas-CT 的子集與 msd 資料集重疊 → 由 pool 的 fingerprint 去重處理。
切分：以 case_id 雜湊（無官方切分）。
"""
from __future__ import annotations

import os

from . import _abd_common as C

NAME = 'panorama'


def _gen(root):
    base = os.path.join(root, 'public_ct', 'PANORAMA')
    for b in (1, 2, 3, 4):
        zp = os.path.join(base, 'batch_%d.zip' % b)
        names = C.zip_names(zp)
        if not names:
            continue
        for n in sorted(names):
            if not n.endswith('_0000.nii.gz'):
                continue
            stem = os.path.basename(n)[:-len('_0000.nii.gz')]
            yield C.record('panorama', stem, 'zip://%s!%s' % (zp, n), 'zip_nifti', 'abdomen',
                           C.hash_split(stem), patient_id=stem.split('_')[0], label_sources=[],
                           license_flags=['NC'],
                           notes='portal-venous/contrast CT; batch_%d; 與 msd/NIH 可能重疊（去重由 pool 處理）' % b)


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
