"""FLARE Task4-CT-FM adapter（約 10k CT，預訓練只可用 raw images）。

<root>/FLARE/Task4-CT-FM/train_part1|train_part2/<name>_0000.nii.gz（part2 的 MSD/amos 檔名無 _0000 後綴）。
只收已完成的影像（下載腳本先寫 .part、size 核對後才改名；故以「檔名不含 .part」判斷，不逐檔 stat）。
license_flags 含 no_public_annotation：label_sources 一律為空，訓練時不得載入任何公開標註。
val_downstream（下游任務驗證集，目前尚未下載）若出現：一律 split='test'，同樣只收影像。
影像是多個公開資料集的彙整（amos、Panorama、MSD、KiTS、NSCLC-Radiomics、LIDC、autoPET、PSMA、WAW-TACE …），
notes 的 src= 記來源前綴，供 core 與 amos22/kits/msd/panorama 等 adapter 去重。
切分：官方無切分 → case_id 雜湊。
"""
from __future__ import annotations

import os
import re

from . import _abd_common as C

NAME = 'flare_task4'


def _region(stem):
    s = stem.lower()
    if s.startswith('chest') or s.startswith('lnq') or 'lymph-med' in s or 'lidc' in s:
        return 'chest'
    if s.startswith('intracranial') or 'brain' in s:
        return 'head_neck'
    if s.startswith('autopet') or s.startswith('psma') or s.startswith('mela'):
        return 'whole_body'
    return 'abdomen'


def _src(stem):
    return re.split(r'[_\-]\d', stem, 1)[0]


def _gen(root):
    base = os.path.join(root, 'FLARE', 'Task4-CT-FM')
    for part, tag in (('train_part1', 'p1'), ('train_part2', 'p2')):
        d = os.path.join(base, part)
        for fn in C.listdir(d):
            if not fn.endswith('.nii.gz') or not C.is_complete_name(fn):
                continue
            stem = fn[:-len('.nii.gz')]
            if stem.endswith('_0000'):
                stem = stem[:-5]
            cid = '%s__%s' % (tag, stem)
            yield C.record(
                'flare_task4', cid, os.path.join(d, fn), 'nifti', _region(stem),
                C.hash_split(cid), patient_id=None, label_sources=[],
                license_flags=['NC', 'no_public_annotation'],
                notes='%s; src=%s; 預訓練只可用 raw images，不得使用任何公開標註（cc-by-nc-4.0）' % (part, _src(stem)))
    # 下游驗證集（若已下載）
    vd = os.path.join(base, 'val_downstream')
    for task in C.listdir(vd):
        for sub in C.listdir(os.path.join(vd, task)):
            if not sub.lower().startswith('images'):
                continue
            dd = os.path.join(vd, task, sub)
            for fn in C.listdir(dd):
                if not fn.endswith('.nii.gz') or not C.is_complete_name(fn):
                    continue
                stem = fn[:-len('.nii.gz')]
                yield C.record(
                    'flare_task4', 'vd__%s__%s__%s' % (task, sub, stem), os.path.join(dd, fn), 'nifti',
                    'chest' if 'lung' in task else 'abdomen', 'test', patient_id=None, label_sources=[],
                    license_flags=['NC', 'no_public_annotation'],
                    notes='val_downstream/%s/%s；下游驗證集 → test；不載入標註' % (task, sub))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
