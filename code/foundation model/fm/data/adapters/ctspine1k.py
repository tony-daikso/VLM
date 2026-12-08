"""CTSpine1K（HF alexanderdann/CTSpine1K 鏡像）adapter，1,005 例（COLONOG 784、MSD-T10 150、COVID-19 40、HNSCC-3DCT-RT 31）。

影像 raw_data/volumes/<子集>/<id>.nii.gz；標註 raw_data/labels/<子集>/<id>_seg.nii.gz（脊椎 25 類，半自動+人工修正 → 'mixed'）。
切分：metadata/data_split.txt（trainset 610 / test_public 197 / test_private 198）：trainset→train（以雜湊切 5% val）、
test_public→test、test_private→test_locked（挑戰私有測試集，雖有檔案也不用）。
重複提示：MSD-T10 子集檔名為 liver_*（實為 MSD Task03 Liver 的子集，與 msd adapter 重複）；COVID-19 子集
（volume-covid19-A-xxxx）與 CADS 0022（TCIA CT Images in COVID-19）可能重複；部分 label 名 verse*（VerSe 影像）。
z 間距 0.7–5.0 mm，依 header 判定。授權：沿用各子集，最嚴為 CC BY-NC-SA。
"""
from __future__ import annotations

import os

from . import _abd_common as C

NAME = 'ctspine1k'

_SUBSETS = {'COLONOG': 'TCIA CT Colonography(ACRIN)', 'MSD-T10': 'MSD（liver_*，疑為 Task03 Liver 子集）',
            'COVID-19': 'TCIA CT Images in COVID-19', 'HNSCC-3DCT-RT': 'TCIA HNSCC-3DCT-RT'}


def _read_split(path):
    out, cur = {}, None
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.endswith(':'):
                    cur = line[:-1]
                elif line and cur:
                    s = line[:-len('.nii.gz')] if line.endswith('.nii.gz') else line
                    if s.endswith('_seg'):
                        s = s[:-4]
                    out[s] = cur
    except OSError:
        pass
    return out


def _gen(root):
    d = os.path.join(root, 'public_ct', 'CTSpine1K')
    sp = _read_split(os.path.join(d, 'metadata', 'data_split.txt'))
    for sub, origin in _SUBSETS.items():
        vd = os.path.join(d, 'raw_data', 'volumes', sub)
        ld = os.path.join(d, 'raw_data', 'labels', sub)
        labs = set(C.listdir(ld))
        for fn in C.listdir(vd):
            if not fn.endswith('.nii.gz') or not C.is_complete_name(fn):
                continue
            stem = fn[:-len('.nii.gz')]
            s = sp.get(stem)
            split = {'trainset': C.carve_val(stem), 'test_public': 'test', 'test_private': 'test_locked'}.get(s) \
                or C.hash_split(stem)
            lf = stem + '_seg.nii.gz'
            labels = []
            if lf in labs:
                labels.append(C.label('ctspine1k_vertebrae', 'seg', 'mixed', os.path.join(ld, lf),
                                      ['vertebrae C1–L5/sacrum 等 25 類（見論文）'], '半自動 + 人工修正'))
            yield C.record('ctspine1k', '%s__%s' % (sub, stem), os.path.join(vd, fn), 'nifti', 'spine', split,
                           patient_id='%s:%s' % (sub, stem), label_sources=labels, license_flags=['NC', 'SA'],
                           notes='subset=%s; origin=%s; 官方 split=%s' % (sub, origin, s or '無（以雜湊）'))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
