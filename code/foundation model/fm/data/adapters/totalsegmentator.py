"""TotalSegmentator v1（Zenodo 6802614，1,204 例）與 v2（Zenodo 10047292，v2.0.1，1,228 例）adapter。

影像在 zip 內：img_path = zip://<zip>!<...>/ct.nii.gz（zip_nifti）。zip 目錄（central directory）讀取很快。
v1：Totalsegmentator_dataset/sXXXX/ct.nii.gz；v2：sXXXX/ct.nii.gz（v2 重新編號，與 v1 大幅重疊 → notes 標 dup_group=ts_v1_v2，
  內容去重請由 core 用 header/hash 判斷，兩套 ID 不可直接對應）。
切分：沿用 meta.csv 的官方 split（train/val/test；test 為公開，標 test）。
標註：<case>/segmentations/<class>.nii.gz（v1 104 類、v2 117 類；nnU-Net 迭代、人工審修 → 'mixed'）。
已重採樣為 1.5 mm 等向。授權 CC BY 4.0。
"""
from __future__ import annotations

import csv
import io
import os

from . import _abd_common as C

NAME = 'totalsegmentator'

_VARIANTS = [
    ('totalsegmentator_v1', 'TotalSegmentator_v1/Totalsegmentator_dataset.zip',
     'Totalsegmentator_dataset/', 'Totalsegmentator_dataset/meta.csv', 104),
    ('totalsegmentator_v2', 'TotalSegmentator_v2/Totalsegmentator_dataset_v201.zip', '', 'meta.csv', 117),
]


def _gen(root):
    for ds, rel, prefix, meta, ncls in _VARIANTS:
        zp = os.path.join(root, 'public_ct', rel)
        names = C.zip_names(zp)
        if not names:
            continue
        nameset = set(names)
        try:
            txt = C.zip_read(zp, meta).decode('utf-8-sig')
        except (KeyError, OSError):
            txt = ''
        rows = {r['image_id']: r for r in csv.DictReader(io.StringIO(txt), delimiter=';')}
        ids = sorted({n[len(prefix):].split('/')[0] for n in names
                      if n.startswith(prefix) and n.endswith('/ct.nii.gz')})
        for sid in ids:
            r = rows.get(sid, {})
            sp = (r.get('split') or '').strip()
            split = sp if sp in ('train', 'val', 'test') else C.hash_split(sid)
            member = '%s%s/ct.nii.gz' % (prefix, sid)
            if member not in nameset:
                continue
            extra = ['%s=%s' % (k, r[k]) for k in ('study_type', 'pathology', 'institute', 'manufacturer') if r.get(k)]
            labels = [C.label(ds + '_masks', 'seg', 'mixed',
                              'zip://%s!%s%s/segmentations' % (zp, prefix, sid),
                              ['%d classes (zip 內 segmentations/<class>.nii.gz)' % ncls],
                              'nnU-Net 迭代 + 人工審修')]
            yield C.record(ds, sid, 'zip://%s!%s' % (zp, member), 'zip_nifti', 'whole_body', split,
                           patient_id=None, label_sources=labels, license_flags=['cc_by'],
                           notes='dup_group=ts_v1_v2（v1/v2 ID 不同但影像大幅重疊）; 已重採樣 1.5mm; ' + '; '.join(extra))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
