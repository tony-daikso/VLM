"""RibFrac（Zenodo 3893508/3893498 train、3893496 val、3993380 test）adapter。

影像與標註皆在 zip 內：
  train：Part1(ribfrac-train-images-1/labels-1，300 例)、Part2(…-2，120 例)；val：ribfrac-val-*（80）；test：ribfrac-test-images（160，無標註）。
img_path = zip://<zip>!<Part1|Part2|...>/RibFracNNN-image.nii.gz；label = 同 zip 家族的 labels zip。
ribfrac-*-info.csv（public_id,label_id,label_code）掛為 cls label_source（骨折型態編碼）。
切分：官方 train→train、val→val、test→test_locked（標註不公開）。region='chest'（肋骨）。授權 CC BY-NC 4.0。
"""
from __future__ import annotations

import os
import re

from . import _abd_common as C

NAME = 'ribfrac'

_GROUPS = [
    ('zenodo_3893508', 'ribfrac-train-images-1.zip', 'ribfrac-train-labels-1.zip', 'ribfrac-train-info-1.csv', 'train'),
    ('zenodo_3893498', 'ribfrac-train-images-2.zip', 'ribfrac-train-labels-2.zip', 'ribfrac-train-info-2.csv', 'train'),
    ('zenodo_3893496', 'ribfrac-val-images.zip', 'ribfrac-val-labels.zip', 'ribfrac-val-info.csv', 'val'),
    ('zenodo_3993380', 'ribfrac-test-images.zip', None, None, 'test_locked'),
]


def _gen(root):
    base = os.path.join(root, 'public_ct', 'RibFrac')
    for rec, iz, lz, info, split in _GROUPS:
        izp = os.path.join(base, rec, iz)
        names = C.zip_names(izp)
        if not names:
            continue
        lnames = set(C.zip_names(os.path.join(base, rec, lz)) or []) if lz else set()
        lzp = os.path.join(base, rec, lz) if lz else None
        infop = os.path.join(base, rec, info) if info else None
        for n in sorted(names):
            m = re.match(r'(.+)/(RibFrac(\d+))-image\.nii\.gz$', n)
            if not m:
                continue
            cid = m.group(2)
            labels = []
            ln = '%s/%s-label.nii.gz' % (m.group(1), cid)
            if lzp and ln in lnames:
                labels.append(C.label('ribfrac_masks', 'seg', 'human', 'zip://%s!%s' % (lzp, ln),
                                      ['rib fracture instances'], '實例 mask（值=instance id），型態見 info csv'))
                if infop and os.path.exists(infop):
                    labels.append(C.label('ribfrac_label_codes', 'cls', 'human', infop,
                                          ['0 background', '1 displaced', '2 non-displaced', '3 buckle', '4 segmental', '-1 ignore'],
                                          'csv 欄位 public_id,label_id,label_code；以 public_id=%s 取列' % cid))
            yield C.record('ribfrac', cid, 'zip://%s!%s' % (izp, n), 'zip_nifti', 'chest', split, patient_id=cid,
                           label_sources=labels, license_flags=['NC'],
                           notes='%s; %s' % (rec, '官方測試集，標註不公開' if split == 'test_locked' else '官方 ' + split))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
