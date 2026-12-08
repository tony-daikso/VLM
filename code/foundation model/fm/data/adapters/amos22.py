"""AMOS22（Zenodo 7155725，amos22.zip，CT+MRI）adapter：只收 CT（amos_0001–0500；ID>500 為 MRI）。

zip 內 amos22/imagesTr|imagesVa|imagesTs/amos_xxxx.nii.gz，標註 labelsTr|labelsVa（15 器官）；imagesTs 無標註（官方隱藏）→ test_locked。
官方切分：Tr→train（CT 200）、Va→val（CT 100）、Ts→test_locked（CT 200）。授權 CC BY-SA 4.0。
重複提示：FLARE Task4 train_part2 與 PancancerCTSeg train_unlabel/AMOS-2350 含同名 amos_xxxx（2,350 例，範圍更大）。
"""
from __future__ import annotations

import os
import re

from . import _abd_common as C

NAME = 'amos22'

_ORGANS = ['spleen', 'right kidney', 'left kidney', 'gallbladder', 'esophagus', 'liver', 'stomach', 'aorta',
           'IVC', 'pancreas', 'right adrenal', 'left adrenal', 'duodenum', 'bladder', 'prostate/uterus']


def _gen(root):
    zp = os.path.join(root, 'public_ct', 'AMOS22', 'amos22.zip')
    names = C.zip_names(zp)
    if not names:
        return
    nameset = set(names)
    rx = re.compile(r'amos22/images(Tr|Va|Ts)/(amos_(\d+))\.nii\.gz$')
    for n in sorted(names):
        m = rx.match(n)
        if not m or int(m.group(3)) > 500:
            continue
        part, cid = m.group(1), m.group(2)
        split = {'Tr': 'train', 'Va': 'val', 'Ts': 'test_locked'}[part]
        lm = 'amos22/labels%s/%s.nii.gz' % (part, cid)
        labels = []
        if lm in nameset:
            labels.append(C.label('amos22_masks', 'seg', 'human', 'zip://%s!%s' % (zp, lm), _ORGANS,
                                  'AMOS 15 器官人工標註（標註經模型預標+人工修正）'))
        yield C.record('amos22', cid, 'zip://%s!%s' % (zp, n), 'zip_nifti', 'abdomen', split, patient_id=cid,
                       label_sources=labels, license_flags=['SA'],
                       notes='AMOS22 CT; 官方 %s; Ts 標註不公開; 亦出現於 FLARE Task4 / PancancerCTSeg AMOS-2350（同名）' % part)


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
