"""CHAOS（Zenodo 3431873）adapter：只收 CT（20 訓練 + 20 測試）。

CT 為 DICOM 序列，在 zip 內：CHAOS_Train_Sets.zip!Train_Sets/CT/<n>/DICOM_anon（img_kind='dicom_dir'，
img_path = zip://<zip>!<資料夾>，需先解出或以 zip 讀取 *.dcm）；訓練標註為 Train_Sets/CT/<n>/Ground/*.png（肝，2D png 序列）。
測試集（Test_Sets）標註不公開 → test_locked。MR 不收。授權 CC BY-NC-SA 4.0。
"""
from __future__ import annotations

import os
import re

from . import _abd_common as C

NAME = 'chaos'


def _gen(root):
    d = os.path.join(root, 'public_ct', 'CHAOS')
    for zname, top, split in (('CHAOS_Train_Sets.zip', 'Train_Sets', 'train'),
                              ('CHAOS_Test_Sets.zip', 'Test_Sets', 'test_locked')):
        zp = os.path.join(d, zname)
        names = C.zip_names(zp)
        if not names:
            continue
        ids = sorted({m.group(1) for n in names
                      for m in [re.match(r'%s/CT/(\d+)/DICOM_anon/.+\.dcm$' % top, n)] if m}, key=int)
        has_ground = {m.group(1) for n in names for m in [re.match(r'%s/CT/(\d+)/Ground/.+\.png$' % top, n)] if m}
        for i in ids:
            cid = 'CT_%s_%s' % ('train' if split == 'train' else 'test', i)
            labels = []
            if i in has_ground:
                labels.append(C.label('chaos_liver', 'seg', 'human',
                                      'zip://%s!%s/CT/%s/Ground' % (zp, top, i), ['liver'],
                                      '2D png 序列（每 slice 一檔），非 NIfTI'))
            yield C.record('chaos', cid, 'zip://%s!%s/CT/%s/DICOM_anon' % (zp, top, i), 'dicom_dir', 'abdomen', split,
                           patient_id=cid, label_sources=labels, license_flags=['NC', 'SA'],
                           notes='CHAOS CT DICOM（zip 內，需解出）; %s' % ('訓練集' if split == 'train' else '測試集，標註不公開'))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
