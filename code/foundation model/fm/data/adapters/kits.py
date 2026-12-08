"""KiTS（HF neheller/KiTS-Challenge-Imaging，涵蓋 KiTS19/21/23）adapter。

images/case_xxxxx.nii.gz 共 489 例＝KiTS23 訓練集（含 KiTS21 的 300 例與 KiTS19 的 210 例，case 編號沿用，故三者在此只算一份）；
segmentations/case_xxxxx.nii.gz 為對應 mask（kidney/tumor/cyst 多類）。
interpolated/images（300 例）是同批病例的內插版本，無 mask → 不另產生記錄（避免重複），僅在 notes 提及。
NIfTI 方向為 IPL（z 在 axis 0），不可取 pixdim[3]：由 core 以 axcodes 判定。
切分：官方測試集未釋出；無官方 train/val → case 雜湊。授權 CC BY-NC-SA 4.0。
"""
from __future__ import annotations

import os

from . import _abd_common as C

NAME = 'kits'


def _gen(root):
    d = os.path.join(root, 'public_ct', 'KiTS')
    segs = set(C.listdir(os.path.join(d, 'segmentations')))
    interp = set(C.listdir(os.path.join(d, 'interpolated', 'images')))
    for fn in C.listdir(os.path.join(d, 'images')):
        if not fn.endswith('.nii.gz') or not C.is_complete_name(fn):
            continue
        cid = fn[:-len('.nii.gz')]
        labels = []
        if fn in segs:
            labels.append(C.label('kits_masks', 'seg', 'human', os.path.join(d, 'segmentations', fn),
                                  ['kidney', 'tumor', 'cyst'], 'KiTS 人工標註（多類 mask；值域含 0/1/2/3）'))
        yield C.record('kits', cid, os.path.join(d, 'images', fn), 'nifti', 'abdomen', C.hash_split(cid),
                       patient_id=cid, label_sources=labels, license_flags=['NC', 'SA'],
                       notes='KiTS19/21/23 共用 case 編號（本檔=KiTS23 訓練 489 例）; axcodes 為 IPL（z 在 axis 0）; '
                             '亦在 FLARE PancancerCTSeg/Task4（Kidney_KiTS23_*, KiTS23_case_*）; interpolated 版本%s' %
                             ('存在（未收）' if fn in interp else '無'))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
