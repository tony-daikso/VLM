"""Medical Segmentation Decathlon（6 個 CT Task）adapter。

<root>/public_ct/MSD/Task0X_*.tar（未壓縮 tar，可快速列出）：img_path = tar://<tar>!TaskXX/imagesTr/<name>.nii.gz。
Task03 Liver、Task06 Lung（胸）、Task07 Pancreas、Task08 HepaticVessel、Task09 Spleen、Task10 Colon。
切分：imagesTr 無官方 val → 以雜湊切 5% val；imagesTs（無標註、官方隱藏）→ test_locked。
重複提示：Task03 即 LiTS 訓練集；CTSpine1K 的 MSD-T10 子集（檔名 liver_*，實為 Task03 Liver 的子集）與 Task03 重疊；
  Task06/07/08/10 與 FLARE Task4/PancancerCTSeg 的 MSD_*、Pancreas-MSD 等重疊。授權 CC BY-SA 4.0。
"""
from __future__ import annotations

import os

from . import _abd_common as C

NAME = 'msd'

_TASKS = {
    'Task03_Liver': ('abdomen', ['liver', 'tumor']),
    'Task06_Lung': ('chest', ['lung_tumor']),
    'Task07_Pancreas': ('abdomen', ['pancreas', 'tumor']),
    'Task08_HepaticVessel': ('abdomen', ['hepatic_vessel', 'tumor']),
    'Task09_Spleen': ('abdomen', ['spleen']),
    'Task10_Colon': ('abdomen', ['colon_cancer_primaries']),
}


def _gen(root):
    d = os.path.join(root, 'public_ct', 'MSD')
    for task, (region, classes) in _TASKS.items():
        tp = os.path.join(d, task + '.tar')
        names = C.tar_names_uncompressed(tp)
        if not names:
            continue
        nameset = set(names)
        for n in sorted(names):
            if not n.endswith('.nii.gz'):
                continue
            parts = n.split('/')
            base = parts[-1]
            if base.startswith('._') or len(parts) < 3:
                continue
            folder = parts[-2]
            if folder not in ('imagesTr', 'imagesTs'):
                continue
            cid = base[:-len('.nii.gz')]
            labels = []
            lm = '%s/labelsTr/%s' % (task, base)
            if folder == 'imagesTr' and lm in nameset:
                labels.append(C.label('msd_' + task.lower(), 'seg', 'human', 'tar://%s!%s' % (tp, lm), classes,
                                      'MSD 人工標註（多類，值域 0/1/2）'))
            split = 'test_locked' if folder == 'imagesTs' else C.carve_val(cid)
            yield C.record('msd', cid, 'tar://%s!%s' % (tp, n), 'tar_nifti', region, split, patient_id=cid,
                           label_sources=labels, license_flags=['SA'],
                           notes='%s/%s; %s' % (task, folder, '官方隱藏測試集（無標註）' if folder == 'imagesTs' else 'MSD 訓練集'))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
