"""VerSe（OSF 4skx2，VerSe19/20）adapter，214 個 CT（61 train / 80 val / 73 test，部分病人有 ax/sag/iso 多方向）。

用 VerSe/list.tsv（OSF 檔案清單，含 size、md5）與 _verify_list.tsv（逐檔驗證 True）列影像，不遍歷目錄樹。
影像 <split資料夾>/rawdata/<sub>/<sub>[_dir-xxx]_ct.nii.gz；標註 derivatives/<sub>/<同前綴>_seg-vert_msk.nii.gz
（椎體 mask）＋ _seg-subreg_ctd.json（質心）。人工標註 → 'mixed'（人工修正的演算法預標）。
case_id = 檔名去掉 _ct.nii.gz（含 dir 標記）；patient_id = sub-xxx。**有矢狀向（dir-sag）影像：第三軸為 L-R 而非 S/I**，
由 core 以 axcodes 判定。切分：官方 01_training→train、02_validation→val、03_test→test（標註公開）。
fracture_data/Genant_Fractures_thoracolumbar_reference.csv 另掛為 cls label_source（若存在）。授權 CC BY-SA 4.0。
"""
from __future__ import annotations

import os

from . import _abd_common as C

NAME = 'verse'

_SPLIT = {'01_training': 'train', '02_validation': 'val', '03_test': 'test'}


def _gen(root):
    d = os.path.join(root, 'public_ct', 'VerSe')
    verified = {}
    try:
        with open(os.path.join(d, '_verify_list.tsv')) as f:
            for line in f:
                p = line.rstrip('\n').split('\t')
                if len(p) >= 3:
                    verified[p[0]] = p[2] == 'True'
    except OSError:
        pass
    files = set()
    try:
        with open(os.path.join(d, 'list.tsv')) as f:
            for line in f:
                p = line.rstrip('\n').split('\t')
                if len(p) >= 2:
                    files.add(p[1])
    except OSError:
        return
    frac = os.path.join(d, 'fracture_data', 'Genant_Fractures_thoracolumbar_reference.csv')
    for rel in sorted(files):
        parts = rel.split('/')
        if len(parts) != 4 or parts[1] != 'rawdata' or not rel.endswith('_ct.nii.gz'):
            continue
        if verified and not verified.get(rel, False):
            continue
        sp, _, sub, fn = parts
        if sp not in _SPLIT:
            continue
        stem = fn[:-len('_ct.nii.gz')]
        msk = '%s/derivatives/%s/%s_seg-vert_msk.nii.gz' % (sp, sub, stem)
        ctd = '%s/derivatives/%s/%s_seg-subreg_ctd.json' % (sp, sub, stem)
        labels = []
        if msk in files:
            labels.append(C.label('verse_vertebrae', 'seg', 'mixed', os.path.join(d, msk),
                                  ['vertebra labels 1-28（C1–L6）'], 'VerSe 椎體 mask（人工修正）'))
        if ctd in files:
            labels.append(C.label('verse_centroids', 'det_box', 'mixed', os.path.join(d, ctd), [],
                                  '椎體質心 json（點，非 box）'))
        if os.path.exists(frac):
            labels.append(C.label('verse_genant_fracture', 'cls', 'human', frac, [],
                                  'Genant 胸腰椎骨折參考表（部分病例）'))
        yield C.record('verse', stem, os.path.join(d, rel), 'nifti', 'spine', _SPLIT[sp], patient_id=sub,
                       label_sources=labels, license_flags=['SA'],
                       notes='官方 %s; %s; 矢狀向（dir-sag）時第 3 軸為 L-R，以 axcodes 取 S/I; 部分病例同時有 ax/sag/iso 版本'
                             % (sp, 'dir 標記=' + (stem.split('_dir-')[1] if '_dir-' in stem else '無')))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
