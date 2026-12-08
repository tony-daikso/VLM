"""FLARE PancancerCTSeg adapter（HF FLARE-MedFM/PancancerCTSeg，下載進行中；只收已完成檔）。

收錄的子資料集：
  train_label/imagesTr_part1|2 + labelsTr_part1|2   17,575 例（腫瘤前景 0/1，僅標主要病灶；人工標註）
  train_unlabel/AMOS-2350、MSD-506                   僅影像
  new_cancer_datasets_after202606/<6 個>             imagesTr+labelsTr（train）；imagesTs+labelsTs（test）
  validation/*                                       Public-Images（+Labels）與 HealthyImages → test，並加 no_val_for_train；
                                                     Validation-Hidden-Images → test_locked（標註不公開）
不收 train_per_cancer_type：README 與 train_label/dataset.json 載明 train_label 是其攤平複本（17,575 例逐一重複）。
完成判斷：檔名不含 .part（下載腳本寫 .part、size 核對後才改名）；label_sources 只在標註檔實際存在時才附。
授權：umbrella 為 cc-by-nc-4.0（NC）；各子資料集不同——PanTS 來源為 CC BY-NC-ND（case 名含 PanTS 者加 ND）；
  new_cancer：ScienceDB=CC0、SpinalMyeloma/BoneTumorLungMetastasis/Longitudinal=CC-BY-4.0、HCUCH 未查明（保守 NC）。
去重提示：case 名中含 PanTS / KiTS / PANORAMA / AbdomenAtlas / MSD / LIDC / LNDb / LUNA25 / DeepLesion 等，
  notes 的 dup_of= 標出可對應其他 adapter 的 key。切分：官方無切分 → case 雜湊（train/val/unassigned）。
"""
from __future__ import annotations

import os
import re

from . import _abd_common as C

NAME = 'flare_pancancer'

_REGION_PREFIX = [
    ('Chest', 'chest'), ('LymphNodes-Mediastinal', 'chest'), ('HeadNeck', 'head_neck'),
    ('WholeBody', 'whole_body'), ('Liver', 'abdomen'), ('Pancreas', 'abdomen'),
    ('Kidney', 'abdomen'), ('Esophagus', 'chest'), ('Colon', 'abdomen'),
    ('Endometrial', 'abdomen'), ('Adrenal', 'abdomen'), ('LymphNodes', 'abdomen'),
]


def _region(stem):
    for p, r in _REGION_PREFIX:
        if stem.startswith(p):
            return r
    return 'other'


def _dup(stem):
    m = re.search(r'PanTS_(\d+)', stem)
    if m:
        return 'dup_of=pants:PanTS_%08d' % int(m.group(1))
    m = re.search(r'KiTS23_(\d+)', stem)
    if m:
        return 'dup_of=kits:case_%05d' % int(m.group(1))
    m = re.search(r'amos_(\d+)', stem)
    if m:
        return 'dup_of=amos22:amos_%s' % m.group(1)
    for k in ('PANORAMA', 'AbdomenAtlas', 'MSD', 'LIDC', 'LNDb', 'LUNA25', 'DeepLesion', 'autoPET',
              'MSWAL', 'NSCLC', 'SegRap', 'WAW-TACE', 'HCC-TACE', 'PanTrack'):
        if k in stem:
            return 'src=%s' % k
    return ''


def _strip(fn):
    s = fn[:-len('.nii.gz')]
    return s[:-5] if s.endswith('_0000') else s


def _images(d):
    return [n for n in C.listdir(d) if n.endswith('.nii.gz') and C.is_complete_name(n)]


def _gen(root):
    base = os.path.join(root, 'FLARE', 'PancancerCTSeg')
    # ---- train_label
    for part in ('part1', 'part2'):
        imd = os.path.join(base, 'train_label', 'imagesTr_' + part)
        lbd = os.path.join(base, 'train_label', 'labelsTr_' + part)
        labs = set(C.listdir(lbd))
        for fn in _images(imd):
            stem = _strip(fn)
            cid = 'tl__' + stem
            lic = ['NC'] + (['ND'] if 'PanTS' in stem else [])
            labels = []
            if stem + '.nii.gz' in labs:
                labels.append(C.label(
                    'pancancer_lesion', 'seg', 'human', os.path.join(lbd, stem + '.nii.gz'),
                    ['lesion(foreground=1)'], '二值腫瘤前景；僅標主要病灶，其他病灶（如轉移）可能未標'))
            yield C.record('flare_pancancer', cid, os.path.join(imd, fn), 'nifti', _region(stem),
                           C.hash_split(cid), label_sources=labels, license_flags=lic,
                           notes='; '.join(x for x in ('train_label/%s' % part, _dup(stem), '標註已下載' if labels else '標註尚未下載（不附 label_sources）') if x))
    # ---- train_unlabel
    for sub in ('AMOS-2350', 'MSD-506'):
        d = os.path.join(base, 'train_unlabel', sub)
        for fn in _images(d):
            stem = _strip(fn)
            cid = 'ul-%s__%s' % (sub.split('-')[0].lower(), stem)
            yield C.record('flare_pancancer', cid, os.path.join(d, fn), 'nifti', 'abdomen',
                           C.hash_split(cid), label_sources=[], license_flags=['NC'],
                           notes='train_unlabel/%s（僅影像，可選用於訓練）; %s' % (sub, _dup(stem) or 'src=' + sub))
    # ---- new_cancer_datasets_after202606
    nc = os.path.join(base, 'new_cancer_datasets_after202606')
    lic_map = {'20260820_ScienceDBLungTumorCT': ([], 'CC0', 'chest'),
               '20260820_SpinalMyelomaCT': (['cc_by'], 'CC-BY-4.0', 'spine'),
               '20260915_BoneTumorLungMetastasis': (['cc_by'], 'CC-BY-4.0', 'chest'),
               '20260915_LongitudinalCTLesionTest': (['cc_by'], 'CC-BY-4.0', 'whole_body'),
               '20261116_HCUCHRecistCT': (['NC'], '未查明（保守 NC）', 'whole_body'),
               '20261116_HCUCHRecistCTTest': (['NC'], '未查明（保守 NC）', 'whole_body')}
    for sub in C.listdir(nc):
        d = os.path.join(nc, sub)
        lic, lic_txt, region = lic_map.get(sub, (['NC'], '未知', 'other'))
        for tr_dir, lb_dir, is_test in (('imagesTr', 'labelsTr', False), ('imagesTs', 'labelsTs', True)):
            imd, lbd = os.path.join(d, tr_dir), os.path.join(d, lb_dir)
            imgs = _images(imd)
            if not imgs:
                continue
            labs = set(C.listdir(lbd))
            for fn in imgs:
                stem = _strip(fn)
                cid = 'nc-%s__%s' % (sub.split('_', 1)[0], stem)
                labels = []
                if stem + '.nii.gz' in labs:
                    labels.append(C.label('pancancer_lesion', 'seg', 'human', os.path.join(lbd, stem + '.nii.gz'),
                                          ['lesion'], '新增癌症資料集（nnU-Net 格式）；授權 ' + lic_txt))
                yield C.record('flare_pancancer', cid, os.path.join(imd, fn), 'nifti', region,
                               'test' if is_test else C.hash_split(cid), label_sources=labels, license_flags=lic,
                               notes='new_cancer_datasets_after202606/%s; license=%s%s' % (sub, lic_txt, '; held-out test' if is_test else ''))
    # ---- validation
    vd = os.path.join(base, 'validation')
    pub_lbl = set(C.listdir(os.path.join(vd, 'Validation-Public-Labels')))
    for sub, split in (('Validation-Public-Images', 'test'), ('HealthyImages-noLesion', 'test'),
                       ('Validation-Hidden-Images', 'test_locked')):
        d = os.path.join(vd, sub)
        for fn in _images(d):
            stem = _strip(fn)
            labels = []
            if sub == 'Validation-Public-Images' and stem + '.nii.gz' in pub_lbl:
                labels.append(C.label('pancancer_lesion', 'seg', 'human',
                                      os.path.join(vd, 'Validation-Public-Labels', stem + '.nii.gz'), [],
                                      '公開驗證集標註：不得用於訓練（no_val_for_train）'))
            yield C.record('flare_pancancer', 'val-%s__%s' % (sub.split('-')[0].lower(), stem), os.path.join(d, fn),
                           'nifti', 'abdomen', split, label_sources=labels,
                           license_flags=['NC', 'no_val_for_train'],
                           notes='validation/%s；公開驗證集不得用於訓練%s' % (sub, '；hidden，標註不公開' if split == 'test_locked' else ''))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
