"""CADS adapter（mrmrx/CADS-dataset 的 HF 鏡像，已完成 14 個子集；167 類偽標註）。

結構：<root>/CADS/<子集>/images/<case>_0000.nii.gz（0042 例外：無 _0000 後綴）、
      <子集>/segmentations/<case>/<case>_part_551..559.nii.gz（9 個子模型，共 167 結構）。
影像多為其他公開資料集（TCIA 等）的重新包裝；patient_id 以子集內的前綴 token 組成（子集:token），
並在 notes 標 origin，供 core 與其他 adapter 去重（CADS 的 TCIA 編號是重新編號，不是原始 patient id）。
標註為 CADS 模型偽標籤（root README：pseudo-labeling + unsupervised QC）。
完成判斷：_status.md 14 筆「完成」＋ 檔名無 .part。
"""
from __future__ import annotations

import os
import re

from . import _abd_common as C

NAME = 'cads'

# 子集 -> (region, license_flags, origin / 去重提示)
_SUBSETS = {
    '0012_cad_pe': ('chest', ['cc_by'], 'CAD-PE challenge 胸部 CTPA'),
    '0019_tcia_ct_lymph_nodes': ('other', ['cc_by'], 'TCIA CT Lymph Nodes（NIH；縱膈+腹部）；亦在 FLARE PancancerCTSeg(LymphNodes-*)'),
    '0020_tcia_cptac_ccrcc': ('abdomen', ['cc_by'], 'TCIA CPTAC-CCRCC'),
    '0021_tcia_cptac_luad': ('chest', ['cc_by'], 'TCIA CPTAC-LUAD'),
    '0022_tcia_ct_images_covid19': ('chest', ['cc_by'], 'TCIA CT Images in COVID-19（volume-covid19-A-xxxx；與 CTSpine1K COVID-19 子集可能重複）'),
    '0023_tcia_nsclc_radiomics': ('chest', ['cc_by'], 'TCIA NSCLC-Radiomics/Radiogenomics；亦在 FLARE PancancerCTSeg'),
    '0025_pancreatic_ct_cbct_seg': ('abdomen', ['cc_by'], 'TCIA Pancreatic-CT-CBCT-SEG'),
    '0026_rider_lung_ct': ('chest', ['cc_by'], 'TCIA RIDER Lung CT'),
    '0027_tcia_tcga_kich': ('abdomen', ['cc_by'], 'TCIA TCGA-KICH'),
    '0028_tcia_tcga_kirc': ('abdomen', ['cc_by'], 'TCIA TCGA-KIRC'),
    '0029_tcia_tcga_kirp': ('abdomen', ['cc_by'], 'TCIA TCGA-KIRP'),
    '0030_tcia_tcga_lihc': ('abdomen', ['cc_by'], 'TCIA TCGA-LIHC'),
    '0042_new_brainct_1mm': ('head_neck', ['cc_by'], 'CADS 新釋出 BrainCT-1mm（腦部 CT）'),
    '0043_new_ct_tri': ('abdomen', ['NC', 'SA'], 'CADS 新釋出 CT-TRI 三相腹部 CT（同一病人 art/nat/pv 三個影像；少數去臉）'),
}

_CLASSES = ['CADS 167 anatomical structures (9 sub-models part_551..part_559)']


def _case_of(fn):
    s = fn[:-len('.nii.gz')]
    return s[:-len('_0000')] if s.endswith('_0000') else s


def _patient(sub, case):
    if sub == '0043_new_ct_tri':
        m = re.match(r'(sub-tri\d+)_', case)
        return '%s:%s' % (sub, m.group(1)) if m else '%s:%s' % (sub, case)
    if sub == '0022_tcia_ct_images_covid19':
        m = re.match(r'volume-covid19-(A-\d+)_', case)
        return '%s:%s' % (sub, m.group(1)) if m else '%s:%s' % (sub, case)
    if sub in ('0012_cad_pe', '0042_new_brainct_1mm'):
        return '%s:%s' % (sub, case)
    m = re.match(r'(\d{5})_', case)  # TCIA 子集：CADS 內部流水號（可能同病人多個 series）
    return '%s:%s' % (sub, m.group(1)) if m else '%s:%s' % (sub, case)


def _gen(root):
    base = os.path.join(root, 'CADS')
    for sub in sorted(_SUBSETS):
        region, lic, origin = _SUBSETS[sub]
        d = os.path.join(base, sub)
        imgs = [n for n in C.listdir(os.path.join(d, 'images'))
                if n.endswith('.nii.gz') and C.is_complete_name(n)]
        if not imgs:
            continue
        segs = set(C.listdir(os.path.join(d, 'segmentations')))
        for fn in imgs:
            case = _case_of(fn)
            pid = _patient(sub, case)
            labels = []
            if case in segs:
                labels.append(C.label(
                    'cads_167', 'seg', 'pseudo',
                    os.path.join(d, 'segmentations', case), _CLASSES,
                    'CADS 模型偽標註；資料夾內 %s_part_551..559.nii.gz 共 9 檔' % case))
            yield C.record(
                'cads', '%s__%s' % (sub.split('_', 1)[0], case),
                os.path.join(d, 'images', fn), 'nifti', region, C.hash_split(pid),
                patient_id=pid, label_sources=labels, license_flags=lic,
                notes='subset=%s; origin=%s; 影像為重新包裝，去重請用 origin 與 patient_id/case 對照' % (sub, origin))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
