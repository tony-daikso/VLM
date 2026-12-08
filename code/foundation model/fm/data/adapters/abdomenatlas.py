"""AbdomenAtlas 3.0 Mini adapter。

影像在 image_only/*.tar.gz（40 卷，每卷約 232 例）：
  img_path = tar://<tar 絕對路徑>!BDMAP_xxxxxxxx/ct.nii.gz，img_kind='tar_nifti'。
case 清單優先順序：
  1. 快取 fm_index/_cache/abdomenatlas_tar_listing.tsv（tar -tzf 全量輸出，欄位：tar<TAB>member）；
  2. 部分快取 fm_index/_cache/_abd_parts/<tar檔名>.tsv（已完成的卷）；
  3. 其餘卷以 meta CSV 的 BDMAP ID + tar 檔名的 ID 範圍推定（notes 標 range_inferred）。
meta CSV 的 spacing 欄有 489 例軸序錯誤，不使用；spacing 由 core 讀 header。
標註 mask 在 mask_only/*.tar.gz（<id>/segmentations/*.nii.gz），報告 PDF 在 pdf_reports.zip。
DeepTumorVQA 的 QA 以 label_sources kind='vqa' 掛在對應 case 上（見 deeptumorvqa.py）。
切分：官方 IID（IID_test→test；IID_train 以雜湊切 5% 當 val）；DeepTumorVQA benchmark CT 一律 test_locked。
"""
from __future__ import annotations

import os
import re

from . import _abd_common as C
from . import deeptumorvqa as DT

NAME = 'abdomenatlas'

_RANGE_RE = re.compile(r'BDMAP_(\d+)_BDMAP_(\d+)\.tar\.gz$')
_ORGAN_CLASSES = [
    'aorta', 'adrenal_gland_left/right', 'bladder', 'colon', 'duodenum', 'esophagus',
    'femur_left/right', 'gall_bladder', 'kidney_left/right', 'liver', 'lung_left/right',
    'pancreas', 'postcava', 'prostate', 'rectum', 'spleen', 'stomach', 'intestine',
    'vessels(aorta/IVC/SMA/CHA/CA/SA/portal/splenic vein)', 'liver_segments_1-8',
    'pancreas_head/body/tail', 'tumors(liver/kidney/pancreas)']


def _tars(d):
    """[(lo, hi, 絕對路徑)]"""
    out = []
    for n in C.listdir(d):
        m = _RANGE_RE.search(n)
        if m and C.is_complete_name(n):
            out.append((int(m.group(1)), int(m.group(2)), os.path.join(d, n)))
    return sorted(out)


def _find(tars, num):
    for lo, hi, p in tars:
        if lo <= num <= hi:
            return p
    return None


def _read_listing(cache_dir):
    """回傳 ({id: tar}, 已涵蓋的 tar 集合)。"""
    id2tar, covered = {}, set()
    main = os.path.join(cache_dir, 'abdomenatlas_tar_listing.tsv')
    files = []
    if os.path.exists(main):
        files = [main]
    else:
        pd = os.path.join(cache_dir, '_abd_parts')
        files = [os.path.join(pd, n) for n in C.listdir(pd) if n.endswith('.tsv')]
    for fp in files:
        try:
            with open(fp) as f:
                for line in f:
                    t, _, m = line.rstrip('\n').partition('\t')
                    if m.endswith('/ct.nii.gz'):
                        id2tar[m.split('/')[0]] = t
                        covered.add(t)
        except OSError:
            continue
    return id2tar, covered


def _official_split(d):
    tt = os.path.join(d, 'TrainTestIDS')
    tr, te = set(), set()
    for name, s in (('IID_train.csv', tr), ('IID_test.csv', te)):
        try:
            for r in C.read_csv_dicts(os.path.join(tt, name)):
                s.add(r['BDMAP ID'])
        except (OSError, KeyError):
            pass
    return tr, te


def _gen(root):
    d = os.path.join(root, 'AbdomenAtlas3Mini')
    cache_dir = os.path.join(root, 'fm_index', '_cache')
    img_tars = _tars(os.path.join(d, 'image_only'))
    msk_tars = _tars(os.path.join(d, 'mask_only'))
    meta = os.path.join(d, 'AbdomenAtlas3.0MiniWithMeta.csv')
    ids = [r['BDMAP ID'] for r in C.read_csv_dicts(meta)]
    id2tar, covered = _read_listing(cache_dir)
    tr, te = _official_split(d)
    dt = DT.case_index(root)
    pdf_zip = os.path.join(d, 'pdf_reports.zip')
    pdf_names = set(C.zip_names(pdf_zip) or [])
    for bid in sorted(ids):
        try:
            num = int(bid.split('_')[1])
        except (IndexError, ValueError):
            continue
        tar = id2tar.get(bid)
        verified = tar is not None
        if tar is None:
            tar = _find(img_tars, num)
            # 該卷已有完整清單但不含此 ID → 此 case 影像不在 tar 內，略過
            if tar is not None and tar in covered:
                continue
        if tar is None:
            continue  # 該卷尚未下載完成
        mtar = _find(msk_tars, num)
        # split
        notes = ['meta CSV spacing 欄不可信（489 例軸序錯誤），以 header 為準',
                 'tar listing=%s' % ('verified' if verified else 'range_inferred')]
        if bid in te:
            split = 'test'
        elif bid in tr:
            split = C.carve_val(bid)
        else:
            split = 'unassigned'
        labels = []
        if mtar:
            labels.append(C.label(
                'abdomenatlas3_masks', 'seg', 'mixed',
                'tar://%s!%s/segmentations' % (mtar, bid), _ORGAN_CLASSES,
                'AI 預測 + 放射科醫師修正（官方：腫瘤逐體素標註）；路徑為 tar 內 segmentations 資料夾前綴'))
        info = dt.get(bid)
        if info:
            labels.append(DT.vqa_label_source(info['in'], root))
            if 'benchmark' in info['in']:
                split = 'test_locked'
            if info['note']:
                notes.append(info['note'])
            if 'val_pool' in info['in'] and 'benchmark' not in info['in']:
                notes.append('在 DeepTumorVQA val_pool（benchmark 抽自此池）')
        pdf = 'pdf_reports/%s.pdf' % bid
        report_ref = ('zip://%s!%s' % (pdf_zip, pdf)) if pdf in pdf_names else None
        yield C.record(
            'abdomenatlas', bid, 'tar://%s!%s/ct.nii.gz' % (tar, bid), 'tar_nifti',
            'abdomen', split, patient_id=None, label_sources=labels,
            report_ref=report_ref, license_flags=['NC', 'SA'],
            notes='; '.join(notes))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
