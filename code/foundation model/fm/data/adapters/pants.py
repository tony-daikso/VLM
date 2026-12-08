"""PanTS（PanTSMini）adapter。

影像在 PanTSMini_ImageTr_<lo>_<hi>.tar.gz（9 卷，PanTS_00000001–00009000）與 ImageTe_00009001_00009901.tar.gz：
  img_path = tar://<tar>!PanTS_xxxxxxxx/ct.nii.gz（tar_nifti）。case 清單來自 metadata.xlsx（9,901 例，用
  zipfile+xml 解析），tar 以 ID 範圍推定（未做 tar -tzf 全量驗證，notes 標 range_inferred）。
標註：PanTSMini_Label.tar.gz（PanTS_00000001–9000 為 LabelTr，PanTS_9xxx 為 LabelTe），路徑為
  tar://<label tar>!PanTS_xxxxxxxx/segmentations（前綴；early-access，僅 taipei1 內部使用）。
切分：官方 Tr→train（以雜湊切 5% 當 val）、Te→test；
授權：README_download 記 CC BY-NC-SA 4.0，PLAN 記 NC-ND；保守同時標 NC、ND、SA。
"""
from __future__ import annotations

import os
import re

from . import _abd_common as C

NAME = 'pants'

_RE = re.compile(r'PanTSMini_Image(Tr|Te)_(\d+)_(\d+)\.tar\.gz$')


def _gen(root):
    d = os.path.join(root, 'PanTS')
    tars = []
    for n in C.listdir(d):
        m = _RE.match(n)
        if m and C.is_complete_name(n):
            tars.append((int(m.group(2)), int(m.group(3)), os.path.join(d, n)))
    label_tar = os.path.join(d, 'PanTSMini_Label.tar.gz')
    has_label = os.path.exists(label_tar) and C.is_complete_name('PanTSMini_Label.tar.gz')
    rows = C.read_xlsx_rows(os.path.join(d, 'metadata.xlsx'))
    hdr = rows[0]
    ix = {h: i for i, h in enumerate(hdr)}
    for r in rows[1:]:
        cid = r[0]
        m = re.match(r'PanTS_(\d+)$', cid or '')
        if not m:
            continue
        num = int(m.group(1))
        tar = next((p for lo, hi, p in tars if lo <= num <= hi), None)
        if tar is None:
            continue
        split = 'test' if num >= 9001 else C.carve_val(cid)
        extra = []
        for k in ('ct phase', 'tumor?', 'site', 'study type'):
            if k in ix and ix[k] < len(r) and r[ix[k]]:
                extra.append('%s=%s' % (k, r[ix[k]]))
        labels = []
        if has_label:
            labels.append(C.label(
                'pants_masks', 'seg', 'mixed', 'tar://%s!%s/segmentations' % (label_tar, cid),
                ['pancreas', 'pancreatic tumor', 'PanTS 多器官/病灶（見官方 README）'],
                'PanTSMini_Label.tar.gz（early-access；僅 taipei1 內部使用，不得轉傳）；'
                '未對 tar 做全量清單驗證，case 以 ID 範圍推定'))
        yield C.record(
            'pants', cid, 'tar://%s!%s/ct.nii.gz' % (tar, cid), 'tar_nifti', 'abdomen', split,
            patient_id=None, label_sources=labels,
            license_flags=['NC', 'ND', 'SA'],
            notes='tar listing=range_inferred; ' + '; '.join(extra) +
                  '; 官方 Tr/Te 切分（Te=%s）; 亦在 FLARE PancancerCTSeg（Pancreas_PanTS_*，876 例）' % ('是' if num >= 9001 else '否'))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
