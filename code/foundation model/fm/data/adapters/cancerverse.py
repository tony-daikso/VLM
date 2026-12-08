"""CancerVerse adapter（CC BY-NC-ND 4.0）。

影像 <root>/CancerVerse/images/CV_xxxxxxxx/ct.nii.gz；只收「已改名完成且大小與 images/manifest.tsv 一致」者
（下載腳本先寫 ct.nii.gz.part，完成才改名；.part 一律不收、不讀）。
標註：<root>/CancerVerse/CancerVerse/CV_xxxxxxxx/segmentations/<13 器官>_lesion.nii.gz，
  非空清單：<root>/CancerVerse/_logs/nonempty_exact.json（[[id, file], ...]，12,529 個、9,639 個 CT）。
metadata：CancerVerse_dataset_metadata.csv（Patient ID 當 patient_id；report 欄不複製，report_ref 指向 csv#id）。
已知至少約 618 例軸向置換（z 不在 axis 2），由 core 以 header 判定；本 adapter 不處理。
切分：官方無切分 → 以 patient_id 雜湊（train 90/val 5/unassigned 5）。
"""
from __future__ import annotations

import os

from . import _abd_common as C

NAME = 'cancerverse'

ORGANS = ['adrenal_gland', 'bladder', 'colon', 'duodenum', 'esophagus', 'gallbladder', 'kidney',
          'liver', 'pancreatic', 'prostate', 'spleen', 'stomach', 'uterus']


def _gen(root):
    d = os.path.join(root, 'CancerVerse')
    imgd = os.path.join(d, 'images')
    existing = set(C.listdir(imgd))
    meta = {}
    try:
        for r in C.read_csv_dicts(os.path.join(d, 'CancerVerse_dataset_metadata.csv')):
            meta[r['CancerVerse ID']] = r
    except (OSError, KeyError):
        pass
    nonempty = {}
    try:
        for cid, fn in C.json_load(os.path.join(d, '_logs', 'nonempty_exact.json')):
            nonempty.setdefault(cid, []).append(fn[:-len('.nii.gz')])
    except (OSError, ValueError):
        pass
    mpath = os.path.join(imgd, 'manifest.tsv')
    csvp = os.path.join(d, 'CancerVerse_dataset_metadata.csv')
    with open(mpath) as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 2:
                continue
            cid = parts[0]
            if cid not in existing:
                continue
            ct = os.path.join(imgd, cid, 'ct.nii.gz')
            try:
                if os.stat(ct).st_size != int(parts[1]):
                    continue  # 大小不符（含寫到一半）→ 不收
            except (OSError, ValueError):
                continue
            m = meta.get(cid, {})
            pid = m.get('Patient ID') or None
            key = pid or cid
            labels = []
            if cid in nonempty:
                labels.append(C.label(
                    'cancerverse_lesions', 'seg', 'human',
                    os.path.join(d, 'CancerVerse', cid, 'segmentations'),
                    sorted(nonempty[cid]),
                    '13 個 *_lesion.nii.gz（0/1）；classes 僅列非空者，其餘為全 0 空檔；標註與 CT 同樣置換軸向'))
            notes = ['約 618 例軸向置換（z 不在 axis 2），以 header/axcodes 判定', 'has_label=%s' % ('1' if cid in nonempty else '0')]
            for k in ('phase', 'icd10_code'):
                if m.get(k):
                    notes.append('%s=%s' % (k, m[k]))
            yield C.record(
                'cancerverse', cid, ct, 'nifti', 'abdomen', C.hash_split(key),
                patient_id=pid, label_sources=labels,
                report_ref=('%s#%s' % (csvp, cid)) if m.get('report') else None,
                license_flags=['NC', 'ND'], notes='; '.join(notes))


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
