"""Merlin adapter（含 Merlin Plus 標註）。

影像：薄切 nii.gz（本專案免 5 mm 規則）/mnt/home/tony.tu/Tony/merlin_m4/raw/<id>.nii.gz；
  5 mm npz 路徑記在 notes（<root>/Merlin/vol5_5mm/<id>.npz）。
切分來源（找到）：<root>/Merlin/lists/split_trval.csv（欄位 study_id,id,split；train 15,309 / val 5,055；
  由 merlin_m4/lists 複製）。**test 不在 taipei1**（資料夾與清單都沒有）；沒有任何檔案列出 test_locked 的 CT 影像。
  Merlin Plus 的 _lists 與 MerlinPlus_manifest.csv 有 25,470 例，其中不在 split_trval 者 5,122 例 = Merlin 官方
  test 側（含腫瘤 mask 者 235 例）；這些 case 沒有影像可用，故不產生記錄，但 `locked_lesion_cases()` 回傳其清單供 core
  /評估排除。另以 patient（merlin_longitudinal_metadata.csv）做保險：若 train/val 的 case 與 test 側共用病人，
  一律改標 test_locked（實測 0 例；split_trval 是病人層級）。
Merlin Plus 標註（tar 內 <case>/segmentations/*.nii.gz；腫瘤檔名 *_lesion.nii.gz、其餘為 44 類器官偽標註）
  直接寫在 merlin 記錄的 label_sources，對齊：薄切 CT 翻 z；5 mm npz 翻 x 與 z。
"""
from __future__ import annotations

import os

from . import _abd_common as C

NAME = 'merlin'

THIN_RAW = '/mnt/home/tony.tu/Tony/merlin_m4/raw'
D14 = ['hydronephrosis', 'free_air', 'bowel_obstruction', 'abdominal_aortic_aneurysm',
       'biliary_ductal_dilation', 'ascites', 'appendicitis', 'hepatic_steatosis', 'osteopenia',
       'fracture', 'atherosclerosis', 'splenomegaly', 'gallstones', 'surgically_absent_gallbladder']

_cache = {}


def _paths(root):
    return {
        'split': os.path.join(root, 'Merlin', 'lists', 'split_trval.csv'),
        'npz_dir': os.path.join(root, 'Merlin', 'vol5_5mm'),
        'reports': os.path.join(root, 'Merlin', 'reports_labels', 'reports_trval.jsonl'),
        'labels14': os.path.join(root, 'Merlin', 'reports_labels', 'labels_d14_trval.jsonl'),
        'mp': os.path.join(root, 'MerlinPlus'),
    }


def _mp_manifest(root):
    """case -> archive 檔名（MerlinPlus_manifest.csv）。"""
    k = ('mpm', root)
    if k not in _cache:
        m = {}
        p = os.path.join(_paths(root)['mp'], 'MerlinPlus_manifest.csv')
        try:
            for r in C.read_csv_dicts(p):
                m[r['case']] = r['archive']
        except (OSError, KeyError):
            pass
        _cache[k] = m
    return _cache[k]


def _part_members(root, archive):
    """解析 _lists/partNNN.tsv → {case: [member,...]}（惰性、逐 part 快取）。"""
    k = ('part', root, archive)
    if k not in _cache:
        import re
        n = re.search(r'part(\d+)of', archive)
        d = {}
        if n:
            fp = os.path.join(_paths(root)['mp'], '_lists', 'part%s.tsv' % n.group(1))
            try:
                with open(fp) as f:
                    for line in f:
                        m = line.split('\t', 1)[0]
                        if '/segmentations/' in m and m.endswith('.nii.gz'):
                            d.setdefault(m.split('/')[0], []).append(m)
            except OSError:
                pass
        _cache[k] = d
    return _cache[k]


def _patients(root):
    k = ('pid', root)
    if k not in _cache:
        m = {}
        try:
            for r in C.read_csv_dicts(os.path.join(_paths(root)['mp'], 'merlin_longitudinal_metadata.csv')):
                m[r['Encrypted Accession Number']] = r['Patient ID']
        except (OSError, KeyError):
            pass
        _cache[k] = m
    return _cache[k]


def _trval(root):
    k = ('trval', root)
    if k not in _cache:
        m = {}
        try:
            for r in C.read_csv_dicts(_paths(root)['split']):
                m[r['id']] = r['split']
        except (OSError, KeyError):
            pass
        _cache[k] = m
    return _cache[k]


def locked_lesion_cases(root=None):
    """Merlin Plus 腫瘤 mask 中、不在 train/val 清單（= 官方 test_locked）的 case（預期 235；沒有影像）。"""
    root = C.shared_root(root)
    trv = _trval(root)
    out = []
    mp = _mp_manifest(root)
    seen_arch = sorted(set(mp.values()))
    for a in seen_arch:
        for c, mem in _part_members(root, a).items():
            if c not in trv and any(x.endswith('_lesion.nii.gz') for x in mem):
                out.append(c)
    return sorted(out)


def _test_side_patients(root):
    k = ('tsp', root)
    if k not in _cache:
        trv, pid = _trval(root), _patients(root)
        _cache[k] = {p for c, p in pid.items() if c not in trv}
    return _cache[k]


def _gen(root):
    P = _paths(root)
    trv = _trval(root)
    thin = set(C.listdir(THIN_RAW))
    npz = set(C.listdir(P['npz_dir']))
    pids = _patients(root)
    test_pat = _test_side_patients(root)
    mp = _mp_manifest(root)
    for cid in sorted(trv):
        split = trv[cid]
        if split not in ('train', 'val'):
            split = 'unassigned'
        fn = cid + '.nii.gz'
        has_thin = fn in thin
        has_npz = (cid + '.npz') in npz
        if not has_thin and not has_npz:
            continue
        if has_thin:
            img, kind = os.path.join(THIN_RAW, fn), 'nifti'
        else:
            img, kind = os.path.join(P['npz_dir'], cid + '.npz'), 'npz'
        pid = pids.get(cid)
        notes = ['薄切為 Merlin 原始解析度（中位約 1.25 mm）']
        if has_npz:
            notes.append('npz5mm=%s' % os.path.join(P['npz_dir'], cid + '.npz'))
        if not has_thin:
            notes.append('薄切 nii.gz 缺，改用 5 mm npz')
        if pid is not None and pid in test_pat:
            split = 'test_locked'
            notes.append('病人與 Merlin test 側共用 → test_locked')
        labels = [C.label(
            'merlin_disease14', 'cls', 'pseudo', P['labels14'], D14,
            'LLM 依報告+metadata 產生的 14 類疾病標籤（非人工）；jsonl 以 study_id=%s 取列' % cid)]
        arch = mp.get(cid)
        if arch:
            members = _part_members(root, arch).get(cid, [])
            tar = os.path.join(P['mp'], arch)
            les = sorted(m for m in members if m.endswith('_lesion.nii.gz'))
            org = sorted(m for m in members if not m.endswith('_lesion.nii.gz'))
            align = ('align: thin_nifti=flip_z; npz5mm=flip_x+flip_z(再 z 降採樣到 5mm 用 any)；'
                     'mask 值域需檢查（gallbladder 有 0/1/2）')
            if les:
                labels.append(C.label(
                    'merlinplus_tumor', 'seg', 'unknown', 'tar://%s!%s/segmentations' % (tar, cid),
                    [os.path.basename(m)[:-len('.nii.gz')] for m in les],
                    '腫瘤 mask（%d 個檔：%s）；provenance 檔案內未明載；%s；授權 CC BY-NC-ND' %
                    (len(les), ','.join(os.path.basename(m) for m in les), align)))
            if org:
                labels.append(C.label(
                    'merlinplus_organs44', 'seg', 'pseudo', 'tar://%s!%s/segmentations' % (tar, cid),
                    [os.path.basename(m)[:-len('.nii.gz')] for m in org],
                    '44 類器官偽標註（%d 檔）；%s' % (len(org), align)))
        yield C.record(
            'merlin', cid, img, kind, 'abdomen', split, patient_id=pid,
            label_sources=labels,
            report_ref='%s#%s' % (P['reports'], cid),
            license_flags=['DUA', 'non_commercial_research_only'],
            notes='; '.join(notes) + '; report_ref 格式為 <jsonl>#<case_id>（欄位 case_id）')


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
