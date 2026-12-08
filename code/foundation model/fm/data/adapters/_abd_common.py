"""腹部／全身／脊椎 adapters 共用工具（標準庫 only）。

只掃檔案系統與讀小型 csv／json／tsv；不讀 NIfTI header。
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile

SHARED = '/mnt/shared/p01/Tony'
CACHE_DIR = os.path.join(SHARED, 'fm_index', '_cache')

REGIONS = ('chest', 'abdomen', 'whole_body', 'head_neck', 'spine', 'other')


def shared_root(root=None):
    return root or SHARED


# ----------------------------------------------------------------- split ----
def bucket(key) -> int:
    """md5 穩定雜湊 → 0..99。"""
    return int(hashlib.md5(str(key).encode('utf-8')).hexdigest(), 16) % 100


def hash_split(key) -> str:
    """官方無切分：train 90%／val 5%／其餘 5% unassigned（不產生 test）。"""
    b = bucket(key)
    return 'train' if b < 90 else ('val' if b < 95 else 'unassigned')


def carve_val(key) -> str:
    """官方只有 train（無 val）時：由 train 以雜湊切出約 5% 當 val。"""
    return 'val' if 90 <= bucket(key) < 95 else 'train'


# ---------------------------------------------------------------- records ---
def label(name, kind, provenance, path, classes=None, notes=''):
    assert kind in ('seg', 'det_box', 'cls', 'report', 'vqa'), kind
    assert provenance in ('human', 'pseudo', 'mixed', 'unknown'), provenance
    return {'name': name, 'kind': kind, 'provenance': provenance,
            'path': path, 'classes': list(classes) if classes else [],
            'notes': notes}


def record(dataset, case_id, img_path, img_kind, region, split,
           patient_id=None, label_sources=None, report_ref=None,
           license_flags=None, notes=''):
    assert img_kind in ('nifti', 'npz', 'tar_nifti', 'zip_nifti',
                        'dicom_dir', 'other'), img_kind
    assert region in REGIONS, region
    assert split in ('train', 'val', 'test', 'test_locked', 'unassigned'), split
    return {
        'dataset': dataset,
        'case_id': str(case_id),
        'patient_id': None if patient_id is None else str(patient_id),
        'img_path': img_path,
        'img_kind': img_kind,
        'label_sources': list(label_sources or []),
        'report_ref': report_ref,
        'region': region,
        'split': split,
        'license_flags': list(license_flags or []),
        'notes': notes,
    }


def run(gen_fn, root, limit):
    """包裝 generator：支援 limit，且單一資料夾異常不丟例外。"""
    def _g():
        try:
            for r in gen_fn(shared_root(root)):
                yield r
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:  # 無法對應不丟例外
            return
    g = _g()
    if limit is not None:
        g = itertools.islice(g, int(limit))
    return g


# ------------------------------------------------------------------- fs -----
def listdir(path):
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def is_complete_name(name: str) -> bool:
    """下載腳本先寫 .part、大小核對後才改名：不含 .part/.tmp 即視為已完成。"""
    return not (name.endswith('.part') or name.endswith('.tmp')
                or '.part' in name or name.startswith('.'))


def read_csv_dicts(path, delimiter=',', encoding='utf-8-sig'):
    csv.field_size_limit(2 ** 31 - 1)
    with open(path, newline='', encoding=encoding) as f:
        for r in csv.DictReader(f, delimiter=delimiter):
            yield r


# ------------------------------------------------------------- archives -----
def zip_names(path):
    """zip 目錄（central directory，快）。失敗回傳 None。"""
    try:
        with zipfile.ZipFile(path) as z:
            return z.namelist()
    except (OSError, zipfile.BadZipFile, NotImplementedError):
        return None


def tar_names_uncompressed(path):
    """未壓縮 .tar（用 seek 跳過資料，快）。"""
    import tarfile
    try:
        with tarfile.open(path, 'r:') as t:
            return t.getnames()
    except (OSError, tarfile.TarError):
        return None


def zip_read(path, member):
    with zipfile.ZipFile(path) as z:
        return z.read(member)


# ----------------------------------------------------------------- xlsx -----
_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def read_xlsx_rows(path, sheet='xl/worksheets/sheet1.xml'):
    """極簡 xlsx 讀取（zipfile + xml）。回傳 list[list[str]]（空格為 ''）。"""
    with zipfile.ZipFile(path) as z:
        ss = []
        if 'xl/sharedStrings.xml' in z.namelist():
            root = ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in root.findall('m:si', _NS):
                ss.append(''.join(t.text or '' for t in si.iter(
                    '{%s}t' % _NS['m'])))
        root = ET.fromstring(z.read(sheet))
    rows = []
    for row in root.iter('{%s}row' % _NS['m']):
        cur = {}
        for c in row.findall('m:c', _NS):
            ref = c.get('r')
            col = re.match(r'[A-Z]+', ref).group(0)
            v = c.find('m:v', _NS)
            if v is None:
                is_ = c.find('m:is', _NS)
                val = ''.join(t.text or '' for t in is_.iter(
                    '{%s}t' % _NS['m'])) if is_ is not None else ''
            elif c.get('t') == 's':
                val = ss[int(v.text)]
            else:
                val = v.text or ''
            cur[col] = val
        if cur:
            def colnum(s):
                n = 0
                for ch in s:
                    n = n * 26 + ord(ch) - 64
                return n
            m = max(colnum(k) for k in cur)
            arr = [''] * m
            for k, v in cur.items():
                arr[colnum(k) - 1] = v
            rows.append(arr)
    return rows


def json_load(path):
    with open(path) as f:
        return json.load(f)
