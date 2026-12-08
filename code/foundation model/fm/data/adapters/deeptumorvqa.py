"""DeepTumorVQA 2.0 adapter（僅提供 QA 檔路徑與 case 清單；不產生獨立影像記錄）。

影像 ID 全為 AbdomenAtlas3.0Mini 的 BDMAP ID，影像由 abdomenatlas adapter 提供；
abdomenatlas 會呼叫 `case_index()` 把 label_sources(kind='vqa') 掛到對應 case，並套用切分規則。
因此本模組 iter_records 不 yield 任何記錄（避免同一 CT 兩筆）。

洩漏風險（README 實測）：train 與 val_pool 有 230 個 CT 重疊，train 與 benchmark 有 68 個重疊。
規則：benchmark 的 991 個 CT 一律 test_locked（含與 train 重疊的 68 個，在 notes 說明）。
"""
from __future__ import annotations

import json
import os

from . import _abd_common as C

NAME = 'deeptumorvqa'
ATTACH_ONLY = True  # 不產生獨立記錄，只供 abdomenatlas 掛 label_sources

_CACHE_NAME = 'deeptumorvqa_case_sets.json'
_mem = {}


def qa_paths(root=None):
    d = os.path.join(C.shared_root(root), 'DeepTumorVQA')
    return {
        'train': os.path.join(d, 'train', 'train_qa.csv'),
        'val_pool': os.path.join(d, 'train', 'val_qa_pool.csv'),
        'benchmark': os.path.join(d, 'benchmark', 'test_qa.json'),
        'benchmark_jsonl': os.path.join(d, 'benchmark', 'test_qa.jsonl'),
        'benchmark_ct_dir': os.path.join(d, 'benchmark', 'ct'),
        'agent_sft_dir': os.path.join(d, 'agent_sft'),
    }


def _ids_from_csv(path):
    s = set()
    for r in C.read_csv_dicts(path):
        s.add(r['Image ID'])
    return s


def _ids_from_jsonl(path):
    s = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                s.add(json.loads(line)['image_id'])
    return s


def case_sets(root=None):
    """回傳 {'train': set, 'val_pool': set, 'benchmark': set}。結果快取到 fm_index/_cache。"""
    root = C.shared_root(root)
    if root in _mem:
        return _mem[root]
    cache = os.path.join(C.CACHE_DIR, _CACHE_NAME)
    p = qa_paths(root)
    try:
        if (os.path.exists(cache) and os.path.getmtime(cache) >=
                max(os.path.getmtime(p['train']), os.path.getmtime(p['val_pool']))):
            d = C.json_load(cache)
            _mem[root] = {k: set(v) for k, v in d.items()}
            return _mem[root]
    except OSError:
        pass
    out = {'train': set(), 'val_pool': set(), 'benchmark': set()}
    try:
        out['train'] = _ids_from_csv(p['train'])
        out['val_pool'] = _ids_from_csv(p['val_pool'])
        if os.path.exists(p['benchmark_jsonl']):
            out['benchmark'] = _ids_from_jsonl(p['benchmark_jsonl'])
        else:
            out['benchmark'] = {x['image_id'] for x in C.json_load(p['benchmark'])}
    except (OSError, KeyError, ValueError):
        return out
    try:
        os.makedirs(C.CACHE_DIR, exist_ok=True)
        tmp = cache + '.tmp%d' % os.getpid()
        with open(tmp, 'w') as f:
            json.dump({k: sorted(v) for k, v in out.items()}, f)
        os.replace(tmp, cache)
    except OSError:
        pass
    _mem[root] = out
    return out


def case_index(root=None):
    """{BDMAP_ID: {'in': [train/val_pool/benchmark...], 'leak_notes': str}}"""
    s = case_sets(root)
    idx = {}
    for part in ('train', 'val_pool', 'benchmark'):
        for i in s[part]:
            idx.setdefault(i, []).append(part)
    out = {}
    for i, parts in idx.items():
        note = ''
        if 'benchmark' in parts:
            note = 'DeepTumorVQA benchmark CT -> test_locked'
            if 'train' in parts:
                note += '（亦在 DeepTumorVQA train，訓練 QA 必須剔除此 CT）'
        elif 'train' in parts and 'val_pool' in parts:
            note = 'DeepTumorVQA train 與 val_pool 重疊 CT'
        out[i] = {'in': parts, 'note': note}
    return out


def vqa_label_source(parts, root=None):
    p = qa_paths(root)
    return C.label(
        'deeptumorvqa_2.0', 'vqa', 'pseudo', p['train'],
        classes=[],
        notes=('QA 檔：train=%s；val_pool=%s；benchmark=%s；以 "Image ID"(image_id) 過濾本 case；'
               '本 case 出現於：%s。QA 為由 AbdomenAtlas 標註與報告自動產生。' %
               (p['train'], p['val_pool'], p['benchmark'], ','.join(parts))))


def iter_records(root=None, limit=None):
    """不產生獨立影像記錄（ATTACH_ONLY）；見 abdomenatlas。"""
    return C.run(lambda r: iter(()), root, limit)
