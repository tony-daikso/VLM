"""PANORAMA（Zenodo 13715870）adapter —— 目前未完成，不產生記錄。

2026-12-08 實測：PANORAMA/batch_1.zip 僅 33.99 GB（應為 49.34 GB；仍在續傳，尚無 central directory，zipfile 無法開啟），
batch_2.zip 僅 75 MB（剛開始）；沒有 DL_DONE。依「只處理已完成」規則：zip 若無法開啟就略過。
完成後（zipfile 可開啟）將以 zip_nifti 產生記錄；結構待下載完成後確認（影像/標註的 zip 內路徑尚不可知），
故目前即使 zip 可開啟也只回報、不猜測路徑。
"""
from __future__ import annotations

from . import _abd_common as C

NAME = 'panorama'


def _gen(root):
    return
    yield  # noqa


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
