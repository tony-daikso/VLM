"""ULS23（Zenodo 10035161）adapter —— 不產生記錄。

實測：ULS23_Part1.zip 是 4 卷分割 zip（.z01–.z03 + .zip，共約 15.9 GB，完整），但其 central directory 只有 12 個項目，
內容為「巢狀 zip」（novel_data/ULS23_DeepLesion3D/images.zip、categories.zip、ULS23_Radboudumc_Bone/images.zip、
ULS23_Radboudumc_Pancreas/images.zip …），且 README 載明內容是「圍繞單一病灶裁切的 VOI（256x256x128）」而非完整 CT；
標註不在此封包（在 GitHub ULS23 repo）。zipfile 不支援跨卷 zip。故在解壓（需 7z／zip -s 0 合併）前無法列出影像，
也不屬於完整 CT；不產生記錄，待使用者決定是否解壓再做。
"""
from __future__ import annotations

from . import _abd_common as C

NAME = 'uls23'


def _gen(root):
    return
    yield  # noqa


def iter_records(root=None, limit=None):
    return C.run(_gen, root, limit)
