"""胸部 adapter 共用工具（只供 ctrate / radgenome / inspect / bimcv_r / public_ct 胸部 adapter 使用）。

adapter 不讀 NIfTI header，只掃檔案系統、讀小型 csv/json/tsv、讀 zip/rar 目錄。
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import struct
import sys
import zipfile
from collections import Counter

TONY = "/mnt/shared/p01/Tony"

csv.field_size_limit(10 ** 9)


def stable_bucket(key: str) -> int:
    """md5 穩定雜湊 → 0..99。"""
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 100


def hash_split(patient_id, case_id: str) -> str:
    """官方無切分時：train 90% / val 5% / unassigned 5%（不產生 test；test_locked 留給官方隱藏集）。"""
    b = stable_bucket(str(patient_id) if patient_id else str(case_id))
    if b < 90:
        return "train"
    if b < 95:
        return "val"
    return "unassigned"


def label_source(name, kind, provenance, path, classes=None, notes=""):
    return {"name": name, "kind": kind, "provenance": provenance, "path": path,
            "classes": list(classes) if classes else [], "notes": notes}


def make_record(dataset, case_id, img_path, img_kind, region, split, patient_id=None,
                label_sources=None, report_ref=None, license_flags=None, notes=""):
    return {
        "dataset": dataset, "case_id": case_id,
        "patient_id": None if patient_id is None else str(patient_id),
        "img_path": img_path, "img_kind": img_kind,
        "label_sources": label_sources or [], "report_ref": report_ref,
        "region": region, "split": split,
        "license_flags": list(license_flags or []), "notes": notes,
    }


def read_csv_rows(path, delimiter=","):
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f, delimiter=delimiter)


def zip_names(path):
    """zip 目錄（central directory）檔名清單，略過 __MACOSX 與目錄項。"""
    try:
        with zipfile.ZipFile(path) as z:
            return [n for n in z.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")
                    and ".DS_Store" not in n]
    except (zipfile.BadZipFile, OSError):
        return []


def zenodo_complete(path):
    """檔案大小是否等於同資料夾 zenodo_meta_*.json 記載的大小（下載未完成時為 False；無 meta 時為 True）。"""
    d, base = os.path.split(path)
    try:
        metas = [f for f in os.listdir(d) if f.startswith("zenodo_meta_") and f.endswith(".json")]
    except OSError:
        return False
    for m in metas:
        try:
            with open(os.path.join(d, m)) as f:
                files = json.load(f).get("files", [])
        except Exception:
            continue
        for x in files:
            if x.get("key") == base and "size" in x:
                try:
                    return os.path.getsize(path) == int(x["size"])
                except OSError:
                    return False
    return True


def rar4_names(path):
    """只讀檔頭走訪 RAR4 的檔名（不解壓；每個檔案 1 次 seek）。失敗回傳已讀到的部分。"""
    names = []
    try:
        with open(path, "rb") as f:
            if f.read(7) != b"Rar!\x1a\x07\x00":
                return names
            pos = 7
            while True:
                f.seek(pos)
                h = f.read(7)
                if len(h) < 7:
                    break
                _crc, htype, flags, hsize = struct.unpack("<HBHH", h)
                if hsize < 7:
                    break
                add = 0
                if htype == 0x74:  # file header
                    rest = f.read(25 if hsize >= 32 else 0)
                    if len(rest) < 25:
                        break
                    packsize = struct.unpack("<I", rest[0:4])[0]
                    namesize = struct.unpack("<H", rest[19:21])[0]
                    extra = 8 if flags & 0x100 else 0
                    if extra:
                        hi = f.read(8)
                        packsize += struct.unpack("<I", hi[0:4])[0] << 32
                    nm = f.read(namesize).decode("utf-8", "replace")
                    names.append(nm.replace("\\", "/"))
                    add = packsize
                elif flags & 0x8000:
                    ab = f.read(4)
                    if len(ab) < 4:
                        break
                    add = struct.unpack("<I", ab)[0]
                if htype == 0x7b:  # end of archive
                    break
                pos += hsize + add
    except OSError:
        pass
    return names


def scan_names(d, suffix):
    """os.scandir 取檔名集合（不 stat）。"""
    out = set()
    try:
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(suffix):
                    out.add(e.name[: -len(suffix)])
    except OSError:
        pass
    return out


# ---------------------------------------------------------------- CT-RATE 共用
def ctrate_dir(root=None):
    return root or os.path.join(TONY, "CT-RATE")


def ctrate_split_map(ct_root):
    """volume -> (patient_id, text_id, split)；split: train->train, dev->val。
    dev 是專案內自 CT-RATE 官方 train 切出的 2,384 筆（官方 valid 不在 vol5_5mm）。"""
    out = {}
    p = os.path.join(ct_root, "labels", "split_traindev_full.csv")
    if not os.path.exists(p):
        return out
    for r in read_csv_rows(p):
        s = r.get("split", "")
        out[r["volume"]] = (r.get("patient_id") or None, r.get("text_id") or None,
                            "train" if s == "train" else "val" if s == "dev" else "unassigned")
    return out


def rexg_hidden_patients(rexg_root):
    """ReXGroundingCT 隱藏 test 病例（dataset.json test + MICCAI test，僅有檔名）。
    回傳 (case_id 集合, patient_id 集合)；CT-RATE 的 patient_id = case_id 去掉 _<scan>_<n>。"""
    cases = set()
    for fn in ("dataset.json", "MICCAI_challenge_dataset.json"):
        p = os.path.join(rexg_root, fn)
        if not os.path.exists(p):
            continue
        try:
            with open(p) as f:
                d = json.load(f)
        except Exception:
            continue
        for x in d.get("test", []):
            cases.add(x["name"].replace(".nii.gz", ""))
    pats = {ctrate_patient(c) for c in cases}
    return cases, pats


_CT_PAT = re.compile(r"^((?:train|valid)_\d+)_[a-z]+_\d+$")


def ctrate_patient(case_id):
    m = _CT_PAT.match(case_id)
    return m.group(1) if m else None


def cli(module):
    """python -m fm.data.adapters.<name> [--count-only] [--limit N] [--root DIR]"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--root", default=None)
    a = ap.parse_args()
    n = 0
    sp, rg = Counter(), Counter()
    for r in module.iter_records(root=a.root, limit=a.limit):
        n += 1
        sp[r["split"]] += 1
        rg[r["region"]] += 1
        if not a.count_only:
            print(json.dumps(r, ensure_ascii=False))
    print(f"[{module.NAME}] records={n} split={dict(sp)} region={dict(rg)} "
          f"stats={getattr(module, 'STATS', {})}", file=sys.stderr)
