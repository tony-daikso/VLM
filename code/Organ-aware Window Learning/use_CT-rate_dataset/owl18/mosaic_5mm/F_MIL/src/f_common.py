"""F_MIL (mosaic_5mm group F) shared helpers: host paths + 5 mm audit guard.

HARD RULE: thin slices do not exist.  Every pixel / mask / patch position / crop box / feature / upstream score used here comes
from the simulated 5 mm pipeline: all5mm vol5 (det5mm thick_slab boxcar, 5.0 mm slabs, read with all5mm a5_prep.load_vol5) and
the 5 mm TotalSegmentator mask (all5mm/features/masks = TS total run ON vol5; Spark copy nod5/masks5, md5-identical).
guard() installs a sys.addaudithook that raises on any open() of a forbidden path and records every data directory opened."""
import os
import socket
import sys

HOST = "spark" if os.path.isdir("/home/daikso_spark") else "ct"
if HOST == "spark":
    ROOT = "/home/daikso_spark/Desktop/Tony/mosaic_5mm/F_MIL"
    A5 = "/home/daikso_spark/Desktop/Tony/all5mm"
    VOL5 = A5 + "/vol5"
    MASKS = "/home/daikso_spark/Desktop/Tony/nod5/masks5"          # md5-identical copy of all5mm/features/masks (Spark ids)
    LOCK = None
    if os.environ.get("F_FROMCT"):   # byte copies of CT-rate all5mm vol5 + 5 mm masks shipped (under hdd.lock) by G group
        _G = "/home/daikso_spark/Desktop/Tony/mosaic_5mm/G_dethead/work/from_ct/media/daikso/Tony/CT-rate/owl18/all5mm"
        VOL5 = _G + "/vol5"
        MASKS = _G + "/features/masks"
        HOST = "spark_fromct"
else:
    ROOT = "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/F_MIL"
    A5 = "/media/daikso/Tony/CT-rate/owl18/all5mm"
    VOL5 = A5 + "/vol5"
    MASKS = A5 + "/features/masks"
    LOCK = "/media/daikso/Tony/CT-rate/owl18/hdd.lock"

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "masks_thin", "out_thin", "_thin.", "/thin/",
          "mosaic_attenuation_analysis", "/owl18/opt6/", "owl_probe/full", "owl_probe_3080/full",
          "test_locked", "valid_fixed", "valid_reports", "validation_", "/fibrosis_mil/", "airway_emb_5mm", "pbt_wall5",
          "/redo5mm/atelectasis/deprecated", "/det5mm/", "/nod5/ft_cache")
OPENED = set()


def _audit(ev, args):
    if ev != "open" or not args:
        return
    a = args[0]
    if isinstance(a, int):
        return
    try:
        p = os.fsdecode(a)
    except Exception:
        return
    for f in FORBID:
        if f in p:
            raise PermissionError(f"F_MIL 5mm guard: forbidden path opened: {p}")
    if p.startswith("/") and not p.startswith(("/proc", "/sys", "/dev", "/usr", "/etc", "/lib", "/tmp", "/run")) \
            and "site-packages" not in p and "/envs/" not in p and "radar_env" not in p and ".cache" not in p \
            and "miniconda" not in p and "/venvs/" not in p:
        OPENED.add(os.path.dirname(p))


def guard():
    sys.addaudithook(_audit)


def opened_dirs():
    return sorted(OPENED)


def hostname():
    return socket.gethostname()
