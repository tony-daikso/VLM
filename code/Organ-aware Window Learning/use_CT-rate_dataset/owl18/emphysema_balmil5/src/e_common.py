"""emphysema_balmil5 (I3): confounder-balanced attention-MIL for 肺氣腫 on the SAME pure-5 mm patches as mosaic_5mm/F_MIL.

HARD RULE: thin slices do not exist.  Inputs are only
  * work/patches/<id>.npy : byte copies (md5-checked sample, hard links for the 5,146 already on CT-rate) of
    mosaic_5mm/F_MIL/work/patches, produced by F_MIL f_extract.py from all5mm vol5 (5.0 mm boxcar slabs, z asserted 5 mm,
    RAS asserted) + the 5 mm TotalSegmentator mask run ON vol5 (mask z asserted 5 mm, mask grid == vol5 grid asserted).
  * labels / covariates / current-best scores: emphysema_5mm/final/scores (pure 5 mm official D0 model), lung5mm_table.
guard() installs a sys.addaudithook that raises on any open() of a forbidden path and records every data directory opened."""
import os
import socket
import sys

HOST = "ct"
ROOT = "/media/daikso/Tony/CT-rate/owl18/emphysema_balmil5"
O = "/media/daikso/Tony/CT-rate/owl18"
LOCK = O + "/hdd.lock"

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "masks_thin", "out_thin", "_thin.", "/thin/",
          "mosaic_attenuation_analysis", "/owl18/opt6/", "owl_probe/full", "owl_probe_3080/full",
          "test_locked", "valid_fixed", "valid_reports", "validation_", "/fibrosis_mil/", "airway_emb_5mm", "pbt_wall5",
          "/redo5mm/atelectasis/deprecated", "/det5mm/", "/nod5/ft_cache", "/emphysema_analysis/", "/emphysema_severity/work")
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
            raise PermissionError(f"emphysema_balmil5 5mm guard: forbidden path opened: {p}")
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
