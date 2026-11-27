"""fibrosis_balmil5 shared helpers (Spark GB10): paths + 5 mm audit guard.

Confounder-balanced attention-MIL for 纖維化後遺症 on the SAME pure-5 mm patches as mosaic_5mm/F_MIL (read-only reuse of
~/Desktop/Tony/mosaic_5mm/F_MIL/work/patches; lineage = F_MIL logs/lineage_rows.csv.gz: image all5mm vol5 z 5.0 mm, mask = 5 mm
TS mask run on vol5, z 5.0 mm, patch [128,3,64,64] uint8).  Labels / baseline scores = small copies (work/in, copied under
hdd.lock) of fib5 cohort / fib3 labels / fib5 final_5mm stack / fib5 full_c1_5mm MIL / r3x R3 R2 (all pure 5 mm, guarded).
HARD RULE: thin slices do not exist.  guard() raises on any open() of a forbidden path and records every data dir opened."""
import os
import socket
import sys

ROOT = "/home/daikso_spark/Desktop/Tony/fibrosis_balmil5"
FMIL = "/home/daikso_spark/Desktop/Tony/mosaic_5mm/F_MIL"
PATCHES = FMIL + "/work/patches"
IN = ROOT + "/work/in"

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "masks_thin", "out_thin", "_thin.", "/thin/", "patches_thin",
          "fib_xres", "nod_xres", "mosaic_attenuation_analysis", "/owl18/opt6/", "owl_probe/full", "owl_probe_3080/full",
          "test_locked", "valid_fixed", "valid_reports", "validation_", "/fibrosis_mil/", "/fibrosis_mil_ts", "/fibrosis_3class/work",
          "/fibrosis_analysis/work", "/A6000/", "Tony_backup", "/det5mm/", "/nod5/ft_cache", "patches_pw", "pack_spark.u8",
          "/all5mm/heads/fibrosis_stack", "airway_emb_5mm", "pbt_wall5")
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
            raise PermissionError(f"fibrosis_balmil5 5mm guard: forbidden path opened: {p}")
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
