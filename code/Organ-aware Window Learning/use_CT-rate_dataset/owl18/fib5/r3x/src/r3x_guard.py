"""r3x audit guard (fib5/r3x): raise on any open / listdir / scandir of a forbidden path.

Forbidden (5 mm-only rule + held-out sets):
  test_locked, official CT-RATE validation (valid / valid_fixed / official_valid / valid_scores), /media/daikso/CTDATA,
  old thin masks owl18/masks/, ft_cache (thin), old fibrosis_mil outputs (thin), fibrosis_mil_ts, out_thin / out_thinhw /
  runs_thin / repro caches, A6000 backup (thin scores), thin R3 original (fibrosis_3class/work), thin R2 (master.pkl),
  all5mm/heads/fibrosis_stack (built on the void thin-mask MIL).
install() adds a sys.addaudithook (python-level open / os.listdir / os.scandir / glob / shutil); check(p) is also called
explicitly for paths handed to C libraries (h5py)."""
import os
import re
import sys

FORBID = [
    (r"test_locked", "test_locked"),
    (r"(^|[/_.-])valid(_fixed)?([/_.-]|$)|/valid/|official_valid|valid_scores", "official validation set"),
    (r"CTDATA", "/media/daikso/CTDATA"),
    (r"/owl18/masks(/|$)", "old thin TS masks (owl18/masks)"),
    (r"(^|/)ft_cache(/|$)", "old ft_cache (thin)"),
    (r"/fibrosis_mil(/|$)", "old fibrosis_mil outputs (thin)"),
    (r"/fibrosis_mil_ts(/|$)", "old fibrosis_mil_ts (thin)"),
    (r"/A6000/|Tony_backup_2026", "A6000 thin backup"),
    (r"/fibrosis_3class/work(/|$)", "thin R3 original"),
    (r"/fibrosis_analysis/work(/|$)", "thin R2 original (master.pkl)"),
    (r"/(out_thin|out_thinhw|runs_thin|runs_thin_rerun|out_repro|repro|ref_thin|work/repro|repro_thin[^/]*)(/|$)", "thin rebuild / repro cache"),
    (r"/all5mm/heads/fibrosis_stack(/|$)", "all5mm stack built on the void (thin-mask) MIL"),
]
_RX = [(re.compile(p), w) for p, w in FORBID]
EVENTS = {"open", "os.listdir", "os.scandir", "glob.glob", "glob.glob/2", "shutil.copyfile", "shutil.rmtree", "os.remove", "os.unlink"}


class GuardError(RuntimeError):
    pass


def check(p, what="path"):
    if p is None or isinstance(p, int):
        return p
    s = os.fsdecode(p) if isinstance(p, (bytes, os.PathLike)) else str(p)
    for cand in (s, os.path.realpath(s) if s else s):
        for rx, why in _RX:
            if cand and rx.search(cand):
                raise GuardError(f"R3X_GUARD: refusing {what} {s!r}: {why}")
    return p


def _hook(event, args):
    if event in EVENTS and args:
        a0 = args[0]
        if event in ("os.remove", "os.unlink", "shutil.rmtree"):
            s = os.fsdecode(a0) if isinstance(a0, (str, bytes, os.PathLike)) else ""
            if not s.startswith(TMP_OK):           # library temp files only; never an existing data / result file
                raise GuardError(f"R3X_GUARD: deleting is not allowed ({a0!r})")
            return
        if isinstance(a0, (str, bytes, os.PathLike)):
            check(a0, event)


_INSTALLED = False
import tempfile  # noqa: E402
TMP_OK = tuple({"/tmp/", "/dev/shm/", "/var/tmp/", tempfile.gettempdir().rstrip("/") + "/"})


def install():
    global _INSTALLED
    if not _INSTALLED:
        sys.addaudithook(_hook)
        _INSTALLED = True


def guard_ids(ids, what="ids"):
    bad = [v for v in ids if not str(v).startswith("train_")]
    if bad:
        raise GuardError(f"R3X_GUARD: {what} has {len(bad)} non-train_ ids, e.g. {bad[:3]}")


def selftest():
    install()
    for p in ["/x/test_locked/a", "/media/daikso/CTDATA/x", "/x/valid_fixed/y.nii.gz", "/media/daikso/Tony/CT-rate/owl18/masks/a.nii.gz",
              "/media/daikso/Tony/CT-rate/owl18/ft_cache/a", "/media/daikso/Tony/CT-rate/owl18/fibrosis_mil/runs/x",
              "/media/daikso/Tony/A6000/Tony_backup_20261116/x", "/a/U6_stacks/out_thinhw/R3", "/a/fibrosis_3class/work/x.npz"]:
        try:
            open(p)
            raise AssertionError("guard missed " + p)
        except GuardError:
            pass
    for p in ["/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks/a.nii.gz", "/home/x/Desktop/Tony/nod5/masks5/a.nii.gz",
              "/media/daikso/Tony/CT-rate/owl18/fibrosis_3class/labels_fib3_v1.csv", "/x/sklearn/utils/validation.py",
              "/media/daikso/Tony/CT-rate/owl18/all5mm/heads/U6_stacks/out5mm/R3"]:
        check(p)
    print("R3X_GUARD_SELFTEST_OK")


if __name__ == "__main__":
    selftest()
