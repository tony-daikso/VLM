#!/usr/bin/env python3
"""r3x wrapper: runs the U5 opt6_u5.py (unchanged, read from <u5_src>) under the r3x audit guard.
usage: r3x_opt6.py <u5_src_dir> <opt6_u5 args...>   (paths in the args are guard-checked before anything is read;
h5py opens are C-level, so --radar_h5 is checked explicitly here)."""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3x_guard as G  # noqa: E402

G.install()
src = sys.argv[1]
args = sys.argv[2:]
for x in args:
    if x.startswith("/") or x.startswith("~"):
        G.check(x, "arg")
for i, x in enumerate(args):
    if x.startswith("--") and "=" in x:
        G.check(x.split("=", 1)[1], "arg")
sys.path.insert(0, src)
sys.argv = [os.path.join(src, "opt6_u5.py")] + args
runpy.run_path(sys.argv[0], run_name="__main__")
