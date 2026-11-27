#!/usr/bin/env python3
"""E_R4 step 1: opt6_radar block for mosaic = the R4 opt6 `rflat` recipes re-trained on radar5 for mosaic_attenuation_pattern.
Runs the UNCHANGED all5mm U5 copy of opt6.py (all5mm/heads/U5_opt6/src/opt6_u5.py, `head` sub-command) under the 5 mm
audit guard (e_common.guard: forbidden paths refused, only radar5-derived h5 files may be opened), on CT-rate CPU.
usage: python e1_opt6.py <opt6_u5 head args...>   (data paths / out_dir are fixed below)
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e_common as C  # noqa: E402

C.guard()
SCRIPT = C.U5 + "/src/opt6_u5.py"
sys.argv = [SCRIPT, "--radar_h5", C.U5D + "/radar_traindev.h5", "--split", C.U5D + "/split_used.csv",
            "--labels", C.U5D + "/labels_traindev.csv", "--aux", C.U5D + "/opt6_aux_traindev.csv",
            "--out_dir", C.E + "/opt6_radar", "head"] + sys.argv[1:] + ["--device", "cpu"]
assert "--tasks" in sys.argv and sys.argv[sys.argv.index("--tasks") + 1] == C.F
runpy.run_path(SCRIPT, run_name="__main__")
