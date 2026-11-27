#!/bin/bash
# U3 5 mm run, driven from the Mac (CT-rate and Spark cannot ssh to each other). Blocks until done (~1.5-2 h).
# 1) copy radar5.h5 CT-rate -> Spark, 2) run the 5 base models on Spark GPU/CPU, 3) copy out5mm back to CT-rate.
set -euo pipefail
CT=/media/daikso/Tony/CT-rate/owl18/all5mm
SP='~/Desktop/Tony/all5mm/heads/U3_radar_base'
ssh CT-rate "test -f $CT/features/radar5.h5"
ssh CT-rate "cat $CT/features/radar5.h5" | ssh sparks "cat > $SP/data/radar5.h5"
ssh sparks "cd $SP && bash src/run_u3.sh \$PWD/data/radar5.h5 \$PWD/out5mm \$PWD/out_thin > logs/run_5mm.out 2>&1; cat out5mm/logs/DONE.json; cat out5mm/logs/eval.log"
ssh sparks "cd $SP && tar cf - out5mm" | ssh CT-rate "cd $CT/heads/U3_radar_base && tar xf - && ls out5mm"
