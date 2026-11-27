#!/bin/bash
# wait for thin patches + ids_pair_ok.txt (chain), then run cell 3 on the 3080 once.
cd /media/daikso/Tony/CT-rate/owl18/fib_xres/model
until grep -q "patches end" logs/chain.log && [ -s lists/ids_pair_ok.txt ]; do sleep 300; done
[ -f runs/xinfer_5mm_c1/xinfer.done ] || bash src/run_xinfer_3080.sh
