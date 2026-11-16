#!/bin/bash
# (11-07) A6000 GPU shared with other jobs: run a6_ncG.sh only after a6_nc_b.sh is done (one final pass).
cd ~/Desktop/Tony/VLM/OWL/cg10k_nc; until grep -q NC_B_DONE ncb.log; do sleep 120; done
echo "$(date +%T) start a6_ncG.sh after NC_B_DONE"; bash a6_ncG.sh
