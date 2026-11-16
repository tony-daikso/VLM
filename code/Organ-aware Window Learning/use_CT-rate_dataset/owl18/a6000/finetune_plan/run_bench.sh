#!/bin/bash
cd ~/Desktop/Tony/VLM/ctrate_owl18/finetune_plan
R=~/miniconda3/envs/radar/bin/python; C=~/Desktop/Tony/VLM/ctrate_owl18/ctfm/venv/bin/python
nice -n 10 $R bench_gpu.py --group ts --vram-gb 10
nice -n 10 $C bench_gpu.py --group ctfm --vram-gb 10
nice -n 10 $R bench_gpu.py --group radar --vram-gb 10
echo BENCH_DONE
