#!/bin/bash
# nod5 env = exact pip versions of envs/d117 (torch 2.6.0+cu124, nnunetv2 2.8.1, TotalSegmentator 2.18.0, blosc2 4.15.0)
set -e
module load miniconda3/24.11.1
E=/work/u3254574/Tony/envs/nod5
B=/work/u3254574/Tony/nod5/env_build
conda create -y -p $E python=3.12.16
export PIP_CACHE_DIR=/work/u3254574/Tony/nod5/env_build/pip_cache
$E/bin/python -m pip install --no-input -r $B/requirements_d117_freeze.txt --extra-index-url https://download.pytorch.org/whl/cu124
$E/bin/python -m pip freeze > $B/nod5_freeze.txt
echo BUILD_OK
