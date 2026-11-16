#!/usr/bin/env bash
# usage: bash run_extract.sh <ids comma list> <out dir> <tag> [extra args]
cd ~/Desktop/Tony/VLM/ctrate_owl18/ctfm
export PYTHONWARNINGS=ignore
exec venv/bin/python src/extract_ctfm.py --ids "$1" --out "$2" --workers 3 --tag "$3" "${@:4}"
