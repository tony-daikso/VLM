#!/bin/bash
# pbt_wall5 measure: compare.py (copy of pbt_wall/compare/src/compare.py, only CMP changed) on the cases that have BOTH
# thin (pbt_wall/measure/work/feat) and 5 mm (pbt_wall5/measure/work/feat) wall features.  CPU only, nice 10, OMP 2.
# usage: run_compare5.sh [tag] [extra compare.py args]
set -u
C=/media/daikso/Tony/CT-rate/owl18/pbt_wall5/measure/compare
PY=/home/daikso/miniconda3/envs/radar/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
cd $C; mkdir -p logs tables
comm -12 <(ls /media/daikso/Tony/CT-rate/owl18/pbt_wall5/measure/work/feat | grep "json$" | sed "s/.json$//" | sort) \
         <(ls /media/daikso/Tony/CT-rate/owl18/pbt_wall/measure/work/feat | grep "json$" | sed "s/.json$//" | sort) \
  | grep -v "^test\|^valid" > cases_same.txt
tag=${1:-same5mm}; shift || true
echo "== $tag cases $(wc -l < cases_same.txt) $*" | tee logs/$tag.log
nice -n 10 $PY -W ignore src/compare.py --tag $tag --cases $C/cases_same.txt --registry $C/routes.tsv --upper "$@" >> logs/$tag.log 2>&1
echo "exit $?" >> logs/$tag.log; echo "-> $C/tables/$tag/summary.md"
