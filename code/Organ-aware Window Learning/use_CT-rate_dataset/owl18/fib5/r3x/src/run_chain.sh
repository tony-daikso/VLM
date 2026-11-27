#!/bin/bash
# r3x chain (CT-rate CPU): wait for the CT-rate quant job -> full candidate OOF (selection on train OOF M1 only)
# -> final (selected R3 + R2 refit, U6-compatible outputs in r3x/R3 r3x/R2, ONE dev evaluation, work/dev.done lock)
cd /media/daikso/Tony/CT-rate/owl18/fib5/r3x
PY=/home/daikso/miniconda3/envs/radar/bin/python
until grep -q "QUANT_DONE\|Traceback" logs/quant_ct.log; do sleep 300; done
grep -q Traceback logs/quant_ct.log && { echo "CHAIN_STOP quant_ct traceback" >> logs/chain.txt; exit 1; }
ok=$($PY -c "import pandas as pd; d=pd.read_csv(\"quant/quant_ct.csv\"); print(int((d.status==\"ok\").mean()*1000))")
[ "$ok" -ge 950 ] || { echo "CHAIN_STOP quant_ct ok fraction ${ok}/1000 < 950" >> logs/chain.txt; exit 1; }
echo "CHAIN quant ok ${ok}/1000 $(date)" >> logs/chain.txt
OMP_NUM_THREADS=2 nice -n 5 $PY src/r3x_fit.py oof > logs/oof_full.log 2>&1 || { echo "CHAIN_STOP oof failed" >> logs/chain.txt; exit 1; }
echo "CHAIN oof done $(date)" >> logs/chain.txt
OMP_NUM_THREADS=2 nice -n 5 $PY src/r3x_fit.py final > logs/final.log 2>&1 || { echo "CHAIN_STOP final failed" >> logs/chain.txt; exit 1; }
echo "CHAIN_DONE $(date)" >> logs/chain.txt
