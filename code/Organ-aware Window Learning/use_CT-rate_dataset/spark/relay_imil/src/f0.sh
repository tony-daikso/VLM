# fold 0, seed 0: gated attention MIL and top-k mean control run concurrently on the same H100 (selection on OOF fold 0 only; dev untouched)
P=/work/u3254574/Tony/hiatal_hernia_5mm/I_mil/src/i_b_mil.py
L=/work/u3254574/Tony/hiatal_hernia_5mm/I_mil/logs
$PY $P --mode cv --folds 0 --pool gated --tag gated --seed 0 --tags ct,spark --max_min 100 > $L/f0_gated_${SLURM_JOB_ID}.log 2>&1 &
P1=$!
$PY $P --mode cv --folds 0 --pool topk --topk 4 --tag topk4 --seed 0 --tags ct,spark --max_min 100 > $L/f0_topk4_${SLURM_JOB_ID}.log 2>&1 &
P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
echo "gated rc=$R1 topk rc=$R2"
exit $(( R1 + R2 ))
