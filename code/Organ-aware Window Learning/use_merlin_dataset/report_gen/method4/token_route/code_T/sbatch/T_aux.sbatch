#!/bin/bash
#SBATCH -J m4tr_Taux
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:40:00
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/slurm_%j.out
# Two-step generation (T1 / T2), step 1 on 1 H100: aux-head logits (L14 / L27, 60 units x 14) of Y1 (runs/Y1/best,
# code_Y1) and Y2 (runs/Y2/Y2/best, code_Y2, raw tokenizer) for calib (val outside val600) + val600, via each arm's own
# infer_tr.py with --max-new-tokens 1 (prompt forward + aux; the 1-token generations are discarded);
# then a 16-row smoke test of code_T/infer_prefix.py with the oracle list (tokenization check + forced-prefix decode).
# Outputs infer/calibT/{Y1,Y2}_aux_calib_val600.npz, infer/calibT/smoke_oracle_*.jsonl. Val only; test never read.
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
precheck || exit 1
O=$W/infer/calibT; IN=$O/aux_calib_val600.jsonl
[ -s $IN ] && [ -s $O/prefix_oracle_val600.jsonl ] || { echo "run make_calib.py first"; exit 1; }
gpu_log_start
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "[Y1 aux] start $(date)"
( cd $W/code_Y1 && $PY infer_tr.py --llm $MODEL --run $RUNS/Y1/best --root $DATA --data $IN --batch 32 --max-new-tokens 1 \
    --num-workers 6 --no-cudnn-sdp --out $O/tmp_Y1_gen1tok.jsonl --aux-out $O/Y1_aux_calib_val600.npz ) > $O/Y1_aux.log 2>&1
echo "[Y1 aux] rc $? $(date)"
echo "[Y2 aux] start $(date)"
( cd $W/code_Y2 && $PY infer_tr.py --llm $MODEL --run $RUNS/Y2/Y2/best --root $DATA --data $IN --batch 32 --max-new-tokens 1 \
    --num-workers 6 --no-cudnn-sdp --out $O/tmp_Y2_gen1tok.jsonl --aux-out $O/Y2_aux_calib_val600.npz ) > $O/Y2_aux.log 2>&1
echo "[Y2 aux] rc $? $(date)"
echo "[smoke] start $(date)"
$PY $W/code_T/infer_prefix.py --code $W/code_Y1 --llm $MODEL --run $RUNS/Y1/best --root $DATA --data $DATA/data/val600.jsonl \
    --prefix $O/prefix_oracle_val600.jsonl --decode-grid "greedy:1:0,dec:1.0:8" --limit 16 --batch 16 --no-cudnn-sdp \
    --out $O/smoke_oracle_{name}.jsonl > $O/smoke.log 2>&1
echo "[smoke] rc $? $(date)"; tail -4 $O/smoke.log
gpu_log_end "m4 token_route T1/T2 step 1: Y1 + Y2 aux logits calib+val600 (1-token fwd, bs 32) + prefix smoke 16 rows"
echo ALLDONE
