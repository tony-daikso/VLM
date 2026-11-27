#!/bin/bash
#SBATCH -J m4tr_Zext
#SBATCH -A MST113181
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -o /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/logs/Z/slurm_%j.out
# Z arms step 1: Qwen3-32B-FP8 (thinking off) (vLLM 0.10.1.1, env envs/vllm) extracts QA items from train + val600
# reports. usage: sbatch -p dev -t 00:30:00 --export=ALL,LIMIT=64,OUT=qa_raw_dev.jsonl Z_extract.sbatch
#                 sbatch -p normal -t 02:00:00 --export=ALL,OUT=qa_raw.jsonl Z_extract.sbatch
source /work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route/sbatch/env.sh
VPY=$T/envs/vllm312/bin/python   # py3.12 venv on the m4tr conda python (py3.11 venv lacked Python.h for triton)
QM=$T/models/${QMODEL:-Qwen3-32B-FP8}   # dense; Qwen3-30B-A3B MoE failed (_moe_C needs GLIBC 2.29)
D=$W/data_Z
export HF_HOME=$T/hf_home VLLM_CACHE_ROOT=$T/hf_home/vllm_cache TRITON_CACHE_DIR=$T/hf_home/triton_cache
gpu_log_start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$VPY $W/code_Z/extract_qa.py --model $QM --reports $D/reports_trval.jsonl --ids $D/ids_extract.txt \
   --out $D/${OUT:-qa_raw.jsonl} --limit ${LIMIT:-0} > $LOGS/Z/extract_${SLURM_JOB_ID}.log 2>&1
RC=$?; echo "[extract] rc $RC"; tail -5 $LOGS/Z/extract_${SLURM_JOB_ID}.log
gpu_log_end "m4 token_route Z: QA extraction $(basename $QM) vLLM (${OUT:-qa_raw.jsonl}, limit ${LIMIT:-0}), rc $RC"
