set -euo pipefail
T=/home/advantech/Desktop/Tony; M4=$T/VLM/OWL/report_gen/m4; F=$M4/improve; PY=$T/tools/vllm-env/bin/python
C=${1:-$F/tmp_N/code_new}; D=$F/data_unit_pil_attr
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p $D
A="--aplus-data $F/data_unit_pil --aplus-val600 $F/data/val600_unit_pil.jsonl --out $D --out-val600 $F/data/val600_unit_pil_attr.jsonl"
$PY $C/improve/build_attr_data.py $A --targets-train $M4/inputs/targets_v2/targets_train.jsonl > $D/build_attr.log
cp $F/data_unit_pil/TARGETS_MD5.txt $D/
echo BUILD_DONE
$PY $C/improve/build_attr_data.py $A --check --cue-gt $M4/cue/cue_gt.json --llm $T/models/Lingshu-7B --check-passes 3 > $D/attr_checks.log
echo CHECK_DONE
ls -la $D $F/data/val600_unit_pil_attr.jsonl
