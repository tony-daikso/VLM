set -euo pipefail
T=/home/advantech/Desktop/Tony; M4=$T/VLM/OWL/report_gen/m4; F=$M4/improve; PY=$T/tools/vllm-env/bin/python
C=${1:-$F/tmp_I/code_new}; D=$F/data_unit_pil_hy; HY=$F/probe_hygrade/probe_scores_hygrade.csv
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p $D
for sp in train val; do
  $PY $C/improve/build_unit_data.py --scores $F/probe_pillar/probe_scores_pillar.csv --in $F/data_unit_v2/$sp.jsonl --out $D/$sp.jsonl --grade-cue-gt $M4/cue/cue_gt.json --hy-grade-scores $HY --stats-out $D/build_stats_$sp.json
done
$PY $C/improve/build_unit_data.py --scores $F/probe_pillar/probe_scores_pillar.csv --in $F/data/val600_unit_v2.jsonl --out $F/data/val600_unit_pil_hy.jsonl --grade-cue-gt $M4/cue/cue_gt.json --hy-grade-scores $HY --stats-out $D/build_stats_val600.json
cp $F/data_unit_pil/TARGETS_MD5.txt $D/
$PY $C/improve/pil_cue.py --probe-pillar $F/probe_pillar --probe $F/probe --cue-gt $M4/cue/cue_gt.json --data $D --base $F/data_unit_v2 --val600 $F/data/val600_unit_pil_hy.jsonl --base-val600 $F/data/val600_unit_v2.jsonl --hy-grade-scores $HY --cue-json $F/probe_hygrade/unit_cue_hygrade.json --out-name unit_cue_pil_hy.json --checks-name pil_hy_checks.json --aplus-data $F/data_unit_pil --aplus-val600 $F/data/val600_unit_pil.jsonl > $D/pil_hy_cue.log
echo BUILD_DONE
python3 - <<PYEOF
import json
D="$D"
for sp in ("train","val","val600"):
    s=json.load(open(f"{D}/build_stats_{sp}.json")); print(sp, s["rows"], "scored", s["grade_scored"], "shown", s["grade_shown"], "line rows", s["grade_line_rows"])
c=json.load(open(f"{D}/pil_hy_checks.json"))
print("grade_cue_thr", c["grade_cue_thr"]); print("thr", c["unit_grade_thresholds"]); print("equal to A+", c["equal_to_aplus_without_hy_item_rows"])
print("rate", c["train_oof_rate_vs_labels"]["hy_grade"]); print("sim", c["train_gt_rebuild_sim"]["grades"]["hy_grade"]); print("neg at thr", c["neg_pool_values_at_thr"]["hy_grade"])
print({k:{kk:vv for kk,vv in v.items() if kk in ("rows","cue_pos","grade_shown","grade_line_rows")} for k,v in c["coverage"].items()})
PYEOF
ls -la $D
