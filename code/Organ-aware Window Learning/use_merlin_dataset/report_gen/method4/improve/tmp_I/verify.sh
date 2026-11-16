set -euo pipefail
T=/home/advantech/Desktop/Tony; M4=$T/VLM/OWL/report_gen/m4; F=$M4/improve; PY=$T/tools/vllm-env/bin/python
W=$F/tmp_I; NEW=$W/code_new; OLD=$M4/code_f
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p $W/out_new $W/out_old $W/pil_new
echo "== unit tests (new code)"; (cd $NEW/improve && $PY test_grade_cue.py 2>&1 | tail -3)
echo "== A+ build with NEW code vs existing A+ data (byte)"
for sp in train val; do
  $PY $NEW/improve/build_unit_data.py --scores $F/probe_pillar/probe_scores_pillar.csv --in $F/data_unit_v2/$sp.jsonl --out $W/out_new/aplus_$sp.jsonl --grade-cue-gt $M4/cue/cue_gt.json --stats-out $W/out_new/aplus_stats_$sp.json >/dev/null
  cmp $W/out_new/aplus_$sp.jsonl $F/data_unit_pil/$sp.jsonl && echo "  $sp identical"
  cmp $W/out_new/aplus_stats_$sp.json $F/data_unit_pil/build_stats_$sp.json && echo "  stats $sp identical"
done
$PY $NEW/improve/build_unit_data.py --scores $F/probe_pillar/probe_scores_pillar.csv --in $F/data/val600_unit_v2.jsonl --out $W/out_new/aplus_val600.jsonl --grade-cue-gt $M4/cue/cue_gt.json --stats-out $W/out_new/aplus_stats_val600.json >/dev/null
cmp $W/out_new/aplus_val600.jsonl $F/data/val600_unit_pil.jsonl && echo "  val600 identical"
cmp $W/out_new/aplus_stats_val600.json $F/data_unit_pil/build_stats_val600.json && echo "  stats val600 identical"
echo "== default build (no grade): old vs new code (byte)"
for c in old new; do d=$OLD; [ $c = new ] && d=$NEW
  for sp in train val; do $PY $d/improve/build_unit_data.py --scores $F/probe/probe_scores.csv --in $F/data_unit_v2/$sp.jsonl --out $W/out_$c/unit_$sp.jsonl >/dev/null; done; done
for sp in train val; do cmp $W/out_old/unit_$sp.jsonl $W/out_new/unit_$sp.jsonl && echo "  $sp identical"; done
echo "== pil_cue default args with NEW code vs existing unit_cue_pil.json / pil_checks.json"
ln -sf $F/data_unit_pil/train.jsonl $W/pil_new/train.jsonl; ln -sf $F/data_unit_pil/val.jsonl $W/pil_new/val.jsonl
$PY $NEW/improve/pil_cue.py --probe-pillar $F/probe_pillar --probe $F/probe --cue-gt $M4/cue/cue_gt.json --data $W/pil_new --base $F/data_unit_v2 --val600 $F/data/val600_unit_pil.jsonl --base-val600 $F/data/val600_unit_v2.jsonl > /dev/null
cmp $W/pil_new/unit_cue_pil.json $F/data_unit_pil/unit_cue_pil.json && echo "  unit_cue_pil.json identical"
cmp $W/pil_new/pil_checks.json $F/data_unit_pil/pil_checks.json && echo "  pil_checks.json identical"
echo "== train-time rebuilt prompts md5 (old / new code)"
for c in $OLD $NEW; do
  echo "  T_unit_gt/U_unit_gt  $($PY $W/simmd5.py $c $F/data_unit_v2 $F/probe/unit_cue.json 0)"
  echo "  T_unit_gt_pil        $($PY $W/simmd5.py $c $F/data_unit_pil $F/data_unit_pil/unit_cue_pil.json 1)"
done
for f in summarize.py; do
  a=$($PY $OLD/improve/summarize.py T_unit_gt_val600=$M4/eval/results_proxy/T_unit_gt_val600/metrics.json A=$M4/eval/results_proxy/T_unit_gt_pil_val600/metrics.json --attr-first --per-disease | md5sum)
  b=$($PY $NEW/improve/summarize.py T_unit_gt_val600=$M4/eval/results_proxy/T_unit_gt_val600/metrics.json A=$M4/eval/results_proxy/T_unit_gt_pil_val600/metrics.json --attr-first --per-disease | md5sum)
  echo "== summarize default output old/new: $a / $b"
done
$PY $NEW/improve/summarize.py PIL=$M4/eval/results_proxy/T_unit_gt_pil_val600/metrics.json --attr-first --hy-first | head -6
echo VERIFY_DONE
