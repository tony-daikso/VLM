set -euo pipefail
T=/home/advantech/Desktop/Tony; M4=$T/VLM/OWL/report_gen/m4; F=$M4/improve; PY=$T/tools/vllm-env/bin/python
W=$F/tmp_N; NEW=$W/code_new; OLD=$M4/code_f
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p $W/out_new $W/pil_new $W/pilhy_new
echo "== unit tests (new code)"; (cd $NEW/improve && $PY test_grade_cue.py 2>&1 | tail -3; $PY test_attr_line.py 2>&1 | tail -3)
echo "== A+ build with NEW code vs existing A+ data (byte)"
for sp in train val; do
  $PY $NEW/improve/build_unit_data.py --scores $F/probe_pillar/probe_scores_pillar.csv --in $F/data_unit_v2/$sp.jsonl --out $W/out_new/aplus_$sp.jsonl --grade-cue-gt $M4/cue/cue_gt.json --stats-out $W/out_new/aplus_stats_$sp.json >/dev/null
  cmp $W/out_new/aplus_$sp.jsonl $F/data_unit_pil/$sp.jsonl && echo "  $sp identical"
  cmp $W/out_new/aplus_stats_$sp.json $F/data_unit_pil/build_stats_$sp.json && echo "  stats $sp identical"
done
$PY $NEW/improve/build_unit_data.py --scores $F/probe_pillar/probe_scores_pillar.csv --in $F/data/val600_unit_v2.jsonl --out $W/out_new/aplus_val600.jsonl --grade-cue-gt $M4/cue/cue_gt.json --stats-out $W/out_new/aplus_stats_val600.json >/dev/null
cmp $W/out_new/aplus_val600.jsonl $F/data/val600_unit_pil.jsonl && echo "  val600 identical"
echo "== hy build with NEW code vs existing hy data (byte)"
HY=$F/probe_hygrade/probe_scores_hygrade.csv
for sp in train val; do
  $PY $NEW/improve/build_unit_data.py --scores $F/probe_pillar/probe_scores_pillar.csv --in $F/data_unit_v2/$sp.jsonl --out $W/out_new/hy_$sp.jsonl --grade-cue-gt $M4/cue/cue_gt.json --hy-grade-scores $HY >/dev/null
  cmp $W/out_new/hy_$sp.jsonl $F/data_unit_pil_hy/$sp.jsonl && echo "  $sp identical"
done
echo "== pil_cue with NEW code vs existing cue / check files (A+ and hy)"
ln -sf $F/data_unit_pil/train.jsonl $W/pil_new/train.jsonl; ln -sf $F/data_unit_pil/val.jsonl $W/pil_new/val.jsonl
$PY $NEW/improve/pil_cue.py --probe-pillar $F/probe_pillar --probe $F/probe --cue-gt $M4/cue/cue_gt.json --data $W/pil_new --base $F/data_unit_v2 --val600 $F/data/val600_unit_pil.jsonl --base-val600 $F/data/val600_unit_v2.jsonl > /dev/null
cmp $W/pil_new/unit_cue_pil.json $F/data_unit_pil/unit_cue_pil.json && echo "  unit_cue_pil.json identical"
cmp $W/pil_new/pil_checks.json $F/data_unit_pil/pil_checks.json && echo "  pil_checks.json identical"
ln -sf $F/data_unit_pil_hy/train.jsonl $W/pilhy_new/train.jsonl; ln -sf $F/data_unit_pil_hy/val.jsonl $W/pilhy_new/val.jsonl
$PY $NEW/improve/pil_cue.py --probe-pillar $F/probe_pillar --probe $F/probe --cue-gt $M4/cue/cue_gt.json --data $W/pilhy_new --base $F/data_unit_v2 --val600 $F/data/val600_unit_pil_hy.jsonl --base-val600 $F/data/val600_unit_v2.jsonl --hy-grade-scores $HY --cue-json $F/probe_hygrade/unit_cue_hygrade.json --out-name unit_cue_pil_hy.json --checks-name pil_hy_checks.json --aplus-data $F/data_unit_pil --aplus-val600 $F/data/val600_unit_pil.jsonl > /dev/null
cmp $W/pilhy_new/unit_cue_pil_hy.json $F/data_unit_pil_hy/unit_cue_pil_hy.json && echo "  unit_cue_pil_hy.json identical"
cmp $W/pilhy_new/pil_hy_checks.json $F/data_unit_pil_hy/pil_hy_checks.json && echo "  pil_hy_checks.json identical"
echo "== train items through M4Dataset.__getitem__ (old / new code), md5"
for c in $OLD $NEW; do
  echo "  T_unit_gt/U_unit_gt  $($PY $W/dsmd5.py $c $F/data_unit_v2 $F/probe/unit_cue.json 0)"
  echo "  T_unit_gt_pil        $($PY $W/dsmd5.py $c $F/data_unit_pil $F/data_unit_pil/unit_cue_pil.json 1)"
  echo "  T_unit_gt_pil_hy     $($PY $W/dsmd5.py $c $F/data_unit_pil_hy $F/data_unit_pil_hy/unit_cue_pil_hy.json 1)"
done
A="T_unit_gt_val600=$M4/eval/results_proxy/T_unit_gt_val600/metrics.json A=$M4/eval/results_proxy/T_unit_gt_pil_val600/metrics.json"
for fl in "--attr-first --per-disease" "--attr-first --hy-first" ""; do
  a=$($PY $OLD/improve/summarize.py $A $fl | md5sum); b=$($PY $NEW/improve/summarize.py $A $fl | md5sum)
  echo "== summarize [$fl] old/new: ${a%% *} / ${b%% *}"
done
$PY $NEW/improve/summarize.py $A --attr-first --attr-all --stated | head -24
echo VERIFY_DONE
