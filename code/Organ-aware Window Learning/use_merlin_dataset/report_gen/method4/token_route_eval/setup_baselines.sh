#!/bin/bash
# One-off (Spark, CPU): per-case attribute flags for the 4 comparison arms from their saved val600 generations and the
# A6000 Qwen cache (no requests). Each run asserts its 21 counts equal the arm's original metrics.json.
# inputs staged 11-24 from CT-rate /media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/report_gen/m4/
#   eval/results_{f,cue}/<arm>/metrics.json -> baselines/<arm>/ ; gen_{f,p,cue} val600 jsonl -> baselines/gen/
#   eval/qwen_extract_cache{,_F}.jsonl -> eval/seed_cache_A6000.jsonl (concatenated; also seeds qwen_extract_cache_tr.jsonl)
set -euo pipefail
E=${E:-$HOME/Desktop/Tony/VLM/OWL/report_gen/m4/token_route_eval}
PY=${PY:-$HOME/Desktop/Tony/radar_env/bin/python}
for a in T_gt_val600 P_gt_val600 T_unit_gt_pil_val600 T_unit_gt_pil_attr_val600; do
    nice -n 19 "$PY" "$E/code/attr_table.py" --gen "$E/baselines/gen/$a.jsonl" --out "$E/baselines/$a" --title "$a" \
        --labels "$E/inputs/labels_val.jsonl" --meta "$E/inputs/metadata.csv" --disease14-dir "$E/disease14" \
        --targets "$E/inputs/targets_val.jsonl" --ids "$E/inputs/val_qwen_subset_ids.txt" \
        --cache "$E/eval/seed_cache_A6000.jsonl" --metrics "$E/baselines/$a/metrics.json"
done
