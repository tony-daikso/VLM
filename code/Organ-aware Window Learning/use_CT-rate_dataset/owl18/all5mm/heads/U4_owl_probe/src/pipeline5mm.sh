#!/bin/bash
# U4 5 mm pipeline, run from the Mac relay (ssh aliases CT-rate, sparks). No data is stored on the Mac (pipe only).
# 1) CT-rate CPU: assemble emb_matrix.npz from all5mm/features/owl5/emb (same loader as the original, train+dev rows of split.csv)
# 2) relay matrix CT-rate -> Spark (stream)  3) Spark GB10: run_u4.sh v6 v61, then v61own
# 4) copy runs (scores + model weights + logs) back to CT-rate all5mm/heads/U4_owl_probe/out5mm/
set -eu
EMB5=${EMB5:-/media/daikso/Tony/CT-rate/owl18/all5mm/features/owl5/emb}
U=/media/daikso/Tony/CT-rate/owl18/all5mm/heads/U4_owl_probe
SP=/home/daikso_spark/Desktop/Tony/all5mm/heads/U4_owl_probe
NP=${NP:-2}
for w in baseline lung_L-600_W1500 mediastinal_L40_W400 bone_L400_W1800; do
  n=$(ssh CT-rate "ls $EMB5/$w 2>/dev/null | grep -c '\.npz$' | cat; true"); echo "$w $n files"
done
ssh CT-rate "cd $U/src && OMP_NUM_THREADS=4 ~/miniconda3/envs/radar/bin/python owl_probe.py probe --cache-only --emb-dir $EMB5 --out-dir $U/out5mm > $U/logs/out5mm_cache.log 2>&1; tail -2 $U/logs/out5mm_cache.log"
ssh CT-rate "cat $U/out5mm/cache/emb_matrix.npz" | ssh sparks "mkdir -p $SP/out5mm && cat > $SP/emb_matrix_5mm.npz.part && mv $SP/emb_matrix_5mm.npz.part $SP/emb_matrix_5mm.npz"
[ "$(ssh CT-rate "md5sum < $U/out5mm/cache/emb_matrix.npz")" = "$(ssh sparks "md5sum < $SP/emb_matrix_5mm.npz")" ] || { echo MD5_MISMATCH; exit 1; }
ssh sparks "cd $SP/src && ./run_u4.sh $SP/emb_matrix_5mm.npz $SP/out5mm $NP v6 v61 > $SP/logs/run_5mm.log 2>&1 < /dev/null && ./run_u4.sh $SP/emb_matrix_5mm.npz $SP/out5mm $NP v61own > $SP/logs/run_5mm_v61own.log 2>&1 < /dev/null; tail -3 $SP/logs/run_5mm.log $SP/logs/run_5mm_v61own.log"
ssh sparks "cd $SP/out5mm && tar cf - v6 v61 v61own" | ssh CT-rate "tar xf - -C $U/out5mm && ls $U/out5mm/*/runs"
ssh sparks "cd $SP/src && for m in v6 v61; do ~/Desktop/Tony/radar_env/bin/python compare_u4.py $SP/out5mm/\$m/runs $SP/ref/\$m $SP/data_\$m/labels_disease18.csv $SP/data_\$m/split.csv $SP/out5mm/compare_\${m}_vs_orig.csv; done" | tee /dev/stderr | ssh CT-rate "cat > $U/out5mm/compare_vs_orig.txt"
echo PIPELINE5MM_DONE
