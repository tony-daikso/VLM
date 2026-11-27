# step 0 = 1-GPU benchmark (go / no-go), can run on a PARTIAL thin upload (>= 4,000 cases): thin (RAM), mix (RAM thin+5mm),
# mix with 5 mm from disk; 60 steps each + predict speed. Go if img/s >= ~45k (fib5 H100: 54k) and GPU util >= 70 %.
export FX_PARTIAL_OK=1
source $W/sbatch/common.sh
B="--mode bench --max_cases 4000 --bench_steps 60"
$PY $W/src/fx_train.py $ARGS $B --cfg bench_thin --res thin --ram thin || exit 1
$PY $W/src/fx_train.py $ARGS $B --cfg bench_mix --res mix --ram thin,5mm || exit 1
$PY $W/src/fx_train.py $ARGS $B --cfg bench_mix_disk5 --res mix --ram thin || exit 1
