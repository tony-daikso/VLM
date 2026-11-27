# step 2 = mix MIL 5-fold CV (cells 5, 6): balanced 50/50 per epoch, both caches in RAM (~225 GB -> sbatch --mem=250G).
# fallback if 250G is refused: FX_MIX_RAM=thin (5 mm half read from disk; check bench_mix_disk5 speed first).
source $W/sbatch/common.sh
$PY $W/src/fx_train.py $ARGS --mode cv --cfg mix_c1 --res mix --ram ${FX_MIX_RAM:-thin,5mm}
